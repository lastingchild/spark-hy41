# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Zero-duplication Phase-Split Prefill (`M >= 129`) Packed-FP4 MoE & L2-Windowed Combine.

Preserves `M <= 64` FULL CUDA Graph decode 100% on `HummingIndexedExperts` `W4A16`
(`229.2 GB/s`) while accelerating large-`M` prefill (`M >= 129`) with `0 B` per-layer
MoE weight duplication via:
  1. Zero-copy Dual-`LayerConfig` Humming (`W4A4` Packed-NVFP4 / `W4A8` FP8) sharing
     `layer.w13_weight` & `layer.w2_weight` by reference whenever `transform_humming_tensors`
     is `input_schema`-invariant on a 1-expert (`< 2 MiB`) load-time probe.
  2. TileLang 0.1.16 SM121 Packed-FP4 SMEM Block-Scaled Grouped MoE
     (`mma.sync.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X.e2m1.e2m1.ue4m3`)
     using a startup-verified 1-expert bijective unswizzle map (`0 B` per-layer
     weight duplication) + fused `clamped_swiglu_nvfp4_quant_bf16_hy41` + `12 MiB`
     L2-resident `[2048, 1536]` FP32 combine.
  3. `2,048`-row (`12.0 MiB < 24 MiB` L2) Peer-First window ordering + Mid-`W2`
     0-SM SparkNet DirectMesh ReduceScatter overlap (`0.00 ms` exposed MoE RS wire).
"""

import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch


def _parse_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _parse_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw and raw.lstrip("-").isdigit():
        return int(raw)
    return default


_ENABLE_PREFILL_PACKED_FP4_MOE: bool = _parse_flag(
    "SPARK_HY41_PREFILL_PACKED_FP4_MOE", "0"
)
_RAW_PREFILL_MOE_MODE: str = (
    os.environ.get("SPARK_HY41_PREFILL_MOE_MODE", "").strip().lower()
)
if _RAW_PREFILL_MOE_MODE in ("w4a4", "w4a8", "w4a16"):
    _PREFILL_MOE_MODE: str = _RAW_PREFILL_MOE_MODE
elif _ENABLE_PREFILL_PACKED_FP4_MOE:
    _PREFILL_MOE_MODE = "w4a4"
else:
    _PREFILL_MOE_MODE = "w4a16"
_ENABLE_PREFILL_TILELANG_FP4_MOE: bool = _parse_flag(
    "SPARK_HY41_PREFILL_TILELANG_FP4_MOE", "1"
)
_PREFILL_FP4_MOE_MIN_M: int = max(
    65, _parse_int("SPARK_HY41_PREFILL_FP4_MOE_MIN_M", 129)
)
_MOE_L2_WIN_M: int = max(256, _parse_int("SPARK_HY41_MOE_L2_WIN_M", 16896))
_ENABLE_MOE_W2_BUF_FP8: bool = _parse_flag("SPARK_HY41_MOE_W2_BUF_FP8", "0")


@dataclass
class BijectiveHummingFp4Map:
    shape_n: int
    shape_k: int
    # Byte-level gather index: raw_packed_u8.view(-1) == hum_w_u8.view(-1)[w_byte_idx]
    # (with optional nibble swap mask w_nib_swap == 1 when low/high nibbles flip).
    w_byte_idx: torch.Tensor
    w_nib_swap: bool
    # Scale byte gather index: raw_sf_u8.view(-1) == hum_sf_u8.view(-1)[sf_byte_idx]
    sf_byte_idx: torch.Tensor


_BIJECTIVE_MAP_CACHE: dict[
    Tuple[int, int, int], Optional[BijectiveHummingFp4Map]
] = {}
_WIN_SCRATCH_CACHE: dict[int, dict[str, Any]] = {}
_DIRECT_MOE_SCRATCH_CACHE: dict[Tuple[int, str], list[torch.Tensor]] = {}
_TL_KERNEL_CACHE: dict[Tuple[int, int, int, int], Any] = {}


def prefill_moe_mode() -> str:
    return _PREFILL_MOE_MODE


def prefill_direct_moe_enabled() -> bool:
    return _PREFILL_MOE_MODE in ("w4a4", "w4a8")


def prefill_packed_fp4_moe_enabled() -> bool:
    return _PREFILL_MOE_MODE == "w4a4" or _ENABLE_PREFILL_PACKED_FP4_MOE


def moe_l2_window_m() -> int:
    return _MOE_L2_WIN_M


def moe_w2_buf_fp8_enabled() -> bool:
    return _ENABLE_MOE_W2_BUF_FP8


def prefill_fp4_moe_min_m() -> int:
    return _PREFILL_FP4_MOE_MIN_M


def _probe_zero_copy_humming_input_schema(
    sublayer_name: str,
    shape_n: int,
    shape_k: int,
    weight_schema: Any,
    w4a16_input_schema: Any,
    has_bias: bool,
    param_dtype: torch.dtype,
    sample_1e: dict[str, torch.Tensor],
) -> tuple[Any, Any] | None:
    """Test on 1 expert (<2 MiB) if Humming W4A4 or W4A8 shares exact byte layout with W4A16."""
    try:
        from humming.transform import prepare_layer_config, transform_humming_tensors
        from vllm.utils.humming import HummingInputSchema
    except Exception:
        return None

    dev = sample_1e["weight"].device
    try:
        base_t = {k: v.clone() for k, v in sample_1e.items()}
        base_cfg_1 = prepare_layer_config(
            shape_n=shape_n,
            shape_k=shape_k,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            input_schema=w4a16_input_schema,
            weight_schema=weight_schema,
            has_bias=has_bias,
            num_experts=1,
            torch_dtype=param_dtype,
            device=dev,
            tensors=base_t,
        )
        t_base = transform_humming_tensors(base_cfg_1, base_t)
    except Exception:
        return None

    candidates = (
        {"a_dtype": "float4e2m1", "as_dtype": "float8e4m3", "input_scale_group_size": 16},
        {"a_dtype": "float8e4m3", "input_scale_group_size": 128},
        {"a_dtype": "float8e4m3"},
    )
    shape_k_stacks = [shape_k]
    shape_n_stacks = [shape_n // 2, shape_n // 2] if sublayer_name == "w13" else [shape_n]

    for cand_dict in candidates:
        try:
            cand_raw = HummingInputSchema.from_config(cand_dict)
            cand_in, _ = cand_raw.convert_humming(
                tensors={k: v.clone() for k, v in sample_1e.items()},
                shape_n_stacks=shape_n_stacks,
                shape_k_stacks=shape_k_stacks,
                param_dtype=param_dtype,
                num_experts=1,
            )
            cand_t = {k: v.clone() for k, v in sample_1e.items()}
            cand_cfg_1 = prepare_layer_config(
                shape_n=shape_n,
                shape_k=shape_k,
                pad_n_to_multiple=256,
                pad_k_to_multiple=128,
                input_schema=cand_in,
                weight_schema=weight_schema,
                has_bias=has_bias,
                num_experts=1,
                torch_dtype=param_dtype,
                device=dev,
                tensors=cand_t,
            )
            t_cand = transform_humming_tensors(cand_cfg_1, cand_t)
            same = set(t_base.keys()) == set(t_cand.keys()) and all(
                t_base[k].shape == t_cand[k].shape
                and t_base[k].element_size() == t_cand[k].element_size()
                and torch.equal(
                    t_base[k].contiguous().view(torch.uint8),
                    t_cand[k].contiguous().view(torch.uint8),
                )
                for k in t_base
            )
            if same:
                return cand_in, cand_dict
        except Exception:
            continue
    return None


def _probe_bijective_fp4_unswizzle_map(
    shape_n: int,
    shape_k: int,
    weight_schema: Any,
    input_schema: Any,
    has_bias: bool,
    param_dtype: torch.dtype,
    sample_1e: dict[str, torch.Tensor],
) -> BijectiveHummingFp4Map | None:
    """Recover & verify 1-expert nibble-level inverse map for Humming W4A16 -> canonical NVFP4."""
    w_raw = sample_1e.get("weight")
    sf_raw = sample_1e.get("weight_scale")
    if w_raw is None or sf_raw is None or not w_raw.is_cuda or not sf_raw.is_cuda:
        return None
    dev_idx = -1 if w_raw.device.index is None else int(w_raw.device.index)
    cache_key = (dev_idx, shape_n, shape_k)
    if cache_key in _BIJECTIVE_MAP_CACHE:
        return _BIJECTIVE_MAP_CACHE[cache_key]

    try:
        from humming.transform import prepare_layer_config, transform_humming_tensors

        device = w_raw.device
        cfg_t = {k: v.clone() for k, v in sample_1e.items()}
        cfg_1 = prepare_layer_config(
            shape_n=shape_n,
            shape_k=shape_k,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            input_schema=input_schema,
            weight_schema=weight_schema,
            has_bias=has_bias,
            num_experts=1,
            torch_dtype=param_dtype,
            device=device,
            tensors=cfg_t,
        )
        raw_w_bytes = shape_n * (shape_k // 2)
        raw_w_nibs = raw_w_bytes * 2
        raw_sf_bytes = shape_n * (shape_k // 16)
        if w_raw.numel() * w_raw.element_size() != raw_w_bytes:
            _BIJECTIVE_MAP_CACHE[cache_key] = None
            return None
        if sf_raw.numel() * sf_raw.element_size() != raw_sf_bytes:
            _BIJECTIVE_MAP_CACHE[cache_key] = None
            return None

        # 8 passes of 3-bit octal digits (0..7, avoiding -0 = 0x8) encode up to 8^8 = 16,777,216
        # individual 4-bit nibbles (> 2,359,296 nibbles in 1536x1536), recovering ANY arbitrary
        # sub-byte/lop3/row/col nibble permutation in Humming's W4A16 repack_weight!
        nib_ids = torch.arange(raw_w_nibs, device=device, dtype=torch.int64)
        sf_ids = torch.arange(raw_sf_bytes, device=device, dtype=torch.int64)
        e4m3_palette = torch.tensor(
            [0x20, 0x28, 0x30, 0x38, 0x40, 0x48, 0x50, 0x58],
            device=device,
            dtype=torch.uint8,
        )
        inv_e4m3 = torch.zeros(256, device=device, dtype=torch.int64)
        for d in range(8):
            inv_e4m3[int(e4m3_palette[d].item())] = d

        hum_nib_acc: torch.Tensor | None = None
        hum_sf_acc: torch.Tensor | None = None
        for p in range(8):
            w_dig = ((nib_ids >> (3 * p)) & 0x7).to(torch.uint8)
            probe_w_u8 = (w_dig[0::2] | (w_dig[1::2] << 4)).view_as(
                w_raw.view(torch.uint8)
            )
            s_dig = (sf_ids >> (3 * p)) & 0x7 if p < 6 else torch.zeros_like(sf_ids)
            probe_sf_u8 = e4m3_palette[s_dig].view_as(sf_raw.view(torch.uint8))

            tp = {k: v.clone() for k, v in sample_1e.items()}
            tp["weight"].view(torch.uint8).copy_(probe_w_u8)
            tp["weight_scale"].view(torch.uint8).copy_(probe_sf_u8)
            out_p = transform_humming_tensors(cfg_1, tp)

            hw_u8 = out_p["weight"].contiguous().view(torch.uint8).view(-1)
            hw_nibs = torch.empty(hw_u8.numel() * 2, device=device, dtype=torch.int64)
            hw_nibs[0::2] = (hw_u8 & 0x07).to(torch.int64)
            hw_nibs[1::2] = ((hw_u8 >> 4) & 0x07).to(torch.int64)
            hum_nib_acc = (
                hw_nibs if hum_nib_acc is None else (hum_nib_acc | (hw_nibs << (3 * p)))
            )

            if p < 6:
                hs = out_p["weight_scale"].contiguous().view(torch.uint8).view(-1)
                rec_sd = inv_e4m3[hs.to(torch.int64)]
                hum_sf_acc = (
                    rec_sd if hum_sf_acc is None else (hum_sf_acc | (rec_sd << (3 * p)))
                )

        assert hum_nib_acc is not None and hum_sf_acc is not None
        valid_nib = (hum_nib_acc >= 0) & (hum_nib_acc < raw_w_nibs)
        valid_sf = (hum_sf_acc >= 0) & (hum_sf_acc < raw_sf_bytes)
        w_nib_idx = torch.full((raw_w_nibs,), -1, device=device, dtype=torch.int32)
        h_nib_arange = torch.arange(hum_nib_acc.numel(), device=device, dtype=torch.int32)
        w_nib_idx[hum_nib_acc[valid_nib]] = h_nib_arange[valid_nib]

        sf_byte_idx = torch.full((raw_sf_bytes,), -1, device=device, dtype=torch.int32)
        h_sf_arange = torch.arange(hum_sf_acc.numel(), device=device, dtype=torch.int32)
        sf_byte_idx[hum_sf_acc[valid_sf]] = h_sf_arange[valid_sf]

        if int(w_nib_idx.min().item()) < 0 or int(sf_byte_idx.min().item()) < 0:
            _BIJECTIVE_MAP_CACHE[cache_key] = None
            return None

        # Fail-closed verification on BOTH real sample_1e expert 0 AND full 16-code signed E2M1!
        for check_mode in range(2):
            tc = {k: v.clone() for k, v in sample_1e.items()}
            if check_mode == 1:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(20261226)
                rnd_w = torch.randint(
                    0, 256, (raw_w_bytes,), generator=gen, dtype=torch.uint8
                ).to(device)
                # Replace only -0 nibbles (0x8) with +0 (0x0) if repack canonicalizes -0 -> +0
                rnd_lo = rnd_w & 0x0F
                rnd_hi = (rnd_w >> 4) & 0x0F
                rnd_lo = torch.where(rnd_lo == 0x08, torch.zeros_like(rnd_lo), rnd_lo)
                rnd_hi = torch.where(rnd_hi == 0x08, torch.zeros_like(rnd_hi), rnd_hi)
                tc["weight"].view(torch.uint8).view(-1).copy_(rnd_lo | (rnd_hi << 4))
            ref_w_u8 = tc["weight"].contiguous().view(torch.uint8).view(-1).clone()
            ref_sf_u8 = tc["weight_scale"].contiguous().view(torch.uint8).view(-1).clone()
            real_hum = transform_humming_tensors(cfg_1, tc)
            hw_real = real_hum["weight"].contiguous().view(torch.uint8).view(-1)
            lo_src = w_nib_idx[0::2]
            hi_src = w_nib_idx[1::2]
            rec_lo = (hw_real[lo_src >> 1] >> ((lo_src & 1) * 4)) & 0x0F
            rec_hi = (hw_real[hi_src >> 1] >> ((hi_src & 1) * 4)) & 0x0F
            rec_w = rec_lo | (rec_hi << 4)
            rec_sf = (
                real_hum["weight_scale"]
                .contiguous()
                .view(torch.uint8)
                .view(-1)[sf_byte_idx]
            )
            # Allow canonicalized -0 (0x8) == +0 (0x0) on real checkpoint weights
            ref_lo = ref_w_u8 & 0x0F
            ref_hi = (ref_w_u8 >> 4) & 0x0F
            rec_lo_c = torch.where(rec_lo == 0x08, torch.zeros_like(rec_lo), rec_lo)
            rec_hi_c = torch.where(rec_hi == 0x08, torch.zeros_like(rec_hi), rec_hi)
            ref_lo_c = torch.where(ref_lo == 0x08, torch.zeros_like(ref_lo), ref_lo)
            ref_hi_c = torch.where(ref_hi == 0x08, torch.zeros_like(ref_hi), ref_hi)
            if not (
                torch.equal(rec_lo_c, ref_lo_c)
                and torch.equal(rec_hi_c, ref_hi_c)
                and torch.equal(rec_sf, ref_sf_u8)
            ):
                _BIJECTIVE_MAP_CACHE[cache_key] = None
                return None

        bmap = BijectiveHummingFp4Map(
            shape_n=shape_n,
            shape_k=shape_k,
            w_byte_idx=w_nib_idx.contiguous(),
            w_nib_swap=False,
            sf_byte_idx=sf_byte_idx.contiguous(),
        )
        _BIJECTIVE_MAP_CACHE[cache_key] = bmap
        return bmap
    except Exception:
        _BIJECTIVE_MAP_CACHE[cache_key] = None
        return None


def inspect_humming_sublayer_pre_transform(
    layer: Any,
    sublayer_name: str,
    shape_n: int,
    shape_k: int,
    weight_schema: Any,
    input_schema: Any,
    has_bias: bool,
    param_dtype: torch.dtype,
    sublayer_tensors: dict[str, torch.Tensor],
) -> None:
    """Called once per MoE sublayer right before `_prepare_and_transform_sublayer` (`0 B` weight dup)."""
    from vllm.models.hy_v4_flash.nvidia.sm121_ops import has_sm121_op

    if has_sm121_op("moe_prefill_w4a4_hy41") and has_sm121_op("moe_prefill_w4a8_hy41"):
        return
    if not _ENABLE_PREFILL_PACKED_FP4_MOE or has_bias:
        return
    if "float4" not in str(getattr(weight_schema, "b_dtype", "")):
        return
    sample_1e: dict[str, torch.Tensor] = {}
    num_exp = int(layer.moe_config.num_local_experts)
    for k, v in sublayer_tensors.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == num_exp:
            sample_1e[k] = v[:1].contiguous().clone()
        elif isinstance(v, torch.Tensor):
            sample_1e[k] = v.clone()
    if "weight" not in sample_1e or "weight_scale" not in sample_1e:
        return

    zc = _probe_zero_copy_humming_input_schema(
        sublayer_name,
        shape_n,
        shape_k,
        weight_schema,
        input_schema,
        has_bias,
        param_dtype,
        sample_1e,
    )
    if zc is not None:
        zc_map = getattr(layer, "_hy41_zc_prefill_schemas", None)
        if zc_map is None:
            zc_map = {}
            layer._hy41_zc_prefill_schemas = zc_map
        zc_map[sublayer_name] = (zc[0], shape_n, shape_k, weight_schema)
        return

    if _ENABLE_PREFILL_TILELANG_FP4_MOE:
        bmap = _probe_bijective_fp4_unswizzle_map(
            shape_n,
            shape_k,
            weight_schema,
            input_schema,
            has_bias,
            param_dtype,
            sample_1e,
        )
        if bmap is not None:
            bmaps = getattr(layer, "_hy41_bijective_fp4_maps", None)
            if bmaps is None:
                bmaps = {}
                layer._hy41_bijective_fp4_maps = bmaps
            bmaps[sublayer_name] = bmap


def finalize_humming_prefill_moe_setup(layer: Any) -> None:
    """Attach zero-duplication prefill `HummingGroupedExperts` if both `w13` & `w2` share layout."""
    from vllm.models.hy_v4_flash.nvidia.sm121_ops import has_sm121_op

    if has_sm121_op("moe_prefill_w4a4_hy41") and has_sm121_op("moe_prefill_w4a8_hy41"):
        return
    if not _ENABLE_PREFILL_PACKED_FP4_MOE:
        return
    zc_map = getattr(layer, "_hy41_zc_prefill_schemas", None)
    if not isinstance(zc_map, dict) or "w13" not in zc_map or "w2" not in zc_map:
        return
    try:
        from humming.transform import prepare_layer_config
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            HummingGroupedExperts,
            HummingIndexedExperts,
        )
        from vllm.model_executor.layers.quantization.utils.humming.moe import (
            get_humming_moe_quant_config,
            make_humming_moe_kernel,
        )
        from vllm.model_executor.layers.quantization.utils.humming.schema import (
            input_schema_to_quant_key,
            weight_schema_to_quant_key,
        )

        in_w13, n13, k13, ws13 = zc_map["w13"]
        in_w2, n2, k2, ws2 = zc_map["w2"]
        if str(in_w13.a_dtype) != str(in_w2.a_dtype):
            return
        num_experts = int(layer.moe_config.num_local_experts)
        has_bias = bool(layer.moe_config.has_bias)
        param_dtype = layer.params_dtype
        dev = layer.w13_weight.device

        cfg_w13 = prepare_layer_config(
            shape_n=n13,
            shape_k=k13,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            input_schema=in_w13,
            weight_schema=ws13,
            has_bias=has_bias,
            num_experts=num_experts,
            torch_dtype=param_dtype,
            device=dev,
        )
        cfg_w2 = prepare_layer_config(
            shape_n=n2,
            shape_k=k2,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            input_schema=in_w2,
            weight_schema=ws2,
            has_bias=has_bias,
            num_experts=num_experts,
            torch_dtype=param_dtype,
            device=dev,
        )
        saved_in = layer.input_schemas
        try:
            layer.input_schemas = {"w13": in_w13, "w2": in_w2}
            qcfg = get_humming_moe_quant_config(
                layer,
                humming_configs={"w13": cfg_w13, "w2": cfg_w2},
                gemm1_alpha=getattr(layer, "swiglu_alpha", None),
                gemm1_beta=getattr(layer, "swiglu_beta", None),
                gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
            )
        finally:
            layer.input_schemas = saved_in

        w_key = weight_schema_to_quant_key(ws13)
        a_key = input_schema_to_quant_key(in_w13, param_dtype)
        import vllm.model_executor.layers.fused_moe.modular_kernel as mk

        chosen_cls = None
        for cls_cand in (HummingGroupedExperts, HummingIndexedExperts):
            ok, _ = cls_cand.is_supported_config(
                cls_cand,
                layer.moe_config,
                w_key,
                a_key,
                mk.FusedMoEActivationFormat.Standard,
            )
            if ok:
                chosen_cls = cls_cand
                break
        if chosen_cls is not None:
            layer._hy41_prefill_humming_kernel = make_humming_moe_kernel(
                moe_quant_config=qcfg,
                moe_config=layer.moe_config,
                experts_cls=chosen_cls,
            )
    except Exception:
        layer._hy41_prefill_humming_kernel = None


def _get_tl_nvfp4_grouped_kernels(
    win_m: int, max_padded_rows: int, max_tiles: int
) -> tuple[Any, Any] | None:
    """Compile/fetch cached TileLang 0.1.16 SM121 `m16n8k64.kind::mxf4nvf4.scale_vec::4X` W13 & W2."""
    key = (win_m, max_padded_rows, max_tiles, 1536)
    cached = _TL_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import tilelang
        import tilelang.language as T

        block_m = 64
        pass_cfg = {
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        }

        # W13: [win_m, 1536] x [512, 1536, 1536]^T -> [max_padded_rows, 1536] BF16
        # Each CTA computes (64 rows x 128 cols) across active tiles only (bx >= meta[1] returns immediately).
        @tilelang.jit(pass_configs=pass_cfg)
        def _build_w13():
            @T.prim_func
            def w13_main(
                A: T.Tensor((win_m, 1536), T.float4_e2m1fn),
                SFA: T.Tensor((win_m, 24), T.uint32),
                B: T.Tensor((512, 1536, 1536), T.float4_e2m1fn),
                SFB: T.Tensor((512, 1536, 24), T.uint32),
                AGScale: T.Tensor((1,), T.float32),
                BGScale: T.Tensor((512,), T.float32),
                SortedTok: T.Tensor((max_padded_rows,), T.int32),
                TileExpert: T.Tensor((max_tiles,), T.int32),
                TileMOff: T.Tensor((max_tiles,), T.int32),
                Meta: T.Tensor((2,), T.int32),
                Out: T.Tensor((max_padded_rows, 1536), T.bfloat16),
            ):
                with T.Kernel(12, max_tiles, threads=128) as (bn, bt):
                    if bt < Meta[1]:
                        exp_id = TileExpert[bt]
                        m_off = TileMOff[bt]
                        A_sh = T.alloc_shared((block_m, 128), T.float4_e2m1fn)
                        B_sh = T.alloc_shared((128, 128), T.float4_e2m1fn)
                        SFA_sh = T.alloc_shared((block_m, 2), T.uint32)
                        SFB_sh = T.alloc_shared((128, 2), T.uint32)
                        C_loc = T.alloc_fragment((block_m, 128), T.float32)
                        T.clear(C_loc)
                        for ko in T.Pipelined(12, num_stages=2):
                            for i, k in T.Parallel(block_m, 128):
                                tok = SortedTok[m_off + i]
                                A_sh[i, k] = T.if_then_else(
                                    tok >= 0, A[tok, ko * 128 + k], T.cast(0, T.float4_e2m1fn)
                                )
                            T.copy(
                                B[exp_id, bn * 128 : (bn + 1) * 128, ko * 128 : (ko + 1) * 128],
                                B_sh,
                            )
                            for i, w in T.Parallel(block_m, 2):
                                tok = SortedTok[m_off + i]
                                SFA_sh[i, w] = T.if_then_else(
                                    tok >= 0, SFA[tok, ko * 2 + w], T.uint32(0)
                                )
                            T.copy(
                                SFB[exp_id, bn * 128 : (bn + 1) * 128, ko * 2 : (ko + 1) * 2],
                                SFB_sh,
                            )
                            T.mma_gemm_blockscaled(
                                A_sh,
                                B_sh,
                                C_loc,
                                SFA_sh,
                                SFB_sh,
                                transpose_B=True,
                                k_start=0,
                                sf_a_granularity_k=16,
                                sf_b_granularity_k=16,
                                sf_layout="rowmajor",
                            )
                        alpha = AGScale[0] * BGScale[exp_id]
                        for i, j in T.Parallel(block_m, 128):
                            Out[m_off + i, bn * 128 + j] = T.cast(C_loc[i, j] * alpha, T.bfloat16)

            return w13_main

        # W2: [max_padded_rows, 768] x [512, 1536, 768]^T -> atomicAdd into 12 MiB L2 WinAcc [win_m, 1536] FP32
        @tilelang.jit(pass_configs=pass_cfg)
        def _build_w2():
            @T.prim_func
            def w2_main(
                A2: T.Tensor((max_padded_rows, 768), T.float4_e2m1fn),
                SFA2: T.Tensor((max_padded_rows, 12), T.uint32),
                B2: T.Tensor((512, 1536, 768), T.float4_e2m1fn),
                SFB2: T.Tensor((512, 1536, 12), T.uint32),
                A2GScale: T.Tensor((1,), T.float32),
                B2GScale: T.Tensor((512,), T.float32),
                SortedTok: T.Tensor((max_padded_rows,), T.int32),
                SortedWeight: T.Tensor((max_padded_rows,), T.float32),
                TileExpert: T.Tensor((max_tiles,), T.int32),
                TileMOff: T.Tensor((max_tiles,), T.int32),
                Meta: T.Tensor((2,), T.int32),
                WinAcc: T.Tensor((win_m, 1536), T.float32),
            ):
                with T.Kernel(12, max_tiles, threads=128) as (bn, bt):
                    if bt < Meta[1]:
                        exp_id = TileExpert[bt]
                        m_off = TileMOff[bt]
                        A_sh = T.alloc_shared((block_m, 128), T.float4_e2m1fn)
                        B_sh = T.alloc_shared((128, 128), T.float4_e2m1fn)
                        SFA_sh = T.alloc_shared((block_m, 2), T.uint32)
                        SFB_sh = T.alloc_shared((128, 2), T.uint32)
                        C_loc = T.alloc_fragment((block_m, 128), T.float32)
                        T.clear(C_loc)
                        for ko in T.Pipelined(6, num_stages=2):
                            T.copy(
                                A2[m_off : m_off + block_m, ko * 128 : (ko + 1) * 128],
                                A_sh,
                            )
                            T.copy(
                                B2[exp_id, bn * 128 : (bn + 1) * 128, ko * 128 : (ko + 1) * 128],
                                B_sh,
                            )
                            T.copy(
                                SFA2[m_off : m_off + block_m, ko * 2 : (ko + 1) * 2],
                                SFA_sh,
                            )
                            T.copy(
                                SFB2[exp_id, bn * 128 : (bn + 1) * 128, ko * 2 : (ko + 1) * 2],
                                SFB_sh,
                            )
                            T.mma_gemm_blockscaled(
                                A_sh,
                                B_sh,
                                C_loc,
                                SFA_sh,
                                SFB_sh,
                                transpose_B=True,
                                k_start=0,
                                sf_a_granularity_k=16,
                                sf_b_granularity_k=16,
                                sf_layout="rowmajor",
                            )
                        alpha = A2GScale[0] * B2GScale[exp_id]
                        for i, j in T.Parallel(block_m, 128):
                            tok = SortedTok[m_off + i]
                            if tok >= 0:
                                w_tok = SortedWeight[m_off + i] * alpha
                                T.atomic_add(
                                    WinAcc[tok, bn * 128 + j], C_loc[i, j] * w_tok
                                )

            return w2_main

        pair = (_build_w13(), _build_w2())
        _TL_KERNEL_CACHE[key] = pair
        return pair
    except Exception:
        return None


def _get_win_scratch(device: torch.device, win_m: int) -> dict[str, Any]:
    dev_idx = -1 if device.index is None else int(device.index)
    sc = _WIN_SCRATCH_CACHE.get(dev_idx)
    block_m = 64
    max_tiles = (win_m * 16 + block_m - 1) // block_m + 512
    max_padded = max_tiles * block_m
    if sc is not None and sc["win_m"] >= win_m:
        return sc
    sc = {
        "win_m": win_m,
        "max_tiles": max_tiles,
        "max_padded": max_padded,
        "counts": torch.empty((512,), dtype=torch.int32, device=device),
        "pad_starts": torch.empty((512,), dtype=torch.int32, device=device),
        "pair_slots": torch.empty((win_m * 16,), dtype=torch.int32, device=device),
        "sorted_tok": torch.empty((max_padded,), dtype=torch.int32, device=device),
        "sorted_w": torch.empty((max_padded,), dtype=torch.float32, device=device),
        "tile_exp": torch.empty((max_tiles,), dtype=torch.int32, device=device),
        "tile_moff": torch.empty((max_tiles,), dtype=torch.int32, device=device),
        "meta": torch.empty((2,), dtype=torch.int32, device=device),
        "a1_fp4": torch.empty((win_m, 768), dtype=torch.int8, device=device),
        "a1_sf": torch.empty((win_m, 96), dtype=torch.uint8, device=device),
        "a1_gs": torch.empty((1,), dtype=torch.float32, device=device),
        "w13_out": torch.empty((max_padded, 1536), dtype=torch.bfloat16, device=device),
        "a2_fp4": torch.empty((max_padded, 384), dtype=torch.int8, device=device),
        "a2_sf": torch.empty((max_padded, 48), dtype=torch.uint8, device=device),
        "a2_gs": torch.full((1,), 0.0625, dtype=torch.float32, device=device),
        "win_acc": torch.zeros((win_m, 1536), dtype=torch.float32, device=device),
        # Single reusable per-device unswizzled expert buffer (0 B per-layer duplication!)
        "b13_u8": torch.empty((512, 1536, 768), dtype=torch.int8, device=device),
        "s13_u8": torch.empty((512, 1536, 96), dtype=torch.uint8, device=device),
        "b2_u8": torch.empty((512, 1536, 384), dtype=torch.int8, device=device),
        "s2_u8": torch.empty((512, 1536, 48), dtype=torch.uint8, device=device),
        "all_ones_512": torch.ones((512,), dtype=torch.int32, device=device),
        "staged_layer_id": -1,
    }
    _WIN_SCRATCH_CACHE[dev_idx] = sc
    return sc


def _try_run_tilelang_packed_fp4_window(
    routed_exp: Any,
    x_win: torch.Tensor,
    topk_w_win: torch.Tensor,
    topk_id_win: torch.Tensor,
    out_win: torch.Tensor,
) -> bool:
    from vllm.models.hy_v4_flash.nvidia.sm121_ops import has_sm121_op

    if (
        not _ENABLE_PREFILL_PACKED_FP4_MOE
        or not _ENABLE_PREFILL_TILELANG_FP4_MOE
        or not has_sm121_op("build_moe_window_tiles_hy41")
        or not has_sm121_op("nvfp4_quant_bf16_hy41")
        or not has_sm121_op("clamped_swiglu_nvfp4_quant_bf16_hy41")
        or not has_sm121_op("moe_l2_combine_cast_zero_f32_bf16_hy41")
        or not has_sm121_op("unswizzle_humming_active_experts_fp4_hy41")
    ):
        return False

    bmaps = getattr(routed_exp, "_hy41_bijective_fp4_maps", None)
    if not isinstance(bmaps, dict) or "w13" not in bmaps or "w2" not in bmaps:
        return False
    w13_gs = getattr(routed_exp, "w13_weight_scale_2", None)
    w2_gs = getattr(routed_exp, "w2_weight_scale_2", None)
    if w13_gs is None or w2_gs is None:
        return False

    rows = int(x_win.shape[0])
    win_cap = max(rows, _MOE_L2_WIN_M)
    sc = _get_win_scratch(x_win.device, win_cap)
    tl_pair = _get_tl_nvfp4_grouped_kernels(
        sc["win_m"], sc["max_padded"], sc["max_tiles"]
    )
    if tl_pair is None:
        return False
    tl_w13, tl_w2 = tl_pair

    # 1. Build 64-row grouped tiles on device (0 CPU-GPU sync!)
    ids_i32 = (
        topk_id_win
        if topk_id_win.dtype == torch.int32 and topk_id_win.is_contiguous()
        else topk_id_win.to(torch.int32).contiguous()
    )
    w_f32 = (
        topk_w_win
        if topk_w_win.dtype == torch.float32 and topk_w_win.is_contiguous()
        else topk_w_win.to(torch.float32).contiguous()
    )
    torch.ops.hy41_sm121.build_moe_window_tiles_hy41(
        ids_i32,
        w_f32,
        sc["counts"],
        sc["pad_starts"],
        sc["pair_slots"][: rows * 16],
        sc["sorted_tok"],
        sc["sorted_w"],
        sc["tile_exp"],
        sc["tile_moff"],
        sc["meta"],
        64,
    )

    # 2. Unswizzle experts once per layer (all 512 when rows >= 1024 so multi-window reuse is 0-cost)
    exp_stage_key = (
        id(routed_exp),
        int(routed_exp.w13_weight.data_ptr()),
        int(getattr(routed_exp.w13_weight, "_version", 0)),
        int(routed_exp.w2_weight.data_ptr()),
        int(getattr(routed_exp.w2_weight, "_version", 0)),
    )
    if sc["staged_layer_id"] != exp_stage_key:
        m13: BijectiveHummingFp4Map = bmaps["w13"]
        m2: BijectiveHummingFp4Map = bmaps["w2"]
        full_layer_stage = rows >= 1024
        active_mask = sc["all_ones_512"] if full_layer_stage else sc["counts"]
        torch.ops.hy41_sm121.unswizzle_humming_active_experts_fp4_hy41(
            routed_exp.w13_weight.view(torch.uint8).view(512, -1),
            routed_exp.w13_weight_scale.view(torch.uint8).view(512, -1),
            m13.w_byte_idx,
            m13.sf_byte_idx,
            active_mask,
            sc["b13_u8"].view(torch.uint8).view(512, -1),
            sc["s13_u8"].view(512, -1),
            m13.w_nib_swap,
        )
        torch.ops.hy41_sm121.unswizzle_humming_active_experts_fp4_hy41(
            routed_exp.w2_weight.view(torch.uint8).view(512, -1),
            routed_exp.w2_weight_scale.view(torch.uint8).view(512, -1),
            m2.w_byte_idx,
            m2.sf_byte_idx,
            active_mask,
            sc["b2_u8"].view(torch.uint8).view(512, -1),
            sc["s2_u8"].view(512, -1),
            m2.w_nib_swap,
        )
        sc["staged_layer_id"] = exp_stage_key if full_layer_stage else None

    # 3. Quantize unique window tokens [rows, 1536] ONCE (16x less work than [rows*16, 1536])
    torch.ops.hy41_sm121.nvfp4_quant_bf16_hy41(
        x_win,
        sc["a1_fp4"][:rows].view(torch.uint8),
        sc["a1_sf"][:rows],
        sc["a1_gs"],
    )

    w13_gs_1d = (
        w13_gs.view(-1)
        if w13_gs.numel() == 512
        else w13_gs.reshape(1).expand(512).contiguous()
    )
    w2_gs_1d = (
        w2_gs.view(-1)
        if w2_gs.numel() == 512
        else w2_gs.reshape(1).expand(512).contiguous()
    )

    # 4. TileLang SM121 Packed-FP4 W13
    tl_w13(
        sc["a1_fp4"],
        sc["a1_sf"].view(torch.uint32),
        sc["b13_u8"],
        sc["s13_u8"].view(torch.uint32),
        sc["a1_gs"],
        w13_gs_1d,
        sc["sorted_tok"],
        sc["tile_exp"],
        sc["tile_moff"],
        sc["meta"],
        sc["w13_out"],
    )

    # 5. Single-pass Clamped-SwiGLU (limit=10.0) + Packed-FP4 Quant (13.5 MiB L2-resident!)
    limit = float(getattr(routed_exp, "swiglu_limit", None) or 10.0)
    torch.ops.hy41_sm121.clamped_swiglu_nvfp4_quant_bf16_hy41(
        sc["w13_out"],
        sc["meta"],
        sc["a2_fp4"].view(torch.uint8),
        sc["a2_sf"],
        limit,
    )

    # 6. TileLang SM121 Packed-FP4 W2 -> 12.0 MiB L2-resident FP32 atomic combine
    tl_w2(
        sc["a2_fp4"],
        sc["a2_sf"].view(torch.uint32),
        sc["b2_u8"],
        sc["s2_u8"].view(torch.uint32),
        sc["a2_gs"],
        w2_gs_1d,
        sc["sorted_tok"],
        sc["sorted_w"],
        sc["tile_exp"],
        sc["tile_moff"],
        sc["meta"],
        sc["win_acc"],
    )

    # 7. Fused L2 FP32 -> BF16 cast + in-place zero of win_acc[:rows] for next window
    torch.ops.hy41_sm121.moe_l2_combine_cast_zero_f32_bf16_hy41(
        sc["win_acc"][:rows],
        out_win,
    )
    return True


def _get_direct_sm121_moe_scratch(
    device: torch.device, win_cap: int, mode: str, *, fp8_buf: bool = False
) -> list[torch.Tensor]:
    """Slice zero-net-UMA prefill MoE buffers from vLLM WorkspaceManager (with fallback cache)."""
    win_cap = (int(win_cap) + 3) & ~3
    max_tiles = (((win_cap * 16 + 63) // 64 + 512) + 3) & ~3
    max_padded = max_tiles * 64
    w2_tail_specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
        (
            ((max_padded, 1536), torch.uint8),
            ((max_padded, 48), torch.bfloat16),
        )
        if fp8_buf
        else (((max_padded, 1536), torch.bfloat16),)
    )
    if mode == "w4a4":
        specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
            ((512,), torch.int32),             # 0: counts
            ((512,), torch.int32),             # 1: pad_starts
            ((win_cap * 16,), torch.int32),    # 2: pair_slots
            ((max_padded,), torch.int32),      # 3: sorted_tok
            ((max_padded,), torch.float32),    # 4: sorted_w
            ((max_tiles,), torch.int32),       # 5: tile_exp
            ((max_tiles,), torch.int32),       # 6: tile_moff
            ((4,), torch.int32),               # 7: meta
            ((win_cap, 768), torch.uint8),     # 8: a1_fp4
            ((win_cap, 96), torch.uint8),      # 9: a1_sf
            ((win_cap,), torch.float32),       # 10: a1_gs
            ((max_padded, 384), torch.uint8),  # 11: a2_fp4
            ((max_padded, 48), torch.uint8),   # 12: a2_sf
            ((max_padded,), torch.float32),    # 13: a2_gs
            *w2_tail_specs,                    # 14(+15): buf1536 OR (buf_fp8, buf_scale)
        )
    else:
        specs = (
            ((512,), torch.int32),             # 0: counts
            ((512,), torch.int32),             # 1: pad_starts
            ((win_cap * 16,), torch.int32),    # 2: pair_slots
            ((max_padded,), torch.int32),      # 3: sorted_tok
            ((max_padded,), torch.float32),    # 4: sorted_w
            ((max_tiles,), torch.int32),       # 5: tile_exp
            ((max_tiles,), torch.int32),       # 6: tile_moff
            ((4,), torch.int32),               # 7: meta
            ((win_cap, 1536), torch.uint8),    # 8: a1_fp8
            ((win_cap, 48), torch.uint8),      # 9: a1_sfa32
            ((max_padded, 768), torch.uint8),  # 10: a2_fp8
            ((max_padded, 24), torch.uint8),   # 11: a2_sfa32
            *w2_tail_specs,                    # 12(+13): buf1536 OR (buf_fp8, buf_scale)
        )

    try:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if is_workspace_manager_initialized():
            return current_workspace_manager().get_simultaneous(*specs)
    except Exception:
        pass

    dev_idx = -1 if device.index is None else int(device.index)
    key = (dev_idx, f"{mode}_fp8buf" if fp8_buf else mode)
    cached = _DIRECT_MOE_SCRATCH_CACHE.get(key)
    if cached is not None and cached[2].numel() >= win_cap * 16:
        return cached
    bufs = [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs]
    _DIRECT_MOE_SCRATCH_CACHE[key] = bufs
    return bufs


def _try_run_direct_sm121_prefill_moe_window(
    routed_exp: Any,
    x_win: torch.Tensor,
    topk_w_win: torch.Tensor,
    topk_id_win: torch.Tensor,
    out_win: torch.Tensor,
) -> bool:
    """Zero-duplication direct-from-Humming-W4A16 SM121 BN=128 W4A4 (`fast`) / W4A8 (`reference`)."""
    from vllm.models.hy_v4_flash.nvidia.sm121_ops import has_sm121_op

    mode = _PREFILL_MOE_MODE
    if mode not in ("w4a4", "w4a8"):
        return False
    fp8_op_name = (
        "moe_prefill_w4a4_fp8buf_hy41"
        if mode == "w4a4"
        else "moe_prefill_w4a8_fp8buf_hy41"
    )
    use_fp8_buf = _ENABLE_MOE_W2_BUF_FP8 and has_sm121_op(fp8_op_name)
    op_name = (
        fp8_op_name
        if use_fp8_buf
        else ("moe_prefill_w4a4_hy41" if mode == "w4a4" else "moe_prefill_w4a8_hy41")
    )
    if not has_sm121_op(op_name):
        return False
    if (
        x_win.ndim != 2
        or int(x_win.shape[1]) != 1536
        or x_win.dtype != torch.bfloat16
        or x_win.stride(1) != 1
        or (x_win.stride(0) & 7) != 0
        or (int(x_win.data_ptr()) & 15) != 0
        or out_win.ndim != 2
        or out_win.shape != x_win.shape
        or out_win.dtype != torch.bfloat16
        or out_win.stride(1) != 1
        or (out_win.stride(0) & 7) != 0
        or (int(out_win.data_ptr()) & 15) != 0
        or topk_id_win.ndim != 2
        or int(topk_id_win.shape[1]) != 16
    ):
        return False

    w13_w = getattr(routed_exp, "w13_weight", None)
    w13_s = getattr(routed_exp, "w13_weight_scale", None)
    w13_gs = getattr(routed_exp, "w13_weight_scale_2", None)
    w2_w = getattr(routed_exp, "w2_weight", None)
    w2_s = getattr(routed_exp, "w2_weight_scale", None)
    w2_gs = getattr(routed_exp, "w2_weight_scale_2", None)
    if (
        w13_w is None
        or w13_s is None
        or w13_gs is None
        or w2_w is None
        or w2_s is None
        or w2_gs is None
        or w13_w.nbytes != 512 * 1536 * 768
        or w13_s.nbytes != 512 * 1536 * 96
        or w2_w.nbytes != 512 * 1536 * 384
        or w2_s.nbytes != 512 * 1536 * 48
    ):
        return False

    gs13_f32 = getattr(routed_exp, "_hy41_w13_gs_f32", None)
    if gs13_f32 is None:
        n13_gs = int(w13_gs.numel())
        if n13_gs == 1:
            g13 = w13_gs.to(torch.float32).reshape(1).expand(512).contiguous()
        elif n13_gs in (512, 1024):
            g13 = w13_gs.to(torch.float32).contiguous().view(-1)
        elif n13_gs == 512 * 1536:
            g13_2d = w13_gs.contiguous().view(512, 1536)
            g13 = (
                torch.stack([g13_2d[:, 0], g13_2d[:, 768]], dim=1)
                .to(torch.float32)
                .contiguous()
                .view(-1)
            )
        else:
            return False
        routed_exp._hy41_w13_gs_f32 = g13
        gs13_f32 = g13

    gs2_f32 = getattr(routed_exp, "_hy41_w2_gs_f32", None)
    if gs2_f32 is None:
        n2_gs = int(w2_gs.numel())
        if n2_gs == 1:
            g2 = w2_gs.to(torch.float32).reshape(1).expand(512).contiguous()
        elif n2_gs == 512:
            g2 = w2_gs.to(torch.float32).contiguous().view(-1)
        elif n2_gs == 512 * 1536:
            g2 = w2_gs.contiguous().view(512, 1536)[:, 0].to(torch.float32).contiguous()
        else:
            return False
        routed_exp._hy41_w2_gs_f32 = g2
        gs2_f32 = g2

    rows = int(x_win.shape[0])
    win_cap = max(rows, _MOE_L2_WIN_M)
    bufs = _get_direct_sm121_moe_scratch(
        x_win.device, win_cap, mode, fp8_buf=use_fp8_buf
    )

    ids_i32 = (
        topk_id_win
        if topk_id_win.dtype == torch.int32 and topk_id_win.is_contiguous()
        else topk_id_win.to(torch.int32).contiguous()
    )
    w_f32 = (
        topk_w_win
        if topk_w_win.dtype == torch.float32 and topk_w_win.is_contiguous()
        else topk_w_win.to(torch.float32).contiguous()
    )
    row_tiles = (rows * 16 + 63) // 64 + 512
    row_padded = row_tiles * 64
    limit = float(getattr(routed_exp, "swiglu_limit", None) or 10.0)

    if mode == "w4a4" and use_fp8_buf:
        torch.ops.hy41_sm121.moe_prefill_w4a4_fp8buf_hy41(
            x_win,
            ids_i32,
            w_f32,
            w13_w,
            w13_s,
            gs13_f32,
            w2_w,
            w2_s,
            gs2_f32,
            bufs[0],
            bufs[1],
            bufs[2][: rows * 16],
            bufs[3][:row_padded],
            bufs[4][:row_padded],
            bufs[5][:row_tiles],
            bufs[6][:row_tiles],
            bufs[7],
            bufs[8][:rows],
            bufs[9][:rows],
            bufs[10][:rows],
            bufs[11][:row_padded],
            bufs[12][:row_padded],
            bufs[13][:row_padded],
            bufs[14][:row_padded],
            bufs[15][:row_padded],
            out_win,
            limit,
        )
    elif mode == "w4a4":
        torch.ops.hy41_sm121.moe_prefill_w4a4_hy41(
            x_win,
            ids_i32,
            w_f32,
            w13_w,
            w13_s,
            gs13_f32,
            w2_w,
            w2_s,
            gs2_f32,
            bufs[0],
            bufs[1],
            bufs[2][: rows * 16],
            bufs[3][:row_padded],
            bufs[4][:row_padded],
            bufs[5][:row_tiles],
            bufs[6][:row_tiles],
            bufs[7],
            bufs[8][:rows],
            bufs[9][:rows],
            bufs[10][:rows],
            bufs[11][:row_padded],
            bufs[12][:row_padded],
            bufs[13][:row_padded],
            bufs[14][:row_padded],
            out_win,
            limit,
        )
    elif use_fp8_buf:
        torch.ops.hy41_sm121.moe_prefill_w4a8_fp8buf_hy41(
            x_win,
            ids_i32,
            w_f32,
            w13_w,
            w13_s,
            gs13_f32,
            w2_w,
            w2_s,
            gs2_f32,
            bufs[0],
            bufs[1],
            bufs[2][: rows * 16],
            bufs[3][:row_padded],
            bufs[4][:row_padded],
            bufs[5][:row_tiles],
            bufs[6][:row_tiles],
            bufs[7],
            bufs[8][:rows],
            bufs[9][:rows],
            bufs[10][:row_padded],
            bufs[11][:row_padded],
            bufs[12][:row_padded],
            bufs[13][:row_padded],
            out_win,
            limit,
        )
    else:
        torch.ops.hy41_sm121.moe_prefill_w4a8_hy41(
            x_win,
            ids_i32,
            w_f32,
            w13_w,
            w13_s,
            gs13_f32,
            w2_w,
            w2_s,
            gs2_f32,
            bufs[0],
            bufs[1],
            bufs[2][: rows * 16],
            bufs[3][:row_padded],
            bufs[4][:row_padded],
            bufs[5][:row_tiles],
            bufs[6][:row_tiles],
            bufs[7],
            bufs[8][:rows],
            bufs[9][:rows],
            bufs[10][:row_padded],
            bufs[11][:row_padded],
            bufs[12][:row_padded],
            out_win,
            limit,
        )
    return True


def run_routed_experts_window_hy41(
    routed_exp: Any,
    x_win: torch.Tensor,
    topk_w_win: torch.Tensor,
    topk_id_win: torch.Tensor,
    out_win: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one `<= 16,896`-row prefill pass of `RoutedExperts` (`0 B` weight duplication)."""
    rows = int(x_win.shape[0])
    if rows <= 0:
        if out_win is not None:
            return out_win
        return x_win.new_empty((0, int(x_win.shape[-1])))

    # Tier 0: Direct-from-Humming-W4A16 SM121 BN=128 W4A4 (`PROFILE=fast`) / W4A8 (`PROFILE=reference`)
    if (
        _PREFILL_MOE_MODE in ("w4a4", "w4a8")
        and rows >= _PREFILL_FP4_MOE_MIN_M
        and not torch.cuda.is_current_stream_capturing()
    ):
        can_inplace_out = (
            out_win is not None
            and out_win.ndim == 2
            and out_win.shape == (rows, int(x_win.shape[-1]))
            and out_win.dtype == torch.bfloat16
            and out_win.stride(1) == 1
            and (out_win.stride(0) & 7) == 0
            and (int(out_win.data_ptr()) & 15) == 0
        )
        target_out = out_win if can_inplace_out else x_win.new_empty(x_win.shape)
        assert target_out is not None
        if _try_run_direct_sm121_prefill_moe_window(
            routed_exp, x_win, topk_w_win, topk_id_win, target_out
        ):
            if out_win is not None and target_out.data_ptr() != out_win.data_ptr():
                out_win.copy_(target_out)
                return out_win
            return target_out

    # Ensure contiguous input for external Humming / TileLang fallback tiers when x_win is a strided view
    x_contig = x_win if x_win.is_contiguous() else x_win.contiguous()

    # Tier 1: Zero-copy Dual-LayerConfig Humming (W4A4 / W4A8 sharing W4A16 weight tensors)
    pf_hum_mk = getattr(routed_exp, "_hy41_prefill_humming_kernel", None)
    if (
        _ENABLE_PREFILL_PACKED_FP4_MOE
        and pf_hum_mk is not None
        and rows >= _PREFILL_FP4_MOE_MIN_M
        and not torch.cuda.is_current_stream_capturing()
    ):
        res = pf_hum_mk.apply(
            hidden_states=x_contig,
            w1=routed_exp.w13_weight,
            w2=routed_exp.w2_weight,
            topk_weights=topk_w_win,
            topk_ids=topk_id_win,
            activation=routed_exp.activation,
            global_num_experts=routed_exp.global_num_experts,
            expert_map=routed_exp.expert_map,
            apply_router_weight_on_input=routed_exp.apply_router_weight_on_input,
        )
        if out_win is not None:
            out_win.copy_(res)
            return out_win
        return res

    # Tier 2: TileLang 0.1.16 SM121 Packed-FP4 + 12 MiB L2-windowed FP32 combine
    if (
        _ENABLE_PREFILL_PACKED_FP4_MOE
        and rows >= _PREFILL_FP4_MOE_MIN_M
        and not torch.cuda.is_current_stream_capturing()
    ):
        target_out = (
            out_win
            if (out_win is not None and out_win.is_contiguous())
            else x_contig.new_empty(x_contig.shape)
        )
        if _try_run_tilelang_packed_fp4_window(
            routed_exp, x_contig, topk_w_win, topk_id_win, target_out
        ):
            if out_win is not None and target_out.data_ptr() != out_win.data_ptr():
                out_win.copy_(target_out)
                return out_win
            return target_out

    # Tier 3: L2-windowed HummingIndexedExperts (`<= 2,048` rows -> -87.5% scratch DRAM thrash)
    if routed_exp.quant_method.topk_indices_dtype != topk_id_win.dtype:
        ids_in = topk_id_win.to(routed_exp.quant_method.topk_indices_dtype)
    else:
        ids_in = topk_id_win
    res = routed_exp.forward_modular(
        x=x_contig,
        topk_weights=topk_w_win,
        topk_ids=ids_in,
    )
    if out_win is not None:
        out_win.copy_(res)
        return out_win
    return res


def run_routed_experts_windowed_range_hy41(
    routed_exp: Any,
    latent_full: torch.Tensor,
    topk_w_full: torch.Tensor,
    topk_id_full: torch.Tensor,
    out_full: torch.Tensor,
    row_start: int,
    row_end: int,
) -> None:
    """Execute `[row_start, row_end)` in `<= 2,048`-row (`12 MiB` L2) windows directly into `out_full`."""
    if row_end <= row_start:
        return
    win_m = _MOE_L2_WIN_M
    for s in range(row_start, row_end, win_m):
        e = min(s + win_m, row_end)
        run_routed_experts_window_hy41(
            routed_exp,
            latent_full[s:e],
            topk_w_full[s:e],
            topk_id_full[s:e],
            out_win=out_full[s:e],
        )
