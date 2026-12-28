# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Runtime dispatchers for zero-spill AOT SM121 native CUDA kernels (`hy41_sm121_ops.so`).

Every custom path is opt-in via `SPARK_HY41_SM121_*` environment flags.
Both serving profiles (`PROFILE=reference` and default `PROFILE=fast`) run
`fp8_per_channel` ON + `W4A16` MoE + `KL=0` speculative decoding (`reference`
strictly pins `BF16 -> FP32` target `lm_head`; `fast` allows validated FP8
target `lm_head` epilogue).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

_LIB_LOADED: bool | None = None
_OP_CACHE: dict[str, bool] = {}
_SPARKNET_TOPO_CACHE: dict[tuple[int, bool], tuple[int, int, int]] = {}


def _parse_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _parse_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw and raw.lstrip("-").isdigit():
        return int(raw)
    return default


_MLA_EXTEND_MODE: int = _parse_int("SPARK_HY41_SM121_MLA_EXTEND", 0)
_MLA_SWA_MIN_ROWS: int = max(1, _parse_int("SPARK_HY41_SM121_MLA_SWA_MIN_ROWS", 65))
_MLA_SPARSE_MIN_ROWS: int = max(
    1, _parse_int("SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS", 65)
)
_ENABLE_ONESHOT_NORM: bool = _parse_flag("SPARK_HY41_SM121_ONESHOT_NORM")
_ENABLE_ONESHOT_IHC_FUSED: bool = _parse_flag(
    "SPARK_HY41_SM121_ONESHOT_IHC_FUSED", "1"
)
_ONESHOT_IHC_MAX_ROWS: int = max(
    1, min(64, _parse_int("SPARK_HY41_SM121_ONESHOT_IHC_MAX_ROWS", 64))
)
_ENABLE_ROCE_SPLIT_PREFILL: bool = _parse_flag(
    "SPARK_HY41_SM121_ROCE_SPLIT_PREFILL", "1"
)
_ROCE_SPLIT_MIN_ROWS: int = max(
    16, _parse_int("SPARK_HY41_SM121_ROCE_SPLIT_MIN_ROWS", 89)
)
_ENABLE_ROUTER_TOPK: bool = _parse_flag("SPARK_HY41_SM121_ROUTER_TOPK")
_ENABLE_FUSED_ROUTER: bool = _parse_flag("SPARK_HY41_SM121_FUSED_ROUTER", "1")
_FUSED_ROUTER_MAX_M: int = max(
    1, min(64, _parse_int("SPARK_HY41_SM121_FUSED_ROUTER_MAX_M", 64))
)
_ENABLE_GATE_MUL: bool = _parse_flag("SPARK_HY41_SM121_GATE_MUL")
_ENABLE_ENGRAM: bool = _parse_flag("SPARK_HY41_SM121_ENGRAM")
_ENABLE_ENGRAM_PREFETCH: bool = _parse_flag(
    "SPARK_HY41_SM121_ENGRAM_PREFETCH", "1"
)
_ONESHOT_IHC_TAG_CACHE: dict[int, torch.Tensor] = {}
_ARMED_ONESHOT_IHC: bool = False
_PENDING_ONESHOT_IHC: (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None
) = None
_ROUTER_SCRATCH_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_PENDING_FUSED_ROUTER: (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any] | None
) = None
_ACTIVE_ENGRAM_LAYER: Any = None
_ACTIVE_ENGRAM_FULL_HASHES: torch.Tensor | None = None
_ACTIVE_ENGRAM_SP: bool = False
_ENGRAM_PREFETCH_STREAM_CACHE: dict[
    int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]
] = {}
_ENGRAM_PREFETCH_BUF_CACHE: dict[int, torch.Tensor] = {}
_ENGRAM_PREFILL_PREFETCH_BUF_CACHE: dict[int, torch.Tensor] = {}
_ARMED_ENGRAM_PREFETCH: tuple[Any, torch.Tensor, bool] | None = None
_INFLIGHT_ENGRAM_PREFETCH: (
    tuple[Any, int, tuple[int, ...], tuple[int, ...], torch.Tensor, torch.cuda.Event]
    | None
) = None
_INFLIGHT_ENGRAM_SP_P2P: (
    tuple[Any, int, int, torch.Tensor, tuple[Any, ...]] | None
) = None
_ENABLE_MOE_SWIGLU: bool = _parse_flag("SPARK_HY41_SM121_MOE_SWIGLU", "1")
_ENABLE_IHC_BOUNDARY: bool = _parse_flag("SPARK_HY41_SM121_IHC_BOUNDARY", "1")
_ENABLE_IHC_INPLACE: bool = _parse_flag("SPARK_HY41_SM121_IHC_INPLACE", "1")
_IHC_MIN_ROWS: int = max(1, _parse_int("SPARK_HY41_SM121_IHC_MIN_ROWS", 1))
_ENABLE_MLA_BMM_FP8: bool = _parse_flag("SPARK_HY41_MLA_BMM_FP8", "1")
_MLA_BMM_W8A16_MAX_M: int = max(0, _parse_int("SPARK_HY41_MLA_BMM_W8A16_MAX_M", 0))
_ENABLE_SPARSE_MLA_BMM_W8A8: bool = _parse_flag(
    "SPARK_HY41_SPARSE_MLA_BMM_W8A8", "0"
)
_SPARSE_MLA_BMM_W8A8_MIN_M: int = max(
    1, _parse_int("SPARK_HY41_SPARSE_MLA_BMM_W8A8_MIN_M", 65)
)
_MLA_DEQUANT_BUF_CACHE: dict[int, torch.Tensor] = {}
_MLA_UK_DEQUANT_BUF_CACHE: dict[int, torch.Tensor] = {}
_MLA_W8A8_SCRATCH_CACHE: dict[int, torch.Tensor] = {}
_PTPC_DEQUANT_BUF_CACHE: dict[int, torch.Tensor] = {}
_W8A8_RES_BUF_CACHE: dict[int, torch.Tensor] = {}
_W8A8_WPACK_BUF_CACHE: dict[int, torch.Tensor] = {}
_ENABLE_W8A16_BLOCK: bool = _parse_flag("SPARK_HY41_SM121_W8A16_BLOCK", "1")
_W8A16_BLOCK_MAX_M: int = max(0, _parse_int("SPARK_HY41_SM121_W8A16_MAX_M", 64))
_ENABLE_UNIFIED_PTPC_FP8: bool = _parse_flag("SPARK_HY41_UNIFIED_PTPC_FP8", "1")
_ENABLE_TARGET_LM_HEAD_FP8: bool = _parse_flag("SPARK_HY41_TARGET_LM_HEAD_FP8", "0")
_TARGET_LM_HEAD_W8A16_MAX_M: int = max(
    0, _parse_int("SPARK_HY41_TARGET_LM_HEAD_W8A16_MAX_M", 128)
)
_ENABLE_PTPC_DECODE_PAIR: bool = _parse_flag("SPARK_HY41_PTPC_DECODE_PAIR", "1")
_ENABLE_PTPC_GATED_O_PROJ: bool = _parse_flag("SPARK_HY41_PTPC_GATED_O_PROJ", "0")
_ENABLE_DFLY_FUSED_LC: bool = _parse_flag("SPARK_HY41_DFLY_FUSED_LC", "1")
_ENABLE_DFLY_SURVIVAL_GATE: bool = _parse_flag("SPARK_HY41_DFLY_SURVIVAL_GATE", "0")
_ENABLE_DFLY_L2_PERSIST: bool = _parse_flag("SPARK_HY41_DFLY_L2_PERSIST", "0")
_DFLY_FUSED_OUT_PROJ_MAX_B: int = max(
    0, _parse_int("SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B", 64)
)
_DFLY_SURVIVAL_MIN_KEEP: int = max(
    3,
    _parse_int("SPARK_HY41_DFLY_SURVIVAL_MIN_KEEP", 3),
    _parse_int("SPARK_HY41_AV_MIN_DRAFTS", 0),
)
_DFLY_AV_MIN_SURVIVAL: float = float(
    os.environ.get("SPARK_HY41_AV_MIN_SURVIVAL", "0.0") or "0.0"
)
_DFLY_SURVIVAL_GATE_PROB: float = (
    min(
        _DFLY_AV_MIN_SURVIVAL * 0.75,
        float(os.environ.get("SPARK_HY41_DFLY_SURVIVAL_MIN_PROB", "0.06") or "0.06"),
    )
    if _DFLY_AV_MIN_SURVIVAL > 0.0
    else 0.0
)
_L2_PINNED_PTRS: set[tuple[int, int]] = set()
_W8A16_PTPC_DEQUANT_MIN_M: int = max(
    0, _parse_int("SPARK_HY41_W8A16_PTPC_DEQUANT_MIN_M", 128)
)
_ENABLE_MROPE_NORM: bool = _parse_flag("SPARK_HY41_SM121_MROPE_NORM", "1")
_ENABLE_MOE_MUL_SUM: bool = _parse_flag("SPARK_HY41_SM121_MOE_MUL_SUM", "1")
_MOE_MUL_SUM_MAX_M: int = max(0, _parse_int("SPARK_HY41_SM121_MOE_MUL_SUM_MAX_M", 0))
_ENABLE_SWA_MHA_PREFILL: bool = _parse_flag("SPARK_HY41_SM121_SWA_MHA_PREFILL", "1")
_ENABLE_SPARSE_MHA_PREFILL: bool = _parse_flag(
    "SPARK_HY41_SM121_SPARSE_MHA_PREFILL", "1"
)
_SPARSE_MHA_MAX_SEQ_LEN: int = max(
    64, min(2048, _parse_int("SPARK_HY41_SM121_SPARSE_MHA_MAX_SEQ_LEN", 2048))
)
_SWA_MHA_MIN_M: int = max(16, _parse_int("SPARK_HY41_SM121_SWA_MHA_MIN_M", 65))
_ENABLE_ENGRAM_CARRY: bool = _parse_flag("SPARK_HY41_SM121_ENGRAM_CARRY", "1")
_ENABLE_PREFILL_DENSE_W8A8: bool = _parse_flag("SPARK_HY41_PREFILL_DENSE_W8A8", "1")
_PREFILL_W8A8_MIN_M: int = max(32, _parse_int("SPARK_HY41_PREFILL_W8A8_MIN_M", 129))
_PREFILL_W8A8_SUBCHUNK_M: int = max(
    256, (_parse_int("SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M", 1024) + 15) & ~15
)
_ENABLE_PREFILL_SP: bool = _parse_flag("SPARK_HY41_PREFILL_SP", "1")
_PREFILL_SP_MIN_M: int = max(64, _parse_int("SPARK_HY41_PREFILL_SP_MIN_M", 512))
_ENABLE_SWA_SP_FULL_HEADS: bool = _parse_flag("SPARK_HY41_SWA_SP_FULL_HEADS", "0")
_ENABLE_SPARSE_SP_FULL_HEADS: bool = _parse_flag(
    "SPARK_HY41_SPARSE_SP_FULL_HEADS", "0"
)
_SPARSE_SP_QUARTER_MIN_M: int = max(
    256, _parse_int("SPARK_HY41_SPARSE_SP_QUARTER_MIN_M", 512)
)
_SPARSE_SP_IDX_SWAP_MIN_SEQ: int = max(
    2049, _parse_int("SPARK_HY41_SPARSE_SP_IDX_SWAP_MIN_SEQ", 6144)
)
_ENABLE_SPARSE_SP_EXTEND_BALANCE: bool = _parse_flag(
    "SPARK_HY41_SPARSE_SP_EXTEND_BALANCE", "1"
)
_SPARSE_SP_EXTEND_MAX_SWAP_ROWS: int = max(
    0, (_parse_int("SPARK_HY41_SPARSE_SP_EXTEND_MAX_SWAP_ROWS", 608) // 8) * 8
)
_ENABLE_MOE_SP_LOCAL_LATENT: bool = _parse_flag("SPARK_HY41_MOE_SP_LOCAL_LATENT", "0")
_ENABLE_MOE_SP_FULL_SHARED: bool = _parse_flag("SPARK_HY41_MOE_SP_FULL_SHARED", "1")
_ENABLE_ASYNC_DIRECT_MESH_RS: bool = _parse_flag(
    "SPARK_HY41_ASYNC_DIRECT_MESH_RS", "1"
)
_ENABLE_ASYNC_SP_ALLGATHER: bool = _parse_flag(
    "SPARK_HY41_ASYNC_SP_ALLGATHER", "1"
)
_ENABLE_ENGRAM_SP_ALL2ALL: bool = _parse_flag("SPARK_HY41_ENGRAM_SP_ALL2ALL", "1")
_ENABLE_SP_FINAL_TAIL_GATHER: bool = _parse_flag(
    "SPARK_HY41_SP_FINAL_TAIL_GATHER", "1"
)
_MOE_PREFILL_WIN_M: int = max(0, _parse_int("SPARK_HY41_MOE_PREFILL_WIN_M", 8448))
_RAW_SPARSE_EXTEND_WIN_M: int = _parse_int("SPARK_HY41_SPARSE_EXTEND_WIN_M", 8448)
_SPARSE_EXTEND_WIN_M: int = (
    0
    if _RAW_SPARSE_EXTEND_WIN_M <= 0
    else max(64, (_RAW_SPARSE_EXTEND_WIN_M + 63) & ~63)
)
_ENABLE_SPARSE_LOGICAL_EXTEND: bool = _parse_flag(
    "SPARK_HY41_SPARSE_LOGICAL_EXTEND", "1"
)
_ENABLE_IHC_FP8_FUSED: bool = _parse_flag("SPARK_HY41_SM121_IHC_FP8_FUSED", "1")
_ENABLE_SWIGLU_FP8_FUSED: bool = _parse_flag(
    "SPARK_HY41_SM121_SWIGLU_FP8_FUSED", "1"
)
_ENABLE_MOE_L2_SUBCHUNK_TAIL: bool = _parse_flag(
    "SPARK_HY41_MOE_L2_SUBCHUNK_TAIL", "0"
)
_ENABLE_DENSE_MLP_SP: bool = _parse_flag("SPARK_HY41_DENSE_MLP_SP", "1")
_SWA_SP_KV_WIN_M: int = max(
    0, (_parse_int("SPARK_HY41_SWA_SP_KV_WIN_M", 8192) + 63) & ~63
)
_ENABLE_MOE_ZERO_UNPACK: bool = _parse_flag("SPARK_HY41_MOE_ZERO_UNPACK", "1")
_ENABLE_SWA_PREFIX_DIRECT_FP8: bool = _parse_flag(
    "SPARK_HY41_SWA_PREFIX_DIRECT_FP8", "1"
)
_ENABLE_SP_SKIP_INTERMEDIATE_GATHER: bool = _parse_flag(
    "SPARK_HY41_SP_SKIP_INTERMEDIATE_GATHER", "1"
)
_ENABLE_ASYNC_SP_P2P: bool = _parse_flag("SPARK_HY41_ASYNC_SP_P2P", "1")
_ENABLE_SPARSE_OVERLAP: bool = _parse_flag("SPARK_HY41_SPARSE_OVERLAP", "1")
_ENABLE_MOE_AG_OVERLAP_GUP: bool = _parse_flag("SPARK_HY41_MOE_AG_OVERLAP_GUP", "1")
_ENABLE_DIRECT_KV_FP8_DS_MLA: bool = _parse_flag(
    "SPARK_HY41_DIRECT_KV_FP8_DS_MLA", "1"
)
_FP8_DS_MLA_SCALE_MODE_ENV: str = (
    os.environ.get("SPARK_HY41_FP8_DS_MLA_SCALE_MODE", "auto").strip().lower()
)
_FP8_DS_MLA_SCALE_MODE_CACHE: dict[int, int] = {}
_ENABLE_ENGRAM_PREFILL_OVERLAP: bool = _parse_flag(
    "SPARK_HY41_ENGRAM_PREFILL_OVERLAP", "1"
)
_ENABLE_LATENT_UP_RS_OVERLAP: bool = _parse_flag(
    "SPARK_HY41_LATENT_UP_RS_OVERLAP", "1"
)
_LATENT_UP_DIRECT_W8A16_MAX_M: int = max(
    0, _parse_int("SPARK_HY41_LATENT_UP_DIRECT_W8A16_MAX_M", 0)
)
_ENABLE_LATENT_UP_W8A8: bool = _parse_flag("SPARK_HY41_LATENT_UP_W8A8", "0")
_ENABLE_W8A8_FUSED_RESIDUAL: bool = _parse_flag(
    "SPARK_HY41_W8A8_FUSED_RESIDUAL", "1"
)
_ENABLE_INDEXER_PROJ_FP8: bool = _parse_flag("SPARK_HY41_INDEXER_PROJ_FP8", "0")
_ENABLE_MROPE_NORM_PTPC_FP8: bool = _parse_flag(
    "SPARK_HY41_MROPE_NORM_PTPC_FP8", "1"
)
_ARMED_IHC_FP8: tuple[bool, bool] | None = None
_LAST_IHC_PREQUANT: (
    tuple[int, int, torch.Tensor, torch.Tensor, bool]
    | tuple[int, int, torch.Tensor, torch.Tensor]
    | None
) = None
_SWA_PREFIX_BUF_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_SWA_PREFIX_KPE_BUF_CACHE: dict[int, torch.Tensor] = {}
_SP_FINAL_GATHER_OFFS_CACHE: dict[int, torch.Tensor] = {}
_SPARSE_SP_TOPK_ARANGE_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_SP_FINAL_GATHER_PLAN: (
    tuple[tuple[int, int], int, torch.Tensor, torch.Tensor, bool] | None
) = None
_IN_DFLY_QUANT_CTX: bool = False


def set_dfly_quant_ctx(active: bool) -> None:
    global _IN_DFLY_QUANT_CTX
    _IN_DFLY_QUANT_CTX = bool(active)


def in_dfly_quant_ctx() -> bool:
    return _IN_DFLY_QUANT_CTX


def _load_hy41_sm121_library() -> bool:
    global _LIB_LOADED
    if _LIB_LOADED is not None:
        return _LIB_LOADED
    ns = getattr(torch.ops, "hy41_sm121", None)
    if ns is not None and hasattr(ns, "ihc_fold_mean_f32"):
        _LIB_LOADED = True
        return True
    so_dir = Path(os.environ.get("VLLM_NATIVE_CACHE_DIR", "/opt/spark-hy41/native"))
    so_path = so_dir / "hy41_sm121_ops.so"
    if so_path.is_file():
        torch.ops.load_library(str(so_path))
        _LIB_LOADED = hasattr(
            getattr(torch.ops, "hy41_sm121", None), "ihc_fold_mean_f32"
        )
        return _LIB_LOADED
    _LIB_LOADED = False
    return False


def _has_live_sm121_op(op_name: str) -> bool:
    return has_sm121_op(op_name) and hasattr(
        getattr(torch.ops, "hy41_sm121", None), op_name
    )


def has_sm121_op(op_name: str) -> bool:
    cached = _OP_CACHE.get(op_name)
    if cached is not None:
        return cached
    if not _load_hy41_sm121_library():
        _OP_CACHE[op_name] = False
        return False
    ns = getattr(torch.ops, "hy41_sm121", None)
    ok = ns is not None and hasattr(ns, op_name)
    _OP_CACHE[op_name] = ok
    return ok


def _mla_extend_settings() -> tuple[int, int, int]:
    return _MLA_EXTEND_MODE, _MLA_SWA_MIN_ROWS, _MLA_SPARSE_MIN_ROWS


def try_sink_mla_extend_bf16(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices_physical: torch.Tensor,
    sinks: torch.Tensor | None,
    sm_scale: float,
) -> torch.Tensor | None:
    """Run SM121 Tensor-Core sink-aware MLA prefill extend if eligible."""
    mode, swa_min_rows, sparse_min_rows = _mla_extend_settings()
    if (
        mode <= 0
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("sink_mla_extend_bf16")
    ):
        return None
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or not q.is_cuda
        or q.stride(2) != 1
        or (q.data_ptr() & 3) != 0
        or (q.stride(0) & 1) != 0
        or (q.stride(1) & 1) != 0
    ):
        return None

    rows, heads, q_dim = q.shape
    if heads not in (16, 32) or q_dim != 576 or rows <= 0:
        return None

    if (
        topk_indices_physical.ndim != 2
        or topk_indices_physical.shape[0] != rows
        or topk_indices_physical.dtype != torch.int32
        or topk_indices_physical.stride(1) != 1
    ):
        return None
    capacity = int(topk_indices_physical.shape[1])
    if capacity <= 0 or capacity > 4096:
        return None
    if mode == 1 and capacity >= 2048:
        return None
    min_rows = swa_min_rows if capacity < 2048 else sparse_min_rows
    if rows < min_rows:
        return None

    kv_u8 = kv_cache.view(torch.uint8)
    if (
        kv_u8.ndim != 3
        or kv_u8.shape[1] != 64
        or kv_u8.shape[2] != 656
        or kv_u8.stride(1) != 656
        or kv_u8.stride(2) != 1
        or (kv_u8.data_ptr() & 15) != 0
        or (kv_u8.stride(0) & 15) != 0
    ):
        return None

    if sinks is not None and (
        not sinks.is_cuda
        or sinks.dtype != torch.float32
        or not sinks.is_contiguous()
        or sinks.numel() != heads
    ):
        return None

    out = q.new_empty((rows, heads, 512))
    if (out.data_ptr() & 15) != 0:
        return None

    kv_flat = kv_u8.as_strided((kv_u8.shape[0], 64 * 656), (kv_u8.stride(0), 1))
    torch.ops.hy41_sm121.sink_mla_extend_bf16(
        q,
        kv_flat,
        topk_indices_physical,
        sinks,
        out,
        float(sm_scale),
    )
    return out


def _sparknet_topology_meta(stripe_count: int, ring4: bool) -> tuple[int, int, int]:
    key = (int(stripe_count), bool(ring4))
    cached = _SPARKNET_TOPO_CACHE.get(key)
    if cached is not None:
        return cached
    from sparknet.oneshot._device import default_single_lane_max_bytes
    from sparknet.oneshot._oneshot_tilelang import _lanes

    lanes, neighbor_lanes = _lanes(key[0], key[1])
    single_lane_max = default_single_lane_max_bytes(key[0], key[1])
    res = (int(lanes), int(neighbor_lanes), int(single_lane_max))
    _SPARKNET_TOPO_CACHE[key] = res
    return res


def _select_oneshot_norm_grid(num_rows: int, max_blocks: int) -> int:
    cap_pow2 = 1 << (max(1, min(int(max_blocks), 64)).bit_length() - 1)
    want = min(max(1, int(num_rows)), cap_pow2)
    grid = 1 << (want - 1).bit_length()
    return min(grid, cap_pow2)


def warmup_wave10_decode_caches(device: torch.device) -> None:
    """Pre-allocate persistent decode scratch buffers and auxiliary stream before CUDA Graph capture."""
    if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return
    dev_idx = (
        torch.cuda.current_device() if device.index is None else int(device.index)
    )
    if dev_idx not in _ONESHOT_IHC_TAG_CACHE:
        _ONESHOT_IHC_TAG_CACHE[dev_idx] = torch.empty(
            (64, 3072), dtype=torch.bfloat16, device=device
        )
    if dev_idx not in _ROUTER_SCRATCH_CACHE:
        _ROUTER_SCRATCH_CACHE[dev_idx] = (
            torch.empty((64, 512), dtype=torch.float32, device=device),
            torch.zeros((4,), dtype=torch.int32, device=device),
        )
    if _ENABLE_ENGRAM and _ENABLE_ENGRAM_PREFETCH and dev_idx not in _ENGRAM_PREFETCH_STREAM_CACHE:
        _ENGRAM_PREFETCH_STREAM_CACHE[dev_idx] = (
            torch.cuda.Stream(device=device, priority=-1),
            torch.cuda.Event(blocking=False),
            torch.cuda.Event(blocking=False),
        )


def can_oneshot_ihc_fusion(num_rows: int) -> bool:
    return (
        _ENABLE_ONESHOT_NORM
        and _ENABLE_IHC_BOUNDARY
        and _ENABLE_ONESHOT_IHC_FUSED
        and 1 <= int(num_rows) <= _ONESHOT_IHC_MAX_ROWS
        and has_sm121_op(
            "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16"
        )
    )


def arm_roce_oneshot_ihc_defer() -> None:
    global _ARMED_ONESHOT_IHC
    _ARMED_ONESHOT_IHC = True


def disarm_roce_oneshot_ihc_defer() -> None:
    global _ARMED_ONESHOT_IHC
    _ARMED_ONESHOT_IHC = False


def _exec_roce_oneshot_allreduce_rmsnorm_into(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    norm_out: torch.Tensor,
    *,
    return_residual: bool,
) -> bool:
    from vllm.distributed.parallel_state import get_tp_group

    num_rows = int(hidden_states.shape[0])
    ca_comm = getattr(get_tp_group(), "device_communicator", None)
    roce_comm: Any = getattr(ca_comm, "roce_ar_comm", None)
    if roce_comm is None or getattr(roce_comm, "disabled", True):
        return False
    if not roce_comm.should_custom_ar(hidden_states):
        return False
    rt: Any = getattr(roce_comm, "_runtime", None)
    if rt is None or int(rt.world_size) != 2 or bool(getattr(rt, "_trace_base", 0)):
        return False
    nbytes = num_rows * 3072 * 2
    if nbytes <= 0 or nbytes > int(rt.max_size):
        return False
    if getattr(rt, "_multi_cta_enabled", False) and nbytes >= int(
        getattr(rt, "_multi_cta_min_bytes", 524289)
    ):
        return False
    ring4 = getattr(rt, "topology", "direct") == "ring4"
    lanes, neighbor_lanes, single_lane_max = _sparknet_topology_meta(
        int(rt.stripe_count), ring4
    )
    if int(rt.world_size) * lanes > 384 or (norm_out.data_ptr() & 15) != 0:
        return False
    res_out = hidden_states if return_residual else None
    grid_x = _select_oneshot_norm_grid(num_rows, int(rt._blocks))
    with rt._lock:
        rt.check_health()
        if not rt._accepts_allreduce(hidden_states, rt.max_size):
            return False
        capturing = torch.cuda.is_current_stream_capturing()
        rt._order_stream(capturing)
        launch = rt._launch(
            hidden_states,
            norm_out,
            nbytes,
            explicit_grid_blocks=grid_x,
        )
        use_split = (
            _ENABLE_ROCE_SPLIT_PREFILL
            and not capturing
            and num_rows >= _ROCE_SPLIT_MIN_ROWS
            and int(rt.world_size) * lanes <= 32
            and has_sm121_op("roce_split_allreduce_rmsnorm_bf16")
        )
        roce_op = (
            torch.ops.hy41_sm121.roce_split_allreduce_rmsnorm_bf16
            if use_split
            else torch.ops.hy41_sm121.roce_oneshot_allreduce_rmsnorm_bf16
        )
        roce_op(
            hidden_states,
            residual,
            norm_weight,
            norm_out,
            res_out,
            launch.counters,
            int(launch.region.data_ptr()),
            int(launch.recv_off),
            int(launch.flag_off),
            int(launch.send_off),
            int(launch.ctrl_off),
            int(launch.slot_bytes),
            int(launch.stage_index),
            int(launch.tail_index),
            int(launch.rung_index),
            int(launch.arrival_index),
            int(launch.grid_x),
            int(rt.world_size),
            int(rt.rank),
            int(rt._layout.slots),
            int(rt._layout.flag_stride),
            lanes,
            neighbor_lanes,
            ring4,
            single_lane_max,
            float(eps),
        )
        rt._mark_stream(capturing)
    return True


def flush_pending_roce_oneshot_ihc() -> None:
    """Materialize any unconsumed deferred RoCE+RMSNorm into its tag buffer cleanly."""
    global _ARMED_ONESHOT_IHC, _PENDING_ONESHOT_IHC
    _ARMED_ONESHOT_IHC = False
    pending = _PENDING_ONESHOT_IHC
    if pending is None:
        return
    _PENDING_ONESHOT_IHC = None
    tag_out, inp, norm_w, eps = pending
    ok = _exec_roce_oneshot_allreduce_rmsnorm_into(
        inp, None, norm_w, eps, tag_out, return_residual=False
    )
    if not ok:
        raise RuntimeError(
            "Failed to flush deferred SparkNet RoCE oneshot AllReduce+RMSNorm"
        )


def try_roce_oneshot_allreduce_rmsnorm_bf16(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    return_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse SparkNet ABI v10 one-shot TP=2 AllReduce + optional residual + H=3072 RMSNorm."""
    if not _ENABLE_ONESHOT_NORM or not has_sm121_op(
        "roce_oneshot_allreduce_rmsnorm_bf16"
    ):
        return None
    if (
        not hidden_states.is_cuda
        or hidden_states.ndim != 2
        or hidden_states.shape[1] != 3072
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
    ):
        return None
    num_rows = int(hidden_states.shape[0])
    if num_rows <= 0:
        norm_out = torch.empty_like(hidden_states)
        return norm_out, (hidden_states if return_residual else norm_out)

    if (
        not norm_weight.is_cuda
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
        or norm_weight.numel() != 3072
    ):
        return None
    if ((hidden_states.data_ptr() | norm_weight.data_ptr()) & 15) != 0:
        return None
    if residual is not None and (
        not residual.is_cuda
        or residual.shape != hidden_states.shape
        or residual.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or (residual.data_ptr() & 15) != 0
    ):
        return None

    from vllm.distributed.parallel_state import get_tp_group

    ca_comm = getattr(get_tp_group(), "device_communicator", None)
    roce_comm: Any = getattr(ca_comm, "roce_ar_comm", None)
    if roce_comm is None or getattr(roce_comm, "disabled", True):
        return None
    if not roce_comm.should_custom_ar(hidden_states):
        return None

    rt: Any = getattr(roce_comm, "_runtime", None)
    if rt is None or int(rt.world_size) != 2 or bool(getattr(rt, "_trace_base", 0)):
        return None

    nbytes = num_rows * 3072 * 2
    if nbytes <= 0:
        return None
    if nbytes > int(rt.max_size):
        if torch.cuda.is_current_stream_capturing():
            return None
        max_rows = (int(rt.max_size) // (3072 * 2)) & ~7
        if max_rows < 16:
            return None
        norm_chunks: list[torch.Tensor] = []
        for s in range(0, num_rows, max_rows):
            e = min(s + max_rows, num_rows)
            res_sub = None if residual is None else residual[s:e]
            sub = try_roce_oneshot_allreduce_rmsnorm_bf16(
                hidden_states[s:e],
                res_sub,
                norm_weight,
                eps,
                return_residual=return_residual,
            )
            if sub is None:
                return None
            norm_chunks.append(sub[0])
        norm_all = torch.cat(norm_chunks, dim=0)
        return norm_all, (hidden_states if return_residual else norm_all)
    if getattr(rt, "_multi_cta_enabled", False) and nbytes >= int(
        getattr(rt, "_multi_cta_min_bytes", 524289)
    ):
        return None

    ring4 = getattr(rt, "topology", "direct") == "ring4"
    lanes, neighbor_lanes, single_lane_max = _sparknet_topology_meta(
        int(rt.stripe_count), ring4
    )
    if int(rt.world_size) * lanes > 384:
        return None

    global _ARMED_ONESHOT_IHC, _PENDING_ONESHOT_IHC
    warmup_wave10_decode_caches(hidden_states.device)
    if (
        _ARMED_ONESHOT_IHC
        and _PENDING_ONESHOT_IHC is None
        and residual is None
        and not return_residual
        and can_oneshot_ihc_fusion(num_rows)
        and rt._accepts_allreduce(hidden_states, rt.max_size)
    ):
        dev_idx = (
            torch.cuda.current_device()
            if hidden_states.device.index is None
            else int(hidden_states.device.index)
        )
        tag_slab = _ONESHOT_IHC_TAG_CACHE.get(dev_idx)
        if tag_slab is not None and (tag_slab.data_ptr() & 15) == 0:
            _ARMED_ONESHOT_IHC = False
            tag_view = tag_slab[:num_rows]
            _PENDING_ONESHOT_IHC = (tag_view, hidden_states, norm_weight, float(eps))
            return tag_view, tag_view
    _ARMED_ONESHOT_IHC = False

    norm_out = torch.empty_like(hidden_states)
    if not _exec_roce_oneshot_allreduce_rmsnorm_into(
        hidden_states,
        residual,
        norm_weight,
        eps,
        norm_out,
        return_residual=return_residual,
    ):
        return None
    return norm_out, (hidden_states if return_residual else norm_out)


def maybe_arm_fused_router_gate(moe_layer: Any, x_2d: torch.Tensor) -> bool:
    """Wrap `moe_layer.gate` once and arm single-launch `router_gemm_topk16_512_bf16` for M <= 64."""
    if (
        not _ENABLE_ROUTER_TOPK
        or not _ENABLE_FUSED_ROUTER
        or not has_sm121_op("router_gemm_topk16_512_bf16")
    ):
        return False
    if (
        not x_2d.is_cuda
        or x_2d.ndim != 2
        or x_2d.shape[1] != 3072
        or x_2d.stride(1) != 1
        or (x_2d.stride(0) & 7) != 0
        or x_2d.dtype != torch.bfloat16
        or (x_2d.data_ptr() & 15) != 0
    ):
        return False
    m_rows = int(x_2d.shape[0])
    if m_rows <= 0 or m_rows > _FUSED_ROUTER_MAX_M:
        return False
    gate = getattr(moe_layer, "gate", None)
    w = getattr(gate, "weight", None)
    if (
        gate is None
        or getattr(gate, "bias", None) is not None
        or not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.shape != (512, 3072)
        or not w.is_contiguous()
        or (w.data_ptr() & 15) != 0
    ):
        return False
    experts = getattr(moe_layer, "experts", None)
    router = getattr(experts, "router", None)
    if router is not None and getattr(router, "scoring_func", "sigmoid") != "sigmoid":
        return False

    warmup_wave10_decode_caches(x_2d.device)
    dev_idx = (
        torch.cuda.current_device()
        if x_2d.device.index is None
        else int(x_2d.device.index)
    )
    scratch = _ROUTER_SCRATCH_CACHE.get(dev_idx)
    if scratch is None:
        return False

    if not getattr(gate, "_hy41_router_hook_installed", False):
        orig_fwd = gate.forward

        def _wrapped_gate_forward(inp: torch.Tensor, *args: Any, **kwargs: Any):
            global _PENDING_FUSED_ROUTER
            ret_tuple = getattr(gate, "_hy41_ret_tuple", None)
            armed_x = getattr(gate, "_hy41_armed_x2d", None)
            if (
                armed_x is not None
                and ret_tuple is not None
                and not args
                and not kwargs
                and isinstance(inp, torch.Tensor)
                and inp.is_cuda
                and inp.dtype == torch.bfloat16
                and inp.ndim == 2
                and inp.shape == armed_x.shape
                and inp.data_ptr() == armed_x.data_ptr()
            ):
                gate._hy41_armed_x2d = None
                tag_logits = scratch[0][: int(inp.shape[0])]
                _PENDING_FUSED_ROUTER = (tag_logits, inp, gate.weight, orig_fwd)
                return (tag_logits, None) if ret_tuple else tag_logits
            out = orig_fwd(inp, *args, **kwargs)
            if ret_tuple is None:
                gate._hy41_ret_tuple = isinstance(out, tuple)
            return out

        gate._hy41_orig_forward = orig_fwd
        gate.forward = _wrapped_gate_forward
        gate._hy41_router_hook_installed = True

    if getattr(gate, "_hy41_ret_tuple", None) is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        probe_out = gate._hy41_orig_forward(x_2d[:1])
        gate._hy41_ret_tuple = isinstance(probe_out, tuple)

    gate._hy41_armed_x2d = x_2d
    return True


def clear_fused_router_gate(moe_layer: Any) -> None:
    global _PENDING_FUSED_ROUTER
    gate = getattr(moe_layer, "gate", None)
    if gate is not None and hasattr(gate, "_hy41_armed_x2d"):
        gate._hy41_armed_x2d = None
    _PENDING_FUSED_ROUTER = None


def try_topk16_sigmoid_bias_512(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    *,
    indices_dtype: torch.dtype = torch.int32,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-warp SM121 512-expert Top-16 sigmoid + bias router (with optional fused BF16 GEMM)."""
    global _PENDING_FUSED_ROUTER
    pending = _PENDING_FUSED_ROUTER
    matched_pending = (
        pending is not None
        and gating_output.is_cuda
        and gating_output.shape == pending[0].shape
        and gating_output.data_ptr() == pending[0].data_ptr()
    )
    if matched_pending:
        _PENDING_FUSED_ROUTER = None

    def _materialize_pending_if_needed() -> None:
        if matched_pending and pending is not None:
            tag_buf, rx, _rw, orig_fwd = pending
            real_out = orig_fwd(rx)
            if isinstance(real_out, tuple):
                real_out = real_out[0]
            tag_buf.copy_(real_out)

    if not _ENABLE_ROUTER_TOPK or not has_sm121_op(
        "topk16_sigmoid_bias_512"
    ):
        _materialize_pending_if_needed()
        return None
    if (
        topk != 16
        or correction_bias is None
        or not gating_output.is_cuda
        or gating_output.ndim != 2
        or gating_output.shape[1] != 512
        or gating_output.stride(1) != 1
        or gating_output.dtype not in (torch.float32, torch.bfloat16)
    ):
        _materialize_pending_if_needed()
        return None
    if (
        not correction_bias.is_cuda
        or correction_bias.dtype != torch.float32
        or correction_bias.numel() != 512
        or not correction_bias.is_contiguous()
        or (correction_bias.data_ptr() & 15) != 0
        or indices_dtype not in (torch.int32, torch.int64)
    ):
        _materialize_pending_if_needed()
        return None
    num_tokens = int(gating_output.shape[0])
    if is_padding is not None and (
        not is_padding.is_cuda
        or not is_padding.is_contiguous()
        or is_padding.element_size() != 1
        or is_padding.numel() < num_tokens
    ):
        _materialize_pending_if_needed()
        return None

    topk_weights = torch.empty(
        (num_tokens, 16), dtype=torch.float32, device=gating_output.device
    )
    topk_ids = torch.empty(
        (num_tokens, 16), dtype=indices_dtype, device=gating_output.device
    )
    if num_tokens == 0:
        return topk_weights, topk_ids
    if matched_pending and pending is not None:
        dev_idx = (
            torch.cuda.current_device()
            if gating_output.device.index is None
            else int(gating_output.device.index)
        )
        scratch = _ROUTER_SCRATCH_CACHE.get(dev_idx)
        if scratch is not None and num_tokens <= 64:
            torch.ops.hy41_sm121.router_gemm_topk16_512_bf16(
                pending[1],
                pending[2],
                correction_bias,
                is_padding,
                bool(renormalize),
                float(routed_scaling_factor),
                scratch[0],
                scratch[1],
                topk_weights,
                topk_ids,
            )
            return topk_weights, topk_ids
        _materialize_pending_if_needed()
    torch.ops.hy41_sm121.topk16_sigmoid_bias_512(
        gating_output,
        correction_bias,
        is_padding,
        bool(renormalize),
        float(routed_scaling_factor),
        topk_weights,
        topk_ids,
    )
    return topk_weights, topk_ids


def try_fused_sigmoid_gate_mul_bf16(
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor | None:
    """128-bit vectorized BF16 `x * sigmoid(gate)` for Gated MLA."""
    if not _ENABLE_GATE_MUL or not has_sm121_op(
        "fused_sigmoid_gate_mul_bf16"
    ):
        return None
    if (
        not x.is_cuda
        or not gate.is_cuda
        or x.ndim != 2
        or x.shape != gate.shape
        or x.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not gate.is_contiguous()
    ):
        return None
    return torch.ops.hy41_sm121.fused_sigmoid_gate_mul_bf16(x, gate)


def set_active_engram_layer(
    layer: Any,
    full_hashes: torch.Tensor | None = None,
    *,
    sequence_parallel: bool = False,
) -> None:
    global _ACTIVE_ENGRAM_LAYER, _ACTIVE_ENGRAM_FULL_HASHES, _ACTIVE_ENGRAM_SP
    _ACTIVE_ENGRAM_LAYER = layer
    _ACTIVE_ENGRAM_FULL_HASHES = full_hashes if layer is not None else None
    _ACTIVE_ENGRAM_SP = bool(sequence_parallel) if layer is not None else False


def _resolve_engram_local_hashes(
    engram_layer: Any, hashes: torch.Tensor
) -> torch.Tensor | None:
    meta = getattr(engram_layer, "_hy41_lookup_meta", None)
    if meta is None or hashes.ndim != 2:
        return None
    gamma = meta[4]
    local_heads = int(gamma.shape[0])
    total_cols = int(hashes.shape[1])
    if total_cols == local_heads:
        return hashes
    head_col_offset = int(meta[6]) if len(meta) > 6 else -1
    if head_col_offset < 0 and total_cols == 2 * local_heads:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            head_col_offset = int(get_tensor_model_parallel_rank()) * local_heads
        except Exception:
            head_col_offset = -1
    if head_col_offset < 0 or head_col_offset + local_heads > total_cols:
        return None
    return hashes[:, head_col_offset : head_col_offset + local_heads]


def _get_engram_prefill_prefetch_buf(
    device: torch.device, min_rows_even: int, cols: int
) -> torch.Tensor:
    dev_idx = (
        torch.cuda.current_device() if device.index is None else int(device.index)
    )
    cap_even = max((int(min_rows_even) + 1) & ~1, 16896)
    buf = _ENGRAM_PREFILL_PREFETCH_BUF_CACHE.get(dev_idx)
    if (
        buf is None
        or buf.device != device
        or int(buf.shape[0]) < cap_even
        or int(buf.shape[1]) != cols
    ):
        buf = torch.empty((cap_even, cols), dtype=torch.bfloat16, device=device)
        _ENGRAM_PREFILL_PREFETCH_BUF_CACHE[dev_idx] = buf
    return buf


def _can_engram_sp_all2all_rows(
    engram_layer: Any, num_tokens: int, cols: int
) -> bool:
    w_col = getattr(engram_layer, "_hy41_sp_proj_full_w_col", None)
    ws_row = getattr(engram_layer, "_hy41_sp_proj_full_ws_row", None)
    return (
        _ENABLE_PREFILL_SP
        and _ENABLE_ENGRAM_SP_ALL2ALL
        and engram_layer is not None
        and num_tokens >= _PREFILL_SP_MIN_M
        and cols > 0
        and not torch.cuda.is_current_stream_capturing()
        and isinstance(w_col, torch.Tensor)
        and isinstance(ws_row, torch.Tensor)
        and int(w_col.shape[0]) == 2 * cols
    )


def _discard_inflight_engram_sp_p2p() -> None:
    global _INFLIGHT_ENGRAM_SP_P2P
    st = _INFLIGHT_ENGRAM_SP_P2P
    if st is not None:
        _INFLIGHT_ENGRAM_SP_P2P = None
        sp_p2p_swap_async_finish_bf16(st[4], discard=True)


def arm_engram_lookup_prefetch(
    engram_layer: Any,
    hashes: torch.Tensor,
    *,
    use_sp: bool = False,
) -> None:
    global _ARMED_ENGRAM_PREFETCH
    if (
        not _ENABLE_ENGRAM
        or not _ENABLE_ENGRAM_PREFETCH
        or engram_layer is None
        or not isinstance(hashes, torch.Tensor)
        or not hashes.is_cuda
        or hashes.ndim != 2
        or int(hashes.shape[0]) <= 0
        or getattr(engram_layer, "_hy41_lookup_meta", None) is None
    ):
        _ARMED_ENGRAM_PREFETCH = None
        return
    num_tokens = int(hashes.shape[0])
    is_prefill_overlap = bool(use_sp or num_tokens > 64)
    if is_prefill_overlap and (
        not _ENABLE_ENGRAM_PREFILL_OVERLAP or torch.cuda.is_current_stream_capturing()
    ):
        _ARMED_ENGRAM_PREFETCH = None
        return
    local_hashes = _resolve_engram_local_hashes(engram_layer, hashes)
    if local_hashes is None or local_hashes.stride(1) != 1:
        _ARMED_ENGRAM_PREFETCH = None
        return
    warmup_wave10_decode_caches(local_hashes.device)
    dev_idx = (
        torch.cuda.current_device()
        if local_hashes.device.index is None
        else int(local_hashes.device.index)
    )
    if dev_idx not in _ENGRAM_PREFETCH_STREAM_CACHE:
        _ARMED_ENGRAM_PREFETCH = None
        return
    heads = int(local_hashes.shape[1])
    if is_prefill_overlap:
        _get_engram_prefill_prefetch_buf(local_hashes.device, num_tokens, heads * 96)
    else:
        buf_key = id(engram_layer)
        if buf_key not in _ENGRAM_PREFETCH_BUF_CACHE:
            if torch.cuda.is_current_stream_capturing():
                _ARMED_ENGRAM_PREFETCH = None
                return
            _ENGRAM_PREFETCH_BUF_CACHE[buf_key] = torch.empty(
                (64, heads * 96), dtype=torch.bfloat16, device=local_hashes.device
            )
    _ARMED_ENGRAM_PREFETCH = (engram_layer, local_hashes, is_prefill_overlap)


def launch_armed_engram_lookup_prefetch() -> bool:
    """Fork aux stream behind previous layer's MLP tail / RoCE collective to overlap Engram gather."""
    global _ARMED_ENGRAM_PREFETCH, _INFLIGHT_ENGRAM_PREFETCH
    armed = _ARMED_ENGRAM_PREFETCH
    _ARMED_ENGRAM_PREFETCH = None
    if armed is None:
        return False
    if _INFLIGHT_ENGRAM_PREFETCH is not None:
        stale_out, stale_ev = _INFLIGHT_ENGRAM_PREFETCH[4], _INFLIGHT_ENGRAM_PREFETCH[5]
        _INFLIGHT_ENGRAM_PREFETCH = None
        torch.cuda.current_stream(stale_out.device).wait_event(stale_ev)
    engram_layer, local_hashes, is_prefill_overlap = armed
    meta = getattr(engram_layer, "_hy41_lookup_meta", None)
    if meta is None:
        return False
    table, scales, vocab_start, vocab_end, gamma, dtype = meta[:6]
    dev = local_hashes.device
    dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    stream_pack = _ENGRAM_PREFETCH_STREAM_CACHE.get(dev_idx)
    num_tokens, heads = int(local_hashes.shape[0]), int(local_hashes.shape[1])
    cols = heads * 96
    if stream_pack is None or num_tokens <= 0 or dtype != torch.bfloat16:
        return False
    if is_prefill_overlap:
        if not _ENABLE_ENGRAM_PREFILL_OVERLAP or torch.cuda.is_current_stream_capturing():
            return False
        buf = _get_engram_prefill_prefetch_buf(dev, num_tokens, cols)
    else:
        buf = _ENGRAM_PREFETCH_BUF_CACHE.get(id(engram_layer))
        if buf is None or num_tokens > 64 or int(buf.shape[1]) != cols:
            return False
    aux_stream, fork_ev, join_ev = stream_pack
    main_stream = torch.cuda.current_stream(dev)
    m_pad = (num_tokens + 1) & ~1
    out_slice = buf[:num_tokens]
    if not torch.cuda.is_current_stream_capturing():
        if hasattr(local_hashes, "record_stream"):
            try:
                local_hashes.record_stream(aux_stream)
            except Exception:
                pass
        if hasattr(out_slice, "record_stream"):
            try:
                out_slice.record_stream(aux_stream)
            except Exception:
                pass
    fork_ev.record(main_stream)
    with torch.cuda.stream(aux_stream):
        aux_stream.wait_event(fork_ev)
        torch.ops.hy41_sm121.engram_lookup_norm_bf16(
            table,
            scales,
            local_hashes,
            int(vocab_start),
            int(vocab_end),
            gamma,
            float(torch.finfo(torch.float32).eps),
            out_slice,
        )
        if is_prefill_overlap and m_pad > num_tokens:
            buf[num_tokens:m_pad].zero_()
        join_ev.record(aux_stream)
    _INFLIGHT_ENGRAM_PREFETCH = (
        engram_layer,
        int(local_hashes.data_ptr()),
        tuple(int(x) for x in local_hashes.shape),
        tuple(int(x) for x in local_hashes.stride()),
        buf[:m_pad] if is_prefill_overlap else out_slice,
        join_ev,
        local_hashes,
    )
    return True


def settle_engram_lookup_prefetch() -> None:
    """Ensure any forked auxiliary stream or async Engram P2P swap rejoins cleanly."""
    global _ARMED_ENGRAM_PREFETCH, _INFLIGHT_ENGRAM_PREFETCH
    global _ACTIVE_ENGRAM_LAYER, _ACTIVE_ENGRAM_FULL_HASHES, _ACTIVE_ENGRAM_SP
    _ARMED_ENGRAM_PREFETCH = None
    _ACTIVE_ENGRAM_LAYER = None
    _ACTIVE_ENGRAM_FULL_HASHES = None
    _ACTIVE_ENGRAM_SP = False
    _discard_inflight_engram_sp_p2p()
    inflight = _INFLIGHT_ENGRAM_PREFETCH
    if inflight is not None:
        _INFLIGHT_ENGRAM_PREFETCH = None
        out_slice = inflight[4]
        join_ev = inflight[5]
        torch.cuda.current_stream(out_slice.device).wait_event(join_ev)


def _begin_engram_sp_p2p_from_even_buf(
    engram_layer: Any,
    x_even: torch.Tensor,
    num_tokens: int,
) -> None:
    global _INFLIGHT_ENGRAM_SP_P2P
    from vllm.distributed import get_tensor_model_parallel_rank

    _discard_inflight_engram_sp_p2p()
    m_half = int(x_even.shape[0]) // 2
    rank = int(get_tensor_model_parallel_rank())
    own_half = x_even[:m_half] if rank == 0 else x_even[m_half : 2 * m_half]
    to_peer = x_even[m_half : 2 * m_half] if rank == 0 else x_even[:m_half]
    p2p_state = sp_p2p_swap_async_begin_bf16(to_peer)
    _INFLIGHT_ENGRAM_SP_P2P = (
        engram_layer,
        int(x_even[:num_tokens].data_ptr()),
        num_tokens,
        own_half,
        p2p_state,
    )


def try_engram_lookup_norm_bf16(
    table: torch.Tensor,
    scales: torch.Tensor | None,
    hashes: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    gamma: torch.Tensor,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-spill SM121 FlashEngram table gather + FP8 dequant + per-head RMSNorm (with O5a/O5b overlap)."""
    if not _ENABLE_ENGRAM or not has_sm121_op(
        "engram_lookup_norm_bf16"
    ):
        return None
    if (
        dtype != torch.bfloat16
        or not table.is_cuda
        or not hashes.is_cuda
        or not gamma.is_cuda
        or table.ndim != 2
        or table.shape[1] != 96
        or not table.is_contiguous()
        or table.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
        or hashes.ndim != 2
        or hashes.stride(1) != 1
        or hashes.dtype != torch.int32
        or gamma.dtype != torch.bfloat16
        or not gamma.is_contiguous()
        or gamma.shape != (hashes.shape[1], 96)
    ):
        return None
    if scales is not None and (
        not scales.is_cuda
        or scales.dtype != torch.bfloat16
        or not scales.is_contiguous()
        or scales.numel() != table.shape[0]
    ):
        return None
    global _ARMED_ENGRAM_PREFETCH, _INFLIGHT_ENGRAM_PREFETCH, _INFLIGHT_ENGRAM_SP_P2P
    num_tokens, heads = int(hashes.shape[0]), int(hashes.shape[1])
    cols = heads * 96
    eps_f32 = float(torch.finfo(torch.float32).eps)
    active_eng = _ACTIVE_ENGRAM_LAYER
    if active_eng is not None:
        if _ARMED_ENGRAM_PREFETCH is not None and _ARMED_ENGRAM_PREFETCH[0] is active_eng:
            _ARMED_ENGRAM_PREFETCH = None
        full_h = _ACTIVE_ENGRAM_FULL_HASHES
        head_col_offset = -1
        if (
            isinstance(full_h, torch.Tensor)
            and full_h.is_cuda
            and full_h.device == hashes.device
            and full_h.dtype == torch.int32
            and full_h.ndim == 2
            and int(full_h.shape[0]) == num_tokens
            and full_h.stride() == hashes.stride()
        ):
            byte_off = int(hashes.data_ptr()) - int(full_h.data_ptr())
            if byte_off >= 0 and (byte_off & 3) == 0:
                cand_off = byte_off >> 2
                if cand_off + heads <= int(full_h.shape[1]):
                    head_col_offset = cand_off
        elif (
            isinstance(full_h, torch.Tensor)
            and full_h.ndim == 2
            and int(full_h.shape[1]) == heads
        ):
            head_col_offset = 0

        cur_meta = getattr(active_eng, "_hy41_lookup_meta", None)
        if not torch.cuda.is_current_stream_capturing() and (
            cur_meta is None
            or (len(cur_meta) > 6 and int(cur_meta[6]) < 0 and head_col_offset >= 0)
        ):
            active_eng._hy41_lookup_meta = (
                table,
                scales,
                int(vocab_start),
                int(vocab_end),
                gamma,
                dtype,
                int(head_col_offset),
            )
            warmup_wave10_decode_caches(hashes.device)
            if _ENABLE_ENGRAM_PREFETCH and id(active_eng) not in _ENGRAM_PREFETCH_BUF_CACHE:
                _ENGRAM_PREFETCH_BUF_CACHE[id(active_eng)] = torch.empty(
                    (64, cols),
                    dtype=torch.bfloat16,
                    device=hashes.device,
                )

        inflight = _INFLIGHT_ENGRAM_PREFETCH
        if inflight is not None:
            _INFLIGHT_ENGRAM_PREFETCH = None
            eng_obj, h_ptr, h_shape, h_stride, pref_buf, join_ev = inflight[:6]
            torch.cuda.current_stream(hashes.device).wait_event(join_ev)
            if (
                eng_obj is active_eng
                and int(hashes.data_ptr()) == h_ptr
                and tuple(int(x) for x in hashes.shape) == h_shape
                and tuple(int(x) for x in hashes.stride()) == h_stride
            ):
                if (
                    _ACTIVE_ENGRAM_SP
                    and _ENABLE_ENGRAM_PREFILL_OVERLAP
                    and _can_engram_sp_all2all_rows(active_eng, num_tokens, cols)
                    and int(pref_buf.shape[0]) == ((num_tokens + 1) & ~1)
                ):
                    _begin_engram_sp_p2p_from_even_buf(
                        active_eng, pref_buf, num_tokens
                    )
                return pref_buf[:num_tokens]

        # O5b: Un-prefetched SP prefill split-gather — gather peer half first, start 0-SM
        # DirectMesh P2P swap immediately, then gather own half behind the active RoCE wire!
        if (
            _ACTIVE_ENGRAM_SP
            and _ENABLE_ENGRAM_PREFILL_OVERLAP
            and _can_engram_sp_all2all_rows(active_eng, num_tokens, cols)
        ):
            from vllm.distributed import get_tensor_model_parallel_rank

            _discard_inflight_engram_sp_p2p()
            m_pad = (num_tokens + 1) & ~1
            m_half = m_pad // 2
            rank = int(get_tensor_model_parallel_rank())
            x_even = torch.empty(
                (m_pad, cols), dtype=torch.bfloat16, device=hashes.device
            )
            if m_pad > num_tokens:
                x_even[num_tokens:m_pad].zero_()
            if rank == 0:
                peer_valid = num_tokens - m_half
                if peer_valid > 0:
                    torch.ops.hy41_sm121.engram_lookup_norm_bf16(
                        table,
                        scales,
                        hashes[m_half:num_tokens],
                        int(vocab_start),
                        int(vocab_end),
                        gamma,
                        eps_f32,
                        x_even[m_half:num_tokens],
                    )
                p2p_state = sp_p2p_swap_async_begin_bf16(x_even[m_half:m_pad])
                try:
                    torch.ops.hy41_sm121.engram_lookup_norm_bf16(
                        table,
                        scales,
                        hashes[:m_half],
                        int(vocab_start),
                        int(vocab_end),
                        gamma,
                        eps_f32,
                        x_even[:m_half],
                    )
                except Exception:
                    sp_p2p_swap_async_finish_bf16(p2p_state, discard=True)
                    raise
                own_half = x_even[:m_half]
            else:
                torch.ops.hy41_sm121.engram_lookup_norm_bf16(
                    table,
                    scales,
                    hashes[:m_half],
                    int(vocab_start),
                    int(vocab_end),
                    gamma,
                    eps_f32,
                    x_even[:m_half],
                )
                p2p_state = sp_p2p_swap_async_begin_bf16(x_even[:m_half])
                try:
                    own_valid = num_tokens - m_half
                    if own_valid > 0:
                        torch.ops.hy41_sm121.engram_lookup_norm_bf16(
                            table,
                            scales,
                            hashes[m_half:num_tokens],
                            int(vocab_start),
                            int(vocab_end),
                            gamma,
                            eps_f32,
                            x_even[m_half:num_tokens],
                        )
                except Exception:
                    sp_p2p_swap_async_finish_bf16(p2p_state, discard=True)
                    raise
                own_half = x_even[m_half:m_pad]

            out_view = x_even[:num_tokens]
            _INFLIGHT_ENGRAM_SP_P2P = (
                active_eng,
                int(out_view.data_ptr()),
                num_tokens,
                own_half,
                p2p_state,
            )
            return out_view

    if out is None:
        out = torch.empty(
            (num_tokens, cols), dtype=torch.bfloat16, device=hashes.device
        )
    elif (
        not out.is_cuda
        or not out.is_contiguous()
        or out.dtype != torch.bfloat16
        or out.shape != (num_tokens, cols)
    ):
        return None

    torch.ops.hy41_sm121.engram_lookup_norm_bf16(
        table,
        scales,
        hashes,
        int(vocab_start),
        int(vocab_end),
        gamma,
        eps_f32,
        out,
    )
    return out


def try_engram_gated_update_bf16(
    hidden: torch.Tensor,
    proj: torch.Tensor,
    hashes: torch.Tensor,
    key_norm: torch.Tensor,
    query_norm: torch.Tensor,
    pre_gamma: torch.Tensor,
    hc_scales: torch.Tensor,
) -> torch.Tensor | None:
    """Zero-spill SM121 FlashEngram 4-stream gated update (`value` loaded 1x/token)."""
    if not _ENABLE_ENGRAM or not has_sm121_op(
        "engram_gated_update_bf16"
    ):
        return None
    if (
        not hidden.is_cuda
        or hidden.ndim != 3
        or hidden.shape[1] != 4
        or hidden.shape[2] != 3072
        or hidden.stride(2) != 1
        or hidden.dtype != torch.bfloat16
    ):
        return None
    num_tokens = int(hidden.shape[0])
    if (
        not proj.is_cuda
        or proj.shape != (num_tokens, 5 * 3072)
        or proj.stride(1) != 1
        or proj.dtype != torch.bfloat16
        or not hashes.is_cuda
        or hashes.ndim != 2
        or hashes.shape[0] != num_tokens
        or hashes.stride(1) != 1
        or hashes.dtype != torch.int32
    ):
        return None
    for w, numel in (
        (key_norm, 4 * 3072),
        (query_norm, 4 * 3072),
        (pre_gamma, 3072),
        (hc_scales, 4 * 3072),
    ):
        if (
            not w.is_cuda
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.numel() != numel
            or (w.data_ptr() & 15) != 0
        ):
            return None

    return torch.ops.hy41_sm121.engram_gated_update_bf16(
        hidden,
        proj,
        hashes,
        key_norm,
        query_norm,
        pre_gamma,
        hc_scales,
        float(torch.finfo(torch.float32).eps),
    )


def can_engram_carry_fusion() -> bool:
    return (
        _ENABLE_ENGRAM
        and _ENABLE_ENGRAM_CARRY
        and has_sm121_op("engram_gated_update_carry_bf16")
    )


def try_engram_gated_update_carry_bf16(
    hidden_or_res: torch.Tensor,
    mlp_out: torch.Tensor | None,
    post_gates: torch.Tensor | None,
    proj: torch.Tensor,
    hashes: torch.Tensor,
    key_norm: torch.Tensor,
    query_norm: torch.Tensor,
    pre_gamma: torch.Tensor,
    hc_scales: torch.Tensor,
) -> torch.Tensor | None:
    """Zero-spill SM121 FlashEngram gated update fused with iHC `carry` fold or 2D->3D broadcast."""
    if not can_engram_carry_fusion():
        return None
    if not hidden_or_res.is_cuda or hidden_or_res.dtype != torch.bfloat16:
        return None
    if hidden_or_res.ndim == 2:
        if (
            mlp_out is not None
            or hidden_or_res.shape[1] != 3072
            or hidden_or_res.stride(1) != 1
        ):
            return None
        num_tokens = int(hidden_or_res.shape[0])
        hidden_3d = hidden_or_res.unsqueeze(1).expand(num_tokens, 4, 3072)
        out = hidden_or_res.new_empty((num_tokens, 4, 3072))
    elif hidden_or_res.ndim == 3:
        if (
            hidden_or_res.shape[1] != 4
            or hidden_or_res.shape[2] != 3072
            or hidden_or_res.stride(2) != 1
            or hidden_or_res.stride(1) < 3072
        ):
            return None
        num_tokens = int(hidden_or_res.shape[0])
        hidden_3d = hidden_or_res
        out = (
            hidden_3d
            if (_ENABLE_IHC_INPLACE and hidden_3d.is_contiguous())
            else torch.empty_like(hidden_3d)
        )
    else:
        return None

    if mlp_out is not None:
        if (
            post_gates is None
            or not mlp_out.is_cuda
            or mlp_out.dtype != torch.bfloat16
            or mlp_out.shape != (num_tokens, 3072)
            or mlp_out.stride(1) != 1
            or (mlp_out.stride(0) & 7) != 0
            or (mlp_out.data_ptr() & 15) != 0
            or not post_gates.is_cuda
            or post_gates.dtype != torch.float32
            or post_gates.shape != (num_tokens, 4)
            or post_gates.stride(1) != 1
        ):
            return None

    if (
        not proj.is_cuda
        or proj.shape != (num_tokens, 5 * 3072)
        or proj.stride(1) != 1
        or proj.dtype != torch.bfloat16
        or not hashes.is_cuda
        or hashes.ndim != 2
        or hashes.shape[0] != num_tokens
        or hashes.stride(1) != 1
        or hashes.dtype != torch.int32
    ):
        return None
    for w, numel in (
        (key_norm, 4 * 3072),
        (query_norm, 4 * 3072),
        (pre_gamma, 3072),
        (hc_scales, 4 * 3072),
    ):
        if (
            not w.is_cuda
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.numel() != numel
            or (w.data_ptr() & 15) != 0
        ):
            return None
    if num_tokens == 0:
        return out
    torch.ops.hy41_sm121.engram_gated_update_carry_bf16(
        hidden_3d,
        mlp_out,
        post_gates if mlp_out is not None else None,
        proj,
        hashes,
        key_norm,
        query_norm,
        pre_gamma,
        hc_scales,
        float(torch.finfo(torch.float32).eps),
        out,
    )
    return out


def try_clamped_swiglu_bf16_out(
    gate_up: torch.Tensor,
    out: torch.Tensor | None,
    limit: float,
) -> torch.Tensor | None:
    """In-place 128-bit vectorized BF16 clamped SwiGLU for Humming W4A16 MoE."""
    if (
        not _ENABLE_MOE_SWIGLU
        or out is None
        or not has_sm121_op("clamped_swiglu_bf16_out")
    ):
        return None
    if (
        not gate_up.is_cuda
        or not out.is_cuda
        or gate_up.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or gate_up.ndim != 2
        or out.ndim != 2
        or not gate_up.is_contiguous()
        or not out.is_contiguous()
        or (gate_up.shape[1] & 1) != 0
    ):
        return None
    rows, two_inter = gate_up.shape
    if out.shape != (rows, two_inter // 2):
        return None
    if rows > 0:
        torch.ops.hy41_sm121.clamped_swiglu_bf16_out(gate_up, out, float(limit))
    return out


def arm_ihc_fp8_epilogue(*, need_bf16: bool = True) -> None:
    global _ARMED_IHC_FP8, _LAST_IHC_PREQUANT
    _LAST_IHC_PREQUANT = None
    if (
        _ENABLE_IHC_BOUNDARY
        and _ENABLE_IHC_FP8_FUSED
        and _ENABLE_PREFILL_DENSE_W8A8
        and not torch.cuda.is_current_stream_capturing()
        and has_sm121_op("ihc_boundary_h3072_hc4_fp8_bf16")
    ):
        _ARMED_IHC_FP8 = (True, bool(need_bf16))
    else:
        _ARMED_IHC_FP8 = None


def disarm_ihc_fp8_epilogue() -> None:
    global _ARMED_IHC_FP8
    _ARMED_IHC_FP8 = None


def clear_ihc_fp8_epilogue() -> None:
    global _ARMED_IHC_FP8, _LAST_IHC_PREQUANT
    _ARMED_IHC_FP8 = None
    _LAST_IHC_PREQUANT = None


def consume_ihc_fp8_prequant(
    x_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    global _LAST_IHC_PREQUANT
    entry = _LAST_IHC_PREQUANT
    _LAST_IHC_PREQUANT = None
    if entry is None:
        return None
    if len(entry) == 5:
        h_ptr, n_rows, xq, xs, need_bf16 = entry
    else:
        h_ptr, n_rows, xq, xs = entry
        need_bf16 = True
    if (
        isinstance(x_2d, torch.Tensor)
        and x_2d.is_cuda
        and x_2d.ndim == 2
        and x_2d.shape == (n_rows, 3072)
        and x_2d.data_ptr() == h_ptr
    ):
        return xq, xs
    if not need_bf16:
        raise RuntimeError(
            "consume_ihc_fp8_prequant missed pointer/shape match after need_bf16=False iHC boundary"
        )
    return None


def try_ihc_boundary_h3072_hc4_bf16(
    residual: torch.Tensor,
    x: torch.Tensor | None,
    post: torch.Tensor | None,
    weight: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None,
    magnitude: float,
    hc_eps: float,
    rms_eps: float,
    variance_eps: float,
    *,
    round_before_norm: bool = False,
    fp8_out: bool = False,
    post_eps: float | None = None,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]
    | None
):
    """Single-pass register-resident SM121 4-stream iHC boundary (`H=3072, hc=4`), with optional fused RoCE+RMSNorm prologue."""
    global _PENDING_ONESHOT_IHC, _ARMED_IHC_FP8, _LAST_IHC_PREQUANT
    armed_fp8 = _ARMED_IHC_FP8
    _ARMED_IHC_FP8 = None
    _LAST_IHC_PREQUANT = None
    pending = _PENDING_ONESHOT_IHC
    matched_pending = (
        pending is not None
        and x is not None
        and x.is_cuda
        and x.shape == pending[0].shape
        and x.data_ptr() == pending[0].data_ptr()
    )
    if (
        not _ENABLE_IHC_BOUNDARY
        or fp8_out
        or not has_sm121_op("ihc_boundary_h3072_hc4_bf16")
    ):
        if matched_pending:
            flush_pending_roce_oneshot_ihc()
        return None
    if (
        not residual.is_cuda
        or residual.dtype != torch.bfloat16
        or residual.ndim != 3
        or residual.shape[1] != 4
        or residual.shape[2] != 3072
        or not residual.is_contiguous()
    ):
        if matched_pending:
            flush_pending_roce_oneshot_ihc()
        return None
    num_tokens = int(residual.shape[0])
    if num_tokens < _IHC_MIN_ROWS:
        if matched_pending:
            flush_pending_roce_oneshot_ihc()
        return None
    if (
        not weight.is_cuda
        or weight.dtype != torch.float32
        or weight.shape != (8, 12288)
        or not weight.is_contiguous()
        or not hc_scale.is_cuda
        or hc_scale.dtype != torch.float32
        or hc_scale.numel() != 2
        or not hc_scale.is_contiguous()
        or not hc_base.is_cuda
        or hc_base.dtype != torch.float32
        or hc_base.numel() != 8
        or not hc_base.is_contiguous()
    ):
        if matched_pending:
            flush_pending_roce_oneshot_ihc()
        return None
    align_mask = (
        residual.data_ptr() | weight.data_ptr() | hc_base.data_ptr()
    )
    res_out: torch.Tensor | None = None
    if x is not None:
        if (
            post is None
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.shape != (num_tokens, 3072)
            or not x.is_contiguous()
            or not post.is_cuda
            or post.dtype != torch.float32
            or post.shape != (num_tokens, 4)
            or not post.is_contiguous()
        ):
            if matched_pending:
                flush_pending_roce_oneshot_ihc()
            return None
        if round_before_norm:
            # Final HYV4HCHeadLayer.fused_post discards the folded residual.
            res_out = None
        elif _ENABLE_IHC_INPLACE:
            res_out = residual
        else:
            res_out = torch.empty_like(residual)
        align_mask |= x.data_ptr() | post.data_ptr()
        if res_out is not None:
            align_mask |= res_out.data_ptr()
    if norm_weight is not None:
        if (
            not norm_weight.is_cuda
            or norm_weight.dtype != torch.bfloat16
            or norm_weight.numel() != 3072
            or not norm_weight.is_contiguous()
        ):
            if matched_pending:
                flush_pending_roce_oneshot_ihc()
            return None
        align_mask |= norm_weight.data_ptr()

    hidden_out = residual.new_empty((num_tokens, 3072))
    post_out = hc_scale.new_empty((num_tokens, 4))
    align_mask |= hidden_out.data_ptr() | post_out.data_ptr()
    if (align_mask & 15) != 0:
        if matched_pending:
            flush_pending_roce_oneshot_ihc()
        return None

    eff_post_eps = hc_eps if post_eps is None else post_eps
    if matched_pending and pending is not None:
        if norm_weight is not None and post is not None and can_oneshot_ihc_fusion(num_tokens):
            from vllm.distributed.parallel_state import get_tp_group

            _tag, ar_inp, ar_norm_w, ar_eps = pending
            ca_comm = getattr(get_tp_group(), "device_communicator", None)
            roce_comm: Any = getattr(ca_comm, "roce_ar_comm", None)
            rt: Any = getattr(roce_comm, "_runtime", None) if roce_comm is not None else None
            nbytes = num_tokens * 3072 * 2
            if (
                rt is not None
                and int(rt.world_size) == 2
                and not bool(getattr(rt, "_trace_base", 0))
                and nbytes <= int(rt.max_size)
            ):
                ring4 = getattr(rt, "topology", "direct") == "ring4"
                lanes, neighbor_lanes, single_lane_max = _sparknet_topology_meta(
                    int(rt.stripe_count), ring4
                )
                grid_x = _select_oneshot_norm_grid(num_tokens, int(rt._blocks))
                with rt._lock:
                    rt.check_health()
                    if rt._accepts_allreduce(ar_inp, rt.max_size):
                        _PENDING_ONESHOT_IHC = None
                        capturing = torch.cuda.is_current_stream_capturing()
                        rt._order_stream(capturing)
                        launch = rt._launch(
                            ar_inp,
                            hidden_out,
                            nbytes,
                            explicit_grid_blocks=grid_x,
                        )
                        torch.ops.hy41_sm121.roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16(
                            ar_inp,
                            ar_norm_w,
                            residual,
                            post,
                            weight,
                            hc_scale,
                            hc_base,
                            norm_weight,
                            res_out,
                            hidden_out,
                            post_out,
                            launch.counters,
                            int(launch.region.data_ptr()),
                            int(launch.recv_off),
                            int(launch.flag_off),
                            int(launch.send_off),
                            int(launch.ctrl_off),
                            int(launch.slot_bytes),
                            int(launch.stage_index),
                            int(launch.tail_index),
                            int(launch.rung_index),
                            int(launch.arrival_index),
                            int(launch.grid_x),
                            int(rt.world_size),
                            int(rt.rank),
                            int(rt._layout.slots),
                            int(rt._layout.flag_stride),
                            lanes,
                            neighbor_lanes,
                            ring4,
                            single_lane_max,
                            float(ar_eps),
                            float(magnitude),
                            float(hc_eps),
                            float(eff_post_eps),
                            float(rms_eps),
                            float(variance_eps),
                            bool(round_before_norm),
                        )
                        rt._mark_stream(capturing)
                        return (
                            res_out if res_out is not None else residual,
                            hidden_out,
                            post_out,
                            None,
                        )
        flush_pending_roce_oneshot_ihc()
    elif _PENDING_ONESHOT_IHC is not None:
        flush_pending_roce_oneshot_ihc()

    if (
        armed_fp8 is not None
        and norm_weight is not None
        and num_tokens >= _PREFILL_W8A8_MIN_M
        and not torch.cuda.is_current_stream_capturing()
        and has_sm121_op("ihc_boundary_h3072_hc4_fp8_bf16")
    ):
        _, need_bf16 = armed_fp8
        xq_out = torch.empty(
            (num_tokens, 3072), dtype=torch.float8_e4m3fn, device=residual.device
        )
        xs_out = torch.empty(
            (num_tokens, 1), dtype=torch.float32, device=residual.device
        )
        if (xq_out.data_ptr() & 7) == 0:
            torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_fp8_bf16(
                residual,
                x,
                post,
                weight,
                hc_scale,
                hc_base,
                norm_weight,
                float(magnitude),
                float(hc_eps),
                float(eff_post_eps),
                float(rms_eps),
                float(variance_eps),
                bool(round_before_norm),
                res_out,
                hidden_out if need_bf16 else None,
                post_out,
                xq_out,
                xs_out,
            )
            _LAST_IHC_PREQUANT = (
                hidden_out.data_ptr(),
                num_tokens,
                xq_out,
                xs_out,
                bool(need_bf16),
            )
            return (
                res_out if res_out is not None else residual,
                hidden_out,
                post_out,
                None,
            )

    torch.ops.hy41_sm121.ihc_boundary_h3072_hc4_bf16(
        residual,
        x,
        post,
        weight,
        hc_scale,
        hc_base,
        norm_weight,
        float(magnitude),
        float(hc_eps),
        float(eff_post_eps),
        float(rms_eps),
        float(variance_eps),
        bool(round_before_norm),
        res_out,
        hidden_out,
        post_out,
    )
    return (
        res_out if res_out is not None else residual,
        hidden_out,
        post_out,
        None,
    )


def _get_mla_dequant_scratch(
    device: torch.device, numel: int, *, slot: str = "uv"
) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    if slot == "uk":
        cache = _MLA_UK_DEQUANT_BUF_CACHE
        min_cap = 32 * 512 * 192  # 3,145,728 BF16 (6.00 MiB)
    else:
        cache = _MLA_DEQUANT_BUF_CACHE
        min_cap = 32 * 256 * 512  # 4,194,304 BF16 (8.00 MiB)
    buf = cache.get(dev_idx)
    if buf is None or buf.numel() < numel:
        cap = max(numel, min_cap)
        buf = torch.empty(cap, dtype=torch.bfloat16, device=device)
        cache[dev_idx] = buf
    return buf[:numel]


_MLA_W8A8_MAX_SCRATCH_ROWS: int = 512


def _get_mla_w8a8_scratch(device: torch.device, nbytes: int) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    aligned = (int(nbytes) + 15) & ~15
    buf = _MLA_W8A8_SCRATCH_CACHE.get(dev_idx)
    if buf is None or buf.numel() < aligned:
        cap = max(aligned, _MLA_W8A8_MAX_SCRATCH_ROWS * 16 * 528)
        buf = torch.empty(cap, dtype=torch.uint8, device=device)
        _MLA_W8A8_SCRATCH_CACHE[dev_idx] = buf
    return buf[:aligned]


def _resolve_mla_w8a8_scratch_u8(
    device: torch.device,
    rows: int,
    heads: int,
    fp8_cols: int,
    scratch_u8: torch.Tensor | None,
) -> torch.Tensor | None:
    mh = int(rows) * int(heads)
    fp8_bytes = mh * int(fp8_cols)
    fp8_off = (fp8_bytes + 15) & ~15
    need_bytes = fp8_off + mh * 4
    if scratch_u8 is not None:
        if (
            not scratch_u8.is_cuda
            or scratch_u8.device != device
            or not scratch_u8.is_contiguous()
            or (int(scratch_u8.data_ptr()) & 15) != 0
        ):
            return None
        u8 = (
            scratch_u8
            if scratch_u8.dtype == torch.uint8
            else scratch_u8.view(torch.uint8)
        )
        if u8.numel() < need_bytes:
            return None
        return u8.reshape(-1)[:need_bytes]
    raw = _get_mla_w8a8_scratch(device, need_bytes)
    if (int(raw.data_ptr()) & 15) != 0:
        return None
    return raw


def try_mla_uk_cat_w8a8_bf16(
    mqa_q: torch.Tensor,
    w_uk_fp8: torch.Tensor | None,
    w_uk_scale: torch.Tensor | None,
    *,
    out: torch.Tensor | None = None,
    scratch_u8: torch.Tensor | None = None,
    min_rows: int | None = None,
) -> torch.Tensor | None:
    """Zero-spill SM121 m16n8k32 W8A8 `q_nope @ W_UK^T` + fused `q_pe` concat -> `[M, H, 576]`."""
    if (
        not _ENABLE_MLA_BMM_FP8
        or not _ENABLE_SPARSE_MLA_BMM_W8A8
        or w_uk_fp8 is None
        or w_uk_scale is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    has_smem = _has_live_sm121_op("mla_uk_w8a8_smem_bm32_bn256_hy41")
    has_legacy = _has_live_sm121_op("mla_uk_cat_w8a8_bf16_hy41")
    if not (has_smem or has_legacy):
        return None
    if (
        not mqa_q.is_cuda
        or mqa_q.dtype != torch.bfloat16
        or mqa_q.ndim != 3
        or mqa_q.shape[2] != 256
        or mqa_q.stride(2) != 1
        or mqa_q.stride(0) < 0
        or mqa_q.stride(1) < 0
        or (mqa_q.stride(0) & 7) != 0
        or (mqa_q.stride(1) & 7) != 0
    ):
        return None
    rows, heads, _ = (int(mqa_q.shape[0]), int(mqa_q.shape[1]), int(mqa_q.shape[2]))
    eff_min_m = _SPARSE_MLA_BMM_W8A8_MIN_M if min_rows is None else max(1, int(min_rows))
    if rows < eff_min_m or heads <= 0 or heads > 65535:
        return None
    dev = mqa_q.device
    if (
        not w_uk_fp8.is_cuda
        or w_uk_fp8.device != dev
        or w_uk_fp8.dtype != torch.float8_e4m3fn
        or w_uk_fp8.shape != (heads, 512, 192)
        or not w_uk_fp8.is_contiguous()
        or not w_uk_scale.is_cuda
        or w_uk_scale.device != dev
        or w_uk_scale.dtype != torch.float32
        or w_uk_scale.shape != (heads, 512)
        or not w_uk_scale.is_contiguous()
    ):
        return None
    if out is not None:
        if (
            not out.is_cuda
            or out.device != dev
            or not out.is_contiguous()
            or out.dtype != torch.bfloat16
            or out.shape != (rows, heads, 576)
        ):
            return None
    else:
        out = mqa_q.new_empty((rows, heads, 576))
    if ((int(mqa_q.data_ptr()) | int(w_uk_fp8.data_ptr()) | int(out.data_ptr())) & 15) != 0:
        return None
    if has_smem:
        torch.ops.hy41_sm121.mla_uk_w8a8_smem_bm32_bn256_hy41(
            mqa_q, w_uk_fp8, w_uk_scale, out
        )
        return out
    if not has_legacy:
        return None
    step_m = rows if scratch_u8 is not None else min(rows, _MLA_W8A8_MAX_SCRATCH_ROWS)
    raw_scr = _resolve_mla_w8a8_scratch_u8(dev, step_m, heads, 192, scratch_u8)
    if raw_scr is None:
        return None
    for s in range(0, rows, step_m):
        e = min(s + step_m, rows)
        torch.ops.hy41_sm121.mla_uk_cat_w8a8_bf16_hy41(
            mqa_q[s:e], w_uk_fp8, w_uk_scale, raw_scr, out[s:e]
        )
    return out


def try_mla_uv_w8a8_bf16(
    x: torch.Tensor,
    w_uv_fp8: torch.Tensor | None,
    w_uv_scale: torch.Tensor | None,
    out: torch.Tensor,
    *,
    scratch_u8: torch.Tensor | None = None,
    min_rows: int | None = None,
) -> bool:
    """Zero-spill SM121 m16n8k32 W8A8 `attn_out @ W_UV` -> `[M, H, 256]`."""
    if (
        not _ENABLE_MLA_BMM_FP8
        or not _ENABLE_SPARSE_MLA_BMM_W8A8
        or w_uv_fp8 is None
        or w_uv_scale is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    has_smem = _has_live_sm121_op("mla_uv_w8a8_smem_bm32_bn256_hy41")
    has_legacy = _has_live_sm121_op("mla_uv_w8a8_bf16_hy41")
    if not (has_smem or has_legacy):
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.shape[2] != 512
        or x.stride(2) != 1
        or x.stride(0) < 0
        or x.stride(1) < 0
        or (x.stride(0) & 7) != 0
        or (x.stride(1) & 7) != 0
    ):
        return False
    rows, heads, _ = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    eff_min_m = _SPARSE_MLA_BMM_W8A8_MIN_M if min_rows is None else max(1, int(min_rows))
    if rows < eff_min_m or heads <= 0 or heads > 65535:
        return False
    dev = x.device
    out_3d = (
        out.view(rows, heads, 256)
        if (out.ndim == 2 and out.is_contiguous() and out.shape == (rows, heads * 256))
        else out
    )
    if (
        not out_3d.is_cuda
        or out_3d.device != dev
        or out_3d.dtype != torch.bfloat16
        or out_3d.ndim != 3
        or out_3d.shape != (rows, heads, 256)
        or out_3d.stride(2) != 1
        or out_3d.stride(0) < 0
        or out_3d.stride(1) < 0
        or (heads > 1 and out_3d.stride(1) < 256)
        or (
            rows > 1
            and out_3d.stride(0) < (256 if heads == 1 else heads * out_3d.stride(1))
        )
        or (out_3d.stride(0) & 7) != 0
        or (out_3d.stride(1) & 7) != 0
    ):
        return False
    if (
        not w_uv_fp8.is_cuda
        or w_uv_fp8.device != dev
        or w_uv_fp8.dtype != torch.float8_e4m3fn
        or w_uv_fp8.shape != (heads, 256, 512)
        or not w_uv_fp8.is_contiguous()
        or not w_uv_scale.is_cuda
        or w_uv_scale.device != dev
        or w_uv_scale.dtype != torch.float32
        or w_uv_scale.shape != (heads, 256)
        or not w_uv_scale.is_contiguous()
    ):
        return False
    if ((int(x.data_ptr()) | int(w_uv_fp8.data_ptr()) | int(out_3d.data_ptr())) & 15) != 0:
        return False
    if has_smem:
        torch.ops.hy41_sm121.mla_uv_w8a8_smem_bm32_bn256_hy41(
            x, w_uv_fp8, w_uv_scale, out_3d
        )
        return True
    if not has_legacy:
        return False
    step_m = rows if scratch_u8 is not None else min(rows, _MLA_W8A8_MAX_SCRATCH_ROWS)
    raw_scr = _resolve_mla_w8a8_scratch_u8(dev, step_m, heads, 512, scratch_u8)
    if raw_scr is None:
        return False
    for s in range(0, rows, step_m):
        e = min(s + step_m, rows)
        torch.ops.hy41_sm121.mla_uv_w8a8_bf16_hy41(
            x[s:e], w_uv_fp8, w_uv_scale, raw_scr, out_3d[s:e]
        )
    return True


def hoist_mla_uk_uv_dequant_bf16(
    total_rows: int,
    w_uk_fp8: torch.Tensor | None,
    w_uk_scale: torch.Tensor | None,
    w_uv_fp8: torch.Tensor | None,
    w_uv_scale: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Hoist 1x per-layer W_UK & W_UV BF16 dequant outside Sparse MLA window loops."""
    if (
        not _ENABLE_MLA_BMM_FP8
        or _MLA_BMM_W8A16_MAX_M <= 0
        or total_rows <= _MLA_BMM_W8A16_MAX_M
        or w_uk_fp8 is None
        or w_uk_scale is None
        or w_uv_fp8 is None
        or w_uv_scale is None
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("dequant_fp8_rowscale_bf16")
    ):
        return None, None
    if (
        not w_uk_fp8.is_cuda
        or w_uk_fp8.dtype != torch.float8_e4m3fn
        or w_uk_fp8.ndim != 3
        or w_uk_fp8.shape[1:] != (512, 192)
        or not w_uk_fp8.is_contiguous()
        or not w_uk_scale.is_cuda
        or w_uk_scale.dtype != torch.float32
        or w_uk_scale.shape != (w_uk_fp8.shape[0], 512)
        or not w_uk_scale.is_contiguous()
        or not w_uv_fp8.is_cuda
        or w_uv_fp8.dtype != torch.float8_e4m3fn
        or w_uv_fp8.shape != (w_uk_fp8.shape[0], 256, 512)
        or not w_uv_fp8.is_contiguous()
        or not w_uv_scale.is_cuda
        or w_uv_scale.dtype != torch.float32
        or w_uv_scale.shape != (w_uk_fp8.shape[0], 256)
        or not w_uv_scale.is_contiguous()
        or ((w_uk_fp8.data_ptr() | w_uv_fp8.data_ptr()) & 15) != 0
    ):
        return None, None
    heads = int(w_uk_fp8.shape[0])
    w_uk_bf16 = _get_mla_dequant_scratch(
        w_uk_fp8.device, w_uk_fp8.numel(), slot="uk"
    ).view(heads, 512, 192)
    torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(w_uk_fp8, w_uk_scale, w_uk_bf16)
    w_uv_bf16 = _get_mla_dequant_scratch(
        w_uv_fp8.device, w_uv_fp8.numel(), slot="uv"
    ).view(heads, 256, 512)
    torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(w_uv_fp8, w_uv_scale, w_uv_bf16)
    return w_uk_bf16, w_uv_bf16


def try_mla_uk_cat_w8a16_bf16(
    mqa_q: torch.Tensor,
    w_uk_fp8: torch.Tensor | None,
    w_uk_scale: torch.Tensor | None,
    *,
    out: torch.Tensor | None = None,
    w_uk_bf16: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-spill SM121 W8A16 `q_nope @ W_UK^T` + fused `q_pe` concat -> `[M, H, 576]`."""
    if not _ENABLE_MLA_BMM_FP8:
        return None
    if (
        not mqa_q.is_cuda
        or mqa_q.dtype != torch.bfloat16
        or mqa_q.ndim != 3
        or mqa_q.shape[2] != 256
        or mqa_q.stride(2) != 1
        or (mqa_q.stride(0) & 7) != 0
        or (mqa_q.stride(1) & 7) != 0
    ):
        return None
    rows, heads, _ = mqa_q.shape
    if out is not None:
        if (
            not out.is_cuda
            or not out.is_contiguous()
            or out.dtype != torch.bfloat16
            or out.shape != (rows, heads, 576)
        ):
            return None
    else:
        out = mqa_q.new_empty((rows, heads, 576))
    if rows == 0:
        return out
    if w_uk_bf16 is not None:
        if (
            not w_uk_bf16.is_cuda
            or w_uk_bf16.dtype != torch.bfloat16
            or w_uk_bf16.shape != (heads, 512, 192)
            or not w_uk_bf16.is_contiguous()
            or ((mqa_q.data_ptr() | w_uk_bf16.data_ptr() | out.data_ptr()) & 15) != 0
        ):
            return None
        q_nope_h = mqa_q[..., :192].transpose(0, 1)
        torch.bmm(
            q_nope_h, w_uk_bf16.transpose(1, 2), out=out[..., :512].transpose(0, 1)
        )
        out[..., 512:].copy_(mqa_q[..., 192:])
        return out
    if (
        w_uk_fp8 is None
        or w_uk_scale is None
        or not has_sm121_op("mla_uk_cat_w8a16_bf16")
    ):
        return None
    if (
        not w_uk_fp8.is_cuda
        or w_uk_fp8.dtype != torch.float8_e4m3fn
        or w_uk_fp8.shape != (heads, 512, 192)
        or not w_uk_fp8.is_contiguous()
        or not w_uk_scale.is_cuda
        or w_uk_scale.dtype != torch.float32
        or w_uk_scale.shape != (heads, 512)
        or not w_uk_scale.is_contiguous()
    ):
        return None
    if ((mqa_q.data_ptr() | w_uk_fp8.data_ptr() | out.data_ptr()) & 15) != 0:
        return None
    if _ENABLE_SPARSE_MLA_BMM_W8A8 and rows >= _SPARSE_MLA_BMM_W8A8_MIN_M:
        w8a8_out = try_mla_uk_cat_w8a8_bf16(mqa_q, w_uk_fp8, w_uk_scale, out=out)
        if w8a8_out is not None:
            return w8a8_out
    if (
        _MLA_BMM_W8A16_MAX_M > 0
        and rows > _MLA_BMM_W8A16_MAX_M
        and not torch.cuda.is_current_stream_capturing()
        and has_sm121_op("dequant_fp8_rowscale_bf16")
    ):
        w_bf16 = _get_mla_dequant_scratch(
            w_uk_fp8.device, w_uk_fp8.numel(), slot="uk"
        ).view(heads, 512, 192)
        torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(w_uk_fp8, w_uk_scale, w_bf16)
        q_nope_h = mqa_q[..., :192].transpose(0, 1)
        torch.bmm(q_nope_h, w_bf16.transpose(1, 2), out=out[..., :512].transpose(0, 1))
        out[..., 512:].copy_(mqa_q[..., 192:])
        return out
    torch.ops.hy41_sm121.mla_uk_cat_w8a16_bf16(mqa_q, w_uk_fp8, w_uk_scale, out)
    return out


def try_mla_uv_w8a16_bf16(
    x: torch.Tensor,
    w_uv_fp8: torch.Tensor | None,
    w_uv_scale: torch.Tensor | None,
    out: torch.Tensor,
    *,
    w_uv_bf16: torch.Tensor | None = None,
) -> bool:
    """Zero-spill SM121 W8A16 `attn_out @ W_UV` -> `[M, H, 256]`."""
    if not _ENABLE_MLA_BMM_FP8:
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.shape[2] != 512
        or x.stride(2) != 1
        or (x.stride(0) & 7) != 0
        or (x.stride(1) & 7) != 0
    ):
        return False
    rows, heads, _ = x.shape
    out_3d = out.view(rows, heads, 256) if out.ndim == 2 else out
    if (
        not out_3d.is_cuda
        or out_3d.dtype != torch.bfloat16
        or out_3d.shape != (rows, heads, 256)
        or out_3d.stride(2) != 1
        or (out_3d.stride(0) & 7) != 0
        or (out_3d.stride(1) & 7) != 0
    ):
        return False
    if rows == 0:
        return True
    if w_uv_bf16 is not None:
        if (
            not w_uv_bf16.is_cuda
            or w_uv_bf16.dtype != torch.bfloat16
            or w_uv_bf16.shape != (heads, 256, 512)
            or not w_uv_bf16.is_contiguous()
            or ((x.data_ptr() | w_uv_bf16.data_ptr() | out_3d.data_ptr()) & 15) != 0
        ):
            return False
        torch.bmm(
            x.transpose(0, 1), w_uv_bf16.transpose(1, 2), out=out_3d.transpose(0, 1)
        )
        return True
    if (
        w_uv_fp8 is None
        or w_uv_scale is None
        or not has_sm121_op("mla_uv_w8a16_bf16")
    ):
        return False
    if (
        not w_uv_fp8.is_cuda
        or w_uv_fp8.dtype != torch.float8_e4m3fn
        or w_uv_fp8.shape != (heads, 256, 512)
        or not w_uv_fp8.is_contiguous()
        or not w_uv_scale.is_cuda
        or w_uv_scale.dtype != torch.float32
        or w_uv_scale.shape != (heads, 256)
        or not w_uv_scale.is_contiguous()
    ):
        return False
    if ((x.data_ptr() | w_uv_fp8.data_ptr() | out_3d.data_ptr()) & 15) != 0:
        return False
    if _ENABLE_SPARSE_MLA_BMM_W8A8 and rows >= _SPARSE_MLA_BMM_W8A8_MIN_M:
        if try_mla_uv_w8a8_bf16(x, w_uv_fp8, w_uv_scale, out_3d):
            return True
    if (
        _MLA_BMM_W8A16_MAX_M > 0
        and rows > _MLA_BMM_W8A16_MAX_M
        and not torch.cuda.is_current_stream_capturing()
        and has_sm121_op("dequant_fp8_rowscale_bf16")
    ):
        w_bf16 = _get_mla_dequant_scratch(
            w_uv_fp8.device, w_uv_fp8.numel(), slot="uv"
        ).view(heads, 256, 512)
        torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(w_uv_fp8, w_uv_scale, w_bf16)
        torch.bmm(x.transpose(0, 1), w_bf16.transpose(1, 2), out=out_3d.transpose(0, 1))
        return True
    torch.ops.hy41_sm121.mla_uv_w8a16_bf16(x, w_uv_fp8, w_uv_scale, out_3d)
    return True


def try_linear_w8a16_ue8m0_bf16(
    x_2d: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-spill SM121 W8A16 fast-path for `M <= _W8A16_BLOCK_MAX_M` over DeepGemm UE8M0 weights."""
    if (
        not _ENABLE_W8A16_BLOCK
        or _W8A16_BLOCK_MAX_M <= 0
        or not has_sm121_op("linear_w8a16_ue8m0_bf16")
    ):
        return None
    if (
        not x_2d.is_cuda
        or x_2d.dtype != torch.bfloat16
        or x_2d.ndim != 2
        or x_2d.stride(1) != 1
    ):
        return None
    rows, k_dim = x_2d.shape
    if rows > _W8A16_BLOCK_MAX_M or k_dim < 64 or (k_dim & 63) != 0:
        return None
    if (x_2d.stride(0) & 7) != 0:
        return None
    if (
        not weight_fp8.is_cuda
        or weight_fp8.dtype != torch.float8_e4m3fn
        or weight_fp8.ndim != 2
        or weight_fp8.shape[1] != k_dim
        or not weight_fp8.is_contiguous()
    ):
        return None
    n_dim = int(weight_fp8.shape[0])
    if n_dim < 8 or (n_dim & 7) != 0:
        return None
    packed_cols = ((k_dim + 127) // 128 + 3) // 4
    if (
        not weight_scale_inv.is_cuda
        or weight_scale_inv.dtype != torch.int32
        or weight_scale_inv.ndim != 2
        or weight_scale_inv.shape[0] < n_dim
        or weight_scale_inv.shape[1] < packed_cols
    ):
        return None
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.numel() != n_dim
    ):
        return None
    out: torch.Tensor
    if residual is not None:
        if (
            not residual.is_cuda
            or residual.dtype != torch.bfloat16
            or residual.shape != (rows, n_dim)
            or residual.stride(1) != 1
            or (residual.stride(0) & 7) != 0
            or (residual.data_ptr() & 15) != 0
        ):
            return None
        out = residual
    else:
        out = x_2d.new_empty((rows, n_dim))
    if rows == 0:
        return out
    if ((x_2d.data_ptr() | weight_fp8.data_ptr() | out.data_ptr()) & 15) != 0:
        return None
    torch.ops.hy41_sm121.linear_w8a16_ue8m0_bf16(
        x_2d, weight_fp8, weight_scale_inv, bias, residual, out
    )
    return out


def _get_ptpc_dequant_scratch(device: torch.device, numel: int) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    buf = _PTPC_DEQUANT_BUF_CACHE.get(dev_idx)
    if buf is None or buf.numel() < numel:
        cap = max(numel, 8192 * 3072)
        buf = torch.empty(cap, dtype=torch.bfloat16, device=device)
        _PTPC_DEQUANT_BUF_CACHE[dev_idx] = buf
    return buf[:numel]


def can_unified_ptpc_fp8(n_dim: int, k_dim: int) -> bool:
    return (
        _ENABLE_UNIFIED_PTPC_FP8
        and n_dim >= 8
        and (n_dim & 7) == 0
        and k_dim >= 64
        and (k_dim & 63) == 0
        and has_sm121_op("linear_w8a16_ptpc_bf16")
    )


def _valid_ptpc_w_row(w: Any, k_dim: int) -> bool:
    return (
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.dtype == torch.float8_e4m3fn
        and w.ndim == 2
        and int(w.shape[1]) == k_dim
        and int(w.stride(1)) == 1
        and int(w.stride(0)) >= k_dim
        and (int(w.stride(0)) & 15) == 0
        and (int(w.data_ptr()) & 15) == 0
    )


def try_linear_w8a16_ptpc_f32(
    x: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    max_m: int | None = None,
) -> torch.Tensor | None:
    """Direct FP32-epilogue SM121 PTPC W8A16 GEMM (`[M, K] BF16 x [N, K]^T FP8 -> [M, N] FP32`)."""
    if (
        not _ENABLE_UNIFIED_PTPC_FP8
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not has_sm121_op("linear_w8a16_ptpc_f32")
    ):
        return None
    k_dim = int(x.shape[-1])
    if k_dim < 64 or (k_dim & 63) != 0:
        return None
    x_2d = x.reshape(-1, k_dim)
    rows = int(x_2d.shape[0])
    eff_max_m = _TARGET_LM_HEAD_W8A16_MAX_M if max_m is None else int(max_m)
    if eff_max_m > 0 and rows > eff_max_m:
        return None
    if not _valid_ptpc_w_row(weight_fp8, k_dim) or not isinstance(
        weight_scale, torch.Tensor
    ):
        return None
    n_dim = int(weight_fp8.shape[0])
    if (
        n_dim < 8
        or (n_dim & 7) != 0
        or not weight_scale.is_cuda
        or weight_scale.dtype != torch.float32
        or weight_scale.numel() != n_dim
        or not weight_scale.is_contiguous()
    ):
        return None
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.numel() != n_dim
    ):
        return None
    if rows > 0 and (
        x_2d.stride(1) != 1
        or (x_2d.stride(0) & 7) != 0
        or (x_2d.data_ptr() & 15) != 0
    ):
        x_2d = x_2d.contiguous()
    out = torch.empty((rows, n_dim), dtype=torch.float32, device=x.device)
    if rows == 0:
        return out.view(*x.shape[:-1], n_dim)
    if ((x_2d.data_ptr() | weight_fp8.data_ptr() | out.data_ptr()) & 15) != 0:
        return None
    torch.ops.hy41_sm121.linear_w8a16_ptpc_f32(
        x_2d, weight_fp8, weight_scale.view(-1), bias, out
    )
    return out.view(*x.shape[:-1], n_dim)


class _Hy41TargetLmHeadPtpcFp8Method:
    """Opt-in Track B (`SPARK_HY41_TARGET_LM_HEAD_FP8=1`) direct-FP32 PTPC W8A16 `lm_head` method."""

    def __init__(self, orig_method: Any) -> None:
        self._orig_method = orig_method

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig_method, name)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_row = getattr(layer, "_hy41_w_row", None)
        ws_row = getattr(layer, "_hy41_ws_row", None)
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        bias_bf16 = (
            bias.to(torch.bfloat16).contiguous()
            if (bias is not None and bias.dtype != torch.bfloat16)
            else bias
        )
        out_f32 = try_linear_w8a16_ptpc_f32(
            x_bf16, w_row, ws_row, bias=bias_bf16
        )
        if out_f32 is not None:
            return out_f32
        assert isinstance(w_row, torch.Tensor) and isinstance(ws_row, torch.Tensor)
        n_dim, k_dim = int(w_row.shape[0]), int(w_row.shape[1])
        if has_sm121_op("dequant_fp8_rowscale_bf16"):
            w_deq = _get_ptpc_dequant_scratch(x_bf16.device, n_dim * k_dim).view(
                n_dim, k_dim
            )
            torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(
                w_row, ws_row.view(-1), w_deq
            )
        else:
            w_deq = (w_row.float() * ws_row.view(-1, 1)).to(torch.bfloat16)
        return torch.nn.functional.linear(x_bf16, w_deq, bias_bf16).float()


def maybe_quantize_target_lm_head_fp8(model: torch.nn.Module) -> bool:
    """Opt-in Track B (`SPARK_HY41_TARGET_LM_HEAD_FP8=1`): convert target `lm_head` `[60416, 3072]`
    BF16 -> per-row FP8 + FP32 scale AFTER DFly head sharing and BEFORE 256-MiB slab compaction."""
    if (
        not _ENABLE_TARGET_LM_HEAD_FP8
        or not _ENABLE_UNIFIED_PTPC_FP8
        or model is None
        or not has_sm121_op("linear_w8a16_ptpc_f32")
    ):
        return False
    lm = (
        model.get_language_model()
        if hasattr(model, "get_language_model")
        else model
    )
    head = getattr(lm, "lm_head", None)
    w_param = getattr(head, "weight", None)
    if (
        head is None
        or getattr(head, "_hy41_unified_ptpc", False)
        or not isinstance(w_param, torch.Tensor)
        or not w_param.is_cuda
        or w_param.dtype != torch.bfloat16
        or w_param.ndim != 2
    ):
        return False
    n_dim, k_dim = int(w_param.shape[0]), int(w_param.shape[1])
    if n_dim < 8 or (n_dim & 7) != 0 or k_dim < 64 or (k_dim & 63) != 0:
        return False
    embed = getattr(getattr(lm, "model", None), "embed_tokens", None)
    embed_w = getattr(embed, "weight", None)
    if isinstance(embed_w, torch.Tensor) and embed_w.data_ptr() == w_param.data_ptr():
        return False

    import logging

    dev = w_param.device
    f8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    w_fp8 = torch.empty((n_dim, k_dim), dtype=torch.float8_e4m3fn, device=dev)
    ws_1d = torch.empty((n_dim,), dtype=torch.float32, device=dev)
    chunk_n = 4096
    with torch.no_grad():
        for r0 in range(0, n_dim, chunk_n):
            r1 = min(r0 + chunk_n, n_dim)
            wf = w_param[r0:r1].float()
            sc = (wf.abs().amax(dim=-1) / f8_max).clamp(min=1e-12)
            ws_1d[r0:r1].copy_(sc)
            w_fp8[r0:r1].copy_(
                (wf / sc.unsqueeze(-1)).clamp(-f8_max, f8_max).to(torch.float8_e4m3fn)
            )
        ws_row = ws_1d.reshape(1, n_dim).contiguous()
        head.weight = torch.nn.Parameter(w_fp8.t(), requires_grad=False)
        head._hy41_unified_ptpc = True
        head._hy41_skip_prefill_w8a8 = True
        head._hy41_w_row = w_fp8
        head._hy41_ws_row = ws_row
        head.quant_method = _Hy41TargetLmHeadPtpcFp8Method(
            getattr(head, "quant_method", None)
        )
        lp = getattr(lm, "logits_processor", None)
        if lp is not None and getattr(lp, "head_dtype", None) == torch.float32:
            # _Hy41TargetLmHeadPtpcFp8Method.apply returns float32 directly from linear_w8a16_ptpc_f32
            lp.head_dtype = None
    logging.getLogger(__name__).info(
        "HY41 Track B target lm_head quantized to per-channel FP8 -> FP32 PTPC "
        "([%d, %d], -%.1f MiB/rank BF16 weight freed prior to slab compaction).",
        n_dim,
        k_dim,
        (n_dim * k_dim) / 1048576.0,
    )
    return True


def maybe_quantize_indexer_onload_fp8(
    model: torch.nn.Module,
    vllm_config: Any = None,
) -> int:
    """W18.3-P3 (`SPARK_HY41_INDEXER_PROJ_FP8=1`): quantize `FlashCompressedIndexer`
    `query_projection` and `token_key_projection` across the 12 Sparse MLA layers to
    unified PTPC FP8 prior to 256-MiB slab compaction, keeping sensitivity-critical
    `head_weight_projection` and `key_projection` in BF16."""
    if (
        not _ENABLE_INDEXER_PROJ_FP8
        or not _ENABLE_UNIFIED_PTPC_FP8
        or model is None
        or getattr(model, "_hy41_indexer_fp8_done", False)
    ):
        return 0

    from contextlib import nullcontext
    import logging

    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PtpcOnlineLinearMethod,
    )

    eff_vcfg = vllm_config
    if eff_vcfg is None:
        eff_vcfg = getattr(model, "_vllm_config", None)
    if eff_vcfg is None and hasattr(model, "get_language_model"):
        eff_vcfg = getattr(model.get_language_model(), "_vllm_config", None)

    ctx_mgr: Any = nullcontext()
    if eff_vcfg is not None:
        try:
            from vllm.config import set_current_vllm_config

            ctx_mgr = set_current_vllm_config(eff_vcfg)
        except Exception:
            ctx_mgr = nullcontext()

    converted = 0
    saved_bytes = 0
    seen_mods: set[int] = set()
    with ctx_mgr, torch.no_grad():
        for sub in model.modules():
            if sub.__class__.__name__ != "FlashCompressedIndexer":
                continue
            for attr_name in ("query_projection", "token_key_projection"):
                mod = getattr(sub, attr_name, None)
                if (
                    mod is None
                    or id(mod) in seen_mods
                    or not isinstance(mod, LinearBase)
                    or getattr(mod, "_hy41_unified_ptpc", False)
                    or not isinstance(
                        getattr(mod, "quant_method", None), UnquantizedLinearMethod
                    )
                ):
                    continue
                w = getattr(mod, "weight", None)
                if (
                    not isinstance(w, torch.Tensor)
                    or not w.is_cuda
                    or w.dtype != torch.bfloat16
                    or w.ndim != 2
                    or int(w.shape[0]) < 64
                    or (int(w.shape[0]) & 63) != 0
                    or int(w.shape[1]) < 64
                    or (int(w.shape[1]) & 63) != 0
                ):
                    continue
                seen_mods.add(id(mod))
                before_bytes = int(w.numel()) * int(w.element_size())
                orig_shape = (int(w.shape[0]), int(w.shape[1]))
                method = Fp8PtpcOnlineLinearMethod()
                # GPUModelRunner.load_model() runs after set_default_torch_dtype(bf16) exits,
                # so OnlineLinearBase.__init__ sees torch.get_default_dtype() == float32.
                # Pin both input_dtype and out_dtype to the module's BF16 weight dtype.
                method.input_dtype = w.dtype
                method.out_dtype = w.dtype
                method.fp8_linear = init_fp8_linear_kernel(
                    activation_quant_key=method.activation_quant_key,
                    weight_quant_key=method.weight_quant_key,
                    weight_shape=w.shape,
                    input_dtype=method.input_dtype,
                    out_dtype=method.out_dtype,
                    module_name=method.__class__.__name__,
                )
                if getattr(method.fp8_linear, "backend", None) != "humming":
                    continue
                sentinel_attr = object()
                prev_attrs = {
                    aname: getattr(mod, aname, sentinel_attr)
                    for aname in (
                        "weight",
                        "weight_scale",
                        "input_scale",
                        "processed_weight_dims",
                        "_hy41_unified_ptpc",
                        "_hy41_w_row",
                        "_hy41_ws_row",
                        "_hy41_w_col",
                        "_already_called_process_weights_after_loading",
                        "logical_widths",
                        "input_size_per_partition",
                        "output_size_per_partition",
                        "orig_dtype",
                        "weight_block_size",
                        "quant_config",
                        "quant_method",
                    )
                }
                try:
                    mod.logical_widths = list(
                        getattr(mod, "output_sizes", None) or [int(w.shape[0])]
                    )
                    mod.input_size_per_partition = int(w.shape[1])
                    mod.output_size_per_partition = int(w.shape[0])
                    mod.orig_dtype = w.dtype
                    mod.weight_block_size = None
                    if not hasattr(mod, "quant_config"):
                        mod.quant_config = None
                    mod.quant_method = method
                    method.process_weights_after_loading(mod)
                    w_row_new = getattr(mod, "_hy41_w_row", None)
                    ws_new = getattr(mod, "_hy41_ws_row", None)
                    w_col_new = getattr(mod, "_hy41_w_col", None)
                    if (
                        not getattr(mod, "_hy41_unified_ptpc", False)
                        or not isinstance(w_row_new, torch.Tensor)
                        or not isinstance(ws_new, torch.Tensor)
                        or not isinstance(w_col_new, torch.Tensor)
                        or (int(w_row_new.shape[0]), int(w_row_new.shape[1])) != orig_shape
                        or int(ws_new.numel()) != orig_shape[0]
                    ):
                        raise RuntimeError(
                            "indexer PTPC FP8 conversion validation failed"
                        )
                except Exception:
                    for aname, aval in prev_attrs.items():
                        if aval is sentinel_attr:
                            if hasattr(mod, aname):
                                delattr(mod, aname)
                        else:
                            setattr(mod, aname, aval)
                    raise
                after_bytes = int(mod.weight.numel()) * int(mod.weight.element_size())
                saved_bytes += max(0, before_bytes - after_bytes)
                converted += 1

    model._hy41_indexer_fp8_done = True
    if converted > 0:
        logging.getLogger(__name__).info(
            "HY41 W18.3-P3 FlashCompressedIndexer on-load PTPC FP8 quantized %d "
            "projections (query_projection + token_key_projection; freed %.1f MiB/rank "
            "prior to slab compaction; head_weight_projection & key_projection pinned BF16).",
            converted,
            saved_bytes / (1024.0 * 1024.0),
        )
    return converted


def try_linear_w8a16_ptpc_pair_bf16(
    x: torch.Tensor,
    mod1: Any,
    mod2: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-launch CTA-partitioned W8A16 decode dual projection (`0-ULP` bit-exact)."""
    if (
        not _ENABLE_UNIFIED_PTPC_FP8
        or not _ENABLE_PTPC_DECODE_PAIR
        or mod1 is None
        or mod2 is None
        or not getattr(mod1, "_hy41_unified_ptpc", False)
        or not getattr(mod2, "_hy41_unified_ptpc", False)
        or getattr(mod1, "bias", None) is not None
        or getattr(mod2, "bias", None) is not None
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not has_sm121_op("linear_w8a16_ptpc_pair_bf16")
    ):
        return None
    k_dim = int(x.shape[-1])
    if k_dim < 64 or (k_dim & 63) != 0:
        return None
    x_2d = x.reshape(-1, k_dim)
    rows = int(x_2d.shape[0])
    if _W8A16_PTPC_DEQUANT_MIN_M > 0 and rows > _W8A16_PTPC_DEQUANT_MIN_M:
        return None
    w1 = getattr(mod1, "_hy41_w_row", None)
    ws1 = getattr(mod1, "_hy41_ws_row", None)
    w2 = getattr(mod2, "_hy41_w_row", None)
    ws2 = getattr(mod2, "_hy41_ws_row", None)
    if (
        not _valid_ptpc_w_row(w1, k_dim)
        or not _valid_ptpc_w_row(w2, k_dim)
        or not isinstance(ws1, torch.Tensor)
        or not isinstance(ws2, torch.Tensor)
    ):
        return None
    n1 = int(w1.shape[0])
    n2 = int(w2.shape[0])
    if n1 < 64 or (n1 & 63) != 0 or n2 < 64 or (n2 & 63) != 0:
        return None
    if (
        ws1.dtype != torch.float32
        or ws2.dtype != torch.float32
        or ws1.numel() != n1
        or ws2.numel() != n2
        or not ws1.is_contiguous()
        or not ws2.is_contiguous()
    ):
        return None
    if rows > 0 and (
        x_2d.stride(1) != 1
        or (x_2d.stride(0) & 7) != 0
        or (x_2d.data_ptr() & 15) != 0
    ):
        x_2d = x_2d.contiguous()
    out1 = torch.empty((rows, n1), dtype=torch.bfloat16, device=x.device)
    out2 = torch.empty((rows, n2), dtype=torch.bfloat16, device=x.device)
    if rows == 0:
        return out1.view(*x.shape[:-1], n1), out2.view(*x.shape[:-1], n2)
    if (
        (
            x_2d.data_ptr()
            | w1.data_ptr()
            | w2.data_ptr()
            | out1.data_ptr()
            | out2.data_ptr()
        )
        & 15
    ) != 0:
        return None
    torch.ops.hy41_sm121.linear_w8a16_ptpc_pair_bf16(x_2d, w1, ws1, out1, w2, ws2, out2)
    return out1.view(*x.shape[:-1], n1), out2.view(*x.shape[:-1], n2)


def try_fused_gate_mul_w8a16_o_proj_bf16(
    x: torch.Tensor,
    gate: torch.Tensor,
    o_proj_mod: Any,
) -> torch.Tensor | None:
    """Fuse `x * sigmoid(gate)` directly into 4-stage W8A16 `o_proj` decode (`0-ULP`)."""
    if (
        not _ENABLE_UNIFIED_PTPC_FP8
        or not _ENABLE_PTPC_GATED_O_PROJ
        or not _ENABLE_GATE_MUL
        or o_proj_mod is None
        or not getattr(o_proj_mod, "_hy41_unified_ptpc", False)
        or not isinstance(x, torch.Tensor)
        or not isinstance(gate, torch.Tensor)
        or not x.is_cuda
        or not gate.is_cuda
        or x.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or x.shape != gate.shape
        or not has_sm121_op("linear_w8a16_ptpc_gated_bf16")
    ):
        return None
    k_dim = int(x.shape[-1])
    if k_dim < 64 or (k_dim & 63) != 0:
        return None
    x_2d = x.reshape(-1, k_dim)
    g_2d = gate.reshape(-1, k_dim)
    rows = int(x_2d.shape[0])
    if _W8A16_PTPC_DEQUANT_MIN_M > 0 and rows > _W8A16_PTPC_DEQUANT_MIN_M:
        return None
    w_row = getattr(o_proj_mod, "_hy41_w_row", None)
    ws_row = getattr(o_proj_mod, "_hy41_ws_row", None)
    if not _valid_ptpc_w_row(w_row, k_dim) or not isinstance(
        ws_row, torch.Tensor
    ):
        return None
    n_dim = int(w_row.shape[0])
    if (
        n_dim < 8
        or (n_dim & 7) != 0
        or ws_row.dtype != torch.float32
        or ws_row.numel() != n_dim
        or not ws_row.is_contiguous()
    ):
        return None
    bias = (
        o_proj_mod.bias
        if getattr(o_proj_mod, "bias", None) is not None
        and not getattr(o_proj_mod, "skip_bias_add", False)
        else None
    )
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.numel() != n_dim
    ):
        return None
    if rows > 0:
        if (
            x_2d.stride(1) != 1
            or (x_2d.stride(0) & 7) != 0
            or (x_2d.data_ptr() & 15) != 0
        ):
            x_2d = x_2d.contiguous()
        if (
            g_2d.stride(1) != 1
            or (g_2d.stride(0) & 7) != 0
            or (g_2d.data_ptr() & 15) != 0
        ):
            g_2d = g_2d.contiguous()
    out_2d = torch.empty((rows, n_dim), dtype=torch.bfloat16, device=x.device)
    if rows == 0:
        return out_2d.view(*x.shape[:-1], n_dim)
    if (
        (x_2d.data_ptr() | g_2d.data_ptr() | w_row.data_ptr() | out_2d.data_ptr()) & 15
    ) != 0:
        return None
    torch.ops.hy41_sm121.linear_w8a16_ptpc_gated_bf16(
        x_2d, g_2d, w_row, ws_row, bias, None, out_2d
    )
    return out_2d.view(*x.shape[:-1], n_dim)


def try_linear_w8a16_ptpc_bf16(
    x: torch.Tensor,
    w_row: torch.Tensor | None,
    ws_row: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-spill SM121 unified unswizzled PTPC FP8 W8A16 (`BM=16 BN=32/64` decode & 1x dequant+cuBLAS prefill)."""
    if (
        w_row is None
        or ws_row is None
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not has_sm121_op("linear_w8a16_ptpc_bf16")
    ):
        return None
    k_dim = int(x.shape[-1])
    if k_dim < 64 or (k_dim & 63) != 0:
        return None
    if not _valid_ptpc_w_row(w_row, k_dim):
        return None
    n_dim = int(w_row.shape[0])
    if n_dim < 8 or (n_dim & 7) != 0:
        return None
    if (
        not ws_row.is_cuda
        or ws_row.dtype != torch.float32
        or ws_row.numel() != n_dim
        or not ws_row.is_contiguous()
    ):
        return None
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.numel() != n_dim
    ):
        return None

    x_2d = x.reshape(-1, k_dim)
    rows = int(x_2d.shape[0])

    # Large-M W8A16 prefill fast-path (when W8A8=0): dequantize weight ONCE into
    # reusable BF16 scratch and run native SM121 cuBLASLt BF16 Tensor-Core GEMM / addmm_.
    if (
        _W8A16_PTPC_DEQUANT_MIN_M > 0
        and rows > _W8A16_PTPC_DEQUANT_MIN_M
        and not torch.cuda.is_current_stream_capturing()
        and has_sm121_op("dequant_fp8_rowscale_bf16")
    ):
        w_bf16 = _get_ptpc_dequant_scratch(w_row.device, n_dim * k_dim).view(
            n_dim, k_dim
        )
        torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(w_row, ws_row, w_bf16)
        if residual is not None:
            if (
                not residual.is_cuda
                or residual.dtype != torch.bfloat16
                or residual.numel() != rows * n_dim
            ):
                return None
            res_2d_mm = residual.reshape(rows, n_dim)
            if not res_2d_mm.is_contiguous():
                return None
            res_2d_mm.addmm_(x_2d, w_bf16.t())
            if bias is not None:
                res_2d_mm.add_(bias)
            return residual
        return torch.nn.functional.linear(x_2d, w_bf16, bias).view(
            *x.shape[:-1], n_dim
        )

    if rows > 0 and (
        x_2d.stride(1) != 1
        or (x_2d.stride(0) & 7) != 0
        or (x_2d.data_ptr() & 15) != 0
    ):
        x_2d = x_2d.contiguous()

    res_2d: torch.Tensor | None = None
    out_2d: torch.Tensor
    if residual is not None:
        if (
            not residual.is_cuda
            or residual.dtype != torch.bfloat16
            or residual.numel() != rows * n_dim
        ):
            return None
        res_view = residual.reshape(rows, n_dim)
        if (
            res_view.stride(1) != 1
            or (res_view.stride(0) & 7) != 0
            or (res_view.data_ptr() & 15) != 0
        ):
            return None
        res_2d = res_view
        out_2d = res_view
    else:
        out_2d = x_2d.new_empty((rows, n_dim))
        if rows > 0 and (out_2d.data_ptr() & 15) != 0:
            return None

    if rows > 0:
        torch.ops.hy41_sm121.linear_w8a16_ptpc_bf16(
            x_2d, w_row, ws_row, bias, res_2d, out_2d
        )
    if residual is not None:
        return residual
    return out_2d.view(*x.shape[:-1], n_dim)


def try_fused_mrope_norm_hy41_bf16(
    rope_pos: torch.Tensor,
    cos_sin: torch.Tensor,
    q_c: torch.Tensor,
    kv_lora: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_eps: float,
    kv_norm_w: torch.Tensor,
    kv_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Single-launch SM121 `q_c [M, 1024|1536]` RMSNorm + `kv_c [M, 512]` RMSNorm + `k_pe [M, 64]` RoPE."""
    if not _ENABLE_MROPE_NORM or not has_sm121_op("fused_mrope_norm_hy41_bf16"):
        return None
    if (
        not q_c.is_cuda
        or not kv_lora.is_cuda
        or q_c.dtype != torch.bfloat16
        or kv_lora.dtype != torch.bfloat16
        or q_c.ndim != 2
        or kv_lora.ndim != 2
        or int(q_c.shape[1]) not in (1024, 1536)
        or kv_lora.shape[1] != 576
        or q_c.shape[0] != kv_lora.shape[0]
        or q_c.stride(1) != 1
        or kv_lora.stride(1) != 1
    ):
        return None
    rows = int(q_c.shape[0])
    q_dim = int(q_c.shape[1])
    if (
        not q_norm_w.is_cuda
        or not kv_norm_w.is_cuda
        or q_norm_w.dtype != torch.bfloat16
        or kv_norm_w.dtype != torch.bfloat16
        or not q_norm_w.is_contiguous()
        or not kv_norm_w.is_contiguous()
        or q_norm_w.numel() != q_dim
        or kv_norm_w.numel() != 512
    ):
        return None
    if (
        not rope_pos.is_cuda
        or rope_pos.ndim != 1
        or not rope_pos.is_contiguous()
        or rope_pos.shape[0] < rows
        or rope_pos.dtype not in (torch.int64, torch.int32)
    ):
        return None
    if (
        not cos_sin.is_cuda
        or cos_sin.ndim != 2
        or cos_sin.shape[0] <= 0
        or cos_sin.shape[1] != 64
        or cos_sin.stride(1) != 1
        or cos_sin.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    q_out = torch.empty((rows, q_dim), dtype=torch.bfloat16, device=q_c.device)
    kv_out = torch.empty((rows, 512), dtype=torch.bfloat16, device=q_c.device)
    k_pe_out = torch.empty((rows, 1, 64), dtype=torch.bfloat16, device=q_c.device)
    if rows > 0:
        torch.ops.hy41_sm121.fused_mrope_norm_hy41_bf16(
            q_c,
            kv_lora,
            q_norm_w,
            kv_norm_w,
            rope_pos,
            cos_sin,
            float(q_eps),
            float(kv_eps),
            q_out,
            kv_out,
            k_pe_out,
        )
    return q_out, kv_out, k_pe_out


def try_fused_mrope_norm_packed_kv_hy41_bf16(
    rope_pos: torch.Tensor,
    cos_sin: torch.Tensor,
    q_c: torch.Tensor,
    kv_lora: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_eps: float,
    kv_norm_w: torch.Tensor,
    kv_eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-launch SM121 `q_c_norm [M, 1024|1536]` + contiguous `kv_pack [M, 576]` (`kv_c_norm | k_pe`)."""
    if not _ENABLE_MROPE_NORM or not has_sm121_op("fused_mrope_norm_hy41_bf16"):
        return None
    if (
        not q_c.is_cuda
        or not kv_lora.is_cuda
        or q_c.dtype != torch.bfloat16
        or kv_lora.dtype != torch.bfloat16
        or q_c.ndim != 2
        or kv_lora.ndim != 2
        or int(q_c.shape[1]) not in (1024, 1536)
        or kv_lora.shape[1] != 576
        or q_c.shape[0] != kv_lora.shape[0]
        or q_c.stride(1) != 1
        or kv_lora.stride(1) != 1
    ):
        return None
    rows = int(q_c.shape[0])
    q_dim = int(q_c.shape[1])
    if (
        not q_norm_w.is_cuda
        or not kv_norm_w.is_cuda
        or q_norm_w.dtype != torch.bfloat16
        or kv_norm_w.dtype != torch.bfloat16
        or not q_norm_w.is_contiguous()
        or not kv_norm_w.is_contiguous()
        or q_norm_w.numel() != q_dim
        or kv_norm_w.numel() != 512
        or not rope_pos.is_cuda
        or rope_pos.ndim != 1
        or not rope_pos.is_contiguous()
        or rope_pos.shape[0] < rows
        or rope_pos.dtype not in (torch.int64, torch.int32)
        or not cos_sin.is_cuda
        or cos_sin.ndim != 2
        or cos_sin.shape[0] <= 0
        or cos_sin.shape[1] != 64
        or cos_sin.stride(1) != 1
        or cos_sin.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    q_out = torch.empty((rows, q_dim), dtype=torch.bfloat16, device=q_c.device)
    kv_pack = torch.empty((rows, 576), dtype=torch.bfloat16, device=q_c.device)
    if rows > 0:
        torch.ops.hy41_sm121.fused_mrope_norm_hy41_bf16(
            q_c,
            kv_lora,
            q_norm_w,
            kv_norm_w,
            rope_pos,
            cos_sin,
            float(q_eps),
            float(kv_eps),
            q_out,
            kv_pack[:, :512],
            kv_pack[:, 512:].unsqueeze(1),
        )
    return q_out, kv_pack


def try_rope_into_hy41_bf16(
    rope_pos: torch.Tensor,
    src: torch.Tensor,
    cos_sin: torch.Tensor,
    dst: torch.Tensor,
) -> bool:
    """Zero-spill SM121 vectorized interleaved RoPE `[M, H, 64]` replacing Triton `_rope_into`."""
    if not _ENABLE_MROPE_NORM or not has_sm121_op("rope_into_hy41_bf16"):
        return False
    if (
        not src.is_cuda
        or not dst.is_cuda
        or src.dtype != torch.bfloat16
        or dst.dtype != torch.bfloat16
        or src.ndim != 3
        or dst.shape != src.shape
        or src.shape[2] != 64
        or src.stride(2) != 1
        or dst.stride(2) != 1
    ):
        return False
    rows, heads, _ = src.shape
    if heads <= 0:
        return False
    if rows == 0:
        return True
    if (
        not rope_pos.is_cuda
        or rope_pos.ndim != 1
        or not rope_pos.is_contiguous()
        or rope_pos.shape[0] < rows
        or rope_pos.dtype not in (torch.int64, torch.int32)
    ):
        return False
    if (
        not cos_sin.is_cuda
        or cos_sin.ndim != 2
        or cos_sin.shape[0] <= 0
        or cos_sin.shape[1] != 64
        or cos_sin.stride(1) != 1
        or cos_sin.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    torch.ops.hy41_sm121.rope_into_hy41_bf16(rope_pos, src, cos_sin, dst)
    return True


def try_moe_mul_sum_top16_k1536_bf16(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    outputs: torch.Tensor,
    topk_ids: torch.Tensor | None = None,
) -> bool:
    """Zero-spill SM121 48-SM vectorized `[M, 16, 1536] -> [M, 1536]` MoE weighted reduction."""
    if not _ENABLE_MOE_MUL_SUM or not has_sm121_op("moe_mul_sum_top16_k1536_bf16"):
        return False
    if (
        not inputs.is_cuda
        or not topk_weights.is_cuda
        or not outputs.is_cuda
        or inputs.dtype != torch.bfloat16
        or topk_weights.dtype != torch.float32
        or outputs.dtype != torch.bfloat16
        or inputs.ndim != 3
        or inputs.shape[1] != 16
        or inputs.shape[2] != 1536
        or not inputs.is_contiguous()
        or not topk_weights.is_contiguous()
        or not outputs.is_contiguous()
    ):
        return False
    rows = int(inputs.shape[0])
    if _MOE_MUL_SUM_MAX_M > 0 and rows > _MOE_MUL_SUM_MAX_M:
        return False
    if topk_weights.shape != (rows, 16) or outputs.shape != (rows, 1536):
        return False
    if topk_ids is not None and (
        not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.shape != (rows, 16)
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if rows == 0:
        return True
    if ((inputs.data_ptr() | outputs.data_ptr()) & 15) != 0:
        return False
    torch.ops.hy41_sm121.moe_mul_sum_top16_k1536_bf16(
        inputs, topk_weights, topk_ids, outputs
    )
    return True


# ---------------------------------------------------------------------------
# Wave 7: Prefill Ceiling Dispatchers (Dense W8A8, SWA Sink MHA, RoCE M/2 SP)
# ---------------------------------------------------------------------------


def can_prefill_w8a8(rows: int) -> bool:
    return (
        _ENABLE_PREFILL_DENSE_W8A8
        and rows >= _PREFILL_W8A8_MIN_M
        and not torch.cuda.is_current_stream_capturing()
        and has_sm121_op("per_token_fp8_quant_bf16")
    )


def quantize_swiglu_per_token_fp8_bf16(
    gate_up: torch.Tensor,
    act_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """0-ULP fused SwiGLU (unclamped SiluAndMul or clamped SwiGLU) + per-token FP8 quantization."""
    if (
        _ENABLE_SWIGLU_FP8_FUSED
        and isinstance(gate_up, torch.Tensor)
        and gate_up.is_cuda
        and gate_up.dtype == torch.bfloat16
        and gate_up.ndim == 2
        and gate_up.stride(1) == 1
        and int(gate_up.shape[1]) >= 16
        and (int(gate_up.shape[1]) & 15) == 0
        and has_sm121_op("clamped_swiglu_fp8_quant_bf16")
    ):
        cls_name = act_fn.__class__.__name__ if act_fn is not None else ""
        raw_lim = (
            getattr(act_fn, "clamp_limit", None)
            if getattr(act_fn, "clamp_limit", None) is not None
            else getattr(act_fn, "limit", None)
        )
        can_fuse = False
        lim_val = 0.0
        if cls_name == "SiluAndMul" and raw_lim is None:
            can_fuse = True
            lim_val = 0.0
        elif cls_name in ("ClampedSiluAndMul", "SiluAndMul") and raw_lim is not None:
            can_fuse = True
            lim_val = float(raw_lim)
        if can_fuse:
            rows = int(gate_up.shape[0])
            inter = int(gate_up.shape[1]) // 2
            aq = torch.empty(
                (rows, inter), dtype=torch.float8_e4m3fn, device=gate_up.device
            )
            as_ = torch.empty((rows, 1), dtype=torch.float32, device=gate_up.device)
            if rows == 0 or (aq.data_ptr() & 7) == 0:
                if rows > 0:
                    torch.ops.hy41_sm121.clamped_swiglu_fp8_quant_bf16(
                        gate_up, aq, as_, lim_val
                    )
                return aq, as_
    act_bf16 = act_fn(gate_up if gate_up.is_contiguous() else gate_up.contiguous())
    return quantize_per_token_fp8_bf16(act_bf16)


def _extract_h3072_rmsnorm_params(
    norm_mod: Any,
) -> tuple[torch.Tensor | None, float, bool]:
    if norm_mod is None:
        return None, 1e-6, True
    if (
        norm_mod.__class__.__name__ == "RMSNorm"
        and getattr(norm_mod, "has_weight", True)
        and getattr(norm_mod, "variance_size_override", None) is None
    ):
        nw = getattr(norm_mod, "weight", None)
        if (
            isinstance(nw, torch.Tensor)
            and nw.is_cuda
            and nw.is_contiguous()
            and nw.dtype == torch.bfloat16
            and nw.numel() == 3072
            and (nw.data_ptr() & 15) == 0
        ):
            return nw, float(getattr(norm_mod, "variance_epsilon", 1e-6)), True
    return None, 1e-6, False


def quantize_per_token_fp8_bf16(
    x_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not _ENABLE_PREFILL_DENSE_W8A8
        or not has_sm121_op("per_token_fp8_quant_bf16")
        or not x_2d.is_cuda
        or x_2d.dtype != torch.bfloat16
        or x_2d.ndim != 2
        or x_2d.stride(1) != 1
    ):
        return None
    rows, k_dim = x_2d.shape
    if rows < _PREFILL_W8A8_MIN_M or k_dim < 16 or (k_dim & 15) != 0:
        return None
    xq = torch.empty((rows, k_dim), dtype=torch.float8_e4m3fn, device=x_2d.device)
    xs = torch.empty((rows, 1), dtype=torch.float32, device=x_2d.device)
    torch.ops.hy41_sm121.per_token_fp8_quant_bf16(x_2d, xq, xs)
    return xq, xs


def _get_w8a8_res_scratch(device: torch.device, numel: int) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    buf = _W8A8_RES_BUF_CACHE.get(dev_idx)
    if buf is None or buf.numel() < numel or buf.device != device:
        cap = max(numel, _PREFILL_W8A8_SUBCHUNK_M * 3072)
        buf = torch.empty(cap, dtype=torch.bfloat16, device=device)
        _W8A8_RES_BUF_CACHE[dev_idx] = buf
    return buf[:numel]


def _get_w8a8_wpack_scratch(device: torch.device, numel: int) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    buf = _W8A8_WPACK_BUF_CACHE.get(dev_idx)
    if buf is None or buf.numel() < numel or buf.device != device:
        buf = torch.empty(numel, dtype=torch.float8_e4m3fn, device=device)
        _W8A8_WPACK_BUF_CACHE[dev_idx] = buf
    return buf[:numel]


def _run_rowwise_w8a8_gemm_bf16(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w_col: torch.Tensor,
    ws_row: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    rows = int(xq.shape[0])
    k_dim = int(xq.shape[1])
    n_dim = int(w_col.shape[1])
    mc = _PREFILL_W8A8_SUBCHUNK_M
    if residual is not None:
        if rows == 0:
            return residual
        res_2d: torch.Tensor | None = None
        if residual.ndim == 2 and residual.shape == (rows, n_dim):
            res_2d = residual
        elif residual.is_contiguous() and residual.numel() == rows * n_dim:
            res_2d = residual.view(rows, n_dim)
        w_row = w_col.t()
        dev = xq.device
        if (
            res_2d is not None
            and _ENABLE_W8A8_FUSED_RESIDUAL
            and k_dim >= 64
            and (k_dim & 63) == 0
            and n_dim >= 16
            and (n_dim & 15) == 0
            and xq.is_cuda
            and xq.dtype == torch.float8_e4m3fn
            and int(xq.stride(1)) == 1
            and int(xq.stride(0)) >= 0
            and (rows == 1 or int(xq.stride(0)) >= k_dim)
            and (int(xq.stride(0)) & 15) == 0
            and (int(xq.data_ptr()) & 15) == 0
            and xs.is_cuda
            and xs.device == dev
            and xs.dtype == torch.float32
            and xs.is_contiguous()
            and int(xs.numel()) == rows
            and (int(xs.data_ptr()) & 3) == 0
            and w_row.is_cuda
            and w_row.device == dev
            and w_row.dtype == torch.float8_e4m3fn
            and int(w_row.stride(1)) == 1
            and int(w_row.stride(0)) >= k_dim
            and (int(w_row.stride(0)) & 15) == 0
            and (int(w_row.data_ptr()) & 15) == 0
            and ws_row.is_cuda
            and ws_row.device == dev
            and ws_row.dtype == torch.float32
            and ws_row.is_contiguous()
            and int(ws_row.numel()) == n_dim
            and (int(ws_row.data_ptr()) & 3) == 0
            and res_2d.is_cuda
            and res_2d.device == dev
            and res_2d.dtype == torch.bfloat16
            and int(res_2d.stride(1)) == 1
            and int(res_2d.stride(0)) >= 0
            and (rows == 1 or int(res_2d.stride(0)) >= n_dim)
            and (int(res_2d.stride(0)) & 7) == 0
            and (int(res_2d.data_ptr()) & 15) == 0
            and (
                bias is None
                or (
                    bias.is_cuda
                    and bias.device == dev
                    and bias.dtype == torch.bfloat16
                    and bias.is_contiguous()
                    and int(bias.numel()) == n_dim
                    and (int(bias.data_ptr()) & 1) == 0
                )
            )
            and _has_live_sm121_op("linear_w8a8_ptpc_res_bf16_hy41")
        ):
            step_m = (
                mc
                if (mc > 0 and rows > mc and n_dim * k_dim > 16 * 1024 * 1024)
                else rows
            )
            xs_1d = xs.view(-1)
            ws_1d = ws_row.view(-1)
            for s in range(0, rows, step_m):
                e = min(s + step_m, rows)
                torch.ops.hy41_sm121.linear_w8a8_ptpc_res_bf16_hy41(
                    xq[s:e],
                    xs_1d[s:e],
                    w_row,
                    ws_1d,
                    bias,
                    None,
                    res_2d[s:e],
                )
            return residual
    if rows > 0 and (
        int(w_col.stride(0)) != 1
        or int(w_col.stride(1)) != k_dim
        or (int(w_col.data_ptr()) & 15) != 0
    ):
        w_pack_nk = _get_w8a8_wpack_scratch(w_col.device, n_dim * k_dim).view(
            n_dim, k_dim
        )
        w_pack_nk.copy_(w_col.t())
        w_col = w_pack_nk.t()
    if residual is not None:
        chunk_rows = min(rows, mc)
        scratch = _get_w8a8_res_scratch(xq.device, chunk_rows * n_dim)
        if residual.ndim == 2 and residual.shape == (rows, n_dim):
            res_fb_2d: torch.Tensor | None = residual
        elif residual.is_contiguous() and residual.numel() == rows * n_dim:
            res_fb_2d = residual.view(rows, n_dim)
        else:
            res_fb_2d = None
        if res_fb_2d is not None:
            for s in range(0, rows, mc):
                e = min(s + mc, rows)
                tmp = scratch[: (e - s) * n_dim].view(e - s, n_dim)
                torch.ops._C.cutlass_scaled_mm(
                    tmp, xq[s:e], w_col, xs[s:e], ws_row, bias
                )
                res_fb_2d[s:e].add_(tmp)
        else:
            full_tmp = torch.empty((rows, n_dim), dtype=torch.bfloat16, device=xq.device)
            for s in range(0, rows, mc):
                e = min(s + mc, rows)
                torch.ops._C.cutlass_scaled_mm(
                    full_tmp[s:e], xq[s:e], w_col, xs[s:e], ws_row, bias
                )
            residual.add_(full_tmp.view_as(residual))
        return residual
    out = torch.empty((rows, n_dim), dtype=torch.bfloat16, device=xq.device)
    if mc > 0 and rows > mc:
        for s in range(0, rows, mc):
            e = min(s + mc, rows)
            torch.ops._C.cutlass_scaled_mm(
                out[s:e], xq[s:e], w_col, xs[s:e], ws_row, bias
            )
    elif rows > 0:
        torch.ops._C.cutlass_scaled_mm(out, xq, w_col, xs, ws_row, bias)
    return out


def try_linear_prefill_w8a8_bf16(
    x: torch.Tensor,
    w_col: torch.Tensor | None,
    ws_row: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """L2-subchunked SM121 Cutlass FP8 Tensor-Core rowwise W8A8 prefill fast-path (`M >= 129`)."""
    if (
        not _ENABLE_PREFILL_DENSE_W8A8
        or w_col is None
        or ws_row is None
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("per_token_fp8_quant_bf16")
    ):
        return None
    k_dim = int(x.shape[-1])
    x_2d = x.reshape(-1, k_dim)
    rows = int(x_2d.shape[0])
    if rows < _PREFILL_W8A8_MIN_M or x_2d.stride(1) != 1:
        return None
    if (
        not w_col.is_cuda
        or w_col.dtype != torch.float8_e4m3fn
        or w_col.ndim != 2
        or w_col.shape[0] != k_dim
        or w_col.stride(0) != 1
        or w_col.stride(1) < k_dim
        or (w_col.data_ptr() & 15) != 0
        or (w_col.stride(1) & 15) != 0
    ):
        return None
    n_dim = int(w_col.shape[1])
    if (k_dim & 15) != 0 or (n_dim & 15) != 0:
        return None
    if (
        not ws_row.is_cuda
        or ws_row.dtype != torch.float32
        or ws_row.shape != (1, n_dim)
        or not ws_row.is_contiguous()
    ):
        return None
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.numel() != n_dim
    ):
        return None
    if residual is not None and (
        not residual.is_cuda
        or residual.dtype != torch.bfloat16
        or residual.numel() != rows * n_dim
        or not residual.is_contiguous()
    ):
        return None
    use_latent_up_w8a8 = (
        residual is not None
        and _ENABLE_LATENT_UP_W8A8
        and _ENABLE_W8A8_FUSED_RESIDUAL
        and k_dim >= 64
        and (k_dim & 63) == 0
        and n_dim >= 16
        and (n_dim & 15) == 0
        and (int(residual.data_ptr()) & 15) == 0
        and _has_live_sm121_op("linear_w8a8_ptpc_res_bf16_hy41")
    )
    # Z3: Optional direct rn_bf16(fp8 * ws) Tensor-Core W8A16 + fused residual for small M
    if (
        residual is not None
        and not use_latent_up_w8a8
        and _LATENT_UP_DIRECT_W8A16_MAX_M > 0
        and rows <= _LATENT_UP_DIRECT_W8A16_MAX_M
        and n_dim * k_dim <= 3072 * 1536
        and k_dim >= 64
        and (k_dim & 63) == 0
        and w_col.stride() == (1, k_dim)
        and (int(x_2d.stride(0)) & 7) == 0
        and (int(x_2d.data_ptr()) & 15) == 0
        and (int(residual.data_ptr()) & 15) == 0
        and (bias is None or (int(bias.data_ptr()) & 3) == 0)
        and has_sm121_op("linear_w8a16_bf16round_res_hy41")
    ):
        w_row_c = w_col.t()
        if w_row_c.is_contiguous() and (int(w_row_c.data_ptr()) & 15) == 0:
            res_2d = residual.view(rows, n_dim)
            torch.ops.hy41_sm121.linear_w8a16_bf16round_res_hy41(
                x_2d, w_row_c, ws_row.view(-1), bias, res_2d, res_2d
            )
            return residual
    # Legacy Phase-2 fallback (`SPARK_HY41_LATENT_UP_W8A8=0`): 1x L2 BF16 dequant + cuBLAS addmm_.
    if (
        residual is not None
        and not use_latent_up_w8a8
        and n_dim * k_dim <= 3072 * 1536
        and w_col.stride() == (1, k_dim)
        and has_sm121_op("dequant_fp8_rowscale_bf16")
    ):
        w_row_c = w_col.t()
        if w_row_c.is_contiguous():
            w_bf16 = _get_ptpc_dequant_scratch(w_col.device, n_dim * k_dim).view(
                n_dim, k_dim
            )
            torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(
                w_row_c, ws_row.view(-1), w_bf16
            )
            res_2d = residual.view(rows, n_dim)
            res_2d.addmm_(x_2d, w_bf16.t())
            if bias is not None:
                res_2d.add_(bias)
            return residual
    if prequant is None and k_dim == 3072:
        prequant = consume_ihc_fp8_prequant(x_2d)
    if prequant is not None:
        xq, xs = prequant
        if (
            xq.shape != (rows, k_dim)
            or xs.shape != (rows, 1)
            or not xq.is_contiguous()
            or not xs.is_contiguous()
        ):
            return None
    else:
        pq = quantize_per_token_fp8_bf16(x_2d)
        if pq is None:
            return None
        xq, xs = pq

    out = _run_rowwise_w8a8_gemm_bf16(
        xq, xs, w_col, ws_row, bias=bias, residual=residual
    )
    if residual is not None:
        return residual
    return out.view(*x.shape[:-1], n_dim)


def try_fused_gate_mul_w8a8_o_proj_bf16(
    attn_out: torch.Tensor,
    gate_score: torch.Tensor,
    o_proj_layer: Any,
) -> torch.Tensor | None:
    """Single-pass `bf16(attn_out * sigmoid(gate))` -> dynamic FP8 -> W8A8 `o_proj`."""
    w_col = getattr(o_proj_layer, "_hy41_w_col", None)
    ws_row = getattr(o_proj_layer, "_hy41_ws_row", None)
    if (
        not _ENABLE_PREFILL_DENSE_W8A8
        or w_col is None
        or ws_row is None
        or not attn_out.is_cuda
        or not gate_score.is_cuda
        or attn_out.dtype != torch.bfloat16
        or gate_score.dtype != torch.bfloat16
        or attn_out.numel() != gate_score.numel()
        or attn_out.shape[-1] != gate_score.shape[-1]
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("fused_sigmoid_gate_mul_fp8_quant_bf16")
    ):
        return None
    k_dim = int(attn_out.shape[-1])
    x_2d = attn_out.reshape(-1, k_dim)
    g_2d = gate_score.reshape(-1, k_dim)
    rows = int(x_2d.shape[0])
    if (
        rows < _PREFILL_W8A8_MIN_M
        or x_2d.stride(1) != 1
        or g_2d.stride(1) != 1
        or (x_2d.stride(0) & 7) != 0
        or (g_2d.stride(0) & 7) != 0
        or ((x_2d.data_ptr() | g_2d.data_ptr()) & 15) != 0
        or (k_dim & 15) != 0
    ):
        return None
    oq = torch.empty((rows, k_dim), dtype=torch.float8_e4m3fn, device=attn_out.device)
    os_t = torch.empty((rows, 1), dtype=torch.float32, device=attn_out.device)
    torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(x_2d, g_2d, oq, os_t)
    bias = getattr(o_proj_layer, "bias", None)
    if getattr(o_proj_layer, "skip_bias_add", False):
        bias = None
    return try_linear_prefill_w8a8_bf16(
        attn_out, w_col, ws_row, bias=bias, prequant=(oq, os_t)
    )


def _get_swa_prefix_scratch(
    device: torch.device, max_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = -1 if device.index is None else int(device.index)
    entry = _SWA_PREFIX_BUF_CACHE.get(dev_idx)
    if entry is None or entry[0].shape[0] < max_rows or entry[0].device != device:
        cap = max(max_rows, 8 * 512)
        buf_c = torch.empty((cap, 512), dtype=torch.bfloat16, device=device)
        buf_pe = torch.empty((cap, 64), dtype=torch.bfloat16, device=device)
        entry = (buf_c, buf_pe)
        _SWA_PREFIX_BUF_CACHE[dev_idx] = entry
    return entry[0][:max_rows], entry[1][:max_rows]


def _get_swa_prefix_kpe_scratch(
    device: torch.device, max_rows: int
) -> torch.Tensor:
    dev_idx = -1 if device.index is None else int(device.index)
    buf_pe = _SWA_PREFIX_KPE_BUF_CACHE.get(dev_idx)
    if buf_pe is None or buf_pe.shape[0] < max_rows or buf_pe.device != device:
        cap = max(max_rows, 8 * 512)
        buf_pe = torch.empty((cap, 64), dtype=torch.bfloat16, device=device)
        _SWA_PREFIX_KPE_BUF_CACHE[dev_idx] = buf_pe
    return buf_pe[:max_rows]


def _has_swa_prefix_unpack_op() -> bool:
    return (
        _ENABLE_SWA_PREFIX_DIRECT_FP8
        and has_sm121_op("unpack_quant_swa_prefix_fp8_ds_mla_hy41")
    ) or has_sm121_op("unpack_swa_prefix_fp8_ds_mla_bf16")


def _unpack_and_project_swa_prefix_w8a8_bf16(
    kv_u8: torch.Tensor,
    bt: torch.Tensor,
    qsl: torch.Tensor,
    sl: torch.Tensor,
    block_size: int,
    block_stride_rows: int,
    prefix_cap: int,
    window_minus_1: int,
    w_col: torch.Tensor,
    ws_row: torch.Tensor,
    num_reqs: int,
    heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack SWA/short-Sparse `fp8_ds_mla` prefix directly to per-token FP8 (`0-ULP`, `0 B` `p_kv_c` BF16)."""
    p_rows = num_reqs * prefix_cap
    dev = kv_u8.device
    pkc_q = torch.empty((p_rows, 512), dtype=torch.float8_e4m3fn, device=dev)
    pkc_s = torch.empty((p_rows, 1), dtype=torch.float32, device=dev)
    if _ENABLE_SWA_PREFIX_DIRECT_FP8 and has_sm121_op(
        "unpack_quant_swa_prefix_fp8_ds_mla_hy41"
    ):
        p_k_pe = _get_swa_prefix_kpe_scratch(dev, p_rows)
        torch.ops.hy41_sm121.unpack_quant_swa_prefix_fp8_ds_mla_hy41(
            kv_u8,
            bt,
            qsl,
            sl,
            pkc_q,
            pkc_s,
            p_k_pe,
            block_size,
            int(block_stride_rows),
            prefix_cap,
            window_minus_1,
        )
    else:
        p_kv_c, p_k_pe = _get_swa_prefix_scratch(dev, p_rows)
        torch.ops.hy41_sm121.unpack_swa_prefix_fp8_ds_mla_bf16(
            kv_u8,
            bt,
            qsl,
            sl,
            p_kv_c,
            p_k_pe,
            block_size,
            int(block_stride_rows),
            prefix_cap,
            window_minus_1,
        )
        torch.ops.hy41_sm121.per_token_fp8_quant_bf16(p_kv_c, pkc_q, pkc_s)
    p_kv_flat = _run_rowwise_w8a8_gemm_bf16(pkc_q, pkc_s, w_col, ws_row)
    del pkc_q, pkc_s
    return p_kv_flat.view(p_rows, heads, 448), p_k_pe


def _valid_swa_prefix_inputs(
    kv_cache: Any,
    meta: Any,
    num_reqs: int,
    *,
    require_kv_cache: bool = True,
) -> bool:
    if num_reqs <= 0 or num_reqs > 65535:
        return False
    bt = getattr(meta, "block_table", None)
    block_size = int(getattr(meta, "block_size", 0))
    if (
        not isinstance(bt, torch.Tensor)
        or block_size <= 0
        or block_size > 2147483647
        or not bt.is_cuda
        or bt.dtype != torch.int32
        or bt.ndim != 2
        or int(bt.shape[0]) < num_reqs
        or int(bt.stride(1)) != 1
    ):
        return False
    if kv_cache is None and not require_kv_cache:
        return True
    if (
        not isinstance(kv_cache, torch.Tensor)
        or not kv_cache.is_cuda
        or kv_cache.numel() <= 0
    ):
        return False
    try:
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        kv_rows, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
        kv_u8 = kv_rows.view(torch.uint8)
        bsr = int(block_stride_rows)
        return (
            bsr >= block_size
            and bsr <= 2147483647
            and kv_u8.ndim == 2
            and int(kv_u8.shape[1]) == 656
            and int(kv_u8.stride(1)) == 1
            and (int(kv_u8.data_ptr()) & 15) == 0
            and (int(kv_u8.stride(0)) & 15) == 0
        )
    except Exception:
        return False


def _eff_prefill_seq_info(
    attn_metadata: Any, num_actual_toks: int
) -> tuple[int, int, bool]:
    num_reqs = int(getattr(attn_metadata, "num_reqs", 0))
    num_decodes = int(getattr(attn_metadata, "num_decodes", 0))
    p_max_seq = getattr(attn_metadata, "prefill_max_seq_len", None)
    if p_max_seq is None or num_decodes > 0:
        eff_max_seq_len = int(getattr(attn_metadata, "max_seq_len", num_actual_toks + 1))
    else:
        eff_max_seq_len = int(p_max_seq)
    need_prefix = not (
        num_reqs == 1 and num_decodes == 0 and 0 < eff_max_seq_len <= num_actual_toks
    )
    return num_decodes, eff_max_seq_len, need_prefix


def can_swa_sink_mha_prefill(
    mla_layer: Any,
    attn_metadata: Any,
    num_actual_toks: int,
) -> bool:
    if (
        not _ENABLE_SWA_MHA_PREFILL
        or attn_metadata is None
        or num_actual_toks < _SWA_MHA_MIN_M
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    num_reqs = int(getattr(attn_metadata, "num_reqs", 0))
    if num_reqs <= 0:
        return False
    num_decodes, eff_max_seq_len, need_prefix = _eff_prefill_seq_info(
        attn_metadata, num_actual_toks
    )
    sw = getattr(mla_layer, "sliding_window", None)
    heads = int(getattr(mla_layer, "num_heads", 0))
    is_swa_32h = sw == 512 and heads == 32
    is_sparse_16h = (
        _ENABLE_SPARSE_MHA_PREFILL
        and sw is None
        and heads == 16
        and num_decodes == 0
        and 0 < eff_max_seq_len <= _SPARSE_MHA_MAX_SEQ_LEN
    )
    if not (is_swa_32h or is_sparse_16h):
        return False
    if (
        getattr(mla_layer, "kv_lora_rank", 0) != 512
        or getattr(mla_layer, "qk_nope_head_dim", 0) != 192
        or getattr(mla_layer, "qk_rope_head_dim", 0) != 64
        or getattr(mla_layer, "v_head_dim", 0) != 256
        or getattr(mla_layer, "kv_cache_dtype", "") != "fp8_ds_mla"
        or getattr(mla_layer, "_hy41_w_kv_mha_col", None) is None
        or getattr(mla_layer, "_hy41_w_kv_mha_scale", None) is None
        or getattr(mla_layer, "hisparse_cache", None) is not None
        or getattr(mla_layer, "use_pcp", False)
    ):
        return False
    impl = getattr(mla_layer, "impl", None)
    if impl is None or getattr(impl, "dcp_world_size", 1) > 1:
        return False
    if getattr(attn_metadata, "pcp_partitioned", False) or (
        getattr(attn_metadata, "shardq", None) is not None
    ):
        return False
    qsl = getattr(attn_metadata, "query_start_loc", None)
    sl = getattr(attn_metadata, "seq_lens", None)
    if (
        qsl is None
        or sl is None
        or not qsl.is_cuda
        or qsl.dtype != torch.int32
        or not qsl.is_contiguous()
        or qsl.numel() < num_reqs + 1
        or not sl.is_cuda
        or sl.dtype != torch.int32
        or not sl.is_contiguous()
        or sl.numel() < num_reqs
    ):
        return False
    if need_prefix and not _valid_swa_prefix_inputs(
        getattr(mla_layer, "kv_cache", None),
        attn_metadata,
        num_reqs,
        require_kv_cache=False,
    ):
        return False
    sinks = getattr(impl, "sinks", None)
    if sinks is not None and (
        not sinks.is_cuda
        or sinks.dtype != torch.float32
        or not sinks.is_contiguous()
        or sinks.numel() != heads
    ):
        return False
    return (
        has_sm121_op("swa_sink_mha_prefill_bf16")
        and _has_swa_prefix_unpack_op()
        and has_sm121_op("per_token_fp8_quant_bf16")
    )


def will_run_swa_sink_mha_prefill(mla_layer: Any, batch_rows: int) -> bool:
    if not _ENABLE_SWA_MHA_PREFILL or batch_rows < _SWA_MHA_MIN_M:
        return False
    from vllm.forward_context import get_forward_context

    attn_meta_raw = get_forward_context().attn_metadata
    if attn_meta_raw is None:
        return False
    layer_name = getattr(mla_layer, "layer_name", "")
    if isinstance(attn_meta_raw, dict):
        meta = attn_meta_raw.get(layer_name)
    elif isinstance(attn_meta_raw, list) and attn_meta_raw:
        meta = attn_meta_raw[0].get(layer_name)
    else:
        meta = attn_meta_raw
    if meta is None:
        return False
    num_actual = int(getattr(meta, "num_actual_tokens", 0))
    if num_actual != batch_rows:
        return False
    return can_swa_sink_mha_prefill(mla_layer, meta, num_actual)


def try_swa_sink_mha_prefill_bf16(
    mla_layer: Any,
    q: torch.Tensor,
    k_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: Any,
    output: torch.Tensor,
) -> bool:
    """Zero-spill SM121 32h SWA (`win=512`) & 16h Sparse (`seq<=2048`) sink MHA prefill."""
    rows = int(q.shape[0])
    if not can_swa_sink_mha_prefill(mla_layer, attn_metadata, rows):
        return False
    heads = int(mla_layer.num_heads)
    win = 512 if getattr(mla_layer, "sliding_window", None) == 512 else 2048
    if (
        not q.is_cuda
        or not k_c_normed.is_cuda
        or not k_pe.is_cuda
        or not output.is_cuda
        or q.dtype != torch.bfloat16
        or k_c_normed.dtype != torch.bfloat16
        or k_pe.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or q.shape != (rows, heads, 256)
        or k_c_normed.shape != (rows, 512)
    ):
        return False

    q_in = (
        q
        if q.stride(2) == 1
        and (q.stride(0) & 7) == 0
        and (q.stride(1) & 7) == 0
        and (q.data_ptr() & 15) == 0
        else q.contiguous()
    )
    kc_in = (
        k_c_normed
        if k_c_normed.stride(1) == 1
        else k_c_normed.contiguous()
    )
    kpe_2d = k_pe.reshape(rows, 64)
    if kpe_2d.stride(1) != 1 or (kpe_2d.data_ptr() & 15) != 0:
        kpe_2d = kpe_2d.contiguous()

    out_3d = output.view(rows, heads, 256)
    out_alias = out_3d.is_contiguous() and (out_3d.data_ptr() & 15) == 0
    out_target = out_3d if out_alias else torch.empty_like(q_in)

    num_reqs = int(attn_metadata.num_reqs)
    qsl = attn_metadata.query_start_loc[: num_reqs + 1]
    sl = attn_metadata.seq_lens[:num_reqs]

    w_col: torch.Tensor = mla_layer._hy41_w_kv_mha_col
    ws_row: torch.Tensor = mla_layer._hy41_w_kv_mha_scale

    # 1. Project live tokens' BF16 kv_c_normed [M, 512] -> [M, H, 448] via W8A8 Cutlass
    kc_q = torch.empty((rows, 512), dtype=torch.float8_e4m3fn, device=q.device)
    kc_s = torch.empty((rows, 1), dtype=torch.float32, device=q.device)
    torch.ops.hy41_sm121.per_token_fp8_quant_bf16(kc_in, kc_q, kc_s)
    q_kv_flat = _run_rowwise_w8a8_gemm_bf16(kc_q, kc_s, w_col, ws_row)
    del kc_q, kc_s
    q_kv_nope_v = q_kv_flat.view(rows, heads, 448)

    # 2. Optional cached prefix unpack + W8A8 projection (zero GPU->CPU sync!)
    _, _, need_prefix = _eff_prefill_seq_info(attn_metadata, rows)
    p_kv_nope_v: torch.Tensor | None = None
    p_k_pe: torch.Tensor | None = None
    prefix_cap = 0
    if need_prefix:
        if not _valid_swa_prefix_inputs(kv_cache, attn_metadata, num_reqs):
            return False
        bt = attn_metadata.block_table
        block_size = int(attn_metadata.block_size)
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        kv_rows, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
        kv_u8 = kv_rows.view(torch.uint8)
        prefix_cap = win
        p_kv_nope_v, p_k_pe = _unpack_and_project_swa_prefix_w8a8_bf16(
            kv_u8,
            bt[:num_reqs],
            qsl,
            sl,
            block_size,
            int(block_stride_rows),
            prefix_cap,
            win - 1,
            w_col,
            ws_row,
            num_reqs,
            heads,
        )

    sinks = getattr(mla_layer.impl, "sinks", None)

    torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16(
        q_in,
        q_kv_nope_v,
        kpe_2d,
        p_kv_nope_v,
        p_k_pe,
        qsl,
        sl,
        sinks,
        out_target,
        float(mla_layer.scale),
        win,
        prefix_cap,
    )
    if not out_alias:
        out_3d.copy_(out_target)
    return True


def _get_roce_sp_runtime() -> tuple[Any, Any, int, int, int, bool] | None:
    from vllm.distributed.parallel_state import get_tp_group

    tp_grp = get_tp_group()
    if tp_grp.world_size != 2:
        return None
    ca_comm = getattr(tp_grp, "device_communicator", None)
    roce_comm: Any = getattr(ca_comm, "roce_ar_comm", None)
    if roce_comm is None or getattr(roce_comm, "disabled", True):
        return None
    rt: Any = getattr(roce_comm, "_runtime", None)
    if rt is None or int(rt.world_size) != 2 or bool(getattr(rt, "_trace_base", 0)):
        return None
    ring4 = getattr(rt, "topology", "direct") == "ring4"
    lanes, neighbor_lanes, single_lane_max = _sparknet_topology_meta(
        int(rt.stripe_count), ring4
    )
    if int(rt.world_size) * lanes > 32:
        return None
    return roce_comm, rt, lanes, neighbor_lanes, single_lane_max, ring4


def can_prefill_sp(num_tokens: int) -> bool:
    if (
        not _ENABLE_PREFILL_SP
        or num_tokens < _PREFILL_SP_MIN_M
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("roce_split_allgather_bf16")
        or not has_sm121_op("roce_split_reducescatter_rmsnorm_bf16")
    ):
        return False
    return _get_roce_sp_runtime() is not None


def sp_shard_rows(x: torch.Tensor, pad_value: int | float = 0) -> torch.Tensor:
    from vllm.distributed import get_tensor_model_parallel_rank

    rows = int(x.shape[0])
    m_pad = (rows + 1) & ~1
    m_half = m_pad // 2
    rank = get_tensor_model_parallel_rank()
    if rank == 0:
        return x[:m_half].contiguous()
    if m_pad == rows:
        return x[m_half:m_pad].contiguous()
    out = torch.full(
        (m_half, *x.shape[1:]),
        pad_value,
        dtype=x.dtype,
        device=x.device,
    )
    if rows > m_half:
        out[: rows - m_half].copy_(x[m_half:rows])
    return out


def sp_shard_positions(positions: torch.Tensor) -> torch.Tensor:
    if positions.ndim == 1:
        return sp_shard_rows(positions, pad_value=0)
    if positions.ndim == 2:
        return sp_shard_rows(positions.transpose(0, 1), pad_value=0).transpose(0, 1).contiguous()
    raise ValueError(f"Unsupported positions ndim={positions.ndim}")


def sp_allgather_bf16(x_half: torch.Tensor) -> torch.Tensor:
    """3-phase zero-C2C-contention SparkNet ABI v10 TP=2 Sequence-Parallel AllGather."""
    x_in = x_half if x_half.is_contiguous() else x_half.contiguous()
    if int(x_in.numel()) > 0 and (int(x_in.data_ptr()) & 15) != 0:
        x_in = x_in.clone()
    half_rows = int(x_in.shape[0])
    if half_rows <= 0:
        return x_in.new_empty((0, *x_in.shape[1:]))
    ctx = (
        None
        if torch.cuda.is_current_stream_capturing()
        else _get_roce_sp_runtime()
    )
    if ctx is not None and x_in.dtype == torch.bfloat16 and (x_in.data_ptr() & 15) == 0:
        roce_comm, rt, lanes, neighbor_lanes, single_lane_max, ring4 = ctx
        half_bytes = int(x_in.nbytes)
        slot_bytes = int(rt._slot_bytes)
        if (half_bytes & 15) == 0 and half_bytes <= slot_bytes:
            out = x_in.new_empty((2 * half_rows, *x_in.shape[1:]))
            if (out.data_ptr() & 15) == 0:
                grid_x = _select_oneshot_norm_grid(half_rows, int(rt._blocks))
                with rt._lock:
                    rt.check_health()
                    if rt._accepts_allreduce(x_in, slot_bytes):
                        rt._order_stream(False)
                        launch = rt._launch(
                            x_in,
                            out,
                            half_bytes,
                            raw_words=True,
                            explicit_grid_blocks=grid_x,
                        )
                        torch.ops.hy41_sm121.roce_split_allgather_bf16(
                            x_in,
                            out,
                            launch.counters,
                            int(launch.region.data_ptr()),
                            int(launch.recv_off),
                            int(launch.flag_off),
                            int(launch.send_off),
                            int(launch.ctrl_off),
                            int(launch.slot_bytes),
                            int(launch.stage_index),
                            int(launch.tail_index),
                            int(launch.rung_index),
                            int(launch.arrival_index),
                            int(launch.grid_x),
                            int(rt.world_size),
                            int(rt.rank),
                            int(rt._layout.slots),
                            int(rt._layout.flag_stride),
                            lanes,
                            neighbor_lanes,
                            ring4,
                            single_lane_max,
                        )
                        rt._mark_stream(False)
                        return out
        if roce_comm.should_all_gather(x_in, 0):
            return roce_comm.all_gather(x_in, 0)
        if x_in.ndim >= 2:
            row_bytes = int(x_in[0].nbytes)
            max_ag_half = min(
                64 * 1024 * 1024,
                max(
                    1024 * 1024,
                    int(os.environ.get("SPARKNET_ROCE_ALLGATHER_MAX_BYTES", "16777216"))
                    // 2,
                ),
            )
            chunk_rows = max(8, (max_ag_half // max(row_bytes, 2)) & ~7)
            if chunk_rows < half_rows:
                sample_chunk = x_in[:chunk_rows].contiguous()
                if roce_comm.should_all_gather(sample_chunk, 0):
                    out = x_in.new_empty((2 * half_rows, *x_in.shape[1:]))
                    for off in range(0, half_rows, chunk_rows):
                        end = min(half_rows, off + chunk_rows)
                        cnt = end - off
                        g_chunk = roce_comm.all_gather(x_in[off:end].contiguous(), 0)
                        out[off:end].copy_(g_chunk[:cnt])
                        out[half_rows + off : half_rows + end].copy_(g_chunk[cnt : 2 * cnt])
                    return out
    from vllm.distributed import tensor_model_parallel_all_gather

    return tensor_model_parallel_all_gather(x_in, 0)


def sp_allgather_async_begin_bf16(x_half: torch.Tensor) -> tuple[Any, ...]:
    """Begin overlapped 0-SM DirectMesh / Split-OneShot TP=2 AllGather while local GEMMs run."""
    x_in = x_half if x_half.is_contiguous() else x_half.contiguous()
    if int(x_in.numel()) > 0 and (int(x_in.data_ptr()) & 15) != 0:
        x_in = x_in.clone()
    half_rows = int(x_in.shape[0])
    if (
        not _ENABLE_ASYNC_SP_ALLGATHER
        or half_rows <= 0
        or x_in.ndim < 2
        or x_in.dtype != torch.bfloat16
        or (x_in.data_ptr() & 15) != 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return ("sync_deferred", x_in)

    ctx = _get_roce_sp_runtime()
    if ctx is None:
        return ("sync_deferred", x_in)

    roce_comm, rt, lanes, neighbor_lanes, single_lane_max, ring4 = ctx
    half_bytes = int(x_in.nbytes)
    if (half_bytes & 15) != 0:
        return ("sync_deferred", x_in)
    slot_bytes = int(rt._slot_bytes)

    if (
        half_bytes <= slot_bytes
        and has_sm121_op("roce_split_ag_begin_bf16")
        and has_sm121_op("roce_split_ag_finish_bf16")
    ):
        out = x_in.new_empty((2 * half_rows, *x_in.shape[1:]))
        if (out.data_ptr() & 15) == 0:
            grid_x = _select_oneshot_norm_grid(half_rows, int(rt._blocks))
            rt._lock.acquire()
            try:
                rt.check_health()
                if rt._accepts_allreduce(x_in, slot_bytes):
                    rt._order_stream(False)
                    launch = rt._launch(
                        x_in,
                        out,
                        half_bytes,
                        raw_words=True,
                        explicit_grid_blocks=grid_x,
                    )
                    torch.ops.hy41_sm121.roce_split_ag_begin_bf16(
                        x_in,
                        out,
                        launch.counters,
                        int(launch.region.data_ptr()),
                        int(launch.send_off),
                        int(launch.ctrl_off),
                        int(launch.slot_bytes),
                        int(launch.stage_index),
                        int(launch.rung_index),
                        int(launch.grid_x),
                        int(rt.rank),
                        single_lane_max,
                    )
                    return (
                        "oneshot_ag",
                        rt,
                        launch,
                        x_in,
                        out,
                        lanes,
                        neighbor_lanes,
                        single_lane_max,
                        ring4,
                    )
                rt._lock.release()
            except Exception:
                rt._lock.release()
                raise

    dm = getattr(roce_comm, "direct_mesh", None)
    if (
        dm is not None
        and hasattr(dm, "can_p2p_exchange_many")
        and hasattr(dm, "p2p_exchange_many_async")
        and dm.can_p2p_exchange_many((x_in,), (half_rows,))
    ):
        main_st = torch.cuda.current_stream(x_in.device)
        rx_views, wait_fn = dm.p2p_exchange_many_async(
            (x_in,),
            recv_rows=(half_rows,),
            stride_rows=(half_rows,),
            stream=main_st,
        )
        # Keep x_in strongly referenced until wait_fn & out[own].copy_(x_in) complete.
        return ("direct_mesh_ag", wait_fn, rx_views[0], x_in, int(rt.rank))

    return ("sync_deferred", x_in)


def sp_allgather_async_finish_bf16(
    ag_state: tuple[Any, ...],
    *,
    discard: bool = False,
) -> torch.Tensor | None:
    """Finish overlapped TP=2 AllGather started by `sp_allgather_async_begin_bf16`."""
    mode = ag_state[0]
    if mode == "sync_deferred":
        if discard:
            return None
        _, x_in = ag_state
        return sp_allgather_bf16(x_in)

    if mode == "direct_mesh_ag":
        _, wait_fn, peer_rx, x_in, rank = ag_state
        half_rows = int(x_in.shape[0])
        main_st = torch.cuda.current_stream(x_in.device)
        wait_fn(main_st)
        if discard:
            return None
        out = x_in.new_empty((2 * half_rows, *x_in.shape[1:]))
        if rank == 0:
            out[:half_rows].copy_(x_in)
            out[half_rows:].copy_(peer_rx)
        else:
            out[:half_rows].copy_(peer_rx)
            out[half_rows:].copy_(x_in)
        return out

    _, rt, launch, _x_in, out, lanes, neighbor_lanes, single_lane_max, ring4 = ag_state
    try:
        torch.ops.hy41_sm121.roce_split_ag_finish_bf16(
            out,
            launch.counters,
            int(launch.region.data_ptr()),
            int(launch.recv_off),
            int(launch.flag_off),
            int(launch.ctrl_off),
            int(launch.slot_bytes),
            int(launch.tail_index),
            int(launch.rung_index),
            int(launch.arrival_index),
            int(launch.grid_x),
            int(rt.world_size),
            int(rt.rank),
            int(rt._layout.slots),
            int(rt._layout.flag_stride),
            lanes,
            neighbor_lanes,
            ring4,
            single_lane_max,
        )
        rt._mark_stream(False)
        return None if discard else out
    finally:
        rt._lock.release()


def sp_reducescatter_rmsnorm_bf16(
    x_full: torch.Tensor,
    norm: Any | None = None,
    *,
    launch_engram_prefetch: bool = False,
) -> torch.Tensor:
    """3-phase SparkNet ABI v10 TP=2 ReduceScatter + optional fused H=3072 Sandwich RMSNorm."""
    assert x_full.ndim == 2
    if launch_engram_prefetch:
        launch_armed_engram_lookup_prefetch()
    rows, cols = x_full.shape
    if (rows & 1) != 0:
        x_even = torch.empty((rows + 1, cols), dtype=x_full.dtype, device=x_full.device)
        x_even[:rows].copy_(x_full)
        x_even[rows:].zero_()
    else:
        x_even = x_full if x_full.is_contiguous() else x_full.contiguous()
        if int(x_even.numel()) > 0 and (int(x_even.data_ptr()) & 15) != 0:
            x_even = x_even.clone()
    full_rows = int(x_even.shape[0])
    half_rows = full_rows // 2
    if half_rows <= 0:
        return x_even.new_empty((0, cols))

    norm_w: torch.Tensor | None = None
    eps = 1e-6
    if norm is not None:
        norm_w = norm.weight
        eps = float(norm.variance_epsilon)

    ctx = (
        None
        if torch.cuda.is_current_stream_capturing()
        else _get_roce_sp_runtime()
    )
    if (
        ctx is not None
        and x_even.dtype == torch.bfloat16
        and (cols & 7) == 0
        and (x_even.data_ptr() & 15) == 0
    ):
        roce_comm, rt, lanes, neighbor_lanes, single_lane_max, ring4 = ctx
        half_bytes = half_rows * cols * 2
        slot_bytes = int(rt._slot_bytes)
        can_fused_norm = norm_w is None or (
            cols == 3072
            and norm_w.is_cuda
            and norm_w.dtype == torch.bfloat16
            and norm_w.is_contiguous()
            and norm_w.numel() == 3072
            and (norm_w.data_ptr() & 15) == 0
        )
        if can_fused_norm and (half_bytes & 15) == 0 and half_bytes <= slot_bytes:
            out = x_even.new_empty((half_rows, cols))
            if (out.data_ptr() & 15) == 0:
                grid_x = _select_oneshot_norm_grid(half_rows, int(rt._blocks))
                with rt._lock:
                    rt.check_health()
                    if rt._accepts_allreduce(out, slot_bytes):
                        rt._order_stream(False)
                        launch = rt._launch(
                            x_even,
                            out,
                            half_bytes,
                            raw_words=True,
                            explicit_grid_blocks=grid_x,
                        )
                        torch.ops.hy41_sm121.roce_split_reducescatter_rmsnorm_bf16(
                            x_even,
                            norm_w,
                            out,
                            launch.counters,
                            int(launch.region.data_ptr()),
                            int(launch.recv_off),
                            int(launch.flag_off),
                            int(launch.send_off),
                            int(launch.ctrl_off),
                            int(launch.slot_bytes),
                            int(launch.stage_index),
                            int(launch.tail_index),
                            int(launch.rung_index),
                            int(launch.arrival_index),
                            int(launch.grid_x),
                            int(rt.world_size),
                            int(rt.rank),
                            int(rt._layout.slots),
                            int(rt._layout.flag_stride),
                            lanes,
                            neighbor_lanes,
                            ring4,
                            single_lane_max,
                            eps,
                        )
                        rt._mark_stream(False)
                        return out
        if roce_comm.should_reduce_scatter(x_even, dim=0):
            rs_out = roce_comm.reduce_scatter(x_even, dim=0)
            return norm(rs_out) if norm is not None else rs_out

    from vllm.distributed import tensor_model_parallel_reduce_scatter

    rs_out = tensor_model_parallel_reduce_scatter(x_even, 0)
    return norm(rs_out) if norm is not None else rs_out


def sp_reducescatter_plain_begin_bf16(
    x_even: torch.Tensor,
) -> tuple[Any, ...] | None:
    """Begin 0-SM DirectMesh / One-Shot ReduceScatter on completed peer half of `[2*M_half, D]` BF16."""
    if (
        torch.cuda.is_current_stream_capturing()
        or x_even.ndim != 2
        or x_even.dtype != torch.bfloat16
        or (x_even.shape[0] & 1) != 0
        or (x_even.shape[1] & 7) != 0
    ):
        return None
    orig_x_even = x_even
    half_rows = int(orig_x_even.shape[0]) // 2
    cols = int(orig_x_even.shape[1])
    if half_rows <= 0:
        return None
    ctx = _get_roce_sp_runtime()
    if ctx is None:
        return None
    roce_comm, rt, lanes, neighbor_lanes, single_lane_max, ring4 = ctx
    half_bytes = half_rows * cols * 2
    if (half_bytes & 15) != 0:
        return None
    slot_bytes = int(rt._slot_bytes)
    rank = int(rt.rank)
    peer_rank = 1 - rank
    if (
        half_bytes <= slot_bytes
        and has_sm121_op("roce_split_rs_begin_bf16")
        and has_sm121_op("roce_split_rs_finish_plain_bf16")
    ):
        x_buf = orig_x_even
        if not x_buf.is_contiguous() or (int(x_buf.data_ptr()) & 15) != 0:
            x_buf = x_buf.contiguous()
            if int(x_buf.numel()) > 0 and (int(x_buf.data_ptr()) & 15) != 0:
                x_buf = x_buf.clone()
        # Preserve peer-first contract: if x_buf detached from orig_x_even, sync orig_own
        # into x_buf inside finish before roce_split_rs_finish_plain_bf16 reads own half.
        orig_own = (
            orig_x_even[rank * half_rows : (rank + 1) * half_rows]
            if x_buf is not orig_x_even
            else None
        )
        out = x_buf.new_empty((half_rows, cols))
        if (out.data_ptr() & 15) == 0:
            grid_x = _select_oneshot_norm_grid(half_rows, int(rt._blocks))
            rt._lock.acquire()
            try:
                rt.check_health()
                if rt._accepts_allreduce(out, slot_bytes):
                    rt._order_stream(False)
                    launch = rt._launch(
                        x_buf,
                        out,
                        half_bytes,
                        raw_words=True,
                        explicit_grid_blocks=grid_x,
                    )
                    torch.ops.hy41_sm121.roce_split_rs_begin_bf16(
                        x_buf,
                        launch.counters,
                        int(launch.region.data_ptr()),
                        int(launch.send_off),
                        int(launch.ctrl_off),
                        int(launch.slot_bytes),
                        int(launch.stage_index),
                        int(launch.rung_index),
                        int(launch.grid_x),
                        rank,
                        single_lane_max,
                    )
                    return (
                        "oneshot",
                        rt,
                        launch,
                        x_buf,
                        out,
                        lanes,
                        neighbor_lanes,
                        single_lane_max,
                        ring4,
                        orig_own,
                    )
                rt._lock.release()
            except Exception:
                rt._lock.release()
                raise

    # >4 MiB eager SP prefill (e.g. 24.0 MiB at 16K): overlap Zero-SM DirectMesh RDMA P2P
    # on isolated fast CPU core behind Own-Half routed MoE / shared_experts compute.
    if _ENABLE_ASYNC_DIRECT_MESH_RS:
        dm = getattr(roce_comm, "direct_mesh", None)
        # Keep own_slice aliased to caller's orig_x_even for peer-first in-place updates;
        # normalize only peer_slice (already computed before begin) for 16B TP=2 symmetry.
        peer_slice = orig_x_even[peer_rank * half_rows : (peer_rank + 1) * half_rows]
        if not peer_slice.is_contiguous() or (int(peer_slice.data_ptr()) & 15) != 0:
            peer_slice = peer_slice.contiguous()
            if int(peer_slice.numel()) > 0 and (int(peer_slice.data_ptr()) & 15) != 0:
                peer_slice = peer_slice.clone()
        own_slice = orig_x_even[rank * half_rows : (rank + 1) * half_rows]
        if (
            dm is not None
            and hasattr(dm, "can_p2p_exchange_many")
            and hasattr(dm, "p2p_exchange_many_async")
            and dm.can_p2p_exchange_many((peer_slice,), (half_rows,))
        ):
            main_st = torch.cuda.current_stream(orig_x_even.device)
            rx_views, wait_fn = dm.p2p_exchange_many_async(
                (peer_slice,),
                recv_rows=(half_rows,),
                stride_rows=(half_rows,),
                stream=main_st,
            )
            return ("direct_mesh", wait_fn, rx_views[0], own_slice, rank)
    return None


def sp_reducescatter_plain_finish_bf16(
    rs_state: tuple[Any, ...],
    *,
    discard: bool = False,
) -> torch.Tensor | None:
    """Finish overlapped 0-SM DirectMesh / One-Shot ReduceScatter after Own-Half compute completes."""
    mode = rs_state[0]
    if mode == "direct_mesh":
        if len(rs_state) == 5:
            _, wait_fn, peer_rx, own_slice, rank = rs_state
            pre_out: torch.Tensor | None = None
        else:
            _, wait_fn, peer_rx, own_slice, pre_out, rank = rs_state
        main_st = torch.cuda.current_stream(own_slice.device)
        wait_fn(main_st)
        if discard:
            return None
        if (
            has_sm121_op("roce_add_sys_bf16_v4")
            and own_slice.is_contiguous()
            and peer_rx.is_contiguous()
            and (int(own_slice.numel()) & 7) == 0
            and ((int(own_slice.data_ptr()) | int(peer_rx.data_ptr())) & 15) == 0
        ):
            # IEEE-754 binary32 addition is strictly commutative (a + b == b + a, 0-ULP);
            # roce_add_sys_bf16_v4 issues 128-bit cache-volatile ld.global.cv.v4.u32 on peer_rx.
            return torch.ops.hy41_sm121.roce_add_sys_bf16_v4(own_slice, peer_rx)
        r0 = own_slice if rank == 0 else peer_rx
        r1 = peer_rx if rank == 0 else own_slice
        out = pre_out if pre_out is not None else own_slice.new_empty(own_slice.shape)
        torch.add(r0, r1, out=out)
        return out

    orig_own: torch.Tensor | None = None
    if mode == "oneshot":
        if len(rs_state) == 10:
            (
                _,
                rt,
                launch,
                x_even,
                out,
                lanes,
                neighbor_lanes,
                single_lane_max,
                ring4,
                orig_own,
            ) = rs_state
        else:
            _, rt, launch, x_even, out, lanes, neighbor_lanes, single_lane_max, ring4 = rs_state
    else:
        rt, launch, x_even, out, lanes, neighbor_lanes, single_lane_max, ring4 = rs_state
    try:
        if orig_own is not None and not discard:
            half_rows = int(x_even.shape[0]) // 2
            r = int(rt.rank)
            x_even[r * half_rows : (r + 1) * half_rows].copy_(orig_own)
        torch.ops.hy41_sm121.roce_split_rs_finish_plain_bf16(
            x_even,
            out,
            launch.counters,
            int(launch.region.data_ptr()),
            int(launch.recv_off),
            int(launch.flag_off),
            int(launch.ctrl_off),
            int(launch.slot_bytes),
            int(launch.tail_index),
            int(launch.rung_index),
            int(launch.arrival_index),
            int(launch.grid_x),
            int(rt.world_size),
            int(rt.rank),
            int(rt._layout.slots),
            int(rt._layout.flag_stride),
            lanes,
            neighbor_lanes,
            ring4,
            single_lane_max,
        )
        rt._mark_stream(False)
        return None if discard else out
    finally:
        rt._lock.release()


def sp_reducescatter_plain_finish_fp8_bf16(
    rs_state: tuple[Any, ...],
    *,
    eff_routed_scale: float = 1.0,
    discard: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Wave 18.4 W18.4-P3: fused Dual-Transport RS finish -> PTPC FP8 (lat_q, lat_s).

    Returns `None` (leaving `rs_state` untouched) when the fused path cannot be
    used so the caller can cleanly fall back to `sp_reducescatter_plain_finish_bf16`.
    """
    if discard:
        return None
    if (
        not _ENABLE_LATENT_UP_W8A8
        or not _ENABLE_W8A8_FUSED_RESIDUAL
        or len(rs_state) == 0
    ):
        return None
    mode = rs_state[0]
    if mode == "direct_mesh":
        if not _has_live_sm121_op("roce_add_sys_fp8_quant_bf16_hy41"):
            return None
        if len(rs_state) == 5:
            _, wait_fn, peer_rx, own_slice, rank = rs_state
        else:
            _, wait_fn, peer_rx, own_slice, _pre_out, rank = rs_state
        if (
            not isinstance(own_slice, torch.Tensor)
            or not isinstance(peer_rx, torch.Tensor)
            or not own_slice.is_cuda
            or not peer_rx.is_cuda
            or peer_rx.device != own_slice.device
            or own_slice.ndim != 2
            or int(own_slice.shape[1]) != 1536
            or int(own_slice.shape[0]) <= 0
            or tuple(peer_rx.shape) != (int(own_slice.shape[0]), 1536)
            or not own_slice.is_contiguous()
            or not peer_rx.is_contiguous()
            or own_slice.dtype != torch.bfloat16
            or peer_rx.dtype != torch.bfloat16
            or (int(own_slice.data_ptr()) & 15) != 0
            or (int(peer_rx.data_ptr()) & 15) != 0
        ):
            return None
        half_rows = int(own_slice.shape[0])
        dev = own_slice.device
        lat_q = torch.empty(
            (half_rows, 1536), dtype=torch.float8_e4m3fn, device=dev
        )
        lat_s = torch.empty((half_rows,), dtype=torch.float32, device=dev)
        main_st = torch.cuda.current_stream(dev)
        wait_fn(main_st)
        torch.ops.hy41_sm121.roce_add_sys_fp8_quant_bf16_hy41(
            own_slice, peer_rx, lat_q, lat_s, float(eff_routed_scale)
        )
        return lat_q, lat_s.view(half_rows, 1)

    if mode == "oneshot":
        if not _has_live_sm121_op("roce_split_rs_finish_fp8_quant_hy41"):
            return None
        orig_own: torch.Tensor | None = None
        if len(rs_state) == 10:
            (
                _,
                rt,
                launch,
                x_even,
                out,
                lanes,
                neighbor_lanes,
                single_lane_max,
                ring4,
                orig_own,
            ) = rs_state
        else:
            _, rt, launch, x_even, out, lanes, neighbor_lanes, single_lane_max, ring4 = rs_state
        if (
            not isinstance(x_even, torch.Tensor)
            or not x_even.is_cuda
            or x_even.ndim != 2
            or (int(x_even.shape[0]) & 1) != 0
            or int(x_even.shape[0]) <= 0
            or int(x_even.shape[1]) != 1536
            or not x_even.is_contiguous()
            or x_even.dtype != torch.bfloat16
            or (int(x_even.data_ptr()) & 15) != 0
            or int(rt.world_size) != 2
            or int(rt.rank) not in (0, 1)
            or int(rt._layout.slots) < 2
            or int(lanes) < 1
            or int(rt.world_size) * int(lanes) > 32
        ):
            return None
        half_rows = int(x_even.shape[0]) // 2
        half_bytes = half_rows * 1536 * 2
        gx = int(launch.grid_x)
        if (
            (half_bytes & 15) != 0
            or half_bytes > int(launch.slot_bytes)
            or half_bytes >= (1 << 30)
            or int(launch.slot_bytes) > 0x7FFFFFFF
            or gx < 1
            or gx > 65536
            or (gx & (gx - 1)) != 0
        ):
            return None
        dev = x_even.device
        # Allocate output buffers BEFORE entering lock-releasing try/finally so OOM
        # leaves rs_state intact for caller's discard=True RDMA epoch drain.
        lat_q = torch.empty(
            (half_rows, 1536), dtype=torch.float8_e4m3fn, device=dev
        )
        lat_s = torch.empty((half_rows,), dtype=torch.float32, device=dev)
        try:
            if orig_own is not None:
                r = int(rt.rank)
                x_even[r * half_rows : (r + 1) * half_rows].copy_(orig_own)
            torch.ops.hy41_sm121.roce_split_rs_finish_fp8_quant_hy41(
                x_even,
                lat_q,
                lat_s,
                launch.counters,
                int(launch.region.data_ptr()),
                int(launch.recv_off),
                int(launch.flag_off),
                int(launch.ctrl_off),
                int(launch.slot_bytes),
                int(launch.tail_index),
                int(launch.rung_index),
                int(launch.arrival_index),
                gx,
                int(rt.world_size),
                int(rt.rank),
                int(rt._layout.slots),
                int(rt._layout.flag_stride),
                lanes,
                neighbor_lanes,
                ring4,
                single_lane_max,
                float(eff_routed_scale),
            )
            rt._mark_stream(False)
            return lat_q, lat_s.view(half_rows, 1)
        finally:
            rt._lock.release()
    return None


def sp_p2p_exchange_half_bf16(
    x_even: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TP=2 1/2-row All-to-All returning `(x_r0_for_my_half, x_r1_for_my_half)` (`[M/2, D]`)."""
    from vllm.distributed import get_tensor_model_parallel_rank

    assert x_even.ndim == 2 and (int(x_even.shape[0]) & 1) == 0
    m_half = int(x_even.shape[0]) // 2
    rank = int(get_tensor_model_parallel_rank())
    own_half = x_even[:m_half] if rank == 0 else x_even[m_half:]
    to_peer = (x_even[m_half:] if rank == 0 else x_even[:m_half]).contiguous()
    if m_half <= 0:
        return own_half, to_peer

    from_peer = sp_p2p_swap_bf16(to_peer)
    if rank == 0:
        return own_half, from_peer
    return from_peer, own_half


def sp_p2p_swap_bf16(to_peer: torch.Tensor) -> torch.Tensor:
    """Symmetric TP=2 P2P exchange of equal-shaped `[rows, cols]` BF16 buffers."""
    from vllm.distributed import get_tensor_model_parallel_rank

    tx = to_peer if to_peer.is_contiguous() else to_peer.contiguous()
    if int(tx.numel()) > 0 and (int(tx.data_ptr()) & 15) != 0:
        tx = tx.clone()
    rows = int(tx.shape[0])
    if rows <= 0:
        return tx.new_empty(tx.shape)
    rank = int(get_tensor_model_parallel_rank())
    ctx = (
        None
        if torch.cuda.is_current_stream_capturing()
        else _get_roce_sp_runtime()
    )
    if ctx is not None and tx.dtype == torch.bfloat16:
        roce_comm, rt, _, _, _, _ = ctx
        if int(tx.nbytes) > int(rt._slot_bytes):
            dm = getattr(roce_comm, "direct_mesh", None)
            if (
                dm is not None
                and hasattr(dm, "can_p2p_exchange_many")
                and hasattr(dm, "p2p_exchange_many_async")
            ):
                main_st = torch.cuda.current_stream(tx.device)
                if dm.can_p2p_exchange_many((tx,), (rows,)):
                    rx_views, wait_fn = dm.p2p_exchange_many_async(
                        (tx,),
                        recv_rows=(rows,),
                        stride_rows=(rows,),
                        stream=main_st,
                    )
                    wait_fn(main_st)
                    return rx_views[0]
                if tx.ndim >= 2:
                    row_bytes = int(tx[0].nbytes)
                    p2p_half_cap = 64 * 1024 * 1024
                    if hasattr(dm, "_p2p_arena_half_cap"):
                        try:
                            cap_b = int(dm._p2p_arena_half_cap())
                            if cap_b > 0:
                                p2p_half_cap = min(p2p_half_cap, max(1024 * 1024, cap_b // 2))
                        except Exception:
                            pass
                    chunk_rows = max(8, (p2p_half_cap // max(row_bytes, 2)) & ~7)
                    if (
                        chunk_rows < rows
                        and (row_bytes & 15) == 0
                        and dm.can_p2p_exchange_many((tx[:chunk_rows],), (chunk_rows,))
                    ):
                        rx_out = torch.empty_like(tx)
                        for off in range(0, rows, chunk_rows):
                            end = min(rows, off + chunk_rows)
                            cnt = end - off
                            tx_c = tx[off:end].contiguous()
                            if cnt == chunk_rows or dm.can_p2p_exchange_many(
                                (tx_c,), (cnt,)
                            ):
                                rx_views, wait_fn = dm.p2p_exchange_many_async(
                                    (tx_c,),
                                    recv_rows=(cnt,),
                                    stride_rows=(cnt,),
                                    stream=main_st,
                                )
                                wait_fn(main_st)
                                rx_out[off:end].copy_(rx_views[0])
                            else:
                                g_c = sp_allgather_bf16(tx_c)
                                rx_out[off:end].copy_(
                                    g_c[cnt : 2 * cnt] if rank == 0 else g_c[:cnt]
                                )
                        return rx_out
    gathered = sp_allgather_bf16(tx)
    return gathered[rows:] if rank == 0 else gathered[:rows]


def sp_p2p_swap_async_begin_bf16(
    to_peer: torch.Tensor,
) -> tuple[Any, ...]:
    """Begin symmetric TP=2 P2P exchange (`0-SM DirectMesh` for >4 MiB, `oneshot_ag` for <=4 MiB)."""
    from vllm.distributed import get_tensor_model_parallel_rank

    tx = to_peer if to_peer.is_contiguous() else to_peer.contiguous()
    if int(tx.numel()) > 0 and (int(tx.data_ptr()) & 15) != 0:
        tx = tx.clone()
    rows = int(tx.shape[0])
    if rows <= 0 or int(tx.numel()) == 0:
        return ("empty_p2p", tx)
    if not _ENABLE_ASYNC_SP_P2P or torch.cuda.is_current_stream_capturing():
        return ("sync_p2p", tx)

    ctx = _get_roce_sp_runtime()
    if ctx is not None and tx.dtype == torch.bfloat16:
        roce_comm, rt, _, _, _, _ = ctx
        if int(tx.nbytes) <= int(rt._slot_bytes):
            ag_state = sp_allgather_async_begin_bf16(tx)
            rank = int(get_tensor_model_parallel_rank())
            return ("ag_p2p", ag_state, rows, rank, tx)
        dm = getattr(roce_comm, "direct_mesh", None)
        if (
            dm is not None
            and hasattr(dm, "can_p2p_exchange_many")
            and hasattr(dm, "p2p_exchange_many_async")
            and dm.can_p2p_exchange_many((tx,), (rows,))
        ):
            main_st = torch.cuda.current_stream(tx.device)
            rx_views, wait_fn = dm.p2p_exchange_many_async(
                (tx,),
                recv_rows=(rows,),
                stride_rows=(rows,),
                stream=main_st,
            )
            return ("direct_mesh_p2p", wait_fn, rx_views[0], tx)
    return ("sync_p2p", tx)


def sp_p2p_swap_async_finish_bf16(
    p2p_state: tuple[Any, ...],
    *,
    discard: bool = False,
) -> torch.Tensor | None:
    """Finish symmetric TP=2 P2P exchange started by `sp_p2p_swap_async_begin_bf16`.

    Lifetime note: on the `> 4 MiB` `direct_mesh_p2p` path, the returned `rx_view` aliases
    DirectMesh's 2-half cyclic UMA arena (`_ex_parity ^= 1`). Callers must consume/copy out
    of `rx_view` on the current stream before starting subsequent DirectMesh exchanges.
    """
    mode = p2p_state[0]
    if mode == "empty_p2p":
        if discard:
            return None
        _, tx = p2p_state
        return tx.new_empty(tx.shape)
    if mode == "sync_p2p":
        if discard:
            return None
        _, tx = p2p_state
        return sp_p2p_swap_bf16(tx)
    if mode == "ag_p2p":
        ag_state, rows, rank = p2p_state[1], p2p_state[2], p2p_state[3]
        gathered = sp_allgather_async_finish_bf16(ag_state, discard=discard)
        if discard or gathered is None:
            return None
        return gathered[rows:] if rank == 0 else gathered[:rows]
    _, wait_fn, rx_view, _tx = p2p_state
    main_st = torch.cuda.current_stream(rx_view.device)
    wait_fn(main_st)
    return None if discard else rx_view


def compute_complementary_quarter_plan(
    full_num_tokens: int, m_half: int
) -> tuple[int, int, int, int]:
    """Return `(q_swap, q0_end, q2_end, q3_valid)` for 50.0%/50.0% causal TP=2 split.

    Rank 0 scores `[0 : q0_end) U [q2_end : full_num_tokens)` (`1/32 + 7/32 = 8/32`),
    Rank 1 scores `[q0_end : q2_end)` (`3/32 + 5/32 = 8/32`), exchanging only `q_swap`
    (`~M/4`) rows (`Q1 <-> Q3`).
    """
    if full_num_tokens < _SPARSE_SP_QUARTER_MIN_M or m_half < 16:
        return 0, m_half, 2 * m_half, 0
    q_swap = (m_half // 2) & ~7
    if q_swap <= 0:
        return 0, m_half, 2 * m_half, 0
    q0_end = m_half - q_swap
    q2_end = 2 * m_half - q_swap
    q3_valid = max(0, full_num_tokens - q2_end)
    if q3_valid <= 0:
        return 0, m_half, 2 * m_half, 0
    return q_swap, q0_end, q2_end, q3_valid


def _prefix_capped_kv_sum(n_rows: int, cap: int) -> int:
    if n_rows <= 0 or cap <= 0:
        return 0
    ramp = min(n_rows, cap)
    return (ramp * (ramp + 1)) // 2 + (n_rows - ramp) * cap


def compute_sparse_extend_balance_swap(
    full_num_tokens: int,
    m_half: int,
    topk_w: int = 2048,
    *,
    max_swap_rows: int | None = None,
) -> int:
    """Return 8-row-aligned `k_swap` swapping Rank-0 `[0:k_swap)` <-> Rank-1 tail `[r1_valid-k_swap:r1_valid)`.

    Balances capped `min(pos + 1, topk_w)` `32h` `sink_mla_extend_bf16` KV gathers & Tensor-Core work
    to `~50.00% / 50.00%` (`< 0.03%` skew across `4K`, `8K`, and `16K` at `k_swap = 600` rows) in O(1)
    closed-form integer arithmetic (`0` GPU-CPU syncs).
    """
    cap_rows = (
        _SPARSE_SP_EXTEND_MAX_SWAP_ROWS
        if max_swap_rows is None
        else max(0, (int(max_swap_rows) // 8) * 8)
    )
    if (
        cap_rows < 8
        or topk_w <= 0
        or full_num_tokens < max(_PREFILL_SP_MIN_M, 2049)
        or m_half < 16
    ):
        return 0
    r0_valid = min(m_half, full_num_tokens)
    r1_valid = max(0, full_num_tokens - m_half)
    max_k = min(r0_valid, r1_valid, cap_rows) & ~7
    if max_k < 8:
        return 0
    total_kv = _prefix_capped_kv_sum(full_num_tokens, topk_w)
    w0 = _prefix_capped_kv_sum(r0_valid, topk_w)
    w1 = total_kv - w0
    if w1 <= w0:
        return 0
    # Trigger only when Rank-1 straggler excess is >= 1/12 of Rank-1 KV work and >= 393,216 KV gathers.
    if (w1 - w0) < 393216 or (w1 - w0) * 12 < w1:
        return 0

    def _gain(k: int) -> int:
        r0_sent = _prefix_capped_kv_sum(k, topk_w)
        r1_sent = total_kv - _prefix_capped_kv_sum(full_num_tokens - k, topk_w)
        return r1_sent - r0_sent

    target = (w1 - w0) // 2
    lo_b, hi_b = 0, max_k // 8
    while lo_b < hi_b:
        mid_b = (lo_b + hi_b) // 2
        if _gain(mid_b * 8) < target:
            lo_b = mid_b + 1
        else:
            hi_b = mid_b
    best_k = lo_b * 8
    if lo_b > 0:
        prev_k = (lo_b - 1) * 8
        if abs((w1 - w0) - 2 * _gain(prev_k)) <= abs((w1 - w0) - 2 * _gain(best_k)):
            best_k = prev_k
    return best_k if _gain(best_k) > 0 else 0


def can_engram_sp_all2all(engram_layer: Any, x: torch.Tensor) -> bool:
    return (
        _ENABLE_PREFILL_SP
        and _ENABLE_ENGRAM_SP_ALL2ALL
        and engram_layer is not None
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and int(x.shape[0]) >= _PREFILL_SP_MIN_M
        and not torch.cuda.is_current_stream_capturing()
        and getattr(engram_layer, "_hy41_sp_proj_full_w_col", None) is not None
        and getattr(engram_layer, "_hy41_sp_proj_full_ws_row", None) is not None
    )


def _quantize_cat2_and_run_engram_w8a8_bf16(
    x_r0_half: torch.Tensor,
    x_r1_half: torch.Tensor,
    w_col: torch.Tensor,
    ws_row: torch.Tensor,
    w_row: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    m_half, k_tp = int(x_r0_half.shape[0]), int(x_r0_half.shape[1])
    k_full = 2 * k_tp
    n_dim = int(w_col.shape[1])
    if (
        _ENABLE_PREFILL_DENSE_W8A8
        and m_half >= _PREFILL_W8A8_MIN_M
        and (k_tp & 7) == 0
        and (k_full & 15) == 0
        and (n_dim & 15) == 0
        and x_r0_half.stride(1) == 1
        and x_r1_half.stride(1) == 1
        and w_col.is_cuda
        and w_col.dtype == torch.float8_e4m3fn
        and w_col.shape == (k_full, n_dim)
        and w_col.stride(0) == 1
        and (int(w_col.data_ptr()) & 15) == 0
        and (int(w_col.stride(1)) & 15) == 0
        and ws_row.is_cuda
        and ws_row.dtype == torch.float32
        and ws_row.shape == (1, n_dim)
        and ws_row.is_contiguous()
        and (
            bias is None
            or (
                bias.is_cuda
                and bias.dtype == torch.bfloat16
                and bias.is_contiguous()
                and bias.numel() == n_dim
            )
        )
        and has_sm121_op("per_token_fp8_quant_cat2_bf16_hy41")
    ):
        xq = torch.empty(
            (m_half, k_full), dtype=torch.float8_e4m3fn, device=x_r0_half.device
        )
        xs = torch.empty(
            (m_half, 1), dtype=torch.float32, device=x_r0_half.device
        )
        torch.ops.hy41_sm121.per_token_fp8_quant_cat2_bf16_hy41(
            x_r0_half, x_r1_half, xq, xs
        )
        return _run_rowwise_w8a8_gemm_bf16(xq, xs, w_col, ws_row, bias=bias)

    x_cat_half = torch.cat([x_r0_half, x_r1_half], dim=-1)
    out_half = try_linear_prefill_w8a8_bf16(x_cat_half, w_col, ws_row, bias=bias)
    if out_half is None and w_row is not None:
        out_half = try_linear_w8a16_ptpc_bf16(
            x_cat_half, w_row, ws_row.view(-1), bias=bias
        )
    return out_half


def run_engram_sp_all2all_proj_bf16(
    engram_layer: Any,
    x: torch.Tensor,
) -> torch.Tensor | None:
    """1/20-wire pre-`proj` `[M/2, 768]` async P2P + 0-`torch.cat` `Z4` W8A8 `proj`."""
    global _INFLIGHT_ENGRAM_SP_P2P
    inflight_p2p = _INFLIGHT_ENGRAM_SP_P2P
    if inflight_p2p is not None:
        _INFLIGHT_ENGRAM_SP_P2P = None
    if not can_engram_sp_all2all(engram_layer, x):
        if inflight_p2p is not None:
            sp_p2p_swap_async_finish_bf16(inflight_p2p[4], discard=True)
        return None
    w_col: torch.Tensor = engram_layer._hy41_sp_proj_full_w_col
    ws_row: torch.Tensor = engram_layer._hy41_sp_proj_full_ws_row
    w_row: torch.Tensor | None = getattr(
        engram_layer, "_hy41_sp_proj_full_w_row", None
    )
    bias: torch.Tensor | None = getattr(engram_layer, "_hy41_sp_proj_full_bias", None)
    rows, k_tp = int(x.shape[0]), int(x.shape[1])
    if int(w_col.shape[0]) != 2 * k_tp:
        if inflight_p2p is not None:
            sp_p2p_swap_async_finish_bf16(inflight_p2p[4], discard=True)
        return None

    from vllm.distributed import get_tensor_model_parallel_rank

    rank = int(get_tensor_model_parallel_rank())
    if (
        inflight_p2p is not None
        and inflight_p2p[0] is engram_layer
        and inflight_p2p[1] == int(x.data_ptr())
        and inflight_p2p[2] == rows
    ):
        own_half = inflight_p2p[3]
        p2p_state: tuple[Any, ...] | None = inflight_p2p[4]
        try:
            _p2p, p2p_state = p2p_state, None
            from_peer = sp_p2p_swap_async_finish_bf16(_p2p)
            assert from_peer is not None
            x_r0_half = own_half if rank == 0 else from_peer
            x_r1_half = from_peer if rank == 0 else own_half
            return _quantize_cat2_and_run_engram_w8a8_bf16(
                x_r0_half, x_r1_half, w_col, ws_row, w_row, bias
            )
        finally:
            if p2p_state is not None:
                sp_p2p_swap_async_finish_bf16(p2p_state, discard=True)

    if inflight_p2p is not None:
        sp_p2p_swap_async_finish_bf16(inflight_p2p[4], discard=True)

    m_pad = (rows + 1) & ~1
    if m_pad != rows:
        x_even = x.new_empty((m_pad, k_tp))
        x_even[:rows].copy_(x)
        x_even[rows:].zero_()
    else:
        x_even = x if x.is_contiguous() else x.contiguous()
    m_half = m_pad // 2
    own_half = x_even[:m_half] if rank == 0 else x_even[m_half:m_pad]
    to_peer = x_even[m_half:m_pad] if rank == 0 else x_even[:m_half]
    p2p_state = sp_p2p_swap_async_begin_bf16(to_peer)
    try:
        _p2p, p2p_state = p2p_state, None
        from_peer = sp_p2p_swap_async_finish_bf16(_p2p)
        assert from_peer is not None
        x_r0_half = own_half if rank == 0 else from_peer
        x_r1_half = from_peer if rank == 0 else own_half
        return _quantize_cat2_and_run_engram_w8a8_bf16(
            x_r0_half, x_r1_half, w_col, ws_row, w_row, bias
        )
    finally:
        if p2p_state is not None:
            sp_p2p_swap_async_finish_bf16(p2p_state, discard=True)


def run_engram_sp_split_lookup_proj_bf16(
    engram_layer: Any,
    local_hashes: torch.Tensor,
) -> torch.Tensor | None:
    """Standalone end-to-end O5a/O5b + Z4 FlashEngram SP lookup + async P2P + cat2 W8A8 proj."""
    meta = getattr(engram_layer, "_hy41_lookup_meta", None)
    if meta is None:
        return None
    table, scales, vocab_start, vocab_end, gamma, dtype = meta[:6]
    set_active_engram_layer(engram_layer, local_hashes, sequence_parallel=True)
    try:
        x = try_engram_lookup_norm_bf16(
            table, scales, local_hashes, vocab_start, vocab_end, gamma, dtype
        )
        if x is None:
            return None
        return run_engram_sp_all2all_proj_bf16(engram_layer, x)
    finally:
        set_active_engram_layer(None)


def _get_sp_final_gather_offs64(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    idx = device.index or 0
    buf = _SP_FINAL_GATHER_OFFS_CACHE.get(idx)
    if buf is None or buf.dtype != dtype or buf.device != device:
        buf = torch.arange(64, device=device, dtype=dtype).unsqueeze(0)
        _SP_FINAL_GATHER_OFFS_CACHE[idx] = buf
    return buf


def clear_sp_final_gather_plan() -> None:
    global _SP_FINAL_GATHER_PLAN
    _SP_FINAL_GATHER_PLAN = None


def arm_sp_final_gather_plan(
    input_batch: Any,
    model_state: Any = None,
    *,
    prompt_logprob_worker: Any = None,
    is_pooling_model: bool = False,
    has_aux_output: bool = False,
    has_pcp: bool = False,
    sampler: Any = None,
    dummy_run: bool = False,
) -> None:
    """Arm Layer-41 selective tail (`<=64` rows/req) + `logits_indices` gather when prompt_logprobs is off."""
    global _SP_FINAL_GATHER_PLAN
    _SP_FINAL_GATHER_PLAN = None
    if (
        not _ENABLE_SP_FINAL_TAIL_GATHER
        or dummy_run
        or input_batch is None
        or is_pooling_model
        or has_aux_output
        or has_pcp
        or getattr(input_batch, "pcp", None) is not None
        or bool(getattr(model_state, "is_pooling_model", False))
        or getattr(getattr(model_state, "model_config", None), "runner_type", None)
        == "pooling"
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    num_toks = int(getattr(input_batch, "num_tokens", 0))
    num_toks_pad = int(getattr(input_batch, "num_tokens_after_padding", num_toks))
    if max(num_toks, num_toks_pad) < _PREFILL_SP_MIN_M:
        return
    num_reqs = int(getattr(input_batch, "num_reqs", 0))
    if num_reqs <= 0 or num_reqs > 64:
        return
    req_ids = getattr(input_batch, "req_ids", None)
    idx_map_np = getattr(input_batch, "idx_mapping_np", None)
    prompt_lp_ids = getattr(model_state, "_prompt_lp_req_ids", None)
    if req_ids is not None and prompt_lp_ids:
        if any(rid in prompt_lp_ids for rid in req_ids[:num_reqs]):
            return
    if bool(getattr(input_batch, "has_prompt_logprobs", False)):
        return
    if prompt_logprob_worker is not None:
        # Upstream vLLM V1 PromptLogprobsWorker uses NumPy arrays (`uses_prompt_logprobs`,
        # `num_prompt_logprobs`) and per-req_id dicts (`in_progress_prompt_logprobs`,
        # `token_id_scores`). Never evaluate `bool(ndarray)` directly (raises ValueError).
        uses_arr = getattr(prompt_logprob_worker, "uses_prompt_logprobs", None)
        if isinstance(uses_arr, np.ndarray):
            if idx_map_np is not None and len(idx_map_np) >= num_reqs:
                valid_slots = idx_map_np[:num_reqs]
                valid_slots = valid_slots[valid_slots >= 0]
                if valid_slots.size > 0 and bool(np.any(uses_arr[valid_slots])):
                    return
            elif bool(np.any(uses_arr)):
                return
        num_lp_arr = getattr(prompt_logprob_worker, "num_prompt_logprobs", None)
        if isinstance(num_lp_arr, np.ndarray):
            if idx_map_np is not None and len(idx_map_np) >= num_reqs:
                valid_slots = idx_map_np[:num_reqs]
                valid_slots = valid_slots[valid_slots >= 0]
                if valid_slots.size > 0 and bool(np.any(num_lp_arr[valid_slots] > 0)):
                    return
            elif bool(np.any(num_lp_arr > 0)):
                return
        for attr in (
            "in_progress_prompt_logprobs",
            "token_id_scores",
            "requests",
            "in_progress",
            "req_ids",
            "prompt_logprobs",
            "num_prompt_logprobs",
        ):
            active_lps = getattr(prompt_logprob_worker, attr, None)
            if active_lps is None or isinstance(active_lps, np.ndarray):
                continue
            if isinstance(active_lps, torch.Tensor):
                if int(active_lps.numel()) > 0:
                    return
                continue
            if active_lps:
                if (
                    req_ids is None
                    or not hasattr(active_lps, "__contains__")
                    or any(rid in active_lps for rid in req_ids[:num_reqs])
                ):
                    return
    qsl = getattr(input_batch, "query_start_loc", None)
    logits_idx = getattr(input_batch, "logits_indices", None)
    if (
        not isinstance(qsl, torch.Tensor)
        or not isinstance(logits_idx, torch.Tensor)
        or not qsl.is_cuda
        or not logits_idx.is_cuda
        or int(qsl.numel()) < num_reqs + 1
        or int(logits_idx.ndim) != 1
        or int(logits_idx.numel()) > num_reqs * 64
    ):
        return

    # True vLLM V1 pure-intermediate prefill chunk detection (0 GPU syncs):
    # In vLLM V1 GPUModelRunner, generative models always populate logits_indices (numel >= num_reqs)
    # and suppress intermediate-chunk sampling inside _get_num_sampled_and_rejected_kernel when
    # seq_len < prefill_len. Detect that on CPU via (num_computed_prefill_tokens_np + num_scheduled_tokens
    # < prefill_len_np) for all active requests when num_draft_tokens == 0 and no sampler observer
    # (compute_nans, trace_replay_state, return_sampling_mask, structured_outputs) needs real logits.
    sampler_allows_skip = sampler is None or (
        not bool(getattr(sampler, "compute_nans", False))
        and getattr(sampler, "trace_replay_state", None) is None
        and not bool(getattr(sampler, "return_sampling_mask", False))
    )
    is_intermediate_chunk = False
    if (
        _ENABLE_SP_SKIP_INTERMEDIATE_GATHER
        and sampler_allows_skip
        and int(getattr(input_batch, "num_draft_tokens", 0)) == 0
        and not bool(getattr(input_batch, "has_structured_output_reqs", False))
    ):
        if int(logits_idx.numel()) == 0:
            is_intermediate_chunk = True
        else:
            is_pref = getattr(input_batch, "is_prefilling_np", None)
            comp_pref = getattr(input_batch, "num_computed_prefill_tokens_np", None)
            sched_toks = getattr(input_batch, "num_scheduled_tokens", None)
            pref_len = getattr(input_batch, "prefill_len_np", None)
            if (
                isinstance(is_pref, np.ndarray)
                and isinstance(comp_pref, np.ndarray)
                and isinstance(sched_toks, np.ndarray)
                and isinstance(pref_len, np.ndarray)
                and len(is_pref) >= num_reqs
                and len(comp_pref) >= num_reqs
                and len(sched_toks) >= num_reqs
                and len(pref_len) >= num_reqs
            ):
                if bool(np.all(is_pref[:num_reqs])) and bool(
                    np.all(
                        comp_pref[:num_reqs].astype(np.int64)
                        + sched_toks[:num_reqs].astype(np.int64)
                        < pref_len[:num_reqs].astype(np.int64)
                    )
                ):
                    is_intermediate_chunk = True

    _SP_FINAL_GATHER_PLAN = (
        (num_toks, num_toks_pad),
        num_reqs,
        qsl[: num_reqs + 1],
        logits_idx,
        is_intermediate_chunk,
    )


def sp_can_skip_intermediate_chunk_sync(full_num_tokens: int) -> bool:
    """Return True when an armed SP prefill chunk produces zero sampled tokens (pure intermediate chunk)."""
    plan = _SP_FINAL_GATHER_PLAN
    if (
        not _ENABLE_SP_SKIP_INTERMEDIATE_GATHER
        or not _ENABLE_SP_FINAL_TAIL_GATHER
        or plan is None
        or full_num_tokens <= 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    valid_counts, _num_reqs, _qsl, _logits_idx, is_intermediate_chunk = plan
    return full_num_tokens in valid_counts and bool(is_intermediate_chunk)


def sp_final_gather_bf16(out_half: torch.Tensor, num_toks: int) -> torch.Tensor:
    """Gather only required Layer-41 tail + `logits_indices` rows (`0-ULP` bit-exact, `0` CPU syncs)."""
    global _SP_FINAL_GATHER_PLAN
    plan = _SP_FINAL_GATHER_PLAN
    _SP_FINAL_GATHER_PLAN = None
    if (
        plan is None
        or not _ENABLE_SP_FINAL_TAIL_GATHER
        or out_half.ndim != 2
        or out_half.dtype != torch.bfloat16
        or num_toks <= 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return sp_allgather_bf16(out_half)[:num_toks]

    valid_counts, num_reqs, qsl, logits_idx, is_intermediate_chunk = plan
    m_half, cols = int(out_half.shape[0]), int(out_half.shape[1])
    if (
        num_toks not in valid_counts
        or m_half <= 0
        or 2 * m_half < num_toks
        or qsl.device != out_half.device
        or logits_idx.device != out_half.device
    ):
        return sp_allgather_bf16(out_half)[:num_toks]

    num_logits = int(logits_idx.numel())
    if _ENABLE_SP_SKIP_INTERMEDIATE_GATHER and is_intermediate_chunk:
        # Pure intermediate prefill chunk: all requests satisfy seq_len < prefill_len so
        # _get_num_sampled_and_rejected_kernel discards sampled tokens (num_sampled = 0),
        # while GPUModelRunner.sample() and DFly speculator.propose() (active = False) may still
        # read row 0, up to 64 tail rows/req (including query_end - 1), and logits_indices.
        # Zeroing only those rows prevents heap NaN/Inf divergence at 0 RoCE wire cost!
        out = out_half.new_empty((num_toks, cols))
        out[0].zero_()
        qs = qsl[:num_reqs].unsqueeze(1)
        qe = qsl[1 : num_reqs + 1].unsqueeze(1)
        offs = _get_sp_final_gather_offs64(qsl.device, qsl.dtype)
        tail_rows = (
            torch.maximum(qe - 1 - offs, qs).clamp(0, num_toks - 1).reshape(-1).long()
        )
        out.index_fill_(0, tail_rows, 0.0)
        if num_logits > 0:
            l_rows = logits_idx.clamp(0, num_toks - 1).long()
            out.index_fill_(0, l_rows, 0.0)
        return out
    r_count = num_reqs * 64 + num_logits
    if r_count <= 0 or r_count >= m_half:
        return sp_allgather_bf16(out_half)[:num_toks]

    from vllm.distributed import get_tensor_model_parallel_rank

    rank = int(get_tensor_model_parallel_rank())
    qs = qsl[:num_reqs].unsqueeze(1)
    qe = qsl[1 : num_reqs + 1].unsqueeze(1)
    offs = _get_sp_final_gather_offs64(qsl.device, qsl.dtype)
    tail_rows = torch.maximum(qe - 1 - offs, qs).clamp(0, num_toks - 1).reshape(-1)
    if num_logits > 0:
        l_rows = logits_idx.to(dtype=qsl.dtype).clamp(0, num_toks - 1)
        rids = torch.cat([tail_rows, l_rows], dim=0)
    else:
        rids = tail_rows

    local_idx = (rids - rank * m_half).clamp(0, m_half - 1).long()
    local_vals = out_half.index_select(0, local_idx)
    gathered = sp_allgather_bf16(local_vals)
    from_r0 = (rids < m_half).unsqueeze(1)
    chosen = torch.where(from_r0, gathered[:r_count], gathered[r_count : 2 * r_count])

    # Redirect any duplicate row indices to distinct scratch rows [num_toks, num_toks + r_count)
    # so index_copy_ performs strictly 1-to-1 single-writer stores with zero CPU syncs.
    rids_long = rids.long()
    sorted_rids, perm = torch.sort(rids_long)
    sorted_chosen = chosen.index_select(0, perm)
    if r_count > 1:
        is_dup = torch.zeros((r_count,), dtype=torch.bool, device=out_half.device)
        is_dup[1:] = sorted_rids[1:] == sorted_rids[:-1]
        scratch_ids = num_toks + torch.arange(
            r_count, device=out_half.device, dtype=torch.long
        )
        unique_dst = torch.where(is_dup, scratch_ids, sorted_rids)
    else:
        unique_dst = sorted_rids

    full_out = out_half.new_empty((num_toks + r_count, cols))
    full_out.index_copy_(0, unique_dst, sorted_chosen)
    return full_out[:num_toks]


def _lookup_attn_metadata_for_mla(mla_layer: Any) -> Any | None:
    from vllm.forward_context import get_forward_context

    attn_meta_raw = get_forward_context().attn_metadata
    if attn_meta_raw is None:
        return None
    layer_name = getattr(mla_layer, "layer_name", "")
    if isinstance(attn_meta_raw, dict):
        return attn_meta_raw.get(layer_name)
    if isinstance(attn_meta_raw, list) and attn_meta_raw:
        return attn_meta_raw[0].get(layer_name)
    return attn_meta_raw


def can_swa_sp_full_heads(attn_layer: Any, full_num_tokens: int) -> bool:
    if (
        not _ENABLE_PREFILL_SP
        or not _ENABLE_SWA_SP_FULL_HEADS
        or not _ENABLE_PREFILL_DENSE_W8A8
        or full_num_tokens < _PREFILL_SP_MIN_M
        or ((full_num_tokens + 1) // 2) < _PREFILL_W8A8_MIN_M
        or torch.cuda.is_current_stream_capturing()
        or not getattr(attn_layer, "is_window_layer", False)
        or getattr(attn_layer, "use_hpc_gated_mla", False)
        or getattr(attn_layer, "_hy41_sp_qb_w_col", None) is None
        or getattr(attn_layer, "_hy41_sp_qb_ws_row", None) is None
        or getattr(attn_layer, "_hy41_sp_qkv_gate_w_col", None) is None
        or getattr(attn_layer, "_hy41_sp_qkv_gate_ws_row", None) is None
        or getattr(attn_layer, "rotary_emb", None) is None
        or getattr(attn_layer, "q_a_layernorm", None) is None
        or getattr(attn_layer, "kv_a_layernorm", None) is None
        or not has_sm121_op("swa_sink_mha_prefill_bf16_offset")
        or not has_sm121_op("fused_sigmoid_gate_mul_fp8_quant_bf16")
    ):
        return False
    o_proj = getattr(attn_layer, "o_proj", None)
    mla_attn = getattr(attn_layer, "mla_attn", None)
    if (
        o_proj is None
        or mla_attn is None
        or (
            (
                getattr(o_proj, "_hy41_sp_o_full_w_col", None) is None
                or getattr(o_proj, "_hy41_sp_o_full_ws_row", None) is None
            )
            and (
                getattr(o_proj, "_hy41_w_col", None) is None
                or getattr(o_proj, "_hy41_ws_row", None) is None
                or getattr(o_proj, "_hy41_sp_o_peer_w_col", None) is None
                or getattr(o_proj, "_hy41_sp_o_peer_ws_row", None) is None
            )
        )
        or getattr(mla_attn, "_hy41_sp_w_kv_mha_col", None) is None
        or getattr(mla_attn, "_hy41_sp_w_kv_mha_scale", None) is None
        or getattr(mla_attn, "sliding_window", None) != 512
        or int(getattr(mla_attn, "num_heads", 0)) != 32
    ):
        return False
    meta = _lookup_attn_metadata_for_mla(mla_attn)
    if meta is None:
        return False
    num_actual = int(getattr(meta, "num_actual_tokens", 0))
    if num_actual != full_num_tokens:
        return False
    num_decodes, _, need_prefix = _eff_prefill_seq_info(meta, num_actual)
    if num_decodes != 0:
        return False
    if need_prefix and not _valid_swa_prefix_inputs(
        getattr(mla_attn, "kv_cache", None),
        meta,
        int(getattr(meta, "num_reqs", 0)),
    ):
        return False
    return can_swa_sink_mha_prefill(mla_attn, meta, num_actual)


def _detect_vllm_fp8_ds_mla_scale_mode(device: torch.device) -> int:
    """Self-verifying boot probe matching upstream vLLM `concat_and_cache_mla` byte-for-byte.

    Returns:
      `0`: raw `fmaxf(max_abs / 448.0f, FLT_MIN)` scale (`0-ULP` verified)
      `1`: `exp2f(ceilf(log2f(fmaxf(max_abs / 448.0f, 1e-4f))))` scale (`0-ULP` verified)
      `-1`: fail-closed fallback to legacy BF16 `mla_attn.update_kv_cache`
    """
    mode_env = _FP8_DS_MLA_SCALE_MODE_ENV
    if mode_env in ("flt_min", "0", "raw"):
        return 0
    if mode_env in ("pow2", "1", "ue8m0"):
        return 1
    if mode_env in ("off", "disable", "disabled", "-1"):
        return -1

    dev_idx = -1 if device.index is None else int(device.index)
    cached = _FP8_DS_MLA_SCALE_MODE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if (
        not device.type == "cuda"
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("fused_mrope_norm_hy41_bf16")
        or not has_sm121_op("fused_mrope_norm_kv_fp8_ds_mla_hy41")
    ):
        return -1

    cache_ops = getattr(torch.ops, "_C_cache_ops", None)
    concat_fn = getattr(cache_ops, "concat_and_cache_mla", None) if cache_ops is not None else None
    if concat_fn is None:
        _FP8_DS_MLA_SCALE_MODE_CACHE[dev_idx] = -1
        return -1

    try:
        g = torch.Generator(device="cpu")
        g.manual_seed(18022026)
        q_c = torch.randn((4, 1024), generator=g, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )
        kv_lora = (
            torch.randn((4, 576), generator=g, dtype=torch.float32) * 3.7
        ).to(device=device, dtype=torch.bfloat16)
        kv_lora[1, :512].mul_(1e-7)
        kv_lora[2, :512].zero_()
        q_nw = torch.ones((1024,), dtype=torch.bfloat16, device=device)
        kv_nw = torch.linspace(0.5, 1.5, 512, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )
        rpos = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
        cs = torch.randn((8, 64), generator=g, dtype=torch.float32).to(
            device=device, dtype=torch.float32
        )
        q_ref = torch.empty((4, 1024), dtype=torch.bfloat16, device=device)
        kv_ref = torch.empty((4, 512), dtype=torch.bfloat16, device=device)
        kpe_ref = torch.empty((4, 1, 64), dtype=torch.bfloat16, device=device)
        torch.ops.hy41_sm121.fused_mrope_norm_hy41_bf16(
            q_c, kv_lora, q_nw, kv_nw, rpos, cs, 1e-6, 1e-6, q_ref, kv_ref, kpe_ref
        )

        kv_cache_ref = torch.zeros((1, 64, 656), dtype=torch.uint8, device=device)
        slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
        one_scale = torch.ones((1,), dtype=torch.float32, device=device)
        kpe_2d = kpe_ref.squeeze(1)
        try:
            concat_fn(kv_ref, kpe_2d, kv_cache_ref, slots, "fp8_ds_mla", one_scale, False)
        except TypeError:
            concat_fn(kv_ref, kpe_2d, kv_cache_ref, slots, "fp8_ds_mla", one_scale)
        target_u8 = kv_cache_ref[0, :4]

        q_cand = torch.empty_like(q_ref)
        pack_cand = torch.empty((4, 656), dtype=torch.uint8, device=device)
        for cand_mode, pow2_flag in ((0, False), (1, True)):
            torch.ops.hy41_sm121.fused_mrope_norm_kv_fp8_ds_mla_hy41(
                q_c,
                kv_lora,
                q_nw,
                kv_nw,
                rpos,
                cs,
                1e-6,
                1e-6,
                pow2_flag,
                q_cand,
                None,
                pack_cand,
            )
            if torch.equal(q_cand.view(torch.int16), q_ref.view(torch.int16)) and torch.equal(
                pack_cand, target_u8
            ):
                _FP8_DS_MLA_SCALE_MODE_CACHE[dev_idx] = cand_mode
                return cand_mode
        import logging

        logging.getLogger(__name__).warning(
            "HY41 direct fp8_ds_mla KV boot probe did not match byte-for-byte on dev=%d; "
            "falling back to legacy update_kv_cache.",
            dev_idx,
        )
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "HY41 direct fp8_ds_mla KV boot probe failed on dev=%d (%s); "
            "falling back to legacy update_kv_cache.",
            dev_idx,
            exc,
        )

    _FP8_DS_MLA_SCALE_MODE_CACHE[dev_idx] = -1
    return -1


def _resolve_direct_fp8_ds_mla_kv_target(
    attn_layer: Any,
    mla_attn: Any,
    meta: Any,
    fwd_ctx: Any,
    m_half: int,
    full_num_tokens: int,
    rope_pos: torch.Tensor,
    cos_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, int, bool] | None:
    """Validate & return `(kv_u8_rows, layer_slots, block_size, block_stride_rows, pow2_scale)`."""
    if (
        not _ENABLE_DIRECT_KV_FP8_DS_MLA
        or not _ENABLE_MROPE_NORM
        or m_half <= 0
        or full_num_tokens <= 0
        or torch.cuda.is_current_stream_capturing()
        or not getattr(mla_attn, "use_direct_call", True)
        or getattr(mla_attn, "kv_cache_dtype", "") != "fp8_ds_mla"
        or getattr(mla_attn, "hisparse_cache", None) is not None
        or not has_sm121_op("fused_mrope_norm_kv_fp8_ds_mla_hy41")
        or not has_sm121_op("scatter_fp8_ds_mla_2half_slots_hy41")
    ):
        return None
    k_scale_f = getattr(mla_attn, "_k_scale_float", None)
    if k_scale_f is not None and float(k_scale_f) != 1.0:
        return None
    q_lora_rank = int(getattr(attn_layer, "q_lora_rank", 0))
    q_nw = getattr(getattr(attn_layer, "q_a_layernorm", None), "weight", None)
    kv_nw = getattr(getattr(attn_layer, "kv_a_layernorm", None), "weight", None)
    if (
        q_lora_rank not in (1024, 1536)
        or not isinstance(q_nw, torch.Tensor)
        or not isinstance(kv_nw, torch.Tensor)
        or not q_nw.is_cuda
        or not kv_nw.is_cuda
        or q_nw.dtype != torch.bfloat16
        or kv_nw.dtype != torch.bfloat16
        or not q_nw.is_contiguous()
        or not kv_nw.is_contiguous()
        or int(q_nw.numel()) != q_lora_rank
        or int(kv_nw.numel()) != 512
        or not rope_pos.is_cuda
        or rope_pos.ndim != 1
        or not rope_pos.is_contiguous()
        or int(rope_pos.shape[0]) < m_half
        or rope_pos.dtype not in (torch.int64, torch.int32)
        or not cos_sin.is_cuda
        or cos_sin.ndim != 2
        or int(cos_sin.shape[0]) <= 0
        or int(cos_sin.shape[1]) != 64
        or int(cos_sin.stride(1)) != 1
        or cos_sin.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    slot_map_dict = getattr(fwd_ctx, "slot_mapping", None)
    layer_slots = (
        slot_map_dict.get(mla_attn.layer_name)
        if isinstance(slot_map_dict, dict)
        else slot_map_dict
    )
    kv_cache = getattr(mla_attn, "kv_cache", None)
    block_size = int(getattr(meta, "block_size", 0))
    if (
        not isinstance(layer_slots, torch.Tensor)
        or not layer_slots.is_cuda
        or not layer_slots.is_contiguous()
        or layer_slots.ndim != 1
        or int(layer_slots.shape[0]) < full_num_tokens
        or layer_slots.dtype not in (torch.int64, torch.int32)
        or not isinstance(kv_cache, torch.Tensor)
        or not kv_cache.is_cuda
        or int(kv_cache.numel()) <= 0
        or block_size <= 0
        or block_size > 2147483647
    ):
        return None
    scale_mode = _detect_vllm_fp8_ds_mla_scale_mode(kv_cache.device)
    if scale_mode < 0:
        return None
    try:
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        kv_rows_cache, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
        kv_u8 = kv_rows_cache.view(torch.uint8)
        bsr = int(block_stride_rows)
        if (
            bsr < block_size
            or bsr > 2147483647
            or kv_u8.ndim != 2
            or int(kv_u8.shape[1]) != 656
            or int(kv_u8.stride(1)) != 1
            or int(kv_u8.stride(0)) < 656
            or (int(kv_u8.data_ptr()) & 15) != 0
            or (int(kv_u8.stride(0)) & 15) != 0
        ):
            return None
        return kv_u8, layer_slots, block_size, bsr, (scale_mode == 1)
    except Exception:
        return None


def _copy_swa_kpe_range_from_2half_fp8(
    r0_kpe: torch.Tensor,
    r1_kpe: torch.Tensor,
    m_half: int,
    lo: int,
    hi: int,
    dst: torch.Tensor | None = None,
) -> torch.Tensor:
    """Slice or copy `[lo:hi, 64]` BF16 `k_pe` from 16B-aligned 2-half `fp8_ds_mla` views."""
    rows = hi - lo
    if hi <= m_half and dst is None:
        return r0_kpe[lo:hi]
    if lo >= m_half and dst is None:
        return r1_kpe[lo - m_half : hi - m_half]
    out = (
        dst
        if dst is not None
        else torch.empty((rows, 64), dtype=torch.bfloat16, device=r0_kpe.device)
    )
    if hi <= m_half:
        out.copy_(r0_kpe[lo:hi])
    elif lo >= m_half:
        out.copy_(r1_kpe[lo - m_half : hi - m_half])
    else:
        n0 = m_half - lo
        out[:n0].copy_(r0_kpe[lo:m_half])
        out[n0:rows].copy_(r1_kpe[: hi - m_half])
    return out


def _fused_mrope_norm_kv_ptpc_hy41(
    q_c: torch.Tensor,
    kv_lora: torch.Tensor,
    q_norm_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    rope_pos: torch.Tensor,
    cos_sin: torch.Tensor,
    q_eps: float,
    kv_eps: float,
    pow2_scale: bool,
    *,
    q_bf16_out: torch.Tensor | None,
    qc_fp8_out: torch.Tensor,
    qc_scale_out: torch.Tensor,
    kv_bf16_out: torch.Tensor | None,
    kv_ptpc_fp8_out: torch.Tensor | None,
    kv_ptpc_scale_out: torch.Tensor | None,
    kv_cache_fp8_out: torch.Tensor,
) -> bool:
    """Wave 18.4 W18.4-P2 register-direct PTPC FP8 mrope_norm + fp8_ds_mla pack."""
    if (
        not _ENABLE_MROPE_NORM_PTPC_FP8
        or not _has_live_sm121_op("fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41")
    ):
        return False
    if (
        not q_c.is_cuda
        or q_c.dtype != torch.bfloat16
        or q_c.ndim != 2
        or int(q_c.shape[1]) not in (1024, 1536)
        or q_c.stride(1) != 1
        or int(q_c.stride(0)) < int(q_c.shape[1])
        or (int(q_c.stride(0)) & 7) != 0
        or (int(q_c.data_ptr()) & 15) != 0
        or not kv_lora.is_cuda
        or kv_lora.device != q_c.device
        or kv_lora.ndim != 2
        or int(kv_lora.shape[0]) != int(q_c.shape[0])
        or int(kv_lora.shape[1]) != 576
        or kv_lora.dtype != torch.bfloat16
        or kv_lora.stride(1) != 1
        or int(kv_lora.stride(0)) < 576
        or (int(kv_lora.stride(0)) & 7) != 0
        or (int(kv_lora.data_ptr()) & 15) != 0
        or not q_norm_w.is_cuda
        or q_norm_w.device != q_c.device
        or not kv_norm_w.is_cuda
        or kv_norm_w.device != q_c.device
        or q_norm_w.dtype != torch.bfloat16
        or kv_norm_w.dtype != torch.bfloat16
        or not q_norm_w.is_contiguous()
        or not kv_norm_w.is_contiguous()
        or int(q_norm_w.numel()) != int(q_c.shape[1])
        or int(kv_norm_w.numel()) != 512
    ):
        return False
    rows = int(q_c.shape[0])
    dev = q_c.device
    if rows <= 0:
        return False
    if (
        not rope_pos.is_cuda
        or rope_pos.device != dev
        or rope_pos.ndim != 1
        or not rope_pos.is_contiguous()
        or int(rope_pos.shape[0]) < rows
        or rope_pos.dtype not in (torch.int64, torch.int32)
        or not cos_sin.is_cuda
        or cos_sin.device != dev
        or cos_sin.ndim != 2
        or int(cos_sin.shape[0]) <= 0
        or int(cos_sin.shape[1]) != 64
        or cos_sin.stride(1) != 1
        or cos_sin.dtype not in (torch.bfloat16, torch.float32)
        or not qc_fp8_out.is_cuda
        or qc_fp8_out.device != dev
        or not qc_fp8_out.is_contiguous()
        or qc_fp8_out.dtype != torch.float8_e4m3fn
        or tuple(qc_fp8_out.shape) != (rows, int(q_c.shape[1]))
        or (int(qc_fp8_out.data_ptr()) & 15) != 0
        or not qc_scale_out.is_cuda
        or qc_scale_out.device != dev
        or not qc_scale_out.is_contiguous()
        or qc_scale_out.dtype != torch.float32
        or int(qc_scale_out.numel()) != rows
        or (int(qc_scale_out.data_ptr()) & 3) != 0
    ):
        return False
    if q_bf16_out is not None and (
        not q_bf16_out.is_cuda
        or q_bf16_out.device != dev
        or not q_bf16_out.is_contiguous()
        or q_bf16_out.dtype != torch.bfloat16
        or tuple(q_bf16_out.shape) != (rows, int(q_c.shape[1]))
        or (int(q_bf16_out.data_ptr()) & 15) != 0
    ):
        return False
    if kv_bf16_out is not None and (
        not kv_bf16_out.is_cuda
        or kv_bf16_out.device != dev
        or not kv_bf16_out.is_contiguous()
        or kv_bf16_out.dtype != torch.bfloat16
        or tuple(kv_bf16_out.shape) != (rows, 512)
        or (int(kv_bf16_out.data_ptr()) & 15) != 0
    ):
        return False
    if (kv_ptpc_fp8_out is None) != (kv_ptpc_scale_out is None):
        return False
    if kv_ptpc_fp8_out is not None and (
        not kv_ptpc_fp8_out.is_cuda
        or kv_ptpc_fp8_out.device != dev
        or kv_ptpc_fp8_out.ndim != 2
        or int(kv_ptpc_fp8_out.shape[0]) != rows
        or int(kv_ptpc_fp8_out.shape[1]) != 512
        or kv_ptpc_fp8_out.stride(1) != 1
        or int(kv_ptpc_fp8_out.stride(0)) < 512
        or (int(kv_ptpc_fp8_out.stride(0)) & 15) != 0
        or (int(kv_ptpc_fp8_out.data_ptr()) & 15) != 0
        or kv_ptpc_fp8_out.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or not kv_ptpc_scale_out.is_cuda
        or kv_ptpc_scale_out.device != dev
        or not kv_ptpc_scale_out.is_contiguous()
        or kv_ptpc_scale_out.dtype != torch.float32
        or int(kv_ptpc_scale_out.numel()) != rows
        or (int(kv_ptpc_scale_out.data_ptr()) & 3) != 0
    ):
        return False
    pack_elem = int(kv_cache_fp8_out.element_size())
    if (
        not kv_cache_fp8_out.is_cuda
        or kv_cache_fp8_out.device != dev
        or kv_cache_fp8_out.ndim != 2
        or int(kv_cache_fp8_out.shape[0]) != rows
        or kv_cache_fp8_out.stride(1) != 1
        or (
            kv_cache_fp8_out.dtype == torch.uint8
            and int(kv_cache_fp8_out.shape[1]) != 656
        )
        or (
            kv_cache_fp8_out.dtype == torch.bfloat16
            and int(kv_cache_fp8_out.shape[1]) != 328
        )
        or kv_cache_fp8_out.dtype not in (torch.uint8, torch.bfloat16)
        or (int(kv_cache_fp8_out.stride(0)) * pack_elem) < 656
        or ((int(kv_cache_fp8_out.stride(0)) * pack_elem) & 15) != 0
        or (int(kv_cache_fp8_out.data_ptr()) & 15) != 0
    ):
        return False
    kv_c = kv_lora[:, :512]
    k_pe = kv_lora[:, 512:576]
    torch.ops.hy41_sm121.fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41(
        q_c,
        q_norm_w,
        kv_c,
        kv_norm_w,
        k_pe,
        cos_sin,
        rope_pos,
        q_bf16_out,
        qc_fp8_out,
        qc_scale_out,
        kv_bf16_out,
        kv_ptpc_fp8_out,
        kv_ptpc_scale_out,
        kv_cache_fp8_out,
        float(q_eps),
        float(kv_eps),
        64,
        bool(pow2_scale),
    )
    return True


def run_swa_sp_full_heads_bf16(
    attn_layer: Any,
    positions: torch.Tensor,
    hidden_half: torch.Tensor,
    full_num_tokens: int,
    llama_4_scaling: Any = None,
) -> torch.Tensor:
    """30-Layer SWA 64-head SP Full-Heads prefill (`W18-P1/Z2a` `656 B/tok + <=576` causal-halo exchange)."""
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.forward_context import get_forward_context
    from vllm.models.hy_v4.common.mrope import rope_into, token_rope

    rank = int(get_tensor_model_parallel_rank())
    x_2d = hidden_half.reshape(-1, int(hidden_half.shape[-1]))
    m_half = int(x_2d.shape[0])
    q_row_offset = rank * m_half
    my_valid_rows = (
        min(m_half, full_num_tokens)
        if rank == 0
        else max(0, full_num_tokens - m_half)
    )

    # 1. Local M/2 single-GEMM [fused_qkv_a_proj (2112) ; linear_gate_64h (16384)]
    qg_out = try_linear_prefill_w8a8_bf16(
        x_2d,
        attn_layer._hy41_sp_qkv_gate_w_col,
        attn_layer._hy41_sp_qkv_gate_ws_row,
    )
    assert qg_out is not None
    q_lora_rank = int(attn_layer.q_lora_rank)
    qkv_n = q_lora_rank + int(attn_layer.kv_lora_rank) + int(attn_layer.qk_rope_head_dim)
    q_c = qg_out[:, :q_lora_rank]
    kv_lora = qg_out[:, q_lora_rank:qkv_n]
    gate_64h = qg_out[:, qkv_n:]

    rotary_emb = attn_layer.rotary_emb
    rope_pos_full, cos_sin = token_rope(
        rotary_emb, positions, rotary_emb._match_cos_sin_cache_dtype(kv_lora)
    )
    rope_pos = sp_shard_positions(rope_pos_full).contiguous()

    mla_attn = attn_layer.mla_attn
    fwd_ctx = get_forward_context()
    meta = _lookup_attn_metadata_for_mla(mla_attn)
    assert meta is not None

    direct_kv_target = _resolve_direct_fp8_ds_mla_kv_target(
        attn_layer,
        mla_attn,
        meta,
        fwd_ctx,
        m_half,
        full_num_tokens,
        rope_pos,
        cos_sin,
    )

    kv_full: torch.Tensor | None = None
    kv_c_buf: torch.Tensor | None = None
    kv_ptpc_buf: torch.Tensor | None = None
    kv_ptpc_scale_buf: torch.Tensor | None = None
    kv_c_base_offset = 0
    r0_kpe_view: torch.Tensor | None = None
    r1_kpe_view: torch.Tensor | None = None

    if direct_kv_target is not None:
        # W18-P1 + Z2a + W18.4-P2: Pre-quantize 656 B/tok fp8_ds_mla in registers during mrope_norm
        # and exchange ONLY 656 B/tok + <=576-row causal FP8 halo (-36.8% / -49.6% wire, 0-ULP)!
        kv_u8_target, layer_slots, block_size_t, bsr_t, pow2_scale = direct_kv_target
        halo_rows = min(m_half, 576)
        use_ptpc_mrope = (
            _ENABLE_MROPE_NORM_PTPC_FP8
            and _has_live_sm121_op("fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41")
            and q_lora_rank in (1024, 1536)
            and (int(kv_lora.stride(0)) & 7) == 0
            and (int(kv_lora.data_ptr()) & 15) == 0
        )
        halo_u4_rows = (
            halo_rows * 32 + ((halo_rows * 4 + 15) // 16)
            if (use_ptpc_mrope and halo_rows > 0)
            else halo_rows * 64
        )
        tx_u4 = torch.empty(
            (m_half * 41 + halo_u4_rows, 8),
            dtype=torch.bfloat16,
            device=x_2d.device,
        )
        my_fp8_pack = tx_u4[: m_half * 41].view(m_half, 328)
        q_c_normed = None
        qc_fp8 = None
        qc_scale = None
        if use_ptpc_mrope:
            qc_fp8 = torch.empty(
                (m_half, q_lora_rank), dtype=torch.float8_e4m3fn, device=x_2d.device
            )
            qc_scale = torch.empty(
                (m_half, 1), dtype=torch.float32, device=x_2d.device
            )
            if rank == 0:
                kv_ptpc_buf = torch.empty(
                    (m_half, 512), dtype=torch.uint8, device=x_2d.device
                )
                kv_ptpc_scale_buf = torch.empty(
                    (m_half,), dtype=torch.float32, device=x_2d.device
                )
                kv_ptpc_dst = kv_ptpc_buf
                kv_ptpc_scale_dst = kv_ptpc_scale_buf
            else:
                kv_ptpc_buf = torch.empty(
                    (halo_rows + m_half, 512), dtype=torch.uint8, device=x_2d.device
                )
                kv_ptpc_scale_buf = torch.empty(
                    (halo_rows + m_half,), dtype=torch.float32, device=x_2d.device
                )
                kv_ptpc_dst = kv_ptpc_buf[halo_rows:]
                kv_ptpc_scale_dst = kv_ptpc_scale_buf[halo_rows:]
            ok_ptpc = _fused_mrope_norm_kv_ptpc_hy41(
                q_c,
                kv_lora,
                attn_layer.q_a_layernorm.weight,
                attn_layer.kv_a_layernorm.weight,
                rope_pos,
                cos_sin,
                float(attn_layer.q_a_layernorm.variance_epsilon),
                float(attn_layer.kv_a_layernorm.variance_epsilon),
                pow2_scale,
                q_bf16_out=None,
                qc_fp8_out=qc_fp8,
                qc_scale_out=qc_scale,
                kv_bf16_out=None,
                kv_ptpc_fp8_out=kv_ptpc_dst,
                kv_ptpc_scale_out=kv_ptpc_scale_dst,
                kv_cache_fp8_out=my_fp8_pack,
            )
            if not ok_ptpc:
                raise RuntimeError(
                    "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 precondition failed in SWA SP prefill"
                )
            if halo_rows > 0:
                if rank == 0:
                    tx_u4[m_half * 41 :].zero_()
                    tx_bytes = tx_u4.view(torch.uint8).reshape(-1)
                    halo_byte_off = m_half * 41 * 16
                    fp8_nbytes = halo_rows * 512
                    tx_bytes[halo_byte_off : halo_byte_off + fp8_nbytes].copy_(
                        kv_ptpc_buf[m_half - halo_rows : m_half].reshape(-1)
                    )
                    scale_off = halo_byte_off + fp8_nbytes
                    tx_bytes[scale_off : scale_off + halo_rows * 4].copy_(
                        kv_ptpc_scale_buf[m_half - halo_rows : m_half]
                        .contiguous()
                        .view(torch.uint8)
                        .reshape(-1)
                    )
                else:
                    tx_u4[m_half * 41 :].zero_()
        else:
            q_c_normed = torch.empty(
                (m_half, q_lora_rank), dtype=torch.bfloat16, device=x_2d.device
            )
            if rank == 0:
                kv_c_buf = torch.empty(
                    (m_half, 512), dtype=torch.bfloat16, device=x_2d.device
                )
                kv_bf16_dst = kv_c_buf
            else:
                kv_c_buf = torch.empty(
                    (halo_rows + m_half, 512), dtype=torch.bfloat16, device=x_2d.device
                )
                kv_bf16_dst = kv_c_buf[halo_rows:]
            torch.ops.hy41_sm121.fused_mrope_norm_kv_fp8_ds_mla_hy41(
                q_c,
                kv_lora,
                attn_layer.q_a_layernorm.weight,
                attn_layer.kv_a_layernorm.weight,
                rope_pos,
                cos_sin,
                float(attn_layer.q_a_layernorm.variance_epsilon),
                float(attn_layer.kv_a_layernorm.variance_epsilon),
                pow2_scale,
                q_c_normed,
                kv_bf16_dst,
                my_fp8_pack,
            )
            if halo_rows > 0:
                if rank == 0:
                    tx_u4[m_half * 41 :].copy_(
                        kv_c_buf[m_half - halo_rows : m_half].view(halo_rows * 64, 8)
                    )
                else:
                    tx_u4[m_half * 41 :].zero_()

        p2p_state: tuple[Any, ...] | None = sp_p2p_swap_async_begin_bf16(tx_u4)
        try:
            if use_ptpc_mrope:
                assert qc_fp8 is not None and qc_scale is not None
                q_flat = _run_rowwise_w8a8_gemm_bf16(
                    qc_fp8,
                    qc_scale,
                    attn_layer._hy41_sp_qb_w_col,
                    attn_layer._hy41_sp_qb_ws_row,
                )
                del qc_fp8, qc_scale
            else:
                q_flat = try_linear_prefill_w8a8_bf16(
                    q_c_normed,
                    attn_layer._hy41_sp_qb_w_col,
                    attn_layer._hy41_sp_qb_ws_row,
                )
            assert q_flat is not None
            del q_c_normed
            q_64h = q_flat.view(m_half, 64, 256)
            q_pe_view = q_64h[..., 192:]
            if not try_rope_into_hy41_bf16(rope_pos, q_pe_view, cos_sin, q_pe_view):
                rope_into(rope_pos, q_pe_view, cos_sin, q_pe_view)
            if llama_4_scaling is not None:
                if (
                    isinstance(llama_4_scaling, torch.Tensor)
                    and llama_4_scaling.ndim >= 1
                    and int(llama_4_scaling.shape[0]) == full_num_tokens
                ):
                    sc_half = sp_shard_rows(llama_4_scaling, pad_value=1.0)
                    while sc_half.ndim < q_64h.ndim:
                        sc_half = sc_half.unsqueeze(-1)
                    q_64h.mul_(sc_half)
                else:
                    q_64h.mul_(llama_4_scaling)

            _p2p, p2p_state = p2p_state, None
            rx_peer = sp_p2p_swap_async_finish_bf16(_p2p)
            assert rx_peer is not None
        finally:
            if p2p_state is not None:
                sp_p2p_swap_async_finish_bf16(p2p_state, discard=True)

        peer_fp8_pack = rx_peer[: m_half * 41].view(m_half, 328)
        r0_fp8 = my_fp8_pack if rank == 0 else peer_fp8_pack
        r1_fp8 = peer_fp8_pack if rank == 0 else my_fp8_pack

        mla_attn.prepare_kv_cache_update(meta)
        torch.ops.hy41_sm121.scatter_fp8_ds_mla_2half_slots_hy41(
            r0_fp8,
            r1_fp8,
            kv_u8_target,
            layer_slots,
            full_num_tokens,
            block_size_t,
            bsr_t,
        )

        if rank == 0:
            kv_c_base_offset = 0
            r0_kpe_view = my_fp8_pack[:, 264:328]
            r1_kpe_view = r0_kpe_view  # Rank 0 causal SWA never accesses rows >= m_half
        else:
            kv_c_base_offset = m_half - halo_rows
            if halo_rows > 0:
                if use_ptpc_mrope:
                    assert kv_ptpc_buf is not None and kv_ptpc_scale_buf is not None
                    rx_bytes = rx_peer.view(torch.uint8).reshape(-1)
                    halo_byte_off = m_half * 41 * 16
                    fp8_nbytes = halo_rows * 512
                    kv_ptpc_buf[:halo_rows].copy_(
                        rx_bytes[halo_byte_off : halo_byte_off + fp8_nbytes].view(
                            halo_rows, 512
                        )
                    )
                    scale_off = halo_byte_off + fp8_nbytes
                    kv_ptpc_scale_buf[:halo_rows].copy_(
                        rx_bytes[scale_off : scale_off + halo_rows * 4]
                        .contiguous()
                        .view(torch.float32)
                    )
                else:
                    assert kv_c_buf is not None
                    kv_c_buf[:halo_rows].copy_(
                        rx_peer[m_half * 41 :].view(halo_rows, 512)
                    )
            # Copy <= 576 halo k_pe rows (<= 72 KiB) so rx_peer DirectMesh view is released immediately.
            r0_halo_kpe = peer_fp8_pack[m_half - halo_rows : m_half, 264:328].clone()
            r0_kpe_view = r0_halo_kpe
            r1_kpe_view = my_fp8_pack[:, 264:328]
        del rx_peer, peer_fp8_pack, r0_fp8, r1_fp8
    else:
        # Legacy fallback: [m_half, 576] BF16 AllGather + update_kv_cache
        mrope_packed = try_fused_mrope_norm_packed_kv_hy41_bf16(
            rope_pos,
            cos_sin,
            q_c,
            kv_lora,
            attn_layer.q_a_layernorm.weight,
            attn_layer.q_a_layernorm.variance_epsilon,
            attn_layer.kv_a_layernorm.weight,
            attn_layer.kv_a_layernorm.variance_epsilon,
        )
        if mrope_packed is not None:
            q_c_normed, kv_pack_half = mrope_packed
        else:
            kv_c_raw, k_pe_raw = kv_lora.split([512, 64], dim=-1)
            q_c_normed = attn_layer.q_a_layernorm(q_c)
            kv_c_normed_half = attn_layer.kv_a_layernorm(kv_c_raw)
            k_pe_3d = k_pe_raw.unsqueeze(1).contiguous()
            rope_into(rope_pos, k_pe_3d, cos_sin, k_pe_3d)
            kv_pack_half = torch.cat([kv_c_normed_half, k_pe_3d.squeeze(1)], dim=-1)

        ag_state: tuple[Any, ...] | None = sp_allgather_async_begin_bf16(kv_pack_half)
        del kv_pack_half
        try:
            q_flat = try_linear_prefill_w8a8_bf16(
                q_c_normed,
                attn_layer._hy41_sp_qb_w_col,
                attn_layer._hy41_sp_qb_ws_row,
            )
            assert q_flat is not None
            del q_c_normed
            q_64h = q_flat.view(m_half, 64, 256)
            q_pe_view = q_64h[..., 192:]
            if not try_rope_into_hy41_bf16(rope_pos, q_pe_view, cos_sin, q_pe_view):
                rope_into(rope_pos, q_pe_view, cos_sin, q_pe_view)
            if llama_4_scaling is not None:
                if (
                    isinstance(llama_4_scaling, torch.Tensor)
                    and llama_4_scaling.ndim >= 1
                    and int(llama_4_scaling.shape[0]) == full_num_tokens
                ):
                    sc_half = sp_shard_rows(llama_4_scaling, pad_value=1.0)
                    while sc_half.ndim < q_64h.ndim:
                        sc_half = sc_half.unsqueeze(-1)
                    q_64h.mul_(sc_half)
                else:
                    q_64h.mul_(llama_4_scaling)

            _ag, ag_state = ag_state, None
            kv_full = sp_allgather_async_finish_bf16(_ag)[:full_num_tokens]
        finally:
            if ag_state is not None:
                sp_allgather_async_finish_bf16(ag_state, discard=True)
        kv_c_buf = kv_full[:, :512]
        k_pe_full_3d = kv_full[:, 512:].unsqueeze(1)

        if getattr(mla_attn, "use_direct_call", True):
            slot_map_dict = fwd_ctx.slot_mapping
            layer_slots = (
                slot_map_dict.get(mla_attn.layer_name)
                if isinstance(slot_map_dict, dict)
                else slot_map_dict
            )
            mla_attn.prepare_kv_cache_update(meta)
            mla_attn.update_kv_cache(
                kv_c_buf,
                k_pe_full_3d,
                mla_attn.kv_cache,
                layer_slots,
                meta,
                mla_attn.kv_cache_dtype,
                mla_attn._k_scale,
            )
            if mla_attn.hisparse_cache is not None:
                mla_attn.hisparse_cache.finish_kv_update()
        else:
            from vllm.model_executor.layers.attention.mla_attention import (
                _encode_layer_name,
            )

            torch.ops.vllm.unified_mla_kv_cache_update(
                kv_c_buf,
                k_pe_full_3d,
                _encode_layer_name(mla_attn.layer_name),
                mla_attn.kv_cache_dtype,
                mla_attn._k_scale,
            )

    # 5. Window-trimmed 64-head kv_b W8A8 projection (~50% of M rows!) + 64-head sink SWA MHA
    attn_out_64h = torch.empty((m_half, 64, 256), dtype=torch.bfloat16, device=x_2d.device)
    if my_valid_rows > 0:
        win = 512
        kv_row_offset = max(0, (q_row_offset - (win - 1) - 32) & ~31)
        kv_row_end = min(full_num_tokens, q_row_offset + my_valid_rows)
        kv_rows = kv_row_end - kv_row_offset

        w_mha_col: torch.Tensor = mla_attn._hy41_sp_w_kv_mha_col
        ws_mha_row: torch.Tensor = mla_attn._hy41_sp_w_kv_mha_scale

        def _cutlass_kv_rows(
            xq: torch.Tensor, xs_2d: torch.Tensor, dst: torch.Tensor
        ) -> None:
            rows_ = int(xq.shape[0])
            mc_ = _PREFILL_W8A8_SUBCHUNK_M
            if mc_ > 0 and rows_ > mc_:
                for ms_ in range(0, rows_, mc_):
                    me_ = min(ms_ + mc_, rows_)
                    torch.ops._C.cutlass_scaled_mm(
                        dst[ms_:me_],
                        xq[ms_:me_],
                        w_mha_col,
                        xs_2d[ms_:me_],
                        ws_mha_row,
                        None,
                    )
            else:
                torch.ops._C.cutlass_scaled_mm(
                    dst, xq, w_mha_col, xs_2d, ws_mha_row, None
                )

        def _project_swa_kv_fp8(
            kc_q: torch.Tensor, kc_s_1d: torch.Tensor, dst: torch.Tensor
        ) -> None:
            rows_ = int(kc_q.shape[0])
            xq_ = (
                kc_q
                if kc_q.dtype == torch.float8_e4m3fn
                else kc_q.view(torch.float8_e4m3fn)
            )
            xs_ = kc_s_1d.view(rows_, 1)
            body_ = rows_ & ~15
            if body_ > 0:
                _cutlass_kv_rows(xq_[:body_], xs_[:body_], dst[:body_])
            tail_ = rows_ - body_
            if tail_ > 0:
                xq_pad_ = torch.zeros(
                    (16, 512), dtype=torch.float8_e4m3fn, device=xq_.device
                )
                xs_pad_ = torch.ones(
                    (16, 1), dtype=torch.float32, device=xq_.device
                )
                xq_pad_[:tail_].copy_(xq_[body_:])
                xs_pad_[:tail_].copy_(xs_[body_:])
                tmp_ = torch.empty(
                    (16, 28672), dtype=torch.bfloat16, device=dst.device
                )
                _cutlass_kv_rows(xq_pad_, xs_pad_, tmp_)
                dst[body_:].copy_(tmp_[:tail_])

        num_reqs = int(meta.num_reqs)
        qsl = meta.query_start_loc[: num_reqs + 1]
        sl = meta.seq_lens[:num_reqs]
        _, _, need_prefix = _eff_prefill_seq_info(meta, full_num_tokens)
        p_kv_nope_v: torch.Tensor | None = None
        p_k_pe: torch.Tensor | None = None
        prefix_cap = 0
        if need_prefix:
            from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

            bt = meta.block_table[:num_reqs]
            block_size = int(meta.block_size)
            kv_rows_cache, block_stride_rows = flat_kv_row_view(
                mla_attn.kv_cache, block_size
            )
            kv_u8 = kv_rows_cache.view(torch.uint8)
            prefix_cap = win
            p_kv_nope_v, p_k_pe = _unpack_and_project_swa_prefix_w8a8_bf16(
                kv_u8,
                bt,
                qsl,
                sl,
                block_size,
                int(block_stride_rows),
                prefix_cap,
                win - 1,
                w_mha_col,
                ws_mha_row,
                num_reqs,
                64,
            )

        q_step = _SWA_SP_KV_WIN_M
        max_kv_buf_rows = 576 + q_step + 128
        sp_sinks = getattr(mla_attn, "_hy41_sp_sinks", None)
        sm_scale = float(mla_attn.scale)
        qsl_cpu = getattr(meta, "query_start_loc_cpu", None)
        can_slide_exact = num_reqs == 1 or (
            isinstance(qsl_cpu, torch.Tensor)
            and not qsl_cpu.is_cuda
            and int(qsl_cpu.numel()) >= num_reqs + 1
        )
        if q_step > 0 and kv_rows > max_kv_buf_rows and can_slide_exact:
            # Incremental 1,024-row sliding kv_b buffer: computes every kv_b row ONCE (0 extra FLOPs,
            # 0 extra 14.0 MiB weight reads) while shrinking q_kv_flat from 478.6 MiB -> 94.5 MiB.
            kv_buf = torch.empty(
                (max_kv_buf_rows, 28672), dtype=torch.bfloat16, device=x_2d.device
            )
            kpe_buf = torch.empty(
                (max_kv_buf_rows, 64), dtype=torch.bfloat16, device=x_2d.device
            )
            mc = _PREFILL_W8A8_SUBCHUNK_M
            buf_kv_lo = kv_row_offset
            buf_kv_hi = kv_row_offset
            qsl_list = (
                [int(x) for x in qsl_cpu[: num_reqs + 1].tolist()]
                if (num_reqs > 1 and qsl_cpu is not None)
                else None
            )
            qs_loc = 0
            while qs_loc < my_valid_rows:
                qe_loc = min(qs_loc + q_step, my_valid_rows)
                if my_valid_rows - qe_loc < 128:
                    qe_loc = my_valid_rows
                elif qsl_list is not None and qe_loc < my_valid_rows:
                    cand_hi = q_row_offset + qe_loc
                    for _ri in range(num_reqs):
                        _rs, _re = qsl_list[_ri], qsl_list[_ri + 1]
                        if _rs < cand_hi < _re:
                            _g_lo = max(_rs, q_row_offset + qs_loc)
                            _snapped = _g_lo + ((cand_hi - _g_lo) & ~63)
                            cand_hi = _snapped if _snapped > (q_row_offset + qs_loc) else min(_re, q_row_offset + my_valid_rows)
                            break
                    qe_loc = cand_hi - q_row_offset
                    if my_valid_rows - qe_loc < 64:
                        qe_loc = my_valid_rows
                q_win_lo = q_row_offset + qs_loc
                q_win_hi = q_row_offset + qe_loc
                need_kv_lo = max(0, (q_win_lo - (win - 1) - 32) & ~31)
                need_kv_hi = min(full_num_tokens, q_win_hi)

                keep_lo = max(need_kv_lo, buf_kv_lo)
                keep_rows = max(0, buf_kv_hi - keep_lo)
                if keep_rows > 0 and keep_lo > buf_kv_lo:
                    src_off = keep_lo - buf_kv_lo
                    src_kv = kv_buf[src_off : src_off + keep_rows]
                    kv_buf[:keep_rows].copy_(
                        src_kv if src_off >= keep_rows else src_kv.clone()
                    )
                    src_pe = kpe_buf[src_off : src_off + keep_rows]
                    kpe_buf[:keep_rows].copy_(
                        src_pe if src_off >= keep_rows else src_pe.clone()
                    )
                buf_kv_lo = keep_lo if keep_rows > 0 else need_kv_lo
                buf_kv_hi = buf_kv_lo + keep_rows

                new_lo = buf_kv_hi
                new_hi = need_kv_hi
                new_rows = new_hi - new_lo
                if new_rows > 0:
                    dst_off = new_lo - buf_kv_lo
                    if kv_ptpc_buf is not None:
                        assert kv_ptpc_scale_buf is not None
                        kc_q_new = kv_ptpc_buf[
                            new_lo - kv_c_base_offset : new_hi - kv_c_base_offset
                        ]
                        kc_s_new = kv_ptpc_scale_buf[
                            new_lo - kv_c_base_offset : new_hi - kv_c_base_offset
                        ]
                        _project_swa_kv_fp8(
                            kc_q_new, kc_s_new, kv_buf[dst_off : dst_off + new_rows]
                        )
                    else:
                        assert kv_c_buf is not None
                        kc_new = kv_c_buf[
                            new_lo - kv_c_base_offset : new_hi - kv_c_base_offset
                        ]
                        kc_q = torch.empty(
                            (new_rows, 512),
                            dtype=torch.float8_e4m3fn,
                            device=x_2d.device,
                        )
                        kc_s = torch.empty(
                            (new_rows, 1), dtype=torch.float32, device=x_2d.device
                        )
                        torch.ops.hy41_sm121.per_token_fp8_quant_bf16(
                            kc_new, kc_q, kc_s
                        )
                        if mc > 0 and new_rows > mc:
                            for ms in range(0, new_rows, mc):
                                me = min(ms + mc, new_rows)
                                torch.ops._C.cutlass_scaled_mm(
                                    kv_buf[dst_off + ms : dst_off + me],
                                    kc_q[ms:me],
                                    w_mha_col,
                                    kc_s[ms:me],
                                    ws_mha_row,
                                    None,
                                )
                        else:
                            torch.ops._C.cutlass_scaled_mm(
                                kv_buf[dst_off : dst_off + new_rows],
                                kc_q,
                                w_mha_col,
                                kc_s,
                                ws_mha_row,
                                None,
                            )
                        del kc_q, kc_s
                    if kv_full is not None:
                        kpe_buf[dst_off : dst_off + new_rows].copy_(
                            kv_full[new_lo:new_hi, 512:]
                        )
                    else:
                        assert r0_kpe_view is not None and r1_kpe_view is not None
                        if rank == 0:
                            kpe_buf[dst_off : dst_off + new_rows].copy_(
                                r0_kpe_view[new_lo:new_hi]
                            )
                        else:
                            _copy_swa_kpe_range_from_2half_fp8(
                                r0_kpe_view,
                                r1_kpe_view,
                                halo_rows,
                                new_lo - kv_c_base_offset,
                                new_hi - kv_c_base_offset,
                                dst=kpe_buf[dst_off : dst_off + new_rows],
                            )
                    buf_kv_hi = new_hi

                avail_kv = buf_kv_hi - buf_kv_lo
                torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16_offset(
                    q_64h[qs_loc:qe_loc],
                    kv_buf[:avail_kv].view(avail_kv, 64, 448),
                    kpe_buf[:avail_kv],
                    p_kv_nope_v,
                    p_k_pe,
                    qsl,
                    sl,
                    sp_sinks,
                    attn_out_64h[qs_loc:qe_loc],
                    sm_scale,
                    win,
                    prefix_cap,
                    q_win_lo,
                    buf_kv_lo,
                )
                qs_loc = qe_loc
            del kv_buf, kpe_buf
        else:
            if kv_ptpc_buf is not None:
                assert kv_ptpc_scale_buf is not None
                kc_q_slice = kv_ptpc_buf[
                    kv_row_offset - kv_c_base_offset : kv_row_end - kv_c_base_offset
                ]
                kc_s_slice = kv_ptpc_scale_buf[
                    kv_row_offset - kv_c_base_offset : kv_row_end - kv_c_base_offset
                ]
                q_kv_flat = torch.empty(
                    (kv_rows, 28672), dtype=torch.bfloat16, device=x_2d.device
                )
                _project_swa_kv_fp8(kc_q_slice, kc_s_slice, q_kv_flat)
            else:
                assert kv_c_buf is not None
                kc_slice = kv_c_buf[
                    kv_row_offset - kv_c_base_offset : kv_row_end - kv_c_base_offset
                ]
                kc_q = torch.empty(
                    (kv_rows, 512), dtype=torch.float8_e4m3fn, device=x_2d.device
                )
                kc_s = torch.empty(
                    (kv_rows, 1), dtype=torch.float32, device=x_2d.device
                )
                torch.ops.hy41_sm121.per_token_fp8_quant_bf16(kc_slice, kc_q, kc_s)
                q_kv_flat = _run_rowwise_w8a8_gemm_bf16(
                    kc_q, kc_s, w_mha_col, ws_mha_row
                )
                del kc_q, kc_s
            q_kv_nope_v = q_kv_flat.view(kv_rows, 64, 448)
            if kv_full is not None:
                kpe_slice = kv_full[kv_row_offset:kv_row_end, 512:]
                kpe_in = (
                    kpe_slice
                    if kpe_slice.stride(1) == 1
                    and (kpe_slice.stride(0) & 7) == 0
                    and (kpe_slice.data_ptr() & 15) == 0
                    else kpe_slice.contiguous()
                )
            else:
                assert r0_kpe_view is not None and r1_kpe_view is not None
                if rank == 0:
                    kpe_in = r0_kpe_view[kv_row_offset:kv_row_end]
                else:
                    kpe_in = _copy_swa_kpe_range_from_2half_fp8(
                        r0_kpe_view,
                        r1_kpe_view,
                        halo_rows,
                        kv_row_offset - kv_c_base_offset,
                        kv_row_end - kv_c_base_offset,
                    )
            torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16_offset(
                q_64h[:my_valid_rows],
                q_kv_nope_v,
                kpe_in,
                p_kv_nope_v,
                p_k_pe,
                qsl,
                sl,
                sp_sinks,
                attn_out_64h[:my_valid_rows],
                sm_scale,
                win,
                prefix_cap,
                q_row_offset,
                kv_row_offset,
            )
            del q_kv_nope_v, q_kv_flat
    if my_valid_rows < m_half:
        attn_out_64h[my_valid_rows:].zero_()
    del q_64h, kv_full

    # 6. Local M/2 single-pass K=16384 register-resident fused_sigmoid_gate_mul_fp8_quant + unified o_proj
    attn_2d = attn_out_64h.view(m_half, 16384)
    o_proj = attn_layer.o_proj
    bias = getattr(o_proj, "bias", None)
    o_bias = (
        bias
        if bias is not None and not getattr(o_proj, "skip_bias_add", False)
        else None
    )
    full_o_w_col = getattr(o_proj, "_hy41_sp_o_full_w_col", None)
    full_o_ws_row = getattr(o_proj, "_hy41_sp_o_full_ws_row", None)
    if full_o_w_col is not None and full_o_ws_row is not None:
        oq_full = torch.empty(
            (m_half, 16384), dtype=torch.float8_e4m3fn, device=x_2d.device
        )
        os_full = torch.empty((m_half, 1), dtype=torch.float32, device=x_2d.device)
        torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(
            attn_2d, gate_64h, oq_full, os_full
        )
        del attn_out_64h, qg_out
        out_half = _run_rowwise_w8a8_gemm_bf16(
            oq_full, os_full, full_o_w_col, full_o_ws_row, bias=o_bias
        )
        del oq_full, os_full
    else:
        own_w_col = o_proj._hy41_w_col
        own_ws_row = o_proj._hy41_ws_row
        peer_w_col = o_proj._hy41_sp_o_peer_w_col
        peer_ws_row = o_proj._hy41_sp_o_peer_ws_row
        if rank == 0:
            w0_col, ws0_row = own_w_col, own_ws_row
            w1_col, ws1_row = peer_w_col, peer_ws_row
        else:
            w0_col, ws0_row = peer_w_col, peer_ws_row
            w1_col, ws1_row = own_w_col, own_ws_row

        oq0 = torch.empty((m_half, 8192), dtype=torch.float8_e4m3fn, device=x_2d.device)
        os0 = torch.empty((m_half, 1), dtype=torch.float32, device=x_2d.device)
        torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(
            attn_2d[:, :8192], gate_64h[:, :8192], oq0, os0
        )
        out_half = _run_rowwise_w8a8_gemm_bf16(oq0, os0, w0_col, ws0_row)
        del oq0, os0

        oq1 = torch.empty((m_half, 8192), dtype=torch.float8_e4m3fn, device=x_2d.device)
        os1 = torch.empty((m_half, 1), dtype=torch.float32, device=x_2d.device)
        torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(
            attn_2d[:, 8192:], gate_64h[:, 8192:], oq1, os1
        )
        del attn_out_64h, qg_out
        _run_rowwise_w8a8_gemm_bf16(
            oq1, os1, w1_col, ws1_row, bias=o_bias, residual=out_half
        )
        del oq1, os1

    post_norm = getattr(attn_layer, "post_proj_norm", None)
    if post_norm is not None:
        out_half = post_norm(out_half)
    return out_half.view(*hidden_half.shape[:-1], int(out_half.shape[-1]))


def _get_sparse_sp_topk_arange(
    device: torch.device, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (-1 if device.index is None else int(device.index), int(width))
    entry = _SPARSE_SP_TOPK_ARANGE_CACHE.get(key)
    if entry is None or entry[0].device != device:
        cols = torch.arange(width, device=device, dtype=torch.int32).unsqueeze(0)
        neg1 = torch.tensor(-1, device=device, dtype=torch.int32)
        entry = (cols, neg1)
        _SPARSE_SP_TOPK_ARANGE_CACHE[key] = entry
    return entry


def _sanitize_skipped_topk_snapshot_sp(
    snap: torch.Tensor,
    qsl: torch.Tensor,
    num_reqs: int,
    full_num_tokens: int,
) -> None:
    """Locally clear active DFly snapshot rows to `-1` (`0` RoCE wire) so stale prior-request indices cannot OOB."""
    snap_cap = int(snap.shape[0])
    if snap_cap <= 0 or full_num_tokens <= 0:
        return
    if full_num_tokens <= 512:
        snap[: min(full_num_tokens, snap_cap)].fill_(-1)
        return
    n_compact = min(snap_cap, max(1, max(0, num_reqs) * 32))
    snap[:n_compact].fill_(-1)
    if full_num_tokens <= snap_cap and num_reqs > 0:
        offs = _get_sp_final_gather_offs64(qsl.device, qsl.dtype)
        qs = qsl[:num_reqs].unsqueeze(1)
        qe = qsl[1 : num_reqs + 1].unsqueeze(1)
        tail_rows = (
            torch.maximum(qe - 1 - offs, qs)
            .clamp(0, min(full_num_tokens, snap_cap) - 1)
            .reshape(-1)
            .long()
        )
        snap.index_fill_(0, tail_rows, -1)


def _populate_short_seq_topk_snapshot_sp(
    attn_layer: Any,
    logical: torch.Tensor,
    live: torch.Tensor,
    qsl: torch.Tensor,
    num_reqs: int,
    full_num_tokens: int,
) -> None:
    snap = getattr(attn_layer, "topk_snapshot", None)
    if snap is None:
        return
    if sp_can_skip_intermediate_chunk_sync(full_num_tokens):
        _sanitize_skipped_topk_snapshot_sp(snap, qsl, num_reqs, full_num_tokens)
        return
    snap_cap, snap_w = int(snap.shape[0]), int(snap.shape[1])
    cols, neg1 = _get_sparse_sp_topk_arange(snap.device, snap_w)
    if full_num_tokens <= snap_cap:
        l_pos = logical[:full_num_tokens].unsqueeze(1)
        l_live = live[:full_num_tokens].to(torch.bool).unsqueeze(1)
        torch.where(
            l_live & (cols <= l_pos),
            cols,
            neg1,
            out=snap[:full_num_tokens],
        )
        return
    offs = _get_sp_final_gather_offs64(qsl.device, qsl.dtype)[:, :32]
    qs = qsl[:num_reqs].unsqueeze(1)
    qe = qsl[1 : num_reqs + 1].unsqueeze(1)
    rids = (
        torch.maximum(qe - 1 - offs, qs)
        .clamp(0, max(full_num_tokens - 1, 0))
        .reshape(-1)
        .long()
    )
    n_sel = int(rids.numel())
    if 0 < n_sel <= snap_cap:
        l_pos = logical.index_select(0, rids).unsqueeze(1)
        l_live = live.index_select(0, rids).to(torch.bool).unsqueeze(1)
        torch.where(
            l_live & (cols <= l_pos),
            cols,
            neg1,
            out=snap[:n_sel],
        )


def _sync_long_seq_topk_snapshot_sp(
    attn_layer: Any,
    my_topk_padded: torch.Tensor,
    qsl: torch.Tensor,
    num_reqs: int,
    full_num_tokens: int,
    m_half: int,
    rank: int,
) -> None:
    snap = getattr(attn_layer, "topk_snapshot", None)
    if snap is None:
        return
    if sp_can_skip_intermediate_chunk_sync(full_num_tokens):
        _sanitize_skipped_topk_snapshot_sp(snap, qsl, num_reqs, full_num_tokens)
        return
    snap_cap, snap_w = int(snap.shape[0]), int(snap.shape[1])
    topk_w = int(my_topk_padded.shape[1])
    w_copy = min(snap_w, topk_w)
    if w_copy <= 0:
        return
    src_topk = (
        my_topk_padded
        if w_copy == topk_w
        else my_topk_padded[:, :w_copy].contiguous()
    )
    if full_num_tokens <= snap_cap:
        g_all = (
            sp_allgather_bf16(src_topk.view(torch.bfloat16))
            .view(torch.int32)[:full_num_tokens]
        )
        snap[:full_num_tokens, :w_copy].copy_(g_all)
        if snap_w > w_copy:
            snap[:full_num_tokens, w_copy:].fill_(-1)
        return
    offs = _get_sp_final_gather_offs64(qsl.device, qsl.dtype)[:, :32]
    qs = qsl[:num_reqs].unsqueeze(1)
    qe = qsl[1 : num_reqs + 1].unsqueeze(1)
    rids = (
        torch.maximum(qe - 1 - offs, qs)
        .clamp(0, max(full_num_tokens - 1, 0))
        .reshape(-1)
    )
    r_count = int(rids.numel())
    if r_count <= 0 or r_count > snap_cap:
        return
    local_idx = (rids - rank * m_half).clamp(0, m_half - 1).long()
    local_sel = src_topk.index_select(0, local_idx)
    gathered = sp_allgather_bf16(local_sel.view(torch.bfloat16)).view(torch.int32)
    from_r0 = (rids < m_half).unsqueeze(1)
    torch.where(
        from_r0,
        gathered[:r_count],
        gathered[r_count : 2 * r_count],
        out=snap[:r_count, :w_copy],
    )
    if snap_w > w_copy:
        snap[:r_count, w_copy:].fill_(-1)


def _score_indexpool_range_sp(
    indexer: Any,
    cache: torch.Tensor,
    quant_q_seg: torch.Tensor,
    weights_seg: torch.Tensor,
    upper_seg: torch.Tensor,
    score_lengths_seg: torch.Tensor,
    owner_seg: torch.Tensor,
    token_table_seg: torch.Tensor,
    logical_seg: torch.Tensor,
    live_seg: torch.Tensor,
    width: int,
    chunk: int,
    out_seg: torch.Tensor,
) -> None:
    from vllm.models.hy_v4_flash.common.indexpool_cache import POOL_PAGE_SIZE
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import select_expand_groups
    from vllm.utils.deep_gemm import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
        mqa_logits_mx_inputs,
    )

    seg_len = int(out_seg.shape[0])
    if seg_len <= 0:
        return
    q_4d = quant_q_seg[:seg_len, None]
    mx_scales, w_mx = mqa_logits_mx_inputs(
        q_4d, None, weights_seg[:seg_len], torch.float32
    )
    for begin in range(0, seg_len, chunk):
        end = min(seg_len, begin + chunk)
        bounds = upper_seg[begin:end]
        lengths = score_lengths_seg[begin:end]
        indices = owner_seg[begin:end] if indexer.varlen else None
        schedule = get_paged_mqa_logits_metadata(
            lengths, POOL_PAGE_SIZE, indexer.num_sms, indices=indices
        )
        logits = fp8_fp4_paged_mqa_logits(
            (
                q_4d[begin:end],
                mx_scales[begin:end] if mx_scales is not None else None,
            ),
            cache.unsqueeze(2),
            w_mx[begin:end],
            lengths,
            token_table_seg[begin:end],
            schedule,
            max_model_len=width,
            indices=indices,
        )
        select_expand_groups(
            logits,
            bounds,
            indexer.group_budget,
            logical_seg[begin:end],
            live_seg[begin:end],
            indexer.ratio,
            out_seg[begin:end],
            indexer.topk,
        )


def can_sparse_sp_full_heads(attn_layer: Any, full_num_tokens: int) -> bool:
    if (
        not _ENABLE_PREFILL_SP
        or not _ENABLE_SPARSE_SP_FULL_HEADS
        or not _ENABLE_PREFILL_DENSE_W8A8
        or full_num_tokens < _PREFILL_SP_MIN_M
        or ((full_num_tokens + 1) // 2) < _PREFILL_W8A8_MIN_M
        or torch.cuda.is_current_stream_capturing()
        or getattr(attn_layer, "use_hpc_gated_mla", False)
        or getattr(attn_layer, "is_window_layer", True)
        or getattr(attn_layer, "skip_topk", False)
        or getattr(attn_layer, "_hy41_sp_qb_w_col", None) is None
        or getattr(attn_layer, "_hy41_sp_qb_ws_row", None) is None
        or getattr(attn_layer, "_hy41_sp_qkv_gate_w_col", None) is None
        or getattr(attn_layer, "_hy41_sp_qkv_gate_ws_row", None) is None
        or getattr(attn_layer, "rotary_emb", None) is None
        or getattr(attn_layer, "q_a_layernorm", None) is None
        or getattr(attn_layer, "kv_a_layernorm", None) is None
        or not has_sm121_op("fused_sigmoid_gate_mul_fp8_quant_bf16")
        or not has_sm121_op("per_token_fp8_quant_bf16")
    ):
        return False
    indexer = getattr(attn_layer, "indexer", None)
    o_proj = getattr(attn_layer, "o_proj", None)
    mla_attn = getattr(attn_layer, "mla_attn", None)
    if (
        indexer is None
        or indexer.__class__.__name__ != "FlashCompressedIndexer"
        or o_proj is None
        or mla_attn is None
        or getattr(o_proj, "_hy41_sp_o_full_w_col", None) is None
        or getattr(o_proj, "_hy41_sp_o_full_ws_row", None) is None
        or getattr(mla_attn, "sliding_window", None) is not None
        or int(getattr(mla_attn, "num_heads", 0)) != 16
        or getattr(mla_attn, "kv_cache_dtype", "") != "fp8_ds_mla"
        or getattr(mla_attn, "hisparse_cache", None) is not None
        or getattr(mla_attn, "use_pcp", False)
    ):
        return False
    sp_sinks = getattr(mla_attn, "_hy41_sp_sinks", None)
    if sp_sinks is not None and (
        not isinstance(sp_sinks, torch.Tensor)
        or not sp_sinks.is_cuda
        or sp_sinks.dtype != torch.float32
        or not sp_sinks.is_contiguous()
        or int(sp_sinks.numel()) != 32
    ):
        return False
    impl = getattr(mla_attn, "impl", None)
    if impl is None or getattr(impl, "dcp_world_size", 1) > 1:
        return False
    from vllm.forward_context import get_forward_context

    attn_meta_raw = get_forward_context().attn_metadata
    if not isinstance(attn_meta_raw, dict):
        return False
    meta = attn_meta_raw.get(getattr(mla_attn, "layer_name", ""))
    km = attn_meta_raw.get(getattr(getattr(indexer, "k_cache", None), "prefix", ""))
    tm = attn_meta_raw.get(getattr(getattr(indexer, "tail_cache", None), "prefix", ""))
    if meta is None or km is None or tm is None:
        return False
    num_actual = int(getattr(meta, "num_actual_tokens", 0))
    if num_actual != full_num_tokens or int(getattr(km, "num_actual_tokens", 0)) != full_num_tokens:
        return False
    if getattr(meta, "pcp_partitioned", False) or getattr(meta, "shardq", None) is not None:
        return False
    num_reqs = int(getattr(meta, "num_reqs", 0))
    qsl = getattr(meta, "query_start_loc", None)
    sl = getattr(meta, "seq_lens", None)
    if (
        num_reqs <= 0
        or not isinstance(qsl, torch.Tensor)
        or not isinstance(sl, torch.Tensor)
        or not qsl.is_cuda
        or not sl.is_cuda
        or qsl.dtype != torch.int32
        or sl.dtype != torch.int32
        or not qsl.is_contiguous()
        or not sl.is_contiguous()
        or int(qsl.numel()) < num_reqs + 1
        or int(sl.numel()) < num_reqs
    ):
        return False
    num_decodes, eff_max_seq_len, need_prefix = _eff_prefill_seq_info(meta, num_actual)
    if num_decodes != 0:
        return False
    kv_cache = getattr(mla_attn, "kv_cache", None)
    if not isinstance(kv_cache, torch.Tensor) or not kv_cache.is_cuda or kv_cache.numel() <= 0:
        return False
    short_mha_ok = (
        _ENABLE_SWA_MHA_PREFILL
        and _ENABLE_SPARSE_MHA_PREFILL
        and 0 < eff_max_seq_len <= _SPARSE_MHA_MAX_SEQ_LEN
        and getattr(mla_attn, "_hy41_sp_w_kv_mha_col", None) is not None
        and getattr(mla_attn, "_hy41_sp_w_kv_mha_scale", None) is not None
        and has_sm121_op("swa_sink_mha_prefill_bf16_offset")
        and (
            not need_prefix
            or (
                _has_swa_prefix_unpack_op()
                and _valid_swa_prefix_inputs(kv_cache, meta, num_reqs)
            )
        )
    )
    if short_mha_ok:
        return True
    topk_buf = getattr(attn_layer, "topk_indices_buffer", None)
    topk_w = (
        int(topk_buf.shape[1])
        if isinstance(topk_buf, torch.Tensor) and topk_buf.ndim == 2
        else int(getattr(indexer, "topk", 0))
    )
    if topk_w <= 0 or topk_w > 4096 or (topk_w & 1) != 0:
        return False
    block_size = int(getattr(meta, "block_size", 0))
    bt = getattr(meta, "block_table", None)
    req_id_tok = getattr(meta, "req_id_per_token", None)
    if (
        _MLA_EXTEND_MODE <= 0
        or block_size < 64
        or (block_size & 63) != 0
        or not isinstance(bt, torch.Tensor)
        or not isinstance(req_id_tok, torch.Tensor)
        or req_id_tok.ndim != 1
        or int(req_id_tok.shape[0]) < num_actual
        or getattr(mla_attn, "_hy41_sp_w_uk_fp8", None) is None
        or getattr(mla_attn, "_hy41_sp_w_uk_scale", None) is None
        or getattr(mla_attn, "_hy41_sp_w_uv_fp8", None) is None
        or getattr(mla_attn, "_hy41_sp_w_uv_scale", None) is None
        or not has_sm121_op("sink_mla_extend_bf16")
        or not has_sm121_op("mla_uk_cat_w8a16_bf16")
        or not has_sm121_op("mla_uv_w8a16_bf16")
    ):
        return False
    try:
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        kv_rows_cache, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
        kv_u8_rows = kv_rows_cache.view(torch.uint8)
        if (
            int(block_stride_rows) < block_size
            or (int(block_stride_rows) & 63) != 0
            or kv_u8_rows.ndim != 2
            or (int(kv_u8_rows.shape[0]) & 63) != 0
            or int(kv_u8_rows.shape[0]) < 64
            or int(kv_u8_rows.shape[1]) != 656
            or int(kv_u8_rows.stride(1)) != 1
            or int(kv_u8_rows.stride(0)) != 656
            or (int(kv_u8_rows.data_ptr()) & 15) != 0
        ):
            return False
    except Exception:
        return False
    return True


def run_sparse_sp_full_heads_bf16(
    attn_layer: Any,
    positions: torch.Tensor,
    hidden_half: torch.Tensor,
    full_num_tokens: int,
    llama_4_scaling: Any = None,
) -> torch.Tensor:
    """12-Layer Sparse MLA 32-head SP Full-Heads + 50%/50% Complementary Quarter-Split IndexPool.

    Eliminates 12x `[M, 3072]` AG + 12x `[M, 3072]` RS (`12,288 -> 1,408 B/tok` packed
    `kv_c[512] | k_pe[64] | idx_key[128]` gather), halves `qkv_a + gate_32h`, `mrope_norm`,
    `token_key_projection`, `IndexPool` scoring (exact `50.0% / 50.0%` `[0:M/4) U [3M/4:M)` vs
    `[M/4:3M/4)` causal work balance), and `32h` `sink_mla_extend_bf16` KV gathers.
    """
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.forward_context import get_forward_context
    from vllm.models.hy_v4.common.mrope import rope_into, token_rope
    from vllm.models.hy_v4_flash.common.indexpool_cache import POOL_PAGE_SIZE
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import (
        pool_quantize_write,
        quantize_query,
    )
    from vllm.models.hy_v4_flash.nvidia.indexpool_prepare import (
        prepare_groups,
        write_tails,
    )
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales
    from vllm.utils.math_utils import cdiv

    rank = int(get_tensor_model_parallel_rank())
    x_2d = hidden_half.reshape(-1, int(hidden_half.shape[-1]))
    m_half = int(x_2d.shape[0])
    q_row_offset = rank * m_half
    my_valid_rows = (
        min(m_half, full_num_tokens)
        if rank == 0
        else max(0, full_num_tokens - m_half)
    )

    # 1. Local M/2 single-GEMM [fused_qkv_a_proj (1600) ; linear_gate_32h (8192) ; tk_proj (128)]
    #    (W18.4-P2: 256-MiB slab-merged Indexer token_key_projection in the same W8A8 GEMM)
    tk_w_col = getattr(attn_layer, "_hy41_sp_qkv_gate_tk_w_col", None)
    tk_ws_row = getattr(attn_layer, "_hy41_sp_qkv_gate_tk_ws_row", None)
    idx_key_precomputed: torch.Tensor | None = None
    if (
        _ENABLE_INDEXER_PROJ_FP8
        and isinstance(tk_w_col, torch.Tensor)
        and isinstance(tk_ws_row, torch.Tensor)
    ):
        qg_out = try_linear_prefill_w8a8_bf16(x_2d, tk_w_col, tk_ws_row)
        assert qg_out is not None
        q_lora_rank = int(attn_layer.q_lora_rank)
        qkv_n = q_lora_rank + int(attn_layer.kv_lora_rank) + int(attn_layer.qk_rope_head_dim)
        gate_cols = int(qg_out.shape[1]) - qkv_n - 128
        assert gate_cols > 0
        q_c_raw = qg_out[:, :q_lora_rank]
        kv_lora = qg_out[:, q_lora_rank:qkv_n]
        gate_32h = qg_out[:, qkv_n : qkv_n + gate_cols]
        idx_key_precomputed = attn_layer.indexer.token_key_norm(
            qg_out[:, qkv_n + gate_cols :].contiguous()
        ).bfloat16()
    else:
        qg_out = try_linear_prefill_w8a8_bf16(
            x_2d,
            attn_layer._hy41_sp_qkv_gate_w_col,
            attn_layer._hy41_sp_qkv_gate_ws_row,
        )
        assert qg_out is not None
        q_lora_rank = int(attn_layer.q_lora_rank)
        qkv_n = q_lora_rank + int(attn_layer.kv_lora_rank) + int(attn_layer.qk_rope_head_dim)
        q_c_raw = qg_out[:, :q_lora_rank]
        kv_lora = qg_out[:, q_lora_rank:qkv_n]
        gate_32h = qg_out[:, qkv_n:]

    # 2. Local M/2 fused q_norm + kv_norm + k_pe RoPE + idx_key pack
    #    W18-P1/Z2a (seq > 2048): direct 912 B/row [fp8_ds_mla (328 BF16 = 656 B) | idx_key (128 BF16 = 256 B)] (-35.2% wire!)
    rotary_emb = attn_layer.rotary_emb
    rope_pos_full, cos_sin = token_rope(
        rotary_emb, positions, rotary_emb._match_cos_sin_cache_dtype(kv_lora)
    )
    rope_pos = sp_shard_positions(rope_pos_full).contiguous()

    indexer = attn_layer.indexer
    mla_attn = attn_layer.mla_attn
    fwd_ctx = get_forward_context()
    attn_meta_dict = fwd_ctx.attn_metadata
    assert isinstance(attn_meta_dict, dict)
    meta = attn_meta_dict[mla_attn.layer_name]
    km = attn_meta_dict[indexer.k_cache.prefix]
    tm = attn_meta_dict[indexer.tail_cache.prefix]
    num_reqs = int(meta.num_reqs)
    qsl = meta.query_start_loc[: num_reqs + 1]
    sl = meta.seq_lens[:num_reqs]
    _, eff_max_seq_len, need_prefix = _eff_prefill_seq_info(meta, full_num_tokens)
    use_short_sparse_mha = (
        _ENABLE_SWA_MHA_PREFILL
        and _ENABLE_SPARSE_MHA_PREFILL
        and 0 < eff_max_seq_len <= _SPARSE_MHA_MAX_SEQ_LEN
        and getattr(mla_attn, "_hy41_sp_w_kv_mha_col", None) is not None
        and getattr(mla_attn, "_hy41_sp_w_kv_mha_scale", None) is not None
        and has_sm121_op("swa_sink_mha_prefill_bf16_offset")
        and (
            not need_prefix
            or (
                _has_swa_prefix_unpack_op()
                and _valid_swa_prefix_inputs(mla_attn.kv_cache, meta, num_reqs)
            )
        )
    )
    direct_sparse_kv = (
        None
        if use_short_sparse_mha
        else _resolve_direct_fp8_ds_mla_kv_target(
            attn_layer,
            mla_attn,
            meta,
            fwd_ctx,
            m_half,
            full_num_tokens,
            rope_pos,
            cos_sin,
        )
    )

    q_nw = attn_layer.q_a_layernorm.weight
    kv_nw = attn_layer.kv_a_layernorm.weight
    q_c_normed: torch.Tensor | None = None
    qc_fp8: torch.Tensor | None = None
    qc_scale: torch.Tensor | None = None
    if direct_sparse_kv is not None:
        pack_half = torch.empty(
            (m_half, 456), dtype=torch.bfloat16, device=x_2d.device
        )
        idxq_w_col = getattr(attn_layer, "_hy41_sp_qb_idxq_w_col", None)
        idxq_ws_row = getattr(attn_layer, "_hy41_sp_qb_idxq_ws_row", None)
        use_ptpc_mrope = (
            _ENABLE_MROPE_NORM_PTPC_FP8
            and _ENABLE_INDEXER_PROJ_FP8
            and _has_live_sm121_op("fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41")
            and isinstance(idxq_w_col, torch.Tensor)
            and isinstance(idxq_ws_row, torch.Tensor)
            and q_lora_rank in (1024, 1536)
            and (int(kv_lora.stride(0)) & 7) == 0
            and (int(kv_lora.data_ptr()) & 15) == 0
        )
        if use_ptpc_mrope:
            qc_fp8 = torch.empty(
                (m_half, q_lora_rank), dtype=torch.float8_e4m3fn, device=x_2d.device
            )
            qc_scale = torch.empty(
                (m_half, 1), dtype=torch.float32, device=x_2d.device
            )
            ok_ptpc = _fused_mrope_norm_kv_ptpc_hy41(
                q_c_raw,
                kv_lora,
                q_nw,
                kv_nw,
                rope_pos,
                cos_sin,
                float(attn_layer.q_a_layernorm.variance_epsilon),
                float(attn_layer.kv_a_layernorm.variance_epsilon),
                direct_sparse_kv[4],
                q_bf16_out=None,
                qc_fp8_out=qc_fp8,
                qc_scale_out=qc_scale,
                kv_bf16_out=None,
                kv_ptpc_fp8_out=None,
                kv_ptpc_scale_out=None,
                kv_cache_fp8_out=pack_half[:, :328],
            )
            if not ok_ptpc:
                raise RuntimeError(
                    "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 precondition failed in Sparse SP prefill"
                )
        else:
            q_c_normed = torch.empty(
                (m_half, q_lora_rank), dtype=torch.bfloat16, device=x_2d.device
            )
            torch.ops.hy41_sm121.fused_mrope_norm_kv_fp8_ds_mla_hy41(
                q_c_raw,
                kv_lora,
                q_nw,
                kv_nw,
                rope_pos,
                cos_sin,
                float(attn_layer.q_a_layernorm.variance_epsilon),
                float(attn_layer.kv_a_layernorm.variance_epsilon),
                direct_sparse_kv[4],
                q_c_normed,
                None,
                pack_half[:, :328],
            )
        if idx_key_precomputed is not None:
            pack_half[:, 328:456].copy_(idx_key_precomputed)
            idx_key_precomputed = None
        else:
            idx_key_half = indexer.token_key_norm(
                indexer.token_key_projection(x_2d)[0]
            ).bfloat16()
            pack_half[:, 328:456].copy_(idx_key_half)
            del idx_key_half
    else:
        pack_half = torch.empty(
            (m_half, 704), dtype=torch.bfloat16, device=x_2d.device
        )
        if (
            _ENABLE_MROPE_NORM
            and has_sm121_op("fused_mrope_norm_hy41_bf16")
            and q_lora_rank in (1024, 1536)
            and rope_pos.is_cuda
            and rope_pos.ndim == 1
            and rope_pos.is_contiguous()
            and rope_pos.shape[0] >= m_half
            and rope_pos.dtype in (torch.int64, torch.int32)
            and cos_sin.is_cuda
            and cos_sin.ndim == 2
            and cos_sin.shape[0] > 0
            and cos_sin.shape[1] == 64
            and cos_sin.stride(1) == 1
            and cos_sin.dtype in (torch.bfloat16, torch.float32)
            and q_nw.is_cuda
            and kv_nw.is_cuda
            and q_nw.dtype == torch.bfloat16
            and kv_nw.dtype == torch.bfloat16
            and q_nw.is_contiguous()
            and kv_nw.is_contiguous()
            and q_nw.numel() == q_lora_rank
            and kv_nw.numel() == 512
        ):
            q_c_normed = torch.empty(
                (m_half, q_lora_rank), dtype=torch.bfloat16, device=x_2d.device
            )
            if m_half > 0:
                torch.ops.hy41_sm121.fused_mrope_norm_hy41_bf16(
                    q_c_raw,
                    kv_lora,
                    q_nw,
                    kv_nw,
                    rope_pos,
                    cos_sin,
                    float(attn_layer.q_a_layernorm.variance_epsilon),
                    float(attn_layer.kv_a_layernorm.variance_epsilon),
                    q_c_normed,
                    pack_half[:, :512],
                    pack_half[:, 512:576].unsqueeze(1),
                )
        else:
            kv_c_raw, k_pe_raw = kv_lora.split([512, 64], dim=-1)
            q_c_normed = attn_layer.q_a_layernorm(q_c_raw)
            pack_half[:, :512].copy_(attn_layer.kv_a_layernorm(kv_c_raw))
            k_pe_3d = k_pe_raw.unsqueeze(1).contiguous()
            rope_into(rope_pos, k_pe_3d, cos_sin, k_pe_3d)
            pack_half[:, 512:576].copy_(k_pe_3d.squeeze(1))

        if idx_key_precomputed is not None:
            pack_half[:, 576:704].copy_(idx_key_precomputed)
            idx_key_precomputed = None
        else:
            idx_key_half = indexer.token_key_norm(
                indexer.token_key_projection(x_2d)[0]
            ).bfloat16()
            pack_half[:, 576:704].copy_(idx_key_half)
            del idx_key_half

    overlap_sparse = _ENABLE_SPARSE_OVERLAP
    quant_q_half: torch.Tensor | None = None
    weights_half: torch.Tensor | None = None
    q_idx_half_precomputed: torch.Tensor | None = None

    # 3. Overlap 912 B/tok (seq > 2048) or 1,408 B/tok (seq <= 2048) AllGather behind 32-head q_b_proj + q_pe RoPE
    #    (+ O4: indexer query_projection, head_weight_projection, and quantize_query when seq > 2048!)
    ag_state: tuple[Any, ...] | None = sp_allgather_async_begin_bf16(pack_half)
    del pack_half
    try:
        qb_w_col = attn_layer._hy41_sp_qb_w_col
        qb_ws_row = attn_layer._hy41_sp_qb_ws_row
        qb_idxq_w_col = getattr(attn_layer, "_hy41_sp_qb_idxq_w_col", None)
        qb_idxq_ws_row = getattr(attn_layer, "_hy41_sp_qb_idxq_ws_row", None)
        qbi_out: torch.Tensor | None = None
        if (
            not use_short_sparse_mha
            and qc_fp8 is not None
            and qc_scale is not None
            and isinstance(qb_idxq_w_col, torch.Tensor)
            and isinstance(qb_idxq_ws_row, torch.Tensor)
        ):
            qbi_out = _run_rowwise_w8a8_gemm_bf16(
                qc_fp8, qc_scale, qb_idxq_w_col, qb_idxq_ws_row
            )
            del qc_fp8, qc_scale
            n_qb_cols = int(qb_w_col.shape[1])
            n_idx_h_all = int(indexer.num_heads)
            assert int(qbi_out.shape[1]) == n_qb_cols + n_idx_h_all * 128
            q_flat = qbi_out[:, :n_qb_cols]
            q_idx_half_precomputed = qbi_out[:, n_qb_cols:].view(
                m_half, n_idx_h_all, 128
            )
        elif qc_fp8 is not None and qc_scale is not None:
            q_flat = _run_rowwise_w8a8_gemm_bf16(qc_fp8, qc_scale, qb_w_col, qb_ws_row)
            del qc_fp8, qc_scale
        else:
            q_flat = try_linear_prefill_w8a8_bf16(q_c_normed, qb_w_col, qb_ws_row)
        assert q_flat is not None
        q_32h = q_flat.view(m_half, 32, 256)
        q_pe_view = q_32h[..., 192:]
        if not try_rope_into_hy41_bf16(rope_pos, q_pe_view, cos_sin, q_pe_view):
            rope_into(rope_pos, q_pe_view, cos_sin, q_pe_view)
        if llama_4_scaling is not None:
            if (
                isinstance(llama_4_scaling, torch.Tensor)
                and llama_4_scaling.ndim >= 1
                and int(llama_4_scaling.shape[0]) == full_num_tokens
            ):
                sc_half = sp_shard_rows(llama_4_scaling, pad_value=1.0)
                while sc_half.ndim < q_32h.ndim:
                    sc_half = sc_half.unsqueeze(-1)
                q_32h.mul_(sc_half)
            else:
                q_32h.mul_(llama_4_scaling)

        if overlap_sparse and not use_short_sparse_mha:
            n_idx_h_pre = int(indexer.num_heads)
            padded_idx_h_pre = 32 if n_idx_h_pre <= 32 else 64
            pos_half_pre = sp_shard_positions(positions)
            if q_idx_half_precomputed is not None:
                q_idx_half_pre = q_idx_half_precomputed.contiguous()
                q_idx_half_precomputed = None
            else:
                q_idx_half_pre = indexer.query_projection(q_c_normed)[0].view(
                    m_half, n_idx_h_pre, 128
                )
            del q_c_normed
            w_idx_half_pre = indexer.head_weight_projection(x_2d)[0]
            quant_q_half, weights_half = quantize_query(
                q_idx_half_pre,
                w_idx_half_pre,
                pos_half_pre,
                indexer.rope_parameters,
                padded_idx_h_pre,
            )
            del q_idx_half_pre, w_idx_half_pre

        # 4. Finish overlapped AllGather & scatter pre-quantized 656 B fp8_ds_mla directly to paged KV
        _ag, ag_state = ag_state, None
        pack_even = sp_allgather_async_finish_bf16(_ag)
        assert pack_even is not None
    finally:
        if ag_state is not None:
            sp_allgather_async_finish_bf16(ag_state, discard=True)

    if direct_sparse_kv is not None:
        kv_u8_target, layer_slots, block_size_t, bsr_t, _ = direct_sparse_kv
        mla_attn.prepare_kv_cache_update(meta)
        torch.ops.hy41_sm121.scatter_fp8_ds_mla_2half_slots_hy41(
            pack_even[:m_half, :328],
            pack_even[m_half : 2 * m_half, :328],
            kv_u8_target,
            layer_slots,
            full_num_tokens,
            block_size_t,
            bsr_t,
        )
        pack_full = pack_even[:full_num_tokens]
        del pack_even
        idx_key_full = pack_full[:, 328:456]
    else:
        pack_full = pack_even[:full_num_tokens]
        del pack_even
        kv_c_full = pack_full[:, :512]
        k_pe_full_3d = pack_full[:, 512:576].unsqueeze(1)
        idx_key_full = pack_full[:, 576:704]

        if getattr(mla_attn, "use_direct_call", True):
            slot_map_dict = fwd_ctx.slot_mapping
            layer_slots = (
                slot_map_dict.get(mla_attn.layer_name)
                if isinstance(slot_map_dict, dict)
                else slot_map_dict
            )
            mla_attn.prepare_kv_cache_update(meta)
            mla_attn.update_kv_cache(
                kv_c_full,
                k_pe_full_3d,
                mla_attn.kv_cache,
                layer_slots,
                meta,
                mla_attn.kv_cache_dtype,
                mla_attn._k_scale,
            )
            if mla_attn.hisparse_cache is not None:
                mla_attn.hisparse_cache.finish_kv_update()
        else:
            from vllm.model_executor.layers.attention.mla_attention import (
                _encode_layer_name,
            )

            torch.ops.vllm.unified_mla_kv_cache_update(
                kv_c_full,
                k_pe_full_3d,
                _encode_layer_name(mla_attn.layer_name),
                mla_attn.kv_cache_dtype,
                mla_attn._k_scale,
            )

    cache, tail = indexer.k_cache.kv_cache, indexer.tail_cache.kv_cache
    eff_idx_max_seq = int(km.max_seq_len)
    eff_width = max(
        POOL_PAGE_SIZE,
        cdiv(eff_idx_max_seq, indexer.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE,
    )
    km_pool_bt = km.block_table[
        :,
        : min(
            int(km.block_table.shape[1]),
            max(16, cdiv(eff_width // POOL_PAGE_SIZE, 16) * 16),
        ),
    ]
    (
        raw,
        group_positions,
        group_owner,
        groups,
        group_live,
        owner,
        logical,
        upper,
        score_lengths,
        token_table,
        live,
    ) = prepare_groups(
        idx_key_full,
        positions,
        tail,
        tm.block_table,
        km_pool_bt,
        km.query_start_loc,
        km.seq_lens,
        full_num_tokens,
        indexer.ratio,
    )
    if int(raw.shape[0]) > 0:
        pool_quantize_write(
            indexer.key_projection(raw),
            indexer.intra_group_ape,
            indexer.key_norm.weight,
            indexer.eps,
            group_positions,
            indexer.rope_parameters,
            cache,
            km.block_table,
            group_owner,
            groups,
            group_live,
            mqa_logits_use_mx_scales(),
        )
    write_tails(
        idx_key_full,
        positions,
        tail,
        tm.block_table,
        km.query_start_loc,
        km.seq_lens,
    )

    attn_out_32h = torch.empty(
        (m_half, 32, 256), dtype=torch.bfloat16, device=x_2d.device
    )
    oq_full = torch.empty((m_half, 8192), dtype=torch.float8_e4m3fn, device=x_2d.device)
    os_full = torch.empty((m_half, 1), dtype=torch.float32, device=x_2d.device)
    oq_quantized_done = False

    # 5A. Short-sequence (seq <= 2048): 100% top-2048 exact 32h swa_sink_mha_prefill_bf16_offset
    if use_short_sparse_mha:
        del q_c_normed
        _populate_short_seq_topk_snapshot_sp(
            attn_layer, logical, live, qsl, num_reqs, full_num_tokens
        )
        mla_attn.impl.record_logical_topk_ready()
        if my_valid_rows > 0:
            win = 2048
            kv_row_offset = max(0, (q_row_offset - (win - 1) - 32) & ~31)
            kv_row_end = min(full_num_tokens, q_row_offset + my_valid_rows)
            kv_rows = kv_row_end - kv_row_offset

            kc_slice = kv_c_full[kv_row_offset:kv_row_end].contiguous()
            kpe_slice = pack_full[kv_row_offset:kv_row_end, 512:576].contiguous()
            w_mha_col: torch.Tensor = mla_attn._hy41_sp_w_kv_mha_col
            ws_mha_row: torch.Tensor = mla_attn._hy41_sp_w_kv_mha_scale

            kc_q = torch.empty(
                (kv_rows, 512), dtype=torch.float8_e4m3fn, device=x_2d.device
            )
            kc_s = torch.empty((kv_rows, 1), dtype=torch.float32, device=x_2d.device)
            torch.ops.hy41_sm121.per_token_fp8_quant_bf16(kc_slice, kc_q, kc_s)
            q_kv_flat = _run_rowwise_w8a8_gemm_bf16(kc_q, kc_s, w_mha_col, ws_mha_row)
            del kc_q, kc_s, kc_slice
            q_kv_nope_v = q_kv_flat.view(kv_rows, 32, 448)

            p_kv_nope_v: torch.Tensor | None = None
            p_k_pe: torch.Tensor | None = None
            prefix_cap = 0
            if need_prefix:
                from vllm.v1.attention.backends.mla.sparse_utils import (
                    flat_kv_row_view,
                )

                bt = meta.block_table[:num_reqs]
                block_size = int(meta.block_size)
                kv_rows_cache, block_stride_rows = flat_kv_row_view(
                    mla_attn.kv_cache, block_size
                )
                kv_u8 = kv_rows_cache.view(torch.uint8)
                prefix_cap = win
                p_kv_nope_v, p_k_pe = _unpack_and_project_swa_prefix_w8a8_bf16(
                    kv_u8,
                    bt,
                    qsl,
                    sl,
                    block_size,
                    int(block_stride_rows),
                    prefix_cap,
                    win - 1,
                    w_mha_col,
                    ws_mha_row,
                    num_reqs,
                    32,
                )

            torch.ops.hy41_sm121.swa_sink_mha_prefill_bf16_offset(
                q_32h[:my_valid_rows],
                q_kv_nope_v,
                kpe_slice,
                p_kv_nope_v,
                p_k_pe,
                qsl,
                sl,
                getattr(mla_attn, "_hy41_sp_sinks", None),
                attn_out_32h[:my_valid_rows],
                float(mla_attn.scale),
                win,
                prefix_cap,
                q_row_offset,
                kv_row_offset,
            )
            del q_kv_nope_v, q_kv_flat, kpe_slice
        del pack_full
    else:
        # 5B. Long-sequence (seq > 2048): 50%/50% Complementary Quarter-Split IndexPool + 32h Extend
        del pack_full
        from vllm.v1.attention.backends.mla.sparse_utils import (
            flat_kv_row_view,
            triton_convert_req_index_to_global_index,
        )

        n_idx_h = int(indexer.num_heads)
        padded_idx_h = 32 if n_idx_h <= 32 else 64
        if quant_q_half is None or weights_half is None:
            pos_half = sp_shard_positions(positions)
            if q_idx_half_precomputed is not None:
                q_idx_half = q_idx_half_precomputed.contiguous()
                q_idx_half_precomputed = None
            else:
                q_idx_half = indexer.query_projection(q_c_normed)[0].view(
                    m_half, n_idx_h, 128
                )
            del q_c_normed
            w_idx_half = indexer.head_weight_projection(x_2d)[0]
            quant_q_half, weights_half = quantize_query(
                q_idx_half,
                w_idx_half,
                pos_half,
                indexer.rope_parameters,
                padded_idx_h,
            )
            del q_idx_half, w_idx_half

        if indexer.logits_budget < eff_width:
            raise ValueError("IndexPool logits budget cannot hold a single scoring row")
        idx_chunk = max(1, int(indexer.logits_budget) // eff_width)
        topk_buf = getattr(attn_layer, "topk_indices_buffer", None)
        topk_w = (
            int(topk_buf.shape[1])
            if isinstance(topk_buf, torch.Tensor) and topk_buf.ndim == 2
            else int(indexer.topk)
        )

        if eff_max_seq_len >= _SPARSE_SP_IDX_SWAP_MIN_SEQ:
            q_swap, q0_end, q2_end, q3_valid = compute_complementary_quarter_plan(
                full_num_tokens, m_half
            )
        else:
            q_swap, q0_end, q2_end, q3_valid = 0, m_half, 2 * m_half, 0
        q2_len = m_half - q_swap

        k_ext_swap = (
            compute_sparse_extend_balance_swap(full_num_tokens, m_half, topk_w)
            if (_ENABLE_SPARSE_SP_EXTEND_BALANCE and num_reqs == 1 and not need_prefix)
            else 0
        )

        # Prepare 32h extend resources up front so local ready rows can overlap Swap 2 (`O1`) & `tx_ext` (`O2`).
        block_size = int(meta.block_size) if my_valid_rows > 0 else 0
        block_stride_rows = 0
        kv_u8_rows: torch.Tensor | None = None
        req_ids_my: torch.Tensor | None = None
        req_id_all = getattr(meta, "req_id_per_token", None)
        bt_2d = getattr(meta, "block_table", None)
        use_logical_extend = False
        if my_valid_rows > 0:
            kv_rows_cache, block_stride_rows = flat_kv_row_view(
                mla_attn.kv_cache, block_size
            )
            kv_u8_rows = kv_rows_cache.view(torch.uint8)
            if isinstance(req_id_all, torch.Tensor) and req_id_all.ndim == 1:
                req_ids_my = req_id_all[
                    q_row_offset : q_row_offset + my_valid_rows
                ]
            use_logical_extend = (
                _ENABLE_SPARSE_LOGICAL_EXTEND
                and has_sm121_op("sink_mla_extend_logical_bf16")
                and isinstance(bt_2d, torch.Tensor)
                and bt_2d.is_cuda
                and bt_2d.ndim == 2
                and bt_2d.stride(1) == 1
                and bt_2d.dtype == torch.int32
                and isinstance(req_id_all, torch.Tensor)
                and req_id_all.is_cuda
                and req_id_all.ndim == 1
                and int(req_id_all.shape[0]) >= full_num_tokens
                and req_id_all.stride(0) >= 0
                and req_id_all.dtype == torch.int32
                and req_ids_my is not None
                and int(req_ids_my.shape[0]) == my_valid_rows
                and (kv_u8_rows.data_ptr() & 15) == 0
                and (kv_u8_rows.stride(0) & 15) == 0
            )

        win_m = _SPARSE_EXTEND_WIN_M if _SPARSE_EXTEND_WIN_M > 0 else my_valid_rows
        max_win = min(my_valid_rows, win_m + 63) if my_valid_rows > 0 else 0
        q_cat_buf = q_32h.new_empty((max_win, 32, 576)) if max_win > 0 else None
        mqa_buf = q_32h.new_empty((max_win, 32, 512)) if max_win > 0 else None
        sp_sinks = getattr(mla_attn, "_hy41_sp_sinks", None)
        sm_scale = float(mla_attn.scale)
        kv_flat_u8: torch.Tensor | None = None
        if my_valid_rows > 0 and not use_logical_extend:
            assert kv_u8_rows is not None
            total_strided_pages = int(kv_u8_rows.shape[0]) // 64
            kv_flat_u8 = kv_u8_rows.as_strided(
                (total_strided_pages, 64 * 656), (64 * 656, 1)
            )
        hoisted_w_uk: torch.Tensor | None = None
        hoisted_w_uv: torch.Tensor | None = None
        hoisted_ready = False

        use_sparse_bmm_w8a8 = (
            _ENABLE_MLA_BMM_FP8
            and _ENABLE_SPARSE_MLA_BMM_W8A8
            and m_half >= _SPARSE_MLA_BMM_W8A8_MIN_M
            and (
                (
                    _has_live_sm121_op("mla_uk_w8a8_smem_bm32_bn256_hy41")
                    and _has_live_sm121_op("mla_uv_w8a8_smem_bm32_bn256_hy41")
                )
                or (
                    _has_live_sm121_op("mla_uk_cat_w8a8_bf16_hy41")
                    and _has_live_sm121_op("mla_uv_w8a8_bf16_hy41")
                )
            )
        )

        def _ensure_hoisted() -> None:
            nonlocal hoisted_w_uk, hoisted_w_uv, hoisted_ready
            if not hoisted_ready and my_valid_rows > 0:
                if not use_sparse_bmm_w8a8:
                    hoisted_w_uk, hoisted_w_uv = hoist_mla_uk_uv_dequant_bf16(
                        m_half,
                        mla_attn._hy41_sp_w_uk_fp8,
                        mla_attn._hy41_sp_w_uk_scale,
                        mla_attn._hy41_sp_w_uv_fp8,
                        mla_attn._hy41_sp_w_uv_scale,
                    )
                hoisted_ready = True

        def _run_extend_subrange(
            topk_src: torch.Tensor, r_start: int, r_end: int
        ) -> None:
            if r_end <= r_start:
                return
            _ensure_hoisted()
            assert q_cat_buf is not None and mqa_buf is not None
            ws_cur = r_start
            while ws_cur < r_end:
                we_cur = min(ws_cur + win_m, r_end)
                if r_end - we_cur < 64:
                    we_cur = r_end
                w_rows = we_cur - ws_cur
                q_cat_w = q_cat_buf[:w_rows]
                mqa_w = mqa_buf[:w_rows]
                q_cat_res: torch.Tensor | None = None
                if use_sparse_bmm_w8a8:
                    # W18.3-P2: 0 B extra UMA scratch by aliasing dead `mqa_w` (1,024 B >= 196 B per (m, h))
                    q_cat_res = try_mla_uk_cat_w8a8_bf16(
                        q_32h[ws_cur:we_cur],
                        mla_attn._hy41_sp_w_uk_fp8,
                        mla_attn._hy41_sp_w_uk_scale,
                        out=q_cat_w,
                        scratch_u8=mqa_w.view(torch.uint8),
                        min_rows=1,
                    )
                if q_cat_res is None:
                    q_cat_res = try_mla_uk_cat_w8a16_bf16(
                        q_32h[ws_cur:we_cur],
                        mla_attn._hy41_sp_w_uk_fp8,
                        mla_attn._hy41_sp_w_uk_scale,
                        out=q_cat_w,
                        w_uk_bf16=hoisted_w_uk,
                    )
                assert q_cat_res is not None
                if use_logical_extend:
                    assert kv_u8_rows is not None and req_ids_my is not None and bt_2d is not None
                    torch.ops.hy41_sm121.sink_mla_extend_logical_bf16(
                        q_cat_w,
                        kv_u8_rows,
                        topk_src[ws_cur:we_cur],
                        req_ids_my[ws_cur:we_cur],
                        bt_2d,
                        sp_sinks,
                        mqa_w,
                        sm_scale,
                        block_size,
                        int(block_stride_rows),
                    )
                else:
                    assert kv_flat_u8 is not None
                    torch.ops.hy41_sm121.sink_mla_extend_bf16(
                        q_cat_w,
                        kv_flat_u8,
                        topk_src[ws_cur:we_cur],
                        sp_sinks,
                        mqa_w,
                        sm_scale,
                    )
                ok_uv = False
                if use_sparse_bmm_w8a8:
                    # W18.3-P2: 0 B extra UMA scratch by aliasing dead `q_cat_w` (1,152 B >= 516 B per (m, h))
                    ok_uv = try_mla_uv_w8a8_bf16(
                        mqa_w,
                        mla_attn._hy41_sp_w_uv_fp8,
                        mla_attn._hy41_sp_w_uv_scale,
                        attn_out_32h[ws_cur:we_cur],
                        scratch_u8=q_cat_w.view(torch.uint8),
                        min_rows=1,
                    )
                if not ok_uv:
                    ok_uv = try_mla_uv_w8a16_bf16(
                        mqa_w,
                        mla_attn._hy41_sp_w_uv_fp8,
                        mla_attn._hy41_sp_w_uv_scale,
                        attn_out_32h[ws_cur:we_cur],
                        w_uv_bf16=hoisted_w_uv,
                    )
                assert ok_uv
                ws_cur = we_cur

        early_done_lo = 0
        early_done_hi = 0
        if q_swap > 0 and overlap_sparse:
            # W18-P3 + O1: zero redundant -1 memset on peer-overwritten half & zero Rank-1 q12 cat/copyback,
            # hiding Swap 1 behind local Q0 (Rank 0) / Q2 (Rank 1) scoring and Swap 2 behind early local extend!
            my_topk_padded = torch.empty(
                (m_half, topk_w), dtype=torch.int32, device=x_2d.device
            )
            if rank == 0:
                my_topk_padded[:q0_end].fill_(-1)
            else:
                my_topk_padded[:q2_len].fill_(-1)
                if q2_len + q3_valid < m_half:
                    my_topk_padded[q2_len + q3_valid :].fill_(-1)

            my_q_send_slice = (
                quant_q_half[q0_end:m_half, :n_idx_h, :]
                if rank == 0
                else quant_q_half[m_half - q_swap : m_half, :n_idx_h, :]
            )
            my_w_send_slice = (
                weights_half[q0_end:m_half, :n_idx_h]
                if rank == 0
                else weights_half[m_half - q_swap : m_half, :n_idx_h]
            )
            q_bf16_cols = n_idx_h * 64
            w_bf16_cols = n_idx_h * 2
            tx_idx_q = torch.empty(
                (q_swap, q_bf16_cols + w_bf16_cols),
                dtype=torch.bfloat16,
                device=x_2d.device,
            )
            tx_idx_q[:, :q_bf16_cols].copy_(
                my_q_send_slice.contiguous().view(torch.bfloat16).view(q_swap, q_bf16_cols)
            )
            tx_idx_q[:, q_bf16_cols:].copy_(
                my_w_send_slice.contiguous().view(torch.bfloat16).view(q_swap, w_bf16_cols)
            )
            swap1_state: tuple[Any, ...] | None = sp_p2p_swap_async_begin_bf16(tx_idx_q)
            del tx_idx_q
            try:
                if rank == 0:
                    _score_indexpool_range_sp(
                        indexer,
                        cache,
                        quant_q_half[:q0_end],
                        weights_half[:q0_end],
                        upper[:q0_end],
                        score_lengths[:q0_end],
                        owner[:q0_end],
                        token_table[:q0_end],
                        logical[:q0_end],
                        live[:q0_end],
                        eff_width,
                        idx_chunk,
                        my_topk_padded[:q0_end],
                    )
                else:
                    _score_indexpool_range_sp(
                        indexer,
                        cache,
                        quant_q_half[:q2_len],
                        weights_half[:q2_len],
                        upper[m_half:q2_end],
                        score_lengths[m_half:q2_end],
                        owner[m_half:q2_end],
                        token_table[m_half:q2_end],
                        logical[m_half:q2_end],
                        live[m_half:q2_end],
                        eff_width,
                        idx_chunk,
                        my_topk_padded[:q2_len],
                    )
                topk_for_peer = torch.full(
                    (q_swap, topk_w), -1, dtype=torch.int32, device=x_2d.device
                )
                _s1, swap1_state = swap1_state, None
                rx_idx_q = sp_p2p_swap_async_finish_bf16(_s1)
                assert rx_idx_q is not None
            finally:
                if swap1_state is not None:
                    sp_p2p_swap_async_finish_bf16(swap1_state, discard=True)
            del quant_q_half, weights_half

            peer_quant_q = torch.zeros(
                (q_swap, padded_idx_h, 128),
                dtype=torch.float8_e4m3fn,
                device=x_2d.device,
            )
            peer_quant_q[:, :n_idx_h, :].copy_(
                rx_idx_q[:, :q_bf16_cols]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .view(q_swap, n_idx_h, 128)
            )
            peer_weights = torch.zeros(
                (q_swap, padded_idx_h), dtype=torch.float32, device=x_2d.device
            )
            peer_weights[:, :n_idx_h].copy_(
                rx_idx_q[:, q_bf16_cols:]
                .contiguous()
                .view(torch.float32)
                .view(q_swap, n_idx_h)
            )
            del rx_idx_q

            if rank == 0:
                _score_indexpool_range_sp(
                    indexer,
                    cache,
                    peer_quant_q[:q3_valid],
                    peer_weights[:q3_valid],
                    upper[q2_end:full_num_tokens],
                    score_lengths[q2_end:full_num_tokens],
                    owner[q2_end:full_num_tokens],
                    token_table[q2_end:full_num_tokens],
                    logical[q2_end:full_num_tokens],
                    live[q2_end:full_num_tokens],
                    eff_width,
                    idx_chunk,
                    topk_for_peer[:q3_valid],
                )
            else:
                _score_indexpool_range_sp(
                    indexer,
                    cache,
                    peer_quant_q,
                    peer_weights,
                    upper[q0_end:m_half],
                    score_lengths[q0_end:m_half],
                    owner[q0_end:m_half],
                    token_table[q0_end:m_half],
                    logical[q0_end:m_half],
                    live[q0_end:m_half],
                    eff_width,
                    idx_chunk,
                    topk_for_peer,
                )
            del peer_quant_q, peer_weights

            swap2_state: tuple[Any, ...] | None = sp_p2p_swap_async_begin_bf16(
                topk_for_peer.view(torch.bfloat16)
            )
            try:
                if my_valid_rows > 0 and use_logical_extend:
                    _ensure_hoisted()
                    if hoisted_w_uk is None:
                        if rank == 0:
                            cand_lo = k_ext_swap if k_ext_swap > 0 else 0
                            raw_hi = max(cand_lo, min(q0_end, my_valid_rows))
                        else:
                            cand_lo = 0
                            unswapped_hi = (
                                (my_valid_rows - k_ext_swap)
                                if k_ext_swap > 0
                                else my_valid_rows
                            )
                            raw_hi = max(0, min(q2_len, unswapped_hi))
                        span = raw_hi - cand_lo
                        aligned_span = (
                            (span // 192) * 192 if span >= 192 else (span & ~63)
                        )
                        if aligned_span > 0:
                            early_done_lo = cand_lo
                            early_done_hi = cand_lo + aligned_span
                            _run_extend_subrange(
                                my_topk_padded[:my_valid_rows],
                                early_done_lo,
                                early_done_hi,
                            )
                _s2, swap2_state = swap2_state, None
                rx_topk_bf16 = sp_p2p_swap_async_finish_bf16(_s2)
                assert rx_topk_bf16 is not None
            finally:
                if swap2_state is not None:
                    sp_p2p_swap_async_finish_bf16(swap2_state, discard=True)
            rx_topk = rx_topk_bf16.view(torch.int32)
            if rank == 0:
                my_topk_padded[q0_end:m_half].copy_(rx_topk)
            else:
                my_topk_padded[q2_len : q2_len + q3_valid].copy_(rx_topk[:q3_valid])
            del topk_for_peer, rx_topk, rx_topk_bf16
        elif q_swap > 0:
            my_topk_padded = torch.full(
                (m_half, topk_w), -1, dtype=torch.int32, device=x_2d.device
            )
            my_q_send_slice = (
                quant_q_half[q0_end:m_half, :n_idx_h, :]
                if rank == 0
                else quant_q_half[m_half - q_swap : m_half, :n_idx_h, :]
            )
            my_w_send_slice = (
                weights_half[q0_end:m_half, :n_idx_h]
                if rank == 0
                else weights_half[m_half - q_swap : m_half, :n_idx_h]
            )
            q_bf16_cols = n_idx_h * 64
            w_bf16_cols = n_idx_h * 2
            tx_idx_q = torch.empty(
                (q_swap, q_bf16_cols + w_bf16_cols),
                dtype=torch.bfloat16,
                device=x_2d.device,
            )
            tx_idx_q[:, :q_bf16_cols].copy_(
                my_q_send_slice.contiguous().view(torch.bfloat16).view(q_swap, q_bf16_cols)
            )
            tx_idx_q[:, q_bf16_cols:].copy_(
                my_w_send_slice.contiguous().view(torch.bfloat16).view(q_swap, w_bf16_cols)
            )
            rx_idx_q = sp_p2p_swap_bf16(tx_idx_q)
            del tx_idx_q

            peer_quant_q = torch.zeros(
                (q_swap, padded_idx_h, 128),
                dtype=torch.float8_e4m3fn,
                device=x_2d.device,
            )
            peer_quant_q[:, :n_idx_h, :].copy_(
                rx_idx_q[:, :q_bf16_cols]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .view(q_swap, n_idx_h, 128)
            )
            peer_weights = torch.zeros(
                (q_swap, padded_idx_h), dtype=torch.float32, device=x_2d.device
            )
            peer_weights[:, :n_idx_h].copy_(
                rx_idx_q[:, q_bf16_cols:]
                .contiguous()
                .view(torch.float32)
                .view(q_swap, n_idx_h)
            )
            del rx_idx_q

            if rank == 0:
                _score_indexpool_range_sp(
                    indexer,
                    cache,
                    quant_q_half[:q0_end],
                    weights_half[:q0_end],
                    upper[:q0_end],
                    score_lengths[:q0_end],
                    owner[:q0_end],
                    token_table[:q0_end],
                    logical[:q0_end],
                    live[:q0_end],
                    eff_width,
                    idx_chunk,
                    my_topk_padded[:q0_end],
                )
                topk_for_peer = torch.full(
                    (q_swap, topk_w), -1, dtype=torch.int32, device=x_2d.device
                )
                _score_indexpool_range_sp(
                    indexer,
                    cache,
                    peer_quant_q[:q3_valid],
                    peer_weights[:q3_valid],
                    upper[q2_end:full_num_tokens],
                    score_lengths[q2_end:full_num_tokens],
                    owner[q2_end:full_num_tokens],
                    token_table[q2_end:full_num_tokens],
                    logical[q2_end:full_num_tokens],
                    live[q2_end:full_num_tokens],
                    eff_width,
                    idx_chunk,
                    topk_for_peer[:q3_valid],
                )
                rx_topk = sp_p2p_swap_bf16(topk_for_peer.view(torch.bfloat16)).view(
                    torch.int32
                )
                my_topk_padded[q0_end:m_half].copy_(rx_topk)
                del topk_for_peer, rx_topk
            else:
                q12_quant = torch.cat([peer_quant_q, quant_q_half[:q2_len]], dim=0)
                q12_weights = torch.cat([peer_weights, weights_half[:q2_len]], dim=0)
                topk_q12 = torch.full(
                    (m_half, topk_w), -1, dtype=torch.int32, device=x_2d.device
                )
                _score_indexpool_range_sp(
                    indexer,
                    cache,
                    q12_quant,
                    q12_weights,
                    upper[q0_end:q2_end],
                    score_lengths[q0_end:q2_end],
                    owner[q0_end:q2_end],
                    token_table[q0_end:q2_end],
                    logical[q0_end:q2_end],
                    live[q0_end:q2_end],
                    eff_width,
                    idx_chunk,
                    topk_q12,
                )
                del q12_quant, q12_weights
                my_topk_padded[:q2_len].copy_(topk_q12[q_swap:])
                rx_topk = sp_p2p_swap_bf16(
                    topk_q12[:q_swap].contiguous().view(torch.bfloat16)
                ).view(torch.int32)
                my_topk_padded[q2_len : q2_len + q3_valid].copy_(rx_topk[:q3_valid])
                del topk_q12, rx_topk
            del peer_quant_q, peer_weights, quant_q_half, weights_half
        else:
            my_topk_padded = torch.full(
                (m_half, topk_w), -1, dtype=torch.int32, device=x_2d.device
            )
            if my_valid_rows > 0:
                g_s = q_row_offset
                g_e = q_row_offset + my_valid_rows
                _score_indexpool_range_sp(
                    indexer,
                    cache,
                    quant_q_half[:my_valid_rows],
                    weights_half[:my_valid_rows],
                    upper[g_s:g_e],
                    score_lengths[g_s:g_e],
                    owner[g_s:g_e],
                    token_table[g_s:g_e],
                    logical[g_s:g_e],
                    live[g_s:g_e],
                    eff_width,
                    idx_chunk,
                    my_topk_padded[:my_valid_rows],
                )
            del quant_q_half, weights_half

        _sync_long_seq_topk_snapshot_sp(
            attn_layer,
            my_topk_padded,
            qsl,
            num_reqs,
            full_num_tokens,
            m_half,
            rank,
        )
        mla_attn.impl.record_logical_topk_ready()

        if my_valid_rows > 0:
            if use_logical_extend:
                topk_work = my_topk_padded[:my_valid_rows]
            else:
                assert req_ids_my is not None and bt_2d is not None
                topk_work = triton_convert_req_index_to_global_index(
                    req_ids_my,
                    bt_2d,
                    my_topk_padded[:my_valid_rows],
                    BLOCK_SIZE=block_size,
                    BLOCK_STRIDE_ROWS=int(block_stride_rows),
                    NUM_TOPK_TOKENS=topk_w,
                )
                if isinstance(topk_work, tuple):
                    topk_work = topk_work[0]
                if not topk_work.is_contiguous():
                    topk_work = topk_work.contiguous()

            _ensure_hoisted()
            if k_ext_swap > 0 and overlap_sparse and hoisted_w_uk is None:
                # O2: Hide BOTH 600-row balance swaps (`tx_ext` & `rx_attn`) behind local non-swapped
                # 32h extend & per-row `fused_sigmoid_gate_mul_fp8_quant_bf16`!
                swap_s = 0 if rank == 0 else (my_valid_rows - k_ext_swap)
                swap_e = swap_s + k_ext_swap
                idx_bf16_cols = topk_w * 2
                idx_bf16_pad = (idx_bf16_cols + 7) & ~7
                tx_ext = torch.empty(
                    (k_ext_swap, 8192 + idx_bf16_pad),
                    dtype=torch.bfloat16,
                    device=x_2d.device,
                )
                tx_ext[:, :8192].copy_(
                    q_32h[swap_s:swap_e].reshape(k_ext_swap, 8192)
                )
                tx_ext[:, 8192 : 8192 + idx_bf16_cols].copy_(
                    topk_work[swap_s:swap_e]
                    .contiguous()
                    .view(torch.bfloat16)
                    .view(k_ext_swap, idx_bf16_cols)
                )
                if idx_bf16_pad > idx_bf16_cols:
                    tx_ext[:, 8192 + idx_bf16_cols :].zero_()
                ext_state: tuple[Any, ...] | None = sp_p2p_swap_async_begin_bf16(tx_ext)
                del tx_ext
                try:
                    if rank == 0:
                        rem_lo = max(swap_e, early_done_hi)
                        _run_extend_subrange(topk_work, rem_lo, my_valid_rows)
                    else:
                        rem_lo = early_done_hi
                        _run_extend_subrange(topk_work, rem_lo, swap_s)
                    _es, ext_state = ext_state, None
                    rx_ext = sp_p2p_swap_async_finish_bf16(_es)
                    assert rx_ext is not None
                finally:
                    if ext_state is not None:
                        sp_p2p_swap_async_finish_bf16(ext_state, discard=True)
                q_32h[swap_s:swap_e].copy_(
                    rx_ext[:, :8192].view(k_ext_swap, 32, 256)
                )
                topk_work[swap_s:swap_e].copy_(
                    rx_ext[:, 8192 : 8192 + idx_bf16_cols]
                    .contiguous()
                    .view(torch.int32)
                    .view(k_ext_swap, topk_w)
                )
                del rx_ext
                _run_extend_subrange(topk_work, swap_s, swap_e)
                del q_cat_buf, mqa_buf, topk_work

                if my_valid_rows < m_half:
                    attn_out_32h[my_valid_rows:].zero_()
                attn_2d_ov = attn_out_32h.view(m_half, 8192)
                attn_state: tuple[Any, ...] | None = sp_p2p_swap_async_begin_bf16(
                    attn_2d_ov[swap_s:swap_e]
                )
                try:
                    if swap_s > 0:
                        torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(
                            attn_2d_ov[:swap_s],
                            gate_32h[:swap_s],
                            oq_full[:swap_s],
                            os_full[:swap_s],
                        )
                    if swap_e < m_half:
                        torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(
                            attn_2d_ov[swap_e:m_half],
                            gate_32h[swap_e:m_half],
                            oq_full[swap_e:m_half],
                            os_full[swap_e:m_half],
                        )
                    _as, attn_state = attn_state, None
                    rx_attn = sp_p2p_swap_async_finish_bf16(_as)
                    assert rx_attn is not None
                finally:
                    if attn_state is not None:
                        sp_p2p_swap_async_finish_bf16(attn_state, discard=True)
                attn_out_32h[swap_s:swap_e].copy_(
                    rx_attn.view(k_ext_swap, 32, 256)
                )
                del rx_attn
                torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(
                    attn_2d_ov[swap_s:swap_e],
                    gate_32h[swap_s:swap_e],
                    oq_full[swap_s:swap_e],
                    os_full[swap_s:swap_e],
                )
                oq_quantized_done = True
            else:
                swap_s = 0
                swap_e = 0
                if k_ext_swap > 0:
                    swap_s = 0 if rank == 0 else (my_valid_rows - k_ext_swap)
                    swap_e = swap_s + k_ext_swap
                    idx_bf16_cols = topk_w * 2
                    idx_bf16_pad = (idx_bf16_cols + 7) & ~7
                    tx_ext = torch.empty(
                        (k_ext_swap, 8192 + idx_bf16_pad),
                        dtype=torch.bfloat16,
                        device=x_2d.device,
                    )
                    tx_ext[:, :8192].copy_(
                        q_32h[swap_s:swap_e].reshape(k_ext_swap, 8192)
                    )
                    tx_ext[:, 8192 : 8192 + idx_bf16_cols].copy_(
                        topk_work[swap_s:swap_e]
                        .contiguous()
                        .view(torch.bfloat16)
                        .view(k_ext_swap, idx_bf16_cols)
                    )
                    if idx_bf16_pad > idx_bf16_cols:
                        tx_ext[:, 8192 + idx_bf16_cols :].zero_()
                    rx_ext = sp_p2p_swap_bf16(tx_ext)
                    del tx_ext
                    q_32h[swap_s:swap_e].copy_(
                        rx_ext[:, :8192].view(k_ext_swap, 32, 256)
                    )
                    topk_work[swap_s:swap_e].copy_(
                        rx_ext[:, 8192 : 8192 + idx_bf16_cols]
                        .contiguous()
                        .view(torch.int32)
                        .view(k_ext_swap, topk_w)
                    )
                    del rx_ext

                if early_done_hi > early_done_lo:
                    _run_extend_subrange(topk_work, 0, early_done_lo)
                    _run_extend_subrange(topk_work, early_done_hi, my_valid_rows)
                else:
                    _run_extend_subrange(topk_work, 0, my_valid_rows)
                del q_cat_buf, mqa_buf, topk_work
                if k_ext_swap > 0:
                    rx_attn = sp_p2p_swap_bf16(
                        attn_out_32h[swap_s:swap_e].reshape(k_ext_swap, 8192)
                    )
                    attn_out_32h[swap_s:swap_e].copy_(
                        rx_attn.view(k_ext_swap, 32, 256)
                    )
                    del rx_attn
        else:
            del q_cat_buf, mqa_buf
        del my_topk_padded

    if not oq_quantized_done and my_valid_rows < m_half:
        attn_out_32h[my_valid_rows:].zero_()
    del q_32h, q_flat, qbi_out

    # 6. Local M/2 single-pass K=8192 register-resident fused_sigmoid_gate_mul_fp8_quant + sub=1024 o_proj
    o_proj = attn_layer.o_proj
    bias = getattr(o_proj, "bias", None)
    o_bias = (
        bias
        if bias is not None and not getattr(o_proj, "skip_bias_add", False)
        else None
    )
    if not oq_quantized_done:
        attn_2d = attn_out_32h.view(m_half, 8192)
        torch.ops.hy41_sm121.fused_sigmoid_gate_mul_fp8_quant_bf16(
            attn_2d, gate_32h, oq_full, os_full
        )
    del attn_out_32h, qg_out
    out_half = _run_rowwise_w8a8_gemm_bf16(
        oq_full,
        os_full,
        o_proj._hy41_sp_o_full_w_col,
        o_proj._hy41_sp_o_full_ws_row,
        bias=o_bias,
    )
    del oq_full, os_full

    post_norm = getattr(attn_layer, "post_proj_norm", None)
    if post_norm is not None:
        out_half = post_norm(out_half)
    return out_half.view(*hidden_half.shape[:-1], int(out_half.shape[-1]))


def can_moe_sp_local_latent(mlp_layer: Any, full_num_tokens: int) -> bool:
    if (
        not _ENABLE_PREFILL_SP
        or not _ENABLE_MOE_SP_LOCAL_LATENT
        or not _ENABLE_MOE_SP_FULL_SHARED
        or not _ENABLE_PREFILL_DENSE_W8A8
        or full_num_tokens < _PREFILL_SP_MIN_M
        or ((full_num_tokens + 1) // 2) < _PREFILL_W8A8_MIN_M
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("pack_moe_sp_latent_route_hy41")
        or not (
            (
                _ENABLE_MOE_ZERO_UNPACK
                and has_sm121_op("unpack_moe_sp_route_hy41")
            )
            or has_sm121_op("unpack_moe_sp_latent_route_hy41")
        )
    ):
        return False
    down = getattr(mlp_layer, "routed_expert_down_proj", None)
    up = getattr(mlp_layer, "routed_expert_up_proj", None)
    gate = getattr(mlp_layer, "gate", None)
    sh = getattr(mlp_layer, "shared_experts", None)
    experts = getattr(mlp_layer, "experts", None)
    if (
        down is None
        or up is None
        or gate is None
        or sh is None
        or experts is None
        or not getattr(up, "accumulates_residual", False)
        or getattr(down, "_hy41_w_col", None) is None
        or getattr(up, "_hy41_w_col", None) is None
        or int(down._hy41_w_col.shape[1]) != 1536
    ):
        return False
    gup = getattr(sh, "gate_up_proj", None)
    sh_down = getattr(sh, "down_proj", None)
    routed_exp = getattr(experts, "routed_experts", None)
    router = getattr(experts, "router", None)
    if (
        gup is None
        or sh_down is None
        or routed_exp is None
        or router is None
        or getattr(gup, "_hy41_w_col", None) is None
        or getattr(sh_down, "_hy41_w_col", None) is None
        or getattr(sh, "_hy41_sp_peer_gup_w_col", None) is None
        or getattr(sh, "_hy41_sp_peer_down_w_col", None) is None
        or getattr(routed_exp.quant_method, "is_monolithic", False)
        or getattr(experts.moe_config, "ep_size", 1) != 1
        or getattr(experts.moe_config, "tp_size", 2) != 2
    ):
        return False
    return True


def run_moe_sp_local_latent_bf16(
    moe_layer: Any,
    hidden_half: torch.Tensor,
    full_num_tokens: int,
) -> torch.Tensor:
    """Local M/2 latent down/up + router + shared_experts + 3,200 B/row gather + 1536d RS."""
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.forward_context import is_forward_context_available, get_forward_context

    if is_forward_context_available():
        fwd_ctx = get_forward_context()
        if getattr(fwd_ctx, "all_moe_layers", None) is not None:
            fwd_ctx.moe_layer_index += 1

    rank = get_tensor_model_parallel_rank()
    x_half = hidden_half.reshape(-1, int(hidden_half.shape[-1]))
    m_half = int(x_half.shape[0])

    pq = consume_ihc_fp8_prequant(x_half)
    if pq is None:
        pq = quantize_per_token_fp8_bf16(x_half)
    assert pq is not None
    xq_half, xs_half = pq

    down = moe_layer.routed_expert_down_proj
    sh = moe_layer.shared_experts
    gup = sh.gate_up_proj
    sh_down = sh.down_proj

    # 1. O3-AG: When `_ENABLE_MOE_AG_OVERLAP_GUP=1`, run ONLY `routed_expert_down_proj` (1536) + router + pack
    #    before `sp_allgather_async_begin_bf16(pack_half)` so BOTH `[own_shared_gup (1536) ; peer_shared_gup (1536)]`
    #    W8A8 GEMMs + 2x fused SwiGLU+FP8 quant (~1.17 ms) execute behind the 26.3 MB RoCE wire (~1.20 ms)!
    n_own_gup = int(gup._hy41_w_col.shape[1])
    n_peer_gup = int(sh._hy41_sp_peer_gup_w_col.shape[1])
    both_gup_w_col = getattr(sh, "_hy41_sp_both_gup_w_col", None)
    both_gup_ws_row = getattr(sh, "_hy41_sp_both_gup_ws_row", None)
    has_valid_both_gup = (
        isinstance(both_gup_w_col, torch.Tensor)
        and isinstance(both_gup_ws_row, torch.Tensor)
        and both_gup_w_col.ndim == 2
        and (n_own_gup & 15) == 0
        and (n_peer_gup & 15) == 0
        and int(both_gup_w_col.shape[0]) == int(xq_half.shape[1])
        and int(both_gup_w_col.shape[1]) == n_own_gup + n_peer_gup
        and both_gup_ws_row.shape == (1, n_own_gup + n_peer_gup)
    )
    defer_own_gup = _ENABLE_MOE_AG_OVERLAP_GUP
    dg_w_col = getattr(moe_layer, "_hy41_down_gup_w_col", None)
    dg_ws_row = getattr(moe_layer, "_hy41_down_gup_ws_row", None)
    dg_out: torch.Tensor | None = None
    own_gup_view: torch.Tensor | None = None
    if defer_own_gup:
        lat_half_view = _run_rowwise_w8a8_gemm_bf16(
            xq_half, xs_half, down._hy41_w_col, down._hy41_ws_row
        )
    elif dg_w_col is not None and dg_ws_row is not None:
        dg_out = _run_rowwise_w8a8_gemm_bf16(xq_half, xs_half, dg_w_col, dg_ws_row)
        lat_half_view = dg_out[:, :1536]
        own_gup_view = dg_out[:, 1536:]
    else:
        lat_half_view = _run_rowwise_w8a8_gemm_bf16(
            xq_half, xs_half, down._hy41_w_col, down._hy41_ws_row
        )
        own_gup_view = _run_rowwise_w8a8_gemm_bf16(
            xq_half, xs_half, gup._hy41_w_col, gup._hy41_ws_row
        )

    # 2. Local M/2 router GEMM + Top-16 sigmoid+bias -> 1-launch 3,200 B/row pack & RoCE AllGather
    router_logits_half = moe_layer.gate(x_half)
    if isinstance(router_logits_half, tuple):
        router_logits_half = router_logits_half[0]
    experts = moe_layer.experts
    routed_exp = experts.routed_experts
    routed_exp._ensure_moe_quant_config_init()
    topk_w_half, topk_id_half = experts.router.select_experts(
        hidden_states=x_half,
        router_logits=router_logits_half,
        topk_indices_dtype=torch.int32,
        input_ids=None,
    )
    del router_logits_half
    if topk_w_half.dtype != torch.float32 or not topk_w_half.is_contiguous():
        topk_w_half = topk_w_half.to(torch.float32).contiguous()
    if topk_id_half.dtype != torch.int32 or not topk_id_half.is_contiguous():
        topk_id_half = topk_id_half.to(torch.int32).contiguous()

    pack_half = torch.empty((m_half, 1600), dtype=torch.bfloat16, device=x_half.device)
    torch.ops.hy41_sm121.pack_moe_sp_latent_route_hy41(
        lat_half_view, topk_w_half, topk_id_half, pack_half
    )
    del lat_half_view, topk_w_half, topk_id_half

    # Overlap 3,200 B/row pack_half AllGather behind [own_gup ; peer_gup] W8A8 & 2x fused SwiGLU+FP8 quant
    ag_state: tuple[Any, ...] | None = sp_allgather_async_begin_bf16(pack_half)
    del pack_half
    try:
        if defer_own_gup:
            if has_valid_both_gup:
                assert both_gup_w_col is not None and both_gup_ws_row is not None
                both_gup_out = _run_rowwise_w8a8_gemm_bf16(
                    xq_half, xs_half, both_gup_w_col, both_gup_ws_row
                )
                del xq_half, xs_half
                own_pq = quantize_swiglu_per_token_fp8_bf16(
                    both_gup_out[:, :n_own_gup], sh.act_fn
                )
                peer_pq = quantize_swiglu_per_token_fp8_bf16(
                    both_gup_out[:, n_own_gup:], sh.act_fn
                )
                assert own_pq is not None and peer_pq is not None
                del both_gup_out
            else:
                own_gup_out = _run_rowwise_w8a8_gemm_bf16(
                    xq_half, xs_half, gup._hy41_w_col, gup._hy41_ws_row
                )
                own_pq = quantize_swiglu_per_token_fp8_bf16(own_gup_out, sh.act_fn)
                assert own_pq is not None
                del own_gup_out
                peer_gup_out = _run_rowwise_w8a8_gemm_bf16(
                    xq_half,
                    xs_half,
                    sh._hy41_sp_peer_gup_w_col,
                    sh._hy41_sp_peer_gup_ws_row,
                )
                del xq_half, xs_half
                peer_pq = quantize_swiglu_per_token_fp8_bf16(peer_gup_out, sh.act_fn)
                assert peer_pq is not None
                del peer_gup_out
        else:
            assert own_gup_view is not None
            own_pq = quantize_swiglu_per_token_fp8_bf16(own_gup_view, sh.act_fn)
            assert own_pq is not None
            del own_gup_view, dg_out
            peer_gup_out = _run_rowwise_w8a8_gemm_bf16(
                xq_half,
                xs_half,
                sh._hy41_sp_peer_gup_w_col,
                sh._hy41_sp_peer_gup_ws_row,
            )
            del xq_half, xs_half
            peer_pq = quantize_swiglu_per_token_fp8_bf16(peer_gup_out, sh.act_fn)
            assert peer_pq is not None
            del peer_gup_out
        _ag, ag_state = ag_state, None
        pack_full = sp_allgather_async_finish_bf16(_ag)[:full_num_tokens]
    finally:
        if ag_state is not None:
            sp_allgather_async_finish_bf16(ag_state, discard=True)

    from vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4 import (
        moe_l2_window_m,
        prefill_direct_moe_enabled,
        prefill_fp4_moe_min_m,
        run_routed_experts_window_hy41,
        run_routed_experts_windowed_range_hy41,
    )

    topk_w_full = torch.empty(
        (full_num_tokens, 16), dtype=torch.float32, device=x_half.device
    )
    topk_id_full = torch.empty(
        (full_num_tokens, 16), dtype=torch.int32, device=x_half.device
    )
    has_legacy_unpack = has_sm121_op("unpack_moe_sp_latent_route_hy41")
    use_zero_unpack = (
        _ENABLE_MOE_ZERO_UNPACK
        and has_sm121_op("unpack_moe_sp_route_hy41")
        and (
            (
                prefill_direct_moe_enabled()
                and full_num_tokens >= prefill_fp4_moe_min_m()
            )
            or not has_legacy_unpack
        )
    )
    if use_zero_unpack:
        if (
            pack_full.stride(1) != 1
            or pack_full.stride(0) < 1600
            or (pack_full.stride(0) & 7) != 0
            or (int(pack_full.data_ptr()) & 15) != 0
        ):
            pack_full = pack_full.clone()
        # Z1: Zero-unpack strided view `pack_full[:, :1536]` (`stride=1600`, 16B-aligned on every row)
        # directly into `moe_prefill_w4a4/w4a8_hy41`, unpacking only 128 B/row route metadata (`-96%` traffic)!
        torch.ops.hy41_sm121.unpack_moe_sp_route_hy41(
            pack_full, topk_w_full, topk_id_full
        )
        latent_full = pack_full[:, :1536]
        del pack_full
    else:
        if not pack_full.is_contiguous() or (int(pack_full.data_ptr()) & 15) != 0:
            pack_full = pack_full.clone()
        latent_full = torch.empty(
            (full_num_tokens, 1536), dtype=torch.bfloat16, device=x_half.device
        )
        torch.ops.hy41_sm121.unpack_moe_sp_latent_route_hy41(
            pack_full, latent_full, topk_w_full, topk_id_full
        )
        del pack_full

    # 3. Single-pass Routed Experts (avoiding 2x-8x 1.0 GB weight re-reads) + 0-SM DirectMesh RS
    #    overlapped behind local M/2 shared_experts (or Peer-First windowed split if > moe_l2_window_m)

    full_even = 2 * m_half
    routed_lat_even = torch.empty(
        (full_even, 1536), dtype=torch.bfloat16, device=x_half.device
    )
    if full_num_tokens < full_even:
        routed_lat_even[full_num_tokens:].zero_()

    routed_scale = float(getattr(experts, "routed_scaling_factor", 1.0))
    apply_routed_scale = (
        bool(getattr(experts, "_apply_routed_scaling_to_output", False))
        and routed_scale != 1.0
    )
    eff_routed_scale = routed_scale if apply_routed_scale else 1.0
    routed_exp._hy41_in_window_dispatch = True
    rs_state = None
    try:
        if full_num_tokens <= moe_l2_window_m():
            # Single 1x weight-read pass across all full_num_tokens (W4A4 / W4A8 / W4A16),
            # then ring 0-SM DirectMesh RS immediately so wire (~0.70 ms) hides behind shared_experts!
            run_routed_experts_window_hy41(
                routed_exp,
                latent_full,
                topk_w_full,
                topk_id_full,
                out_win=routed_lat_even[:full_num_tokens],
            )
            del latent_full, topk_w_full, topk_id_full
            rs_state = sp_reducescatter_plain_begin_bf16(routed_lat_even)
            launch_armed_engram_lookup_prefetch()
        else:
            peer_rank = 1 - rank
            peer_start = peer_rank * m_half
            peer_end = min(peer_start + m_half, full_num_tokens)
            own_start = rank * m_half
            own_end = min(own_start + m_half, full_num_tokens)

            run_routed_experts_windowed_range_hy41(
                routed_exp,
                latent_full,
                topk_w_full,
                topk_id_full,
                routed_lat_even,
                peer_start,
                peer_end,
            )
            rs_state = sp_reducescatter_plain_begin_bf16(routed_lat_even)
            launch_armed_engram_lookup_prefetch()
            run_routed_experts_windowed_range_hy41(
                routed_exp,
                latent_full,
                topk_w_full,
                topk_id_full,
                routed_lat_even,
                own_start,
                own_end,
            )
            del latent_full, topk_w_full, topk_id_full

        if rank == 0:
            act0_q, act0_s = own_pq
            w0_col, ws0_row = sh_down._hy41_w_col, sh_down._hy41_ws_row
            act1_q, act1_s = peer_pq
            w1_col, ws1_row = (
                sh._hy41_sp_peer_down_w_col,
                sh._hy41_sp_peer_down_ws_row,
            )
        else:
            act0_q, act0_s = peer_pq
            w0_col, ws0_row = (
                sh._hy41_sp_peer_down_w_col,
                sh._hy41_sp_peer_down_ws_row,
            )
            act1_q, act1_s = own_pq
            w1_col, ws1_row = sh_down._hy41_w_col, sh_down._hy41_ws_row
        del own_pq, peer_pq

        up_proj = moe_layer.routed_expert_up_proj
        up_w_col = getattr(up_proj, "_hy41_w_col", None)
        up_ws_row = getattr(up_proj, "_hy41_ws_row", None)
        norm = getattr(moe_layer, "combine_output_norm", None)
        use_subchunk_tail = (
            _ENABLE_MOE_L2_SUBCHUNK_TAIL
            and up_w_col is not None
            and up_ws_row is not None
            and getattr(up_proj, "bias", None) is None
            and has_sm121_op("add_rmsnorm_h3072_bf16")
        )

        # O3-RS: Run BOTH `act0 @ W_down0` and `act1 @ W_down1` while 0-SM DirectMesh rs_state is in flight!
        shared_half = _run_rowwise_w8a8_gemm_bf16(act0_q, act0_s, w0_col, ws0_row)
        del act0_q, act0_s
        act1_done_in_rs = False
        up_w_bf16_pre: torch.Tensor | None = None
        can_latent_up_w8a8 = False
        if not use_subchunk_tail:
            _run_rowwise_w8a8_gemm_bf16(
                act1_q, act1_s, w1_col, ws1_row, residual=shared_half
            )
            del act1_q, act1_s
            act1_done_in_rs = True
            can_latent_up_w8a8 = (
                _ENABLE_PREFILL_DENSE_W8A8
                and _ENABLE_LATENT_UP_W8A8
                and _ENABLE_W8A8_FUSED_RESIDUAL
                and m_half >= _PREFILL_W8A8_MIN_M
                and not torch.cuda.is_current_stream_capturing()
                and isinstance(up_w_col, torch.Tensor)
                and isinstance(up_ws_row, torch.Tensor)
                and up_w_col.is_cuda
                and up_w_col.dtype == torch.float8_e4m3fn
                and up_w_col.ndim == 2
                and int(up_w_col.shape[0]) == int(routed_lat_even.shape[1])
                and int(up_w_col.shape[1]) == int(shared_half.shape[1])
                and int(up_w_col.shape[0]) >= 64
                and (int(up_w_col.shape[0]) & 63) == 0
                and int(up_w_col.shape[1]) >= 16
                and (int(up_w_col.shape[1]) & 15) == 0
                and int(up_w_col.stride(0)) == 1
                and int(up_w_col.stride(1)) >= int(up_w_col.shape[0])
                and (int(up_w_col.stride(1)) & 15) == 0
                and (int(up_w_col.data_ptr()) & 15) == 0
                and up_ws_row.is_cuda
                and up_ws_row.dtype == torch.float32
                and up_ws_row.shape == (1, int(up_w_col.shape[1]))
                and up_ws_row.is_contiguous()
                and (int(shared_half.data_ptr()) & 15) == 0
                and getattr(up_proj, "bias", None) is None
                and _has_live_sm121_op("per_token_fp8_quant_bf16")
                and _has_live_sm121_op("linear_w8a8_ptpc_res_bf16_hy41")
            )
            # Z3 fallback (`SPARK_HY41_LATENT_UP_W8A8=0`): Hoist 9.0 MiB LatentUpProjection FP8->BF16
            # dequantization INSIDE the active RoCE ReduceScatter window.
            if (
                not can_latent_up_w8a8
                and _ENABLE_LATENT_UP_RS_OVERLAP
                and rs_state is not None
                and not (
                    _LATENT_UP_DIRECT_W8A16_MAX_M > 0
                    and _PREFILL_W8A8_MIN_M <= m_half <= _LATENT_UP_DIRECT_W8A16_MAX_M
                )
                and isinstance(up_w_col, torch.Tensor)
                and isinstance(up_ws_row, torch.Tensor)
                and up_w_col.is_cuda
                and up_w_col.dtype == torch.float8_e4m3fn
                and up_w_col.ndim == 2
                and (int(up_w_col.data_ptr()) & 15) == 0
                and int(up_w_col.shape[0]) == int(routed_lat_even.shape[1])
                and int(up_w_col.shape[1]) == int(shared_half.shape[1])
                and (int(up_w_col.shape[0]) & 7) == 0
                and up_w_col.stride() == (1, int(up_w_col.shape[0]))
                and int(up_w_col.shape[0]) * int(up_w_col.shape[1]) <= 3072 * 1536
                and up_ws_row.is_cuda
                and up_ws_row.dtype == torch.float32
                and up_ws_row.shape == (1, int(up_w_col.shape[1]))
                and up_ws_row.is_contiguous()
                and has_sm121_op("dequant_fp8_rowscale_bf16")
            ):
                up_k, up_n = int(up_w_col.shape[0]), int(up_w_col.shape[1])
                w_row_c = up_w_col.t()
                if w_row_c.is_contiguous():
                    up_w_bf16_pre = _get_ptpc_dequant_scratch(
                        up_w_col.device, up_n * up_k
                    ).view(up_n, up_k)
                    torch.ops.hy41_sm121.dequant_fp8_rowscale_bf16(
                        w_row_c, up_ws_row.view(-1), up_w_bf16_pre
                    )

        latent_pq: tuple[torch.Tensor, torch.Tensor] | None = None
        if rs_state is not None:
            if can_latent_up_w8a8 and not use_subchunk_tail:
                latent_pq = sp_reducescatter_plain_finish_fp8_bf16(
                    rs_state, eff_routed_scale=eff_routed_scale
                )
            if latent_pq is not None:
                rs_state = None
                routed_lat_half = None
            else:
                _rs, rs_state = rs_state, None
                routed_lat_half = sp_reducescatter_plain_finish_bf16(_rs)
        else:
            routed_lat_half = sp_reducescatter_rmsnorm_bf16(routed_lat_even, None)
    finally:
        routed_exp._hy41_in_window_dispatch = False
        if rs_state is not None:
            sp_reducescatter_plain_finish_bf16(rs_state, discard=True)
    del routed_lat_even

    if latent_pq is None and apply_routed_scale:
        routed_lat_half.mul_(routed_scale)

    if use_subchunk_tail:
        lat_pq = quantize_per_token_fp8_bf16(routed_lat_half)
        assert lat_pq is not None
        lat_q, lat_s = lat_pq
        del routed_lat_half
        mc = _PREFILL_W8A8_SUBCHUNK_M
        chunk_rows = min(m_half, mc) if mc > 0 else m_half
        scratch = _get_w8a8_res_scratch(x_half.device, 2 * chunk_rows * 3072)
        nw, eps, fused_norm_ok = _extract_h3072_rmsnorm_params(norm)
        step_m = mc if mc > 0 else max(m_half, 1)
        for s in range(0, m_half, step_m):
            e = min(s + step_m, m_half)
            n_r = e - s
            tmp1 = scratch[: n_r * 3072].view(n_r, 3072)
            tmp2 = scratch[
                chunk_rows * 3072 : chunk_rows * 3072 + n_r * 3072
            ].view(n_r, 3072)
            torch.ops._C.cutlass_scaled_mm(
                tmp1, act1_q[s:e], w1_col, act1_s[s:e], ws1_row, None
            )
            torch.ops._C.cutlass_scaled_mm(
                tmp2, lat_q[s:e], up_w_col, lat_s[s:e], up_ws_row, None
            )
            torch.ops.hy41_sm121.add_rmsnorm_h3072_bf16(
                shared_half[s:e],
                tmp1,
                tmp2,
                nw if fused_norm_ok else None,
                eps,
            )
        del act1_q, act1_s, lat_q, lat_s
        out_half = shared_half
        if not fused_norm_ok and norm is not None:
            out_half = norm(out_half)
    else:
        if latent_pq is not None:
            if not act1_done_in_rs:
                _run_rowwise_w8a8_gemm_bf16(
                    act1_q, act1_s, w1_col, ws1_row, residual=shared_half
                )
                del act1_q, act1_s
            lat_q, lat_s = latent_pq
            assert up_w_col is not None and up_ws_row is not None
            _run_rowwise_w8a8_gemm_bf16(
                lat_q, lat_s, up_w_col, up_ws_row, bias=None, residual=shared_half
            )
            del lat_q, lat_s
            out_half = shared_half
        else:
            if not act1_done_in_rs:
                _run_rowwise_w8a8_gemm_bf16(
                    act1_q, act1_s, w1_col, ws1_row, residual=shared_half
                )
                del act1_q, act1_s
            if up_w_bf16_pre is not None:
                shared_half.addmm_(routed_lat_half, up_w_bf16_pre.t())
                up_bias = getattr(up_proj, "bias", None)
                if up_bias is not None and not getattr(up_proj, "skip_bias_add", False):
                    shared_half.add_(up_bias)
                out_half = shared_half
                del up_w_bf16_pre
            else:
                out_half, _ = up_proj(routed_lat_half, residual=shared_half)
            del routed_lat_half
        if norm is not None:
            out_half = norm(out_half)
    return out_half.view(*hidden_half.shape[:-1], int(out_half.shape[-1]))


def can_dense_mlp_sp_hy41(mlp_layer: Any, full_num_tokens: int) -> bool:
    if (
        not _ENABLE_PREFILL_SP
        or not _ENABLE_DENSE_MLP_SP
        or not _ENABLE_PREFILL_DENSE_W8A8
        or full_num_tokens < _PREFILL_SP_MIN_M
        or ((full_num_tokens + 1) // 2) < _PREFILL_W8A8_MIN_M
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("per_token_fp8_quant_bf16")
    ):
        return False
    if getattr(mlp_layer, "routed_expert_down_proj", None) is not None:
        return False
    gup = getattr(mlp_layer, "gate_up_proj", None)
    down = getattr(mlp_layer, "down_proj", None)
    act_fn = getattr(mlp_layer, "act_fn", None)
    if (
        gup is None
        or down is None
        or act_fn is None
        or getattr(gup, "bias", None) is not None
        or getattr(down, "bias", None) is not None
        or getattr(gup, "_hy41_w_col", None) is None
        or getattr(gup, "_hy41_ws_row", None) is None
        or getattr(down, "_hy41_w_col", None) is None
        or getattr(down, "_hy41_ws_row", None) is None
        or getattr(mlp_layer, "_hy41_sp_peer_gup_w_col", None) is None
        or getattr(mlp_layer, "_hy41_sp_peer_gup_ws_row", None) is None
        or getattr(mlp_layer, "_hy41_sp_peer_down_w_col", None) is None
        or getattr(mlp_layer, "_hy41_sp_peer_down_ws_row", None) is None
    ):
        return False
    return True


def run_dense_mlp_sp_bf16(
    mlp_layer: Any,
    hidden_half: torch.Tensor,
    full_num_tokens: int,
) -> torch.Tensor:
    """Layer-0 Dense MLP M/2 Sequence Parallelism (0 [M, 3072] AG/RS -> 84/84 100% SP!)."""
    from vllm.distributed import get_tensor_model_parallel_rank

    del full_num_tokens
    rank = get_tensor_model_parallel_rank()
    x_half = hidden_half.reshape(-1, int(hidden_half.shape[-1]))
    m_half = int(x_half.shape[0])

    pq = consume_ihc_fp8_prequant(x_half)
    if pq is None:
        pq = quantize_per_token_fp8_bf16(x_half)
    assert pq is not None
    xq_half, xs_half = pq

    gup = mlp_layer.gate_up_proj
    down = mlp_layer.down_proj

    own_gup_out = _run_rowwise_w8a8_gemm_bf16(
        xq_half, xs_half, gup._hy41_w_col, gup._hy41_ws_row
    )
    own_pq = quantize_swiglu_per_token_fp8_bf16(own_gup_out, mlp_layer.act_fn)
    assert own_pq is not None
    del own_gup_out

    peer_gup_out = _run_rowwise_w8a8_gemm_bf16(
        xq_half,
        xs_half,
        mlp_layer._hy41_sp_peer_gup_w_col,
        mlp_layer._hy41_sp_peer_gup_ws_row,
    )
    del xq_half, xs_half
    peer_pq = quantize_swiglu_per_token_fp8_bf16(peer_gup_out, mlp_layer.act_fn)
    assert peer_pq is not None
    del peer_gup_out

    if rank == 0:
        act0_q, act0_s = own_pq
        w0_col, ws0_row = down._hy41_w_col, down._hy41_ws_row
        act1_q, act1_s = peer_pq
        w1_col, ws1_row = (
            mlp_layer._hy41_sp_peer_down_w_col,
            mlp_layer._hy41_sp_peer_down_ws_row,
        )
    else:
        act0_q, act0_s = peer_pq
        w0_col, ws0_row = (
            mlp_layer._hy41_sp_peer_down_w_col,
            mlp_layer._hy41_sp_peer_down_ws_row,
        )
        act1_q, act1_s = own_pq
        w1_col, ws1_row = down._hy41_w_col, down._hy41_ws_row
    del own_pq, peer_pq
    launch_armed_engram_lookup_prefetch()

    norm = getattr(mlp_layer, "post_fc2_norm", None)
    if _ENABLE_MOE_L2_SUBCHUNK_TAIL and has_sm121_op("add_rmsnorm_h3072_bf16"):
        out_half = torch.empty(
            (m_half, 3072), dtype=torch.bfloat16, device=x_half.device
        )
        mc = _PREFILL_W8A8_SUBCHUNK_M
        chunk_rows = min(m_half, mc) if mc > 0 else m_half
        scratch = _get_w8a8_res_scratch(x_half.device, chunk_rows * 3072)
        nw, eps, fused_norm_ok = _extract_h3072_rmsnorm_params(norm)
        step_m = mc if mc > 0 else max(m_half, 1)
        for s in range(0, m_half, step_m):
            e = min(s + step_m, m_half)
            n_r = e - s
            tmp1 = scratch[: n_r * 3072].view(n_r, 3072)
            torch.ops._C.cutlass_scaled_mm(
                out_half[s:e], act0_q[s:e], w0_col, act0_s[s:e], ws0_row, None
            )
            torch.ops._C.cutlass_scaled_mm(
                tmp1, act1_q[s:e], w1_col, act1_s[s:e], ws1_row, None
            )
            torch.ops.hy41_sm121.add_rmsnorm_h3072_bf16(
                out_half[s:e],
                tmp1,
                None,
                nw if fused_norm_ok else None,
                eps,
            )
        del act0_q, act0_s, act1_q, act1_s
        if not fused_norm_ok and norm is not None:
            out_half = norm(out_half)
    else:
        out_half = _run_rowwise_w8a8_gemm_bf16(act0_q, act0_s, w0_col, ws0_row)
        del act0_q, act0_s
        _run_rowwise_w8a8_gemm_bf16(
            act1_q, act1_s, w1_col, ws1_row, residual=out_half
        )
        del act1_q, act1_s
        if norm is not None:
            out_half = norm(out_half)
    return out_half.view(*hidden_half.shape[:-1], int(out_half.shape[-1]))


def prepare_hy41_sp_prefill_replicas(model: torch.nn.Module) -> None:
    """Gather TP=2 peer FP8 shards for 30 SWA layers (+1.96 GiB) & 41 shared_experts (+0.27 GiB).

    Zero duplication of own TP=2 shards: full `[r0 ; r1]` tensors rebind each rank's
    decode `_hy41_w_row` / `_hy41_w_kv_mha_col` to its 256B-aligned half slice, and
    all buffers are subsequently packed into 256-MiB zero-hole slabs by
    `compact_hy41_prefill_weights(model)`.
    """
    import gc
    import logging

    if (
        not _ENABLE_UNIFIED_PTPC_FP8
        or not _ENABLE_PREFILL_SP
        or not (
            _ENABLE_SWA_SP_FULL_HEADS
            or _ENABLE_SPARSE_SP_FULL_HEADS
            or _ENABLE_MOE_SP_LOCAL_LATENT
            or _ENABLE_ENGRAM_SP_ALL2ALL
            or _ENABLE_DENSE_MLP_SP
        )
    ):
        return
    if getattr(model, "_hy41_sp_replicas_ready", False):
        return
    from vllm.distributed.parallel_state import get_tp_group

    tp_grp = get_tp_group()
    if tp_grp.world_size != 2:
        return
    rank = int(tp_grp.rank_in_group)

    def _tp2_allgather_dim0(t: torch.Tensor) -> torch.Tensor:
        # Chunked <=4 MiB/rank (<=8 MiB gathered <= 16 MiB SPARKNET_ROCE_ALLGATHER_MAX_BYTES)
        # BF16-viewed AllGather so Float8_e4m3fn & 24-MiB tensors never fail under VLLM_DISABLE_PYNCCL=1.
        src = t.contiguous()
        rows = int(src.shape[0])
        u8 = src.view(torch.uint8).reshape(rows, -1)
        row_bytes = int(u8.shape[1])
        assert (row_bytes & 1) == 0, f"expected even row_bytes, got {row_bytes}"
        bf = u8.view(torch.bfloat16)
        max_rows = max(1, (4 * 1024 * 1024) // max(row_bytes, 2))
        if rows <= max_rows:
            g_bf = tp_grp.all_gather(bf, dim=0).contiguous()
        else:
            r0_parts: list[torch.Tensor] = []
            r1_parts: list[torch.Tensor] = []
            for s in range(0, rows, max_rows):
                e = min(s + max_rows, rows)
                n_c = e - s
                g_c = tp_grp.all_gather(bf[s:e].contiguous(), dim=0)
                r0_parts.append(g_c[:n_c])
                r1_parts.append(g_c[n_c:])
            g_bf = torch.cat(r0_parts + r1_parts, dim=0).contiguous()
        return g_bf.view(torch.uint8).view(src.dtype).reshape(2 * rows, *src.shape[1:])

    def _rebind_own_half(m_obj: torch.nn.Module, full_nk: torch.Tensor, n_tp: int) -> None:
        own_nk = full_nk[rank * n_tp : (rank + 1) * n_tp, :]
        own_kn = own_nk.t()
        m_obj._hy41_w_row = own_nk
        w_col_cur = getattr(m_obj, "_hy41_w_col", None)
        if isinstance(w_col_cur, torch.nn.Parameter):
            w_col_cur.data = own_kn
        elif w_col_cur is not None:
            m_obj._hy41_w_col = own_kn
        w_param = getattr(m_obj, "weight", None)
        if isinstance(w_param, torch.nn.Parameter):
            w_param.data = own_kn
        elif isinstance(w_param, torch.Tensor):
            m_obj.weight = own_kn

    f8_max = float(torch.finfo(torch.float8_e4m3fn).max)

    def _build_joint_rowpar_fp8(
        w_both: torch.Tensor,
        ws_both: torch.Tensor,
        n_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r0_nk = w_both[:n_rows, :]
        r1_nk = w_both[n_rows : 2 * n_rows, :]
        ws0 = ws_both[0].reshape(n_rows, 1).to(torch.float32)
        ws1 = ws_both[1].reshape(n_rows, 1).to(torch.float32)
        ws_joint = torch.maximum(ws0, ws1).clamp(min=1e-12)
        r0_j = (
            (r0_nk.to(torch.float32) * (ws0 / ws_joint))
            .clamp(-f8_max, f8_max)
            .to(torch.float8_e4m3fn)
        )
        r1_j = (
            (r1_nk.to(torch.float32) * (ws1 / ws_joint))
            .clamp(-f8_max, f8_max)
            .to(torch.float8_e4m3fn)
        )
        full_nk = torch.cat([r0_j, r1_j], dim=1).contiguous()
        return full_nk, ws_joint.view(1, n_rows).contiguous()

    def _rebind_own_col_half(
        m_obj: torch.nn.Module,
        full_nk: torch.Tensor,
        ws_joint_row: torch.Tensor,
        k_tp: int,
    ) -> None:
        own_nk = full_nk[:, rank * k_tp : (rank + 1) * k_tp]
        own_kn = own_nk.t()
        m_obj._hy41_w_row = own_nk
        m_obj._hy41_ws_row = ws_joint_row
        w_col_cur = getattr(m_obj, "_hy41_w_col", None)
        if isinstance(w_col_cur, torch.nn.Parameter):
            w_col_cur.data = own_kn
        elif w_col_cur is not None:
            m_obj._hy41_w_col = own_kn
        w_param = getattr(m_obj, "weight", None)
        if isinstance(w_param, torch.nn.Parameter):
            w_param.data = own_kn
        elif isinstance(w_param, torch.Tensor):
            m_obj.weight = own_kn
        ws_param = getattr(m_obj, "weight_scale", None)
        ws_col = ws_joint_row.view(-1, 1)
        if isinstance(ws_param, torch.nn.Parameter):
            ws_param.data = ws_col
        elif isinstance(ws_param, torch.Tensor):
            m_obj.weight_scale = ws_col

    swa_layers = 0
    sparse_layers = 0
    moe_layers = 0
    dense_mlp_layers = 0
    engram_layers = 0
    named_mods = sorted(model.named_modules(), key=lambda kv: kv[0])
    shared_expert_ids = {
        id(getattr(m, "shared_experts", None))
        for _, m in named_mods
        if getattr(m, "shared_experts", None) is not None
    }

    if _ENABLE_SWA_SP_FULL_HEADS:
        for _, mod in named_mods:
            mla = getattr(mod, "mla_attn", None)
            qkv = getattr(mod, "fused_qkv_a_proj", None)
            qb = getattr(mod, "q_b_proj", None)
            gate = getattr(mod, "linear_gate", None)
            o_proj = getattr(mod, "o_proj", None)
            if (
                mla is None
                or qkv is None
                or qb is None
                or gate is None
                or o_proj is None
                or getattr(mod, "use_hpc_gated_mla", False)
                or getattr(mla, "sliding_window", None) != 512
                or int(getattr(mla, "num_heads", 0)) != 32
            ):
                continue
            if not (
                getattr(qkv, "_hy41_unified_ptpc", False)
                and getattr(qb, "_hy41_unified_ptpc", False)
                and getattr(gate, "_hy41_unified_ptpc", False)
                and getattr(o_proj, "_hy41_unified_ptpc", False)
                and getattr(mla, "_hy41_w_kv_mha_col", None) is not None
                and getattr(mla, "_hy41_w_kv_mha_scale", None) is not None
            ):
                continue
            if (
                tuple(qb._hy41_w_row.shape) not in ((8192, 1024), (8192, 1536))
                or tuple(gate._hy41_w_row.shape) != (8192, 3072)
                or tuple(o_proj._hy41_w_row.shape) != (3072, 8192)
                or tuple(mla._hy41_w_kv_mha_col.shape) != (512, 14336)
            ):
                continue

            qb_full = _tp2_allgather_dim0(qb._hy41_w_row)
            qb_ws_full = (
                _tp2_allgather_dim0(qb._hy41_ws_row.reshape(8192, 1))
                .view(1, 16384)
                .contiguous()
            )
            mod._hy41_sp_qb_w_row = qb_full
            mod._hy41_sp_qb_w_col = qb_full.t()
            mod._hy41_sp_qb_ws_row = qb_ws_full
            _rebind_own_half(qb, qb_full, 8192)

            gate_full = _tp2_allgather_dim0(gate._hy41_w_row)
            gate_ws_full = (
                _tp2_allgather_dim0(gate._hy41_ws_row.reshape(8192, 1))
                .view(1, 16384)
                .contiguous()
            )
            mod._hy41_sp_gate_w_row = gate_full
            mod._hy41_sp_gate_ws_row = gate_ws_full
            _rebind_own_half(gate, gate_full, 8192)

            mha_full = _tp2_allgather_dim0(mla._hy41_w_kv_mha_col.t())
            mha_ws_full = (
                _tp2_allgather_dim0(mla._hy41_w_kv_mha_scale.reshape(14336, 1))
                .view(1, 28672)
                .contiguous()
            )
            mla._hy41_sp_mha_w_row = mha_full
            mla._hy41_sp_w_kv_mha_col = mha_full.t()
            mla._hy41_sp_w_kv_mha_scale = mha_ws_full
            mla._hy41_w_kv_mha_col = mha_full[rank * 14336 : (rank + 1) * 14336, :].t()

            sinks = getattr(getattr(mla, "impl", None), "sinks", None)
            if isinstance(sinks, torch.Tensor) and sinks.is_cuda and sinks.numel() == 32:
                mla._hy41_sp_sinks = (
                    _tp2_allgather_dim0(sinks.to(torch.float32).reshape(32, 1))
                    .view(64)
                    .contiguous()
                )

            o_both = _tp2_allgather_dim0(o_proj._hy41_w_row)
            o_ws_both = _tp2_allgather_dim0(o_proj._hy41_ws_row.reshape(1, 3072))
            o_full_nk, o_ws_joint = _build_joint_rowpar_fp8(o_both, o_ws_both, 3072)
            del o_both, o_ws_both
            o_proj._hy41_sp_o_full_w_row = o_full_nk
            o_proj._hy41_sp_o_full_w_col = o_full_nk.t()
            o_proj._hy41_sp_o_full_ws_row = o_ws_joint
            _rebind_own_col_half(o_proj, o_full_nk, o_ws_joint, 8192)
            swa_layers += 1

    if _ENABLE_SPARSE_SP_FULL_HEADS:
        for _, mod in named_mods:
            mla = getattr(mod, "mla_attn", None)
            qkv = getattr(mod, "fused_qkv_a_proj", None)
            qb = getattr(mod, "q_b_proj", None)
            gate = getattr(mod, "linear_gate", None)
            o_proj = getattr(mod, "o_proj", None)
            indexer = getattr(mod, "indexer", None)
            if (
                mla is None
                or qkv is None
                or qb is None
                or gate is None
                or o_proj is None
                or indexer is None
                or indexer.__class__.__name__ != "FlashCompressedIndexer"
                or getattr(mod, "use_hpc_gated_mla", False)
                or getattr(mla, "sliding_window", None) is not None
                or int(getattr(mla, "num_heads", 0)) != 16
            ):
                continue
            if not (
                getattr(qkv, "_hy41_unified_ptpc", False)
                and getattr(qb, "_hy41_unified_ptpc", False)
                and getattr(gate, "_hy41_unified_ptpc", False)
                and getattr(o_proj, "_hy41_unified_ptpc", False)
                and getattr(mla, "_hy41_w_uk_fp8", None) is not None
                and getattr(mla, "_hy41_w_uk_scale", None) is not None
                and getattr(mla, "_hy41_w_uv_fp8", None) is not None
                and getattr(mla, "_hy41_w_uv_scale", None) is not None
            ):
                continue
            if (
                tuple(qb._hy41_w_row.shape) not in ((4096, 1024), (4096, 1536))
                or tuple(gate._hy41_w_row.shape) != (4096, 3072)
                or tuple(o_proj._hy41_w_row.shape) != (3072, 4096)
                or tuple(mla._hy41_w_uk_fp8.shape) != (16, 512, 192)
                or tuple(mla._hy41_w_uv_fp8.shape) != (16, 256, 512)
            ):
                continue

            qb_full = _tp2_allgather_dim0(qb._hy41_w_row)
            qb_ws_full = (
                _tp2_allgather_dim0(qb._hy41_ws_row.reshape(4096, 1))
                .view(1, 8192)
                .contiguous()
            )
            mod._hy41_sp_qb_w_row = qb_full
            mod._hy41_sp_qb_w_col = qb_full.t()
            mod._hy41_sp_qb_ws_row = qb_ws_full
            _rebind_own_half(qb, qb_full, 4096)

            gate_full = _tp2_allgather_dim0(gate._hy41_w_row)
            gate_ws_full = (
                _tp2_allgather_dim0(gate._hy41_ws_row.reshape(4096, 1))
                .view(1, 8192)
                .contiguous()
            )
            mod._hy41_sp_gate_w_row = gate_full
            mod._hy41_sp_gate_ws_row = gate_ws_full
            _rebind_own_half(gate, gate_full, 4096)

            if (
                getattr(mla, "_hy41_w_kv_mha_col", None) is not None
                and getattr(mla, "_hy41_w_kv_mha_scale", None) is not None
                and tuple(mla._hy41_w_kv_mha_col.shape) == (512, 7168)
            ):
                mha_full = _tp2_allgather_dim0(mla._hy41_w_kv_mha_col.t())
                mha_ws_full = (
                    _tp2_allgather_dim0(mla._hy41_w_kv_mha_scale.reshape(7168, 1))
                    .view(1, 14336)
                    .contiguous()
                )
                mla._hy41_sp_mha_w_row = mha_full
                mla._hy41_sp_w_kv_mha_col = mha_full.t()
                mla._hy41_sp_w_kv_mha_scale = mha_ws_full
                mla._hy41_w_kv_mha_col = mha_full[rank * 7168 : (rank + 1) * 7168, :].t()

            uk_full = _tp2_allgather_dim0(mla._hy41_w_uk_fp8)
            uk_sc_full = _tp2_allgather_dim0(mla._hy41_w_uk_scale).contiguous()
            mla._hy41_sp_w_uk_fp8 = uk_full
            mla._hy41_sp_w_uk_scale = uk_sc_full
            mla._hy41_w_uk_fp8 = uk_full[rank * 16 : (rank + 1) * 16]
            mla._hy41_w_uk_scale = uk_sc_full[rank * 16 : (rank + 1) * 16]

            uv_full = _tp2_allgather_dim0(mla._hy41_w_uv_fp8)
            uv_sc_full = _tp2_allgather_dim0(mla._hy41_w_uv_scale).contiguous()
            mla._hy41_sp_w_uv_fp8 = uv_full
            mla._hy41_sp_w_uv_scale = uv_sc_full
            mla._hy41_w_uv_fp8 = uv_full[rank * 16 : (rank + 1) * 16]
            mla._hy41_w_uv_scale = uv_sc_full[rank * 16 : (rank + 1) * 16]

            sinks = getattr(getattr(mla, "impl", None), "sinks", None)
            if isinstance(sinks, torch.Tensor) and sinks.is_cuda and sinks.numel() == 16:
                mla._hy41_sp_sinks = (
                    _tp2_allgather_dim0(sinks.to(torch.float32).reshape(16, 1))
                    .view(32)
                    .contiguous()
                )

            o_both = _tp2_allgather_dim0(o_proj._hy41_w_row)
            o_ws_both = _tp2_allgather_dim0(o_proj._hy41_ws_row.reshape(1, 3072))
            o_full_nk, o_ws_joint = _build_joint_rowpar_fp8(o_both, o_ws_both, 3072)
            del o_both, o_ws_both
            o_proj._hy41_sp_o_full_w_row = o_full_nk
            o_proj._hy41_sp_o_full_w_col = o_full_nk.t()
            o_proj._hy41_sp_o_full_ws_row = o_ws_joint
            _rebind_own_col_half(o_proj, o_full_nk, o_ws_joint, 4096)
            sparse_layers += 1

    if _ENABLE_MOE_SP_LOCAL_LATENT and _ENABLE_MOE_SP_FULL_SHARED:
        for _, mod in named_mods:
            down = getattr(mod, "routed_expert_down_proj", None)
            sh = getattr(mod, "shared_experts", None)
            gup = getattr(sh, "gate_up_proj", None) if sh is not None else None
            sh_down = getattr(sh, "down_proj", None) if sh is not None else None
            if down is None or sh is None or gup is None or sh_down is None:
                continue
            if not (
                getattr(down, "_hy41_unified_ptpc", False)
                and getattr(gup, "_hy41_unified_ptpc", False)
                and getattr(sh_down, "_hy41_unified_ptpc", False)
            ):
                continue
            n_gup, k_gup = int(gup._hy41_w_row.shape[0]), int(gup._hy41_w_row.shape[1])
            n_sd, k_sd = int(sh_down._hy41_w_row.shape[0]), int(sh_down._hy41_w_row.shape[1])

            gup_both = _tp2_allgather_dim0(gup._hy41_w_row)
            peer_gup_nk = gup_both[(1 - rank) * n_gup : (2 - rank) * n_gup, :].contiguous()
            del gup_both
            gup_ws_both = _tp2_allgather_dim0(gup._hy41_ws_row.reshape(1, n_gup))
            sh._hy41_sp_peer_gup_w_col = peer_gup_nk.t()
            sh._hy41_sp_peer_gup_ws_row = gup_ws_both[1 - rank : 2 - rank, :].contiguous()
            del gup_ws_both

            sd_both = _tp2_allgather_dim0(sh_down._hy41_w_row)
            peer_sd_nk = sd_both[(1 - rank) * n_sd : (2 - rank) * n_sd, :].contiguous()
            del sd_both
            sd_ws_both = _tp2_allgather_dim0(sh_down._hy41_ws_row.reshape(1, n_sd))
            sh._hy41_sp_peer_down_w_col = peer_sd_nk.t()
            sh._hy41_sp_peer_down_ws_row = sd_ws_both[1 - rank : 2 - rank, :].contiguous()
            del sd_ws_both
            moe_layers += 1

    if _ENABLE_PREFILL_SP and _ENABLE_ENGRAM_SP_ALL2ALL:
        for _, mod in named_mods:
            holder = getattr(mod, "_fp8_proj_holder", None)
            if holder is None or not getattr(holder, "_hy41_unified_ptpc", False):
                continue
            w_row = getattr(holder, "_hy41_w_row", None)
            ws_row = getattr(holder, "_hy41_ws_row", None)
            if (
                not isinstance(w_row, torch.Tensor)
                or not isinstance(ws_row, torch.Tensor)
                or not w_row.is_cuda
                or w_row.ndim != 2
                or w_row.dtype != torch.float8_e4m3fn
            ):
                continue
            n_eng, k_tp = int(w_row.shape[0]), int(w_row.shape[1])
            if (
                n_eng < 16
                or (n_eng & 15) != 0
                or k_tp < 64
                or (k_tp & 63) != 0
                or ws_row.numel() != n_eng
            ):
                continue
            eng_both = _tp2_allgather_dim0(w_row)
            eng_ws_both = _tp2_allgather_dim0(ws_row.reshape(1, n_eng))
            eng_full_nk, eng_ws_joint = _build_joint_rowpar_fp8(
                eng_both, eng_ws_both, n_eng
            )
            del eng_both, eng_ws_both
            h_bias = getattr(holder, "bias", None)
            if isinstance(h_bias, torch.Tensor) and h_bias.numel() == n_eng:
                b_both = _tp2_allgather_dim0(
                    h_bias.to(torch.bfloat16).reshape(1, n_eng)
                )
                mod._hy41_sp_proj_full_bias = (
                    (b_both[0].to(torch.float32) + b_both[1].to(torch.float32))
                    .to(torch.bfloat16)
                    .contiguous()
                )
                del b_both
            else:
                mod._hy41_sp_proj_full_bias = None
            mod._hy41_sp_proj_full_w_row = eng_full_nk
            mod._hy41_sp_proj_full_w_col = eng_full_nk.t()
            mod._hy41_sp_proj_full_ws_row = eng_ws_joint
            _rebind_own_col_half(holder, eng_full_nk, eng_ws_joint, k_tp)
            engram_layers += 1

    if _ENABLE_DENSE_MLP_SP:
        for mod_name, mod in named_mods:
            if (
                id(mod) in shared_expert_ids
                or getattr(mod, "routed_expert_down_proj", None) is not None
                or "drafter" in mod_name
                or "speculator" in mod_name
            ):
                continue
            gup = getattr(mod, "gate_up_proj", None)
            down = getattr(mod, "down_proj", None)
            if gup is None or down is None:
                continue
            if not (
                getattr(gup, "_hy41_unified_ptpc", False)
                and getattr(down, "_hy41_unified_ptpc", False)
            ):
                continue
            n_gup, k_gup = int(gup._hy41_w_row.shape[0]), int(gup._hy41_w_row.shape[1])
            n_dn, k_dn = int(down._hy41_w_row.shape[0]), int(down._hy41_w_row.shape[1])
            if k_gup != 3072 or n_dn != 3072 or n_gup != 2 * k_dn:
                continue

            gup_both = _tp2_allgather_dim0(gup._hy41_w_row)
            peer_gup_nk = gup_both[(1 - rank) * n_gup : (2 - rank) * n_gup, :].contiguous()
            del gup_both
            gup_ws_both = _tp2_allgather_dim0(gup._hy41_ws_row.reshape(1, n_gup))
            mod._hy41_sp_peer_gup_w_col = peer_gup_nk.t()
            mod._hy41_sp_peer_gup_ws_row = gup_ws_both[1 - rank : 2 - rank, :].contiguous()
            del gup_ws_both

            dn_both = _tp2_allgather_dim0(down._hy41_w_row)
            peer_dn_nk = dn_both[(1 - rank) * n_dn : (2 - rank) * n_dn, :].contiguous()
            del dn_both
            dn_ws_both = _tp2_allgather_dim0(down._hy41_ws_row.reshape(1, n_dn))
            mod._hy41_sp_peer_down_w_col = peer_dn_nk.t()
            mod._hy41_sp_peer_down_ws_row = dn_ws_both[1 - rank : 2 - rank, :].contiguous()
            del dn_ws_both
            dense_mlp_layers += 1

    setattr(model, "_hy41_sp_replicas_ready", True)
    if _ENABLE_DIRECT_KV_FP8_DS_MLA and (swa_layers or sparse_layers):
        probe_dev = next(
            (p.device for p in model.parameters() if p.is_cuda),
            torch.device("cuda", torch.cuda.current_device()),
        )
        local_mode = int(_detect_vllm_fp8_ds_mla_scale_mode(probe_dev))
        try:
            mode_t = torch.full((1, 8), local_mode, dtype=torch.int16, device=probe_dev)
            both_modes = _tp2_allgather_dim0(mode_t)
            r0_m, r1_m = int(both_modes[0, 0].item()), int(both_modes[1, 0].item())
            dev_idx = -1 if probe_dev.index is None else int(probe_dev.index)
            if r0_m != r1_m or r0_m < 0 or r1_m < 0:
                _FP8_DS_MLA_SCALE_MODE_CACHE[dev_idx] = -1
                logging.getLogger(__name__).warning(
                    "HY41 direct fp8_ds_mla KV disabled across TP=2 (rank0=%d, rank1=%d).",
                    r0_m,
                    r1_m,
                )
            else:
                _FP8_DS_MLA_SCALE_MODE_CACHE[dev_idx] = r0_m
                logging.getLogger(__name__).info(
                    "HY41 direct fp8_ds_mla KV boot probe verified byte-exact across TP=2 (scale_mode=%d).",
                    r0_m,
                )
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "HY41 direct fp8_ds_mla TP=2 boot-probe sync skipped (%s); local_mode=%d.",
                exc,
                local_mode,
            )
    gc.collect()
    torch.cuda.empty_cache()
    if swa_layers or sparse_layers or moe_layers or dense_mlp_layers or engram_layers:
        logging.getLogger(__name__).info(
            "HY41 prepared TP=2 SP prefill peer shards: %d SWA 64h layers, %d Sparse 32h layers, %d Dense MLP layers, %d MoE shared_experts, %d FlashEngram layers.",
            swa_layers,
            sparse_layers,
            dense_mlp_layers,
            moe_layers,
            engram_layers,
        )


def compact_hy41_prefill_weights(model: torch.nn.Module) -> None:
    """Pack unified PTPC FP8 weights and prefill FP8 views into 256-MiB zero-hole slabs.

    Under `SPARK_HY41_UNIFIED_PTPC_FP8=1`, `layer.weight` (`[K, N]` col-major),
    `layer._hy41_w_row` (`[N, K]` row-major), and `layer._hy41_w_col` (`[K, N]`
    col-major) share one single unswizzled FP8 storage. Relocating all such
    weights plus `_hy41_w_kv_mha_col` into 256-byte-aligned 256-MiB slabs and
    calling `empty_cache()` after each batch eliminates both duplicate Humming
    swizzled weights and PyTorch allocator fragmentation holes.
    """
    import gc
    import logging

    if getattr(model, "_hy41_weights_compacted", False):
        return

    def _valid_unified_mod(m_obj: Any) -> torch.Tensor | None:
        if (
            not isinstance(m_obj, torch.nn.Module)
            or not getattr(m_obj, "_hy41_unified_ptpc", False)
            or getattr(m_obj, "_hy41_slab_packed", False)
        ):
            return None
        w_row = getattr(m_obj, "_hy41_w_row", None)
        ws_row = getattr(m_obj, "_hy41_ws_row", None)
        if (
            isinstance(w_row, torch.Tensor)
            and isinstance(ws_row, torch.Tensor)
            and w_row.is_cuda
            and w_row.ndim == 2
            and w_row.element_size() == 1
            and w_row.numel() > 0
            and (int(w_row.shape[0]) & 15) == 0
            and (int(w_row.shape[1]) & 15) == 0
            and ws_row.is_cuda
            and ws_row.dtype == torch.float32
            and ws_row.numel() == int(w_row.shape[0])
            and getattr(m_obj, "bias", None) is None
            and getattr(m_obj, "_hy41_w_col", None) is not None
        ):
            return w_row
        return None

    # Zero-byte co-located merged slab pairs:
    #   1) attn: [fused_qkv_a_proj (2112) ; linear_gate (8192/4096)] x 3072
    #   2) moe : [routed_expert_down_proj (1536) ; shared_experts.gate_up_proj (1536)] x 3072
    # Because N1 * K is a multiple of 256 bytes, placing w1 and w2 adjacently inside
    # the 256-MiB slab gives each individual module an independent 256B-aligned
    # `_hy41_w_row` view for decode while exposing a 0-copy merged `[K, N1+N2]`
    # column-major view for single-GEMM W8A8 prefill.
    tp_rank = 0
    try:
        from vllm.distributed.parallel_state import get_tp_group

        if get_tp_group().world_size == 2:
            tp_rank = int(get_tp_group().rank_in_group)
    except Exception:
        tp_rank = 0

    paired_mods: set[int] = set()
    triple_peer_gup_mods: set[int] = set()
    sp_mha_mods: set[int] = set()
    sp_uk_mods: set[int] = set()
    sp_uv_mods: set[int] = set()
    sp_full_entries: list[tuple[Any, ...]] = []
    pair_entries: list[tuple[Any, ...]] = []
    for owner in model.modules():
        qkv_m = getattr(owner, "fused_qkv_a_proj", None)
        gate_m = getattr(owner, "linear_gate", None)
        sp_gate_full = getattr(owner, "_hy41_sp_gate_w_row", None)
        sp_gate_ws = getattr(owner, "_hy41_sp_gate_ws_row", None)
        if (
            qkv_m is not None
            and gate_m is not None
            and isinstance(sp_gate_full, torch.Tensor)
            and isinstance(sp_gate_ws, torch.Tensor)
            and not getattr(owner, "use_hpc_gated_mla", False)
        ):
            w1 = _valid_unified_mod(qkv_m)
            if (
                w1 is not None
                and not getattr(gate_m, "_hy41_slab_packed", False)
                and id(qkv_m) not in paired_mods
                and id(gate_m) not in paired_mods
                and sp_gate_full.is_cuda
                and sp_gate_full.dtype == w1.dtype
                and sp_gate_full.ndim == 2
                and int(sp_gate_full.shape[0]) in (8192, 16384)
                and int(sp_gate_full.shape[1]) == int(w1.shape[1])
                and ((int(w1.shape[0]) * int(w1.shape[1])) & 255) == 0
            ):
                idx_obj = getattr(owner, "indexer", None)
                tk_m = (
                    getattr(idx_obj, "token_key_projection", None)
                    if (
                        idx_obj is not None
                        and idx_obj.__class__.__name__ == "FlashCompressedIndexer"
                    )
                    else None
                )
                tk_row = _valid_unified_mod(tk_m) if tk_m is not None else None
                if (
                    tk_row is not None
                    and id(tk_m) not in paired_mods
                    and not getattr(tk_m, "_hy41_slab_packed", False)
                    and tk_row.dtype == w1.dtype
                    and tk_row.device == w1.device
                    and int(sp_gate_full.shape[0]) == 8192
                    and tuple(tk_row.shape) == (128, int(w1.shape[1]))
                    and ((128 * int(w1.shape[1])) & 255) == 0
                    and int(tk_row.data_ptr()) != int(w1.data_ptr())
                    and int(tk_row.data_ptr()) != int(sp_gate_full.data_ptr())
                ):
                    paired_mods.add(id(qkv_m))
                    paired_mods.add(id(gate_m))
                    paired_mods.add(id(tk_m))
                    sp_full_entries.append(
                        (
                            "sp_qkv_gate_tk",
                            owner,
                            qkv_m,
                            w1,
                            gate_m,
                            sp_gate_full,
                            tk_m,
                            tk_row,
                        )
                    )
                else:
                    paired_mods.add(id(qkv_m))
                    paired_mods.add(id(gate_m))
                    sp_full_entries.append(
                        ("sp_qkv_gate", owner, qkv_m, w1, gate_m, sp_gate_full)
                    )
        elif qkv_m is not None and gate_m is not None and not getattr(
            owner, "use_hpc_gated_mla", False
        ):
            w1 = _valid_unified_mod(qkv_m)
            w2 = _valid_unified_mod(gate_m)
            if (
                w1 is not None
                and w2 is not None
                and id(qkv_m) not in paired_mods
                and id(gate_m) not in paired_mods
                and w1.dtype == w2.dtype
                and w1.device == w2.device
                and int(w1.shape[1]) == int(w2.shape[1])
                and ((int(w1.shape[0]) * int(w1.shape[1])) & 255) == 0
                and int(w1.data_ptr()) != int(w2.data_ptr())
            ):
                paired_mods.add(id(qkv_m))
                paired_mods.add(id(gate_m))
                pair_entries.append(
                    (
                        owner,
                        "_hy41_qkv_gate_w_col",
                        "_hy41_qkv_gate_ws_row",
                        "_hy41_qkv_gate_split",
                        qkv_m,
                        w1,
                        gate_m,
                        w2,
                    )
                )

        qb_m = getattr(owner, "q_b_proj", None)
        sp_qb_full = getattr(owner, "_hy41_sp_qb_w_row", None)
        if (
            qb_m is not None
            and not getattr(qb_m, "_hy41_slab_packed", False)
            and isinstance(sp_qb_full, torch.Tensor)
            and sp_qb_full.is_cuda
            and tuple(sp_qb_full.shape)
            in ((8192, 1024), (8192, 1536), (16384, 1024), (16384, 1536))
            and id(qb_m) not in paired_mods
        ):
            idx_obj_qb = getattr(owner, "indexer", None)
            qp_m = (
                getattr(idx_obj_qb, "query_projection", None)
                if (
                    idx_obj_qb is not None
                    and idx_obj_qb.__class__.__name__ == "FlashCompressedIndexer"
                )
                else None
            )
            qp_row = _valid_unified_mod(qp_m) if qp_m is not None else None
            if (
                qp_row is not None
                and id(qp_m) not in paired_mods
                and not getattr(qp_m, "_hy41_slab_packed", False)
                and qp_row.dtype == sp_qb_full.dtype
                and qp_row.device == sp_qb_full.device
                and isinstance(getattr(owner, "_hy41_sp_qb_ws_row", None), torch.Tensor)
                and int(sp_qb_full.shape[0]) == 8192
                and qp_row.ndim == 2
                and int(qp_row.shape[1]) == int(sp_qb_full.shape[1])
                and int(qp_row.shape[0]) in (2048, 3072)
                and (
                    getattr(idx_obj_qb, "num_heads", None) is None
                    or int(qp_row.shape[0]) == int(idx_obj_qb.num_heads) * 128
                )
                and ((int(qp_row.shape[0]) * int(qp_row.shape[1])) & 255) == 0
                and int(qp_row.data_ptr()) != int(sp_qb_full.data_ptr())
            ):
                paired_mods.add(id(qb_m))
                paired_mods.add(id(qp_m))
                sp_full_entries.append(
                    ("sp_qb_idxq", owner, qb_m, sp_qb_full, qp_m, qp_row)
                )
            else:
                paired_mods.add(id(qb_m))
                sp_full_entries.append(("sp_qb", owner, qb_m, sp_qb_full))

        o_m = getattr(owner, "o_proj", None)
        sp_o_full = getattr(o_m, "_hy41_sp_o_full_w_row", None) if o_m is not None else None
        if (
            o_m is not None
            and not getattr(o_m, "_hy41_slab_packed", False)
            and isinstance(sp_o_full, torch.Tensor)
            and sp_o_full.is_cuda
            and tuple(sp_o_full.shape) in ((3072, 8192), (3072, 16384))
            and id(o_m) not in paired_mods
        ):
            paired_mods.add(id(o_m))
            sp_full_entries.append(("sp_o_full", o_m, sp_o_full))

        eng_holder = getattr(owner, "_fp8_proj_holder", None)
        sp_eng_full = getattr(owner, "_hy41_sp_proj_full_w_row", None)
        if (
            eng_holder is not None
            and not getattr(eng_holder, "_hy41_slab_packed", False)
            and isinstance(sp_eng_full, torch.Tensor)
            and sp_eng_full.is_cuda
            and sp_eng_full.ndim == 2
            and (int(sp_eng_full.shape[0]) & 15) == 0
            and (int(sp_eng_full.shape[1]) & 127) == 0
            and id(eng_holder) not in paired_mods
        ):
            paired_mods.add(id(eng_holder))
            sp_full_entries.append(("sp_eng_full", owner, eng_holder, sp_eng_full))

        sp_mha_full = getattr(owner, "_hy41_sp_mha_w_row", None)
        if (
            isinstance(sp_mha_full, torch.Tensor)
            and sp_mha_full.is_cuda
            and tuple(sp_mha_full.shape) in ((14336, 512), (28672, 512))
            and id(owner) not in sp_mha_mods
            and not getattr(owner, "_hy41_sp_mha_packed", False)
        ):
            sp_mha_mods.add(id(owner))
            sp_full_entries.append(("sp_mha", owner, sp_mha_full))
        sp_uk_full = getattr(owner, "_hy41_sp_w_uk_fp8", None)
        if (
            isinstance(sp_uk_full, torch.Tensor)
            and sp_uk_full.is_cuda
            and tuple(sp_uk_full.shape) == (32, 512, 192)
            and id(owner) not in sp_uk_mods
            and not getattr(owner, "_hy41_sp_uk_packed", False)
        ):
            sp_uk_mods.add(id(owner))
            sp_full_entries.append(("sp_uk32", owner, sp_uk_full.view(32 * 512, 192)))
        sp_uv_full = getattr(owner, "_hy41_sp_w_uv_fp8", None)
        if (
            isinstance(sp_uv_full, torch.Tensor)
            and sp_uv_full.is_cuda
            and tuple(sp_uv_full.shape) == (32, 256, 512)
            and id(owner) not in sp_uv_mods
            and not getattr(owner, "_hy41_sp_uv_packed", False)
        ):
            sp_uv_mods.add(id(owner))
            sp_full_entries.append(("sp_uv32", owner, sp_uv_full.view(32 * 256, 512)))
        down_m = getattr(owner, "routed_expert_down_proj", None)
        sh_m = getattr(owner, "shared_experts", None)
        gup_m = getattr(sh_m, "gate_up_proj", None) if sh_m is not None else None
        if down_m is not None and gup_m is not None:
            w1 = _valid_unified_mod(down_m)
            w2 = _valid_unified_mod(gup_m)
            if (
                w1 is not None
                and w2 is not None
                and id(down_m) not in paired_mods
                and id(gup_m) not in paired_mods
                and w1.dtype == w2.dtype
                and w1.device == w2.device
                and int(w1.shape[1]) == int(w2.shape[1])
                and ((int(w1.shape[0]) * int(w1.shape[1])) & 255) == 0
                and int(w1.data_ptr()) != int(w2.data_ptr())
            ):
                paired_mods.add(id(down_m))
                paired_mods.add(id(gup_m))
                peer_gup_opt: tuple[Any, torch.Tensor] | None = None
                peer_gup_col = getattr(sh_m, "_hy41_sp_peer_gup_w_col", None)
                peer_gup_ws = getattr(sh_m, "_hy41_sp_peer_gup_ws_row", None)
                if (
                    not getattr(sh_m, "_hy41_sp_peer_gup_w_col_packed", False)
                    and isinstance(peer_gup_col, torch.Tensor)
                    and isinstance(peer_gup_ws, torch.Tensor)
                    and peer_gup_col.is_cuda
                    and peer_gup_ws.is_cuda
                    and peer_gup_col.ndim == 2
                    and peer_gup_col.dtype == w2.dtype
                    and peer_gup_ws.dtype == torch.float32
                    and peer_gup_col.device == w2.device
                    and peer_gup_ws.device == w2.device
                    and int(peer_gup_col.shape[0]) == int(w2.shape[1])
                    and int(peer_gup_col.shape[1]) > 0
                    and (int(peer_gup_col.shape[1]) & 15) == 0
                    and int(peer_gup_ws.numel()) == int(peer_gup_col.shape[1])
                    and ((int(w2.shape[0]) * int(w2.shape[1])) & 255) == 0
                    and int(peer_gup_col.data_ptr())
                    not in (int(w1.data_ptr()), int(w2.data_ptr()))
                ):
                    triple_peer_gup_mods.add(id(sh_m))
                    peer_gup_opt = (sh_m, peer_gup_col)
                pair_entries.append(
                    (
                        owner,
                        "_hy41_down_gup_w_col",
                        "_hy41_down_gup_ws_row",
                        "_hy41_down_gup_split",
                        down_m,
                        w1,
                        gup_m,
                        w2,
                        peer_gup_opt,
                    )
                )

    entries: list[tuple[torch.nn.Module, str, torch.Tensor]] = []
    extra_col_attrs = (
        "_hy41_w_kv_mha_col",
        "_hy41_sp_o_peer_w_col",
        "_hy41_sp_peer_gup_w_col",
        "_hy41_sp_peer_down_w_col",
    )
    for mod in model.modules():
        if id(mod) not in paired_mods and not getattr(mod, "_hy41_slab_packed", False):
            if getattr(mod, "_hy41_unified_ptpc", False):
                w_row = getattr(mod, "_hy41_w_row", None)
                if (
                    isinstance(w_row, torch.Tensor)
                    and w_row.is_cuda
                    and w_row.ndim == 2
                    and w_row.element_size() == 1
                    and w_row.numel() > 0
                ):
                    entries.append((mod, "unified", w_row))
            else:
                t_col = getattr(mod, "_hy41_w_col", None)
                if (
                    isinstance(t_col, torch.Tensor)
                    and t_col.is_cuda
                    and t_col.ndim == 2
                    and t_col.element_size() == 1
                    and t_col.numel() > 0
                ):
                    entries.append((mod, "_hy41_w_col", t_col))
        for attr_name in extra_col_attrs:
            if attr_name == "_hy41_w_kv_mha_col" and (
                id(mod) in sp_mha_mods or getattr(mod, "_hy41_sp_mha_packed", False)
            ):
                continue
            if attr_name == "_hy41_sp_peer_gup_w_col" and id(mod) in triple_peer_gup_mods:
                continue
            if getattr(mod, f"{attr_name}_packed", False):
                continue
            t_extra = getattr(mod, attr_name, None)
            if (
                isinstance(t_extra, torch.Tensor)
                and t_extra.is_cuda
                and t_extra.ndim == 2
                and t_extra.element_size() == 1
                and t_extra.numel() > 0
            ):
                entries.append((mod, attr_name, t_extra))
    if not entries and not pair_entries and not sp_full_entries:
        return

    if entries:
        dev = entries[0][2].device
    elif pair_entries:
        dev = pair_entries[0][5].device
    else:
        dev = sp_full_entries[0][-1].device
    gc.collect()
    torch.cuda.empty_cache()
    res_before_gib = torch.cuda.memory_reserved(dev) / (1024.0**3)

    max_slab_bytes = 256 * 1024 * 1024
    slabs: list[torch.Tensor] = list(getattr(model, "_hy41_prefill_w_slabs", ()) or ())
    seen: dict[tuple[int, str, tuple[int, int]], torch.Tensor] = {}
    batch: list[tuple[Any, ...]] = []
    batch_bytes = 0
    total_payload_bytes = 0
    relocated = 0

    def _bind_unified(m_obj: torch.nn.Module, dst_nk: torch.Tensor) -> None:
        dst_kn = dst_nk.t()
        m_obj._hy41_w_row = dst_nk
        w_col_cur = getattr(m_obj, "_hy41_w_col", None)
        if isinstance(w_col_cur, torch.nn.Parameter):
            w_col_cur.data = dst_kn
        elif w_col_cur is not None:
            m_obj._hy41_w_col = dst_kn
        w_param = getattr(m_obj, "weight", None)
        if isinstance(w_param, torch.nn.Parameter):
            w_param.data = dst_kn
        elif isinstance(w_param, torch.Tensor):
            m_obj.weight = dst_kn
        m_obj._hy41_slab_packed = True

    def _flush_batch(items: list[tuple[Any, ...]], nbytes_aligned: int) -> None:
        nonlocal relocated
        if not items or nbytes_aligned <= 0:
            return
        slab = torch.empty(nbytes_aligned, dtype=torch.uint8, device=dev)
        slabs.append(slab)
        off = 0
        for rec in items:
            tag = rec[0]
            if tag == "sp_qkv_gate":
                _, owner, qkv_m, old_qkv, gate_m, old_gate_full, aligned_sz = rec
                n1, k_dim = int(old_qkv.shape[0]), int(old_qkv.shape[1])
                n2_full = int(old_gate_full.shape[0])
                n2_tp = n2_full // 2
                raw_tot = (n1 + n2_full) * k_dim
                dst_tot = (
                    slab[off : off + raw_tot]
                    .view(old_qkv.dtype)
                    .view(n1 + n2_full, k_dim)
                )
                dst_tot[:n1, :].copy_(
                    old_qkv if old_qkv.is_contiguous() else old_qkv.contiguous()
                )
                dst_tot[n1:, :].copy_(
                    old_gate_full
                    if old_gate_full.is_contiguous()
                    else old_gate_full.contiguous()
                )
                _bind_unified(qkv_m, dst_tot[:n1, :])
                _bind_unified(
                    gate_m,
                    dst_tot[n1 + tp_rank * n2_tp : n1 + (tp_rank + 1) * n2_tp, :],
                )
                owner._hy41_sp_gate_w_row = dst_tot[n1:, :]
                owner._hy41_sp_qkv_gate_w_col = dst_tot.t()
                owner._hy41_sp_qkv_gate_ws_row = torch.cat(
                    [
                        qkv_m._hy41_ws_row.reshape(1, n1),
                        owner._hy41_sp_gate_ws_row.reshape(1, n2_full),
                    ],
                    dim=1,
                ).contiguous()
                off += aligned_sz
                relocated += 2
                continue
            if tag == "sp_qkv_gate_tk":
                _, owner, qkv_m, old_qkv, gate_m, old_gate_full, tk_m, old_tk, aligned_sz = rec
                n1, k_dim = int(old_qkv.shape[0]), int(old_qkv.shape[1])
                n2_full = int(old_gate_full.shape[0])
                n3 = int(old_tk.shape[0])
                n2_tp = n2_full // 2
                raw_tot = (n1 + n2_full + n3) * k_dim
                dst_tot = (
                    slab[off : off + raw_tot]
                    .view(old_qkv.dtype)
                    .view(n1 + n2_full + n3, k_dim)
                )
                dst_tot[:n1, :].copy_(
                    old_qkv if old_qkv.is_contiguous() else old_qkv.contiguous()
                )
                dst_tot[n1 : n1 + n2_full, :].copy_(
                    old_gate_full
                    if old_gate_full.is_contiguous()
                    else old_gate_full.contiguous()
                )
                dst_tot[n1 + n2_full :, :].copy_(
                    old_tk if old_tk.is_contiguous() else old_tk.contiguous()
                )
                _bind_unified(qkv_m, dst_tot[:n1, :])
                _bind_unified(
                    gate_m,
                    dst_tot[n1 + tp_rank * n2_tp : n1 + (tp_rank + 1) * n2_tp, :],
                )
                _bind_unified(tk_m, dst_tot[n1 + n2_full :, :])
                owner._hy41_sp_gate_w_row = dst_tot[n1 : n1 + n2_full, :]
                owner._hy41_sp_qkv_gate_w_col = dst_tot[: n1 + n2_full, :].t()
                owner._hy41_sp_qkv_gate_ws_row = torch.cat(
                    [
                        qkv_m._hy41_ws_row.reshape(1, n1),
                        owner._hy41_sp_gate_ws_row.reshape(1, n2_full),
                    ],
                    dim=1,
                ).contiguous()
                owner._hy41_sp_qkv_gate_tk_w_col = dst_tot.t()
                owner._hy41_sp_qkv_gate_tk_ws_row = torch.cat(
                    [
                        qkv_m._hy41_ws_row.reshape(1, n1),
                        owner._hy41_sp_gate_ws_row.reshape(1, n2_full),
                        tk_m._hy41_ws_row.reshape(1, n3),
                    ],
                    dim=1,
                ).contiguous()
                off += aligned_sz
                relocated += 3
                continue
            if tag == "sp_qb_idxq":
                _, owner, qb_m, old_qb_full, qp_m, old_qp, aligned_sz = rec
                n_full, k_dim = int(old_qb_full.shape[0]), int(old_qb_full.shape[1])
                n_q = int(old_qp.shape[0])
                n_tp = n_full // 2
                raw_tot = (n_full + n_q) * k_dim
                dst_tot = (
                    slab[off : off + raw_tot]
                    .view(old_qb_full.dtype)
                    .view(n_full + n_q, k_dim)
                )
                dst_tot[:n_full, :].copy_(
                    old_qb_full
                    if old_qb_full.is_contiguous()
                    else old_qb_full.contiguous()
                )
                dst_tot[n_full:, :].copy_(
                    old_qp if old_qp.is_contiguous() else old_qp.contiguous()
                )
                _bind_unified(qb_m, dst_tot[tp_rank * n_tp : (tp_rank + 1) * n_tp, :])
                _bind_unified(qp_m, dst_tot[n_full:, :])
                owner._hy41_sp_qb_w_row = dst_tot[:n_full, :]
                owner._hy41_sp_qb_w_col = dst_tot[:n_full, :].t()
                owner._hy41_sp_qb_idxq_w_col = dst_tot.t()
                owner._hy41_sp_qb_idxq_ws_row = torch.cat(
                    [
                        owner._hy41_sp_qb_ws_row.reshape(1, n_full),
                        qp_m._hy41_ws_row.reshape(1, n_q),
                    ],
                    dim=1,
                ).contiguous()
                off += aligned_sz
                relocated += 2
                continue
            if tag == "sp_qb":
                _, owner, qb_m, old_qb_full, aligned_sz = rec
                n_full, k_dim = int(old_qb_full.shape[0]), int(old_qb_full.shape[1])
                n_tp = n_full // 2
                raw_bytes = n_full * k_dim
                dst_full = (
                    slab[off : off + raw_bytes]
                    .view(old_qb_full.dtype)
                    .view(n_full, k_dim)
                )
                dst_full.copy_(
                    old_qb_full
                    if old_qb_full.is_contiguous()
                    else old_qb_full.contiguous()
                )
                _bind_unified(qb_m, dst_full[tp_rank * n_tp : (tp_rank + 1) * n_tp, :])
                owner._hy41_sp_qb_w_row = dst_full
                owner._hy41_sp_qb_w_col = dst_full.t()
                off += aligned_sz
                relocated += 1
                continue
            if tag == "sp_o_full":
                _, o_m, old_o_full, aligned_sz = rec
                n_rows, k_full = int(old_o_full.shape[0]), int(old_o_full.shape[1])
                k_tp = k_full // 2
                raw_bytes = n_rows * k_full
                dst_full = (
                    slab[off : off + raw_bytes]
                    .view(old_o_full.dtype)
                    .view(n_rows, k_full)
                )
                dst_full.copy_(
                    old_o_full
                    if old_o_full.is_contiguous()
                    else old_o_full.contiguous()
                )
                _bind_unified(o_m, dst_full[:, tp_rank * k_tp : (tp_rank + 1) * k_tp])
                o_m._hy41_sp_o_full_w_row = dst_full
                o_m._hy41_sp_o_full_w_col = dst_full.t()
                off += aligned_sz
                relocated += 1
                continue
            if tag == "sp_eng_full":
                _, eng_owner, eng_holder, old_eng_full, aligned_sz = rec
                n_rows, k_full = int(old_eng_full.shape[0]), int(old_eng_full.shape[1])
                k_tp = k_full // 2
                raw_bytes = n_rows * k_full
                dst_full = (
                    slab[off : off + raw_bytes]
                    .view(old_eng_full.dtype)
                    .view(n_rows, k_full)
                )
                dst_full.copy_(
                    old_eng_full
                    if old_eng_full.is_contiguous()
                    else old_eng_full.contiguous()
                )
                _bind_unified(
                    eng_holder, dst_full[:, tp_rank * k_tp : (tp_rank + 1) * k_tp]
                )
                eng_owner._hy41_sp_proj_full_w_row = dst_full
                eng_owner._hy41_sp_proj_full_w_col = dst_full.t()
                off += aligned_sz
                relocated += 1
                continue
            if tag == "sp_mha":
                _, mla_owner, old_mha_full, aligned_sz = rec
                n_full, k_dim = int(old_mha_full.shape[0]), int(old_mha_full.shape[1])
                n_tp = n_full // 2
                raw_bytes = n_full * k_dim
                dst_full = (
                    slab[off : off + raw_bytes]
                    .view(old_mha_full.dtype)
                    .view(n_full, k_dim)
                )
                dst_full.copy_(
                    old_mha_full
                    if old_mha_full.is_contiguous()
                    else old_mha_full.contiguous()
                )
                mla_owner._hy41_sp_mha_w_row = dst_full
                mla_owner._hy41_sp_w_kv_mha_col = dst_full.t()
                mla_owner._hy41_w_kv_mha_col = dst_full[
                    tp_rank * n_tp : (tp_rank + 1) * n_tp, :
                ].t()
                mla_owner._hy41_sp_mha_packed = True
                off += aligned_sz
                relocated += 1
                continue
            if tag == "sp_uk32":
                _, mla_owner, old_uk_2d, aligned_sz = rec
                raw_bytes = 32 * 512 * 192
                dst_uk = (
                    slab[off : off + raw_bytes]
                    .view(old_uk_2d.dtype)
                    .view(32, 512, 192)
                )
                dst_uk.copy_(old_uk_2d.view(32, 512, 192))
                mla_owner._hy41_sp_w_uk_fp8 = dst_uk
                mla_owner._hy41_w_uk_fp8 = dst_uk[tp_rank * 16 : (tp_rank + 1) * 16]
                mla_owner._hy41_sp_uk_packed = True
                off += aligned_sz
                relocated += 1
                continue
            if tag == "sp_uv32":
                _, mla_owner, old_uv_2d, aligned_sz = rec
                raw_bytes = 32 * 256 * 512
                dst_uv = (
                    slab[off : off + raw_bytes]
                    .view(old_uv_2d.dtype)
                    .view(32, 256, 512)
                )
                dst_uv.copy_(old_uv_2d.view(32, 256, 512))
                mla_owner._hy41_sp_w_uv_fp8 = dst_uv
                mla_owner._hy41_w_uv_fp8 = dst_uv[tp_rank * 16 : (tp_rank + 1) * 16]
                mla_owner._hy41_sp_uv_packed = True
                off += aligned_sz
                relocated += 1
                continue
            if tag == "pair":
                (
                    _,
                    owner,
                    col_attr,
                    ws_attr,
                    split_attr,
                    m1,
                    old1,
                    m2,
                    old2,
                    peer_gup_opt,
                    aligned_sz,
                ) = rec
                n1, k_dim = int(old1.shape[0]), int(old1.shape[1])
                n2 = int(old2.shape[0])
                raw1 = n1 * k_dim
                raw2 = n2 * k_dim
                src1 = old1 if old1.is_contiguous() else old1.contiguous()
                src2 = old2 if old2.is_contiguous() else old2.contiguous()
                if peer_gup_opt is not None:
                    sh_obj, old_peer_col = peer_gup_opt
                    n3 = int(old_peer_col.shape[1])
                    raw3 = n3 * k_dim
                    src3_nk = old_peer_col.t()
                    if not src3_nk.is_contiguous():
                        src3_nk = src3_nk.contiguous()
                    dst_triple = (
                        slab[off : off + raw1 + raw2 + raw3]
                        .view(old1.dtype)
                        .view(n1 + n2 + n3, k_dim)
                    )
                    dst1 = dst_triple[:n1, :]
                    dst2 = dst_triple[n1 : n1 + n2, :]
                    dst3 = dst_triple[n1 + n2 :, :]
                    dst1.copy_(src1)
                    dst2.copy_(src2)
                    dst3.copy_(src3_nk)
                    _bind_unified(m1, dst1)
                    _bind_unified(m2, dst2)
                    sh_obj._hy41_sp_peer_gup_w_col = dst3.t()
                    sh_obj._hy41_sp_peer_gup_w_col_packed = True
                    sh_obj._hy41_sp_both_gup_w_col = dst_triple[n1:, :].t()
                    sh_obj._hy41_sp_both_gup_ws_row = torch.cat(
                        [
                            m2._hy41_ws_row.reshape(1, n2),
                            sh_obj._hy41_sp_peer_gup_ws_row.reshape(1, n3),
                        ],
                        dim=1,
                    ).contiguous()
                    dst_pair = dst_triple[: n1 + n2, :]
                    seen[
                        (
                            int(old_peer_col.data_ptr()),
                            "_hy41_sp_peer_gup_w_col",
                            (k_dim, n3),
                        )
                    ] = dst3.t()
                    relocated += 3
                else:
                    dst_pair = (
                        slab[off : off + raw1 + raw2]
                        .view(old1.dtype)
                        .view(n1 + n2, k_dim)
                    )
                    dst1 = dst_pair[:n1, :]
                    dst2 = dst_pair[n1:, :]
                    dst1.copy_(src1)
                    dst2.copy_(src2)
                    _bind_unified(m1, dst1)
                    _bind_unified(m2, dst2)
                    relocated += 2
                seen[(int(old1.data_ptr()), "unified", (n1, k_dim))] = dst1
                seen[(int(old2.data_ptr()), "unified", (n2, k_dim))] = dst2
                setattr(owner, col_attr, dst_pair.t())
                setattr(
                    owner,
                    ws_attr,
                    torch.cat(
                        [m1._hy41_ws_row.reshape(1, n1), m2._hy41_ws_row.reshape(1, n2)],
                        dim=1,
                    ).contiguous(),
                )
                setattr(owner, split_attr, (n1, n2))
                off += aligned_sz
                continue

            _, m_obj, kind, old_t, aligned_sz = rec
            key = (int(old_t.data_ptr()), kind, (int(old_t.shape[0]), int(old_t.shape[1])))
            cached = seen.get(key)
            if cached is not None:
                if kind == "unified":
                    _bind_unified(m_obj, cached)
                else:
                    setattr(m_obj, kind, cached)
                    if kind == "_hy41_w_col":
                        m_obj._hy41_slab_packed = True
                    else:
                        setattr(m_obj, f"{kind}_packed", True)
                continue
            if kind == "unified":
                n_dim, k_dim = int(old_t.shape[0]), int(old_t.shape[1])
                raw_bytes = n_dim * k_dim
                src_nk = old_t if old_t.is_contiguous() else old_t.contiguous()
                dst_nk = slab[off : off + raw_bytes].view(old_t.dtype).view(n_dim, k_dim)
                dst_nk.copy_(src_nk)
                _bind_unified(m_obj, dst_nk)
                seen[key] = dst_nk
            else:
                k_dim, n_dim = int(old_t.shape[0]), int(old_t.shape[1])
                raw_bytes = k_dim * n_dim
                if old_t.stride() == (1, k_dim):
                    src_nk = old_t.t()
                    if not src_nk.is_contiguous():
                        src_nk = src_nk.contiguous()
                    dst_nk = slab[off : off + raw_bytes].view(old_t.dtype).view(n_dim, k_dim)
                    dst_nk.copy_(src_nk)
                    new_t = dst_nk.t()
                else:
                    src_kn = old_t if old_t.is_contiguous() else old_t.contiguous()
                    dst_kn = slab[off : off + raw_bytes].view(old_t.dtype).view(k_dim, n_dim)
                    dst_kn.copy_(src_kn)
                    new_t = dst_kn
                setattr(m_obj, kind, new_t)
                if kind == "_hy41_w_col":
                    m_obj._hy41_slab_packed = True
                else:
                    setattr(m_obj, f"{kind}_packed", True)
                seen[key] = new_t
            off += aligned_sz
            relocated += 1
        items.clear()
        gc.collect()
        torch.cuda.empty_cache()

    planned_keys: set[tuple[int, str, tuple[int, int]]] = set()
    for srec in sp_full_entries:
        stag = srec[0]
        if stag == "sp_qkv_gate":
            _, owner, qkv_m, w1, gate_m, gfull = srec
            raw_sz = (int(w1.numel()) + int(gfull.numel())) * int(w1.element_size())
            aligned_sz = (raw_sz + 255) & ~255
            total_payload_bytes += raw_sz
            if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
                _flush_batch(batch, batch_bytes)
                batch_bytes = 0
            batch.append(("sp_qkv_gate", owner, qkv_m, w1, gate_m, gfull, aligned_sz))
            batch_bytes += aligned_sz
        elif stag == "sp_qkv_gate_tk":
            _, owner, qkv_m, w1, gate_m, gfull, tk_m, tkrow = srec
            raw_sz = (
                int(w1.numel()) + int(gfull.numel()) + int(tkrow.numel())
            ) * int(w1.element_size())
            aligned_sz = (raw_sz + 255) & ~255
            total_payload_bytes += raw_sz
            if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
                _flush_batch(batch, batch_bytes)
                batch_bytes = 0
            batch.append(
                (
                    "sp_qkv_gate_tk",
                    owner,
                    qkv_m,
                    w1,
                    gate_m,
                    gfull,
                    tk_m,
                    tkrow,
                    aligned_sz,
                )
            )
            batch_bytes += aligned_sz
        elif stag == "sp_qb_idxq":
            _, owner, qb_m, qbfull, qp_m, qprow = srec
            raw_sz = (int(qbfull.numel()) + int(qprow.numel())) * int(
                qbfull.element_size()
            )
            aligned_sz = (raw_sz + 255) & ~255
            total_payload_bytes += raw_sz
            if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
                _flush_batch(batch, batch_bytes)
                batch_bytes = 0
            batch.append(("sp_qb_idxq", owner, qb_m, qbfull, qp_m, qprow, aligned_sz))
            batch_bytes += aligned_sz
        elif stag == "sp_qb":
            _, owner, qb_m, qbfull = srec
            raw_sz = int(qbfull.numel()) * int(qbfull.element_size())
            aligned_sz = (raw_sz + 255) & ~255
            total_payload_bytes += raw_sz
            if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
                _flush_batch(batch, batch_bytes)
                batch_bytes = 0
            batch.append(("sp_qb", owner, qb_m, qbfull, aligned_sz))
            batch_bytes += aligned_sz
        elif stag == "sp_o_full":
            _, o_m, ofull = srec
            raw_sz = int(ofull.numel()) * int(ofull.element_size())
            aligned_sz = (raw_sz + 255) & ~255
            total_payload_bytes += raw_sz
            if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
                _flush_batch(batch, batch_bytes)
                batch_bytes = 0
            batch.append(("sp_o_full", o_m, ofull, aligned_sz))
            batch_bytes += aligned_sz
        elif stag == "sp_eng_full":
            _, eng_owner, eng_holder, engfull = srec
            raw_sz = int(engfull.numel()) * int(engfull.element_size())
            aligned_sz = (raw_sz + 255) & ~255
            total_payload_bytes += raw_sz
            if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
                _flush_batch(batch, batch_bytes)
                batch_bytes = 0
            batch.append(("sp_eng_full", eng_owner, eng_holder, engfull, aligned_sz))
            batch_bytes += aligned_sz
        elif stag == "sp_mha":
            _, mla_owner, mhafull = srec
            raw_sz = int(mhafull.numel()) * int(mhafull.element_size())
            aligned_sz = (raw_sz + 255) & ~255
            total_payload_bytes += raw_sz
            if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
                _flush_batch(batch, batch_bytes)
                batch_bytes = 0
            batch.append(("sp_mha", mla_owner, mhafull, aligned_sz))
            batch_bytes += aligned_sz
        elif stag in ("sp_uk32", "sp_uv32"):
            _, mla_owner, t2d = srec
            raw_sz = int(t2d.numel()) * int(t2d.element_size())
            aligned_sz = (raw_sz + 255) & ~255
            total_payload_bytes += raw_sz
            if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
                _flush_batch(batch, batch_bytes)
                batch_bytes = 0
            batch.append((stag, mla_owner, t2d, aligned_sz))
            batch_bytes += aligned_sz

    for rec_p in pair_entries:
        if len(rec_p) == 9:
            owner, col_attr, ws_attr, split_attr, m1, w1, m2, w2, peer_gup_opt = rec_p
        else:
            owner, col_attr, ws_attr, split_attr, m1, w1, m2, w2 = rec_p
            peer_gup_opt = None
        k1 = (int(w1.data_ptr()), "unified", (int(w1.shape[0]), int(w1.shape[1])))
        k2 = (int(w2.data_ptr()), "unified", (int(w2.shape[0]), int(w2.shape[1])))
        planned_keys.add(k1)
        planned_keys.add(k2)
        extra_numel = 0
        if peer_gup_opt is not None:
            _sh_o, old_pcol = peer_gup_opt
            kp = (
                int(old_pcol.data_ptr()),
                "_hy41_sp_peer_gup_w_col",
                (int(old_pcol.shape[0]), int(old_pcol.shape[1])),
            )
            planned_keys.add(kp)
            extra_numel = int(old_pcol.numel())
        raw_sz = (int(w1.numel()) + int(w2.numel()) + extra_numel) * int(w1.element_size())
        aligned_sz = (raw_sz + 255) & ~255
        total_payload_bytes += raw_sz
        if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
            _flush_batch(batch, batch_bytes)
            batch_bytes = 0
        batch.append(
            (
                "pair",
                owner,
                col_attr,
                ws_attr,
                split_attr,
                m1,
                w1,
                m2,
                w2,
                peer_gup_opt,
                aligned_sz,
            )
        )
        batch_bytes += aligned_sz

    for mod, kind, t in entries:
        key = (int(t.data_ptr()), kind, (int(t.shape[0]), int(t.shape[1])))
        if key in planned_keys:
            batch.append(("single", mod, kind, t, 0))
            continue
        planned_keys.add(key)
        raw_sz = int(t.numel()) * int(t.element_size())
        aligned_sz = (raw_sz + 255) & ~255
        total_payload_bytes += raw_sz
        if batch_bytes > 0 and batch_bytes + aligned_sz > max_slab_bytes:
            _flush_batch(batch, batch_bytes)
            batch_bytes = 0
        batch.append(("single", mod, kind, t, aligned_sz))
        batch_bytes += aligned_sz

    if batch:
        _flush_batch(batch, batch_bytes)

    entries.clear()
    sp_full_entries.clear()
    pair_entries.clear()
    gc.collect()
    torch.cuda.empty_cache()
    setattr(model, "_hy41_prefill_w_slabs", slabs)
    setattr(model, "_hy41_weights_compacted", True)
    warmup_wave10_decode_caches(dev)
    if _ENABLE_ROUTER_TOPK and _ENABLE_FUSED_ROUTER:
        with torch.no_grad():
            probe_x = torch.zeros((1, 3072), dtype=torch.bfloat16, device=dev)
            for mod in model.modules():
                if getattr(mod, "gate", None) is not None and getattr(mod, "experts", None) is not None:
                    if maybe_arm_fused_router_gate(mod, probe_x):
                        clear_fused_router_gate(mod)
    res_after_gib = torch.cuda.memory_reserved(dev) / (1024.0**3)
    logging.getLogger(__name__).info(
        "HY41 compacted %d FP8 weight tensors into %d zero-hole slabs "
        "(%.2f MiB payload, CUDA reserved %.2f -> %.2f GiB).",
        relocated,
        len(slabs),
        total_payload_bytes / 1048576.0,
        res_before_gib,
        res_after_gib,
    )



def maybe_pin_dfly_out_proj_l2(out_proj: Any) -> None:
    """Pin DFly2.1 `out_proj` FP8 weights (`7.38 MiB <= 8.0 MiB`) in GB10's 24 MiB L2 prior to capture."""
    if (
        not _ENABLE_DFLY_L2_PERSIST
        or out_proj is None
        or torch.cuda.is_current_stream_capturing()
        or not has_sm121_op("set_stream_l2_persisting_hy41")
    ):
        return
    w_row = getattr(out_proj, "_hy41_w_row", None)
    if (
        not isinstance(w_row, torch.Tensor)
        or not w_row.is_cuda
        or not w_row.is_contiguous()
        or w_row.element_size() != 1
    ):
        return
    stream_id = int(torch.cuda.current_stream(w_row.device).cuda_stream)
    key = (stream_id, int(w_row.data_ptr()))
    if key in _L2_PINNED_PTRS:
        return
    torch.ops.hy41_sm121.set_stream_l2_persisting_hy41(
        int(w_row.data_ptr()), int(w_row.numel())
    )
    _L2_PINNED_PTRS.add(key)


def try_dfly_lc_dual_rmsnorm_cat_bf16(
    hidden: torch.Tensor,
    prev_embed: torch.Tensor,
    hidden_norm: Any,
    embed_norm: Any,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Single-launch `[hidden_norm(hidden) ; embed_norm(prev_embed)]` -> `[B, 6144]` BF16."""
    if not _ENABLE_DFLY_FUSED_LC or not has_sm121_op(
        "dfly_lc_dual_rmsnorm_cat_bf16"
    ):
        return None
    hw = getattr(hidden_norm, "weight", None)
    ew = getattr(embed_norm, "weight", None)
    if (
        not isinstance(hw, torch.Tensor)
        or not isinstance(ew, torch.Tensor)
        or not hidden.is_cuda
        or not prev_embed.is_cuda
        or hidden.dtype != torch.bfloat16
        or hidden.ndim != 2
        or prev_embed.ndim != 2
        or hidden.shape[1] != 3072
        or prev_embed.shape != hidden.shape
        or hidden.stride(1) != 1
        or prev_embed.stride(1) != 1
        or hw.dtype != torch.bfloat16
        or ew.dtype != torch.bfloat16
        or not hw.is_contiguous()
        or not ew.is_contiguous()
        or hw.numel() != 3072
        or ew.numel() != 3072
        or ((hw.data_ptr() | ew.data_ptr()) & 15) != 0
    ):
        return None
    if prev_embed.dtype != torch.bfloat16:
        prev_embed = prev_embed.to(torch.bfloat16)
    batch = int(hidden.shape[0])
    if out is None or out.shape != (batch, 6144) or not out.is_contiguous():
        out = hidden.new_empty((batch, 6144))
    if (out.data_ptr() & 15) != 0:
        return None
    if batch > 0:
        torch.ops.hy41_sm121.dfly_lc_dual_rmsnorm_cat_bf16(
            hidden,
            prev_embed,
            hw,
            ew,
            float(getattr(hidden_norm, "variance_epsilon", 1e-6)),
            float(getattr(embed_norm, "variance_epsilon", 1e-6)),
            out,
        )
    return out


def try_dfly_conf_survival_gate_f32(
    conf_probs: torch.Tensor | None,
    active: torch.Tensor,
    cum_surv_buf: torch.Tensor,
    alive_flag: torch.Tensor,
    step: int,
) -> torch.Tensor | None:
    """Update cumulative draft survival in-graph and return `alive_flag` (`[1]` int32) if gating is active."""
    if (
        not _ENABLE_DFLY_FUSED_LC
        or not _ENABLE_DFLY_SURVIVAL_GATE
        or conf_probs is None
        or _DFLY_SURVIVAL_GATE_PROB <= 0.0
        or not has_sm121_op("dfly_conf_survival_gate_f32")
    ):
        return None
    batch = int(active.shape[0])
    if (
        batch <= 0
        or batch > 64
        or not conf_probs.is_cuda
        or conf_probs.dtype != torch.float32
        or conf_probs.ndim != 2
        or conf_probs.stride(1) != 1
        or conf_probs.shape[0] < batch
        or not active.is_cuda
        or not active.is_contiguous()
        or active.element_size() != 1
    ):
        return None
    torch.ops.hy41_sm121.dfly_conf_survival_gate_f32(
        conf_probs,
        active,
        cum_surv_buf[:batch],
        alive_flag,
        int(step),
        int(_DFLY_SURVIVAL_MIN_KEEP),
        float(_DFLY_SURVIVAL_GATE_PROB),
    )
    return alive_flag


def try_dfly_out_proj_add_top2_ptpc_bf16(
    low: torch.Tensor,
    slot_scale: torch.Tensor | None,
    step: int,
    out_proj: Any,
    local_base_step: torch.Tensor,
    alive_flag: torch.Tensor | None,
    cta_scratch: torch.Tensor,
    done_cnt: torch.Tensor,
    vocab_start: int,
    valid_vocab: int,
    pack_out: torch.Tensor,
) -> bool:
    """Single-launch survival-gated DFly `out_proj` (`[B, 128] -> [B, 60416]`) + `local_base` add + Top-2."""
    if (
        not _ENABLE_DFLY_FUSED_LC
        or out_proj is None
        or not getattr(out_proj, "_hy41_unified_ptpc", False)
        or not has_sm121_op("dfly_out_proj_add_top2_ptpc_bf16")
    ):
        return False
    w_row = getattr(out_proj, "_hy41_w_row", None)
    ws_row = getattr(out_proj, "_hy41_ws_row", None)
    b_rows = int(low.shape[0]) if low.ndim >= 1 else 0
    req_cnt = 1 if b_rows == 1 else ((b_rows + 15) // 16)
    if (
        not isinstance(w_row, torch.Tensor)
        or not isinstance(ws_row, torch.Tensor)
        or not low.is_cuda
        or low.dtype != torch.bfloat16
        or low.ndim != 2
        or low.shape[1] != 128
        or low.stride(1) != 1
        or int(low.shape[0]) <= 0
        or int(low.shape[0]) > min(64, _DFLY_FUSED_OUT_PROJ_MAX_B)
        or w_row.dtype != torch.float8_e4m3fn
        or not w_row.is_contiguous()
        or w_row.ndim != 2
        or w_row.shape[1] != 128
        or (w_row.data_ptr() & 15) != 0
        or ws_row.dtype != torch.float32
        or not ws_row.is_contiguous()
        or ws_row.numel() != w_row.shape[0]
        or not local_base_step.is_cuda
        or local_base_step.dtype != torch.bfloat16
        or local_base_step.ndim != 2
        or (local_base_step.shape[0] != b_rows and 2 * local_base_step.shape[0] != b_rows)
        or local_base_step.shape[1] < valid_vocab
        or local_base_step.stride(1) != 1
        or not pack_out.is_cuda
        or not pack_out.is_contiguous()
        or pack_out.dtype != torch.float32
        or pack_out.shape != (b_rows, 4)
        or (pack_out.data_ptr() & 15) != 0
        or (
            alive_flag is not None
            and (
                not alive_flag.is_cuda
                or not alive_flag.is_contiguous()
                or alive_flag.dtype != torch.int32
                or alive_flag.numel() < 1
            )
        )
        or not cta_scratch.is_cuda
        or not cta_scratch.is_contiguous()
        or cta_scratch.dtype != torch.float32
        or (cta_scratch.data_ptr() & 15) != 0
        or cta_scratch.numel() < b_rows * 64 * 4
        or not done_cnt.is_cuda
        or not done_cnt.is_contiguous()
        or done_cnt.dtype != torch.int32
        or done_cnt.numel() < req_cnt
    ):
        return False
    bias = (
        getattr(out_proj, "bias", None)
        if not getattr(out_proj, "skip_bias_add", False)
        else None
    )
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.numel() != w_row.shape[0]
    ):
        return False
    if slot_scale is not None and (
        not slot_scale.is_cuda
        or not slot_scale.is_contiguous()
        or slot_scale.dtype not in (torch.bfloat16, torch.float32)
        or step < 0
        or step >= int(slot_scale.numel())
    ):
        return False
    torch.ops.hy41_sm121.dfly_out_proj_add_top2_ptpc_bf16(
        low,
        slot_scale,
        int(step),
        w_row,
        ws_row.view(-1),
        bias,
        local_base_step,
        alive_flag,
        cta_scratch,
        done_cnt,
        int(vocab_start),
        int(valid_vocab),
        pack_out,
    )
    return True


def try_dfly_out_proj_add_top8_ptpc_bf16(
    low: torch.Tensor,
    slot_scale: torch.Tensor | None,
    step: int,
    out_proj: Any,
    local_base_step: torch.Tensor,
    alive_flag: torch.Tensor | None,
    cta_scratch: torch.Tensor,
    done_cnt: torch.Tensor,
    vocab_start: int,
    valid_vocab: int,
    pack_out: torch.Tensor,
) -> bool:
    """Single-launch 1x-weight survival-gated DFly `out_proj` (`[B, 128] -> [B, 60416]`) + `local_base` add + Top-8."""
    if (
        not _ENABLE_DFLY_FUSED_LC
        or out_proj is None
        or not getattr(out_proj, "_hy41_unified_ptpc", False)
        or not has_sm121_op("dfly_out_proj_add_top8_ptpc_bf16")
    ):
        return False
    w_row = getattr(out_proj, "_hy41_w_row", None)
    ws_row = getattr(out_proj, "_hy41_ws_row", None)
    b_rows = int(low.shape[0]) if low.ndim >= 1 else 0
    req_cnt = 1 if b_rows == 1 else ((b_rows + 15) // 16)
    if (
        not isinstance(w_row, torch.Tensor)
        or not isinstance(ws_row, torch.Tensor)
        or not low.is_cuda
        or low.dtype != torch.bfloat16
        or low.ndim != 2
        or low.shape[1] != 128
        or low.stride(1) != 1
        or b_rows <= 0
        or b_rows > min(64, _DFLY_FUSED_OUT_PROJ_MAX_B)
        or w_row.dtype != torch.float8_e4m3fn
        or not w_row.is_contiguous()
        or w_row.ndim != 2
        or w_row.shape[1] != 128
        or (w_row.data_ptr() & 15) != 0
        or ws_row.dtype != torch.float32
        or not ws_row.is_contiguous()
        or ws_row.numel() != w_row.shape[0]
        or not local_base_step.is_cuda
        or local_base_step.dtype != torch.bfloat16
        or local_base_step.ndim != 2
        or local_base_step.shape[0] != b_rows
        or local_base_step.shape[1] < valid_vocab
        or local_base_step.stride(1) != 1
        or not pack_out.is_cuda
        or not pack_out.is_contiguous()
        or pack_out.dtype != torch.float32
        or pack_out.shape != (b_rows, 16)
        or (pack_out.data_ptr() & 15) != 0
        or (
            alive_flag is not None
            and (
                not alive_flag.is_cuda
                or not alive_flag.is_contiguous()
                or alive_flag.dtype != torch.int32
                or alive_flag.numel() < 1
            )
        )
        or not cta_scratch.is_cuda
        or not cta_scratch.is_contiguous()
        or cta_scratch.dtype != torch.float32
        or (cta_scratch.data_ptr() & 15) != 0
        or cta_scratch.numel() < b_rows * 64 * 16
        or not done_cnt.is_cuda
        or not done_cnt.is_contiguous()
        or done_cnt.dtype != torch.int32
        or done_cnt.numel() < req_cnt
    ):
        return False
    bias = (
        getattr(out_proj, "bias", None)
        if not getattr(out_proj, "skip_bias_add", False)
        else None
    )
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
        or bias.numel() != w_row.shape[0]
    ):
        return False
    if slot_scale is not None and (
        not slot_scale.is_cuda
        or not slot_scale.is_contiguous()
        or slot_scale.dtype not in (torch.bfloat16, torch.float32)
        or step < 0
        or step >= int(slot_scale.numel())
    ):
        return False
    torch.ops.hy41_sm121.dfly_out_proj_add_top8_ptpc_bf16(
        low,
        slot_scale,
        int(step),
        w_row,
        ws_row.view(-1),
        bias,
        local_base_step,
        alive_flag,
        cta_scratch,
        done_cnt,
        int(vocab_start),
        int(valid_vocab),
        pack_out,
    )
    return True
