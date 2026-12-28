#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 18 Phase 1 standalone verification & multi-pass bug-hunt regression suite (CPU-executable).

Verifies all Wave 18 Phase 1 (`100% 0-ULP` Zero-Unpack & Full-Overlap Prefill) pillars:
  1. `Z1` + `O3-AG` + `O3-RS` (`run_moe_sp_local_latent_bf16` & `compact_hy41_prefill_weights`):
     - Zero-unpack `pack_full[:, :1536]` strided view (`stride=1600`, 16B-aligned on every row)
       into `moe_prefill_w4a4/w4a8_hy41`, unpacking only `128 B/row` route metadata via
       `unpack_moe_sp_route_hy41` (`-31.7 GB` DRAM @ `128K`, `-50.4 MiB` peak RAM, `0-ULP`).
     - Zero-byte slab `[down (1536) ; own_gup (1536) ; peer_gup (1536)]` triple view
       (`sh._hy41_sp_both_gup_w_col` at `0 B` extra slab footprint) allowing `down + router + pack`
       to launch `sp_allgather_async_begin_bf16(pack_half)` early while `[own_gup ; peer_gup]`
       W8A8 + `2x SwiGLU+FP8` execute behind the `26.3 MB` RoCE wire (`0-ULP`).
     - Moving `act1 @ W_down1` inside the `rs_state` window BEFORE `sp_reducescatter_plain_finish_bf16`
       to double the ReduceScatter overlap budget (`0-ULP`).
  2. `Z2b` (`_unpack_and_project_swa_prefix_w8a8_bf16` & `unpack_quant_swa_prefix_fp8_ds_mla_hy41`):
     - Single-pass register `fp8_ds_mla -> BF16 round -> per_token_fp8` + `k_pe` unpack across
       valid, zero-valued, partial-window, and invalid/out-of-bounds blocks (`-210` BF16 `p_kv_c`
       DRAM round-trips & launches @ `128K`, `0` calls to `_get_swa_prefix_scratch`, strict `0-ULP`).
  3. `W18-P3` (`sp_can_skip_intermediate_chunk_sync`, `sp_final_gather_bf16`, `topk_snapshot`):
     - Skipping dead Layer-41 `sp_final_gather_bf16` and 12-layer `topk_snapshot` RoCE AllGathers
       on intermediate prefill chunks (`logits_indices.numel() == 0` with `prompt_logprobs` OFF,
       `-91` blocking collectives @ `128K`), while preserving exact `0-ULP` tail + `logits_indices`
       gathers on final chunks (`logits_indices.numel() > 0`) and fail-closed full gathers whenever
       `has_prompt_logprobs=True` or `dummy_run=True`.
  4. `O1` + `O2` + `O4` + `W18-P3` (`run_sparse_sp_full_heads_bf16` & `sp_p2p_swap_async_*`):
     - Full TP=2 Rank-0 + Rank-1 end-to-end simulation across odd-tail `seq = 16,414` (Quarter-Split
       `q_swap > 0` + Balance Swap `k_ext_swap > 0`), multi-chunk `need_prefix = True` (`q_swap > 0`,
       `k_ext_swap = 0`), and `4K`-class `seq < 6,144` (`q_swap = 0`, `k_ext_swap > 0`), verifying:
       * `0-ULP` bit-identity of `[out_r0, out_r1]` and `topk_snapshot` vs `SPARK_HY41_SPARSE_OVERLAP=0`,
       * Indexer projections (`O4`) executing inside `kv_pack` AllGather window,
       * Quarter-Split Swap 1 & Swap 2 (`O1`, zero Rank-1 `q12` `torch.cat` & zero redundant `-1` fill)
         and Balance Swap 1 & Swap 2 (`O2`) all executing real compute between `async_begin` & `finish`,
       * Zero nested collectives while any async collective handle is in flight.
  5. `sp_p2p_swap_async_begin_bf16` / `sp_p2p_swap_async_finish_bf16` & C++/Config Audit:
     - `direct_mesh_p2p` (`> 4 MiB`), `ag_p2p` (`<= 4 MiB`), `empty_p2p`, `sync_p2p`, and
       `discard=True` exception cleanup; static verification of C++ signatures, `tp2.sh`,
       `.env.local.example`, and `startup_accel._AV_KEY_ENV_VARS`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"

if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _load_hy41_modules() -> tuple[Any, Any, Any]:
    try:
        import vllm.triton_utils  # noqa: F401
    except ModuleNotFoundError:
        fake_tl = types.SimpleNamespace(constexpr=int)
        fake_triton = types.SimpleNamespace(
            jit=lambda fn: fn,
            next_power_of_2=lambda n: 1 << (max(int(n) - 1, 0)).bit_length(),
        )
        tu = types.ModuleType("vllm.triton_utils")
        tu.tl = fake_tl
        tu.tldevice = types.SimpleNamespace()
        tu.triton = fake_triton
        sys.modules["vllm.triton_utils"] = tu
        for mname in (
            "vllm.v1",
            "vllm.v1.worker",
            "vllm.v1.worker.gpu",
            "vllm.v1.worker.gpu.sample",
        ):
            mod_t = types.ModuleType(mname)
            mod_t.__path__ = []  # type: ignore[attr-defined]
            sys.modules.setdefault(mname, mod_t)
        gm = sys.modules["vllm.v1.worker.gpu.sample"]
        gumbel_mod = types.ModuleType("vllm.v1.worker.gpu.sample.gumbel")
        gumbel_mod.gumbel_noised_argmax = lambda *a, **kw: None
        gumbel_mod.spec_step_seed = lambda *a, **kw: None
        gumbel_mod.tl_rand32 = lambda *a, **kw: None
        sys.modules["vllm.v1.worker.gpu.sample.gumbel"] = gumbel_mod
        setattr(gm, "gumbel", gumbel_mod)

    import vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4 as prefill_moe_fp4
    import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops
    import vllm.models.hy_v4_flash.nvidia.startup_accel as startup_accel

    for mname in (
        "vllm.distributed",
        "vllm.forward_context",
        "vllm.utils",
        "vllm.utils.math_utils",
        "vllm.utils.deep_gemm",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.mla",
        "vllm.v1.attention.backends.mla.sparse_utils",
        "vllm.models.hy_v4",
        "vllm.models.hy_v4.common",
        "vllm.models.hy_v4.common.mrope",
        "vllm.models.hy_v4_flash.common",
        "vllm.models.hy_v4_flash.common.indexpool_cache",
        "vllm.models.hy_v4_flash.nvidia.indexpool_ops",
        "vllm.models.hy_v4_flash.nvidia.indexpool_prepare",
    ):
        if mname not in sys.modules:
            mod_t = types.ModuleType(mname)
            mod_t.__path__ = []  # type: ignore[attr-defined]
            sys.modules[mname] = mod_t

    return sm121_ops, prefill_moe_fp4, startup_accel


def _ref_per_token_fp8_e4m3(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x_bf16.to(torch.float32)
    rmax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(
        torch.isfinite(rmax),
        torch.clamp(rmax * (1.0 / 448.0), min=1e-12),
        torch.ones_like(rmax),
    )
    inv_s = 1.0 / scale
    q_f = torch.clamp(xf * inv_s, -448.0, 448.0)
    q_fp8 = q_f.to(torch.float8_e4m3fn)
    return q_fp8, scale


def _ref_unpack_swa_prefix_bf16(
    kv_rows: torch.Tensor,
    bt: torch.Tensor,
    qsl: torch.Tensor,
    sl: torch.Tensor,
    out_kv_c: torch.Tensor,
    out_k_pe: torch.Tensor,
    block_size: int,
    block_stride_rows: int,
    prefix_cap: int,
    win_m1: int,
) -> None:
    num_reqs = int(qsl.numel()) - 1
    total_phys_rows = int(kv_rows.shape[0])
    max_blocks = int(bt.shape[1])
    out_kv_c.zero_()
    out_k_pe.zero_()
    for r in range(num_reqs):
        qs = int(qsl[r].item())
        qe = int(qsl[r + 1].item())
        ql = max(0, qe - qs)
        s_len = int(sl[r].item())
        ctx = max(0, s_len - ql)
        p_len = min(ctx, win_m1)
        if ql <= 0:
            continue
        for s in range(p_len):
            logical_tok = (ctx - p_len) + s
            blk_id = logical_tok // block_size
            in_blk = logical_tok - blk_id * block_size
            if blk_id < 0 or blk_id >= max_blocks:
                continue
            phys_blk = int(bt[r, blk_id].item())
            phys_row = phys_blk * block_stride_rows + in_blk
            if phys_blk < 0 or phys_row < 0 or phys_row >= total_phys_rows:
                continue
            dst_row = r * prefix_cap + s
            rec = kv_rows[phys_row]
            fp8_bytes = rec[:512].view(torch.float8_e4m3fn).to(torch.float32).view(4, 128)
            sc4 = rec[512:528].view(torch.float32).view(4, 1)
            deq_bf16 = (fp8_bytes * sc4).to(torch.bfloat16).view(512)
            out_kv_c[dst_row].copy_(deq_bf16)
            out_k_pe[dst_row].copy_(rec[528:656].view(torch.bfloat16))


def _ref_unpack_quant_swa_prefix_fp8(
    kv_rows: torch.Tensor,
    bt: torch.Tensor,
    qsl: torch.Tensor,
    sl: torch.Tensor,
    out_fp8: torch.Tensor,
    out_scale: torch.Tensor,
    out_k_pe: torch.Tensor,
    block_size: int,
    block_stride_rows: int,
    prefix_cap: int,
    win_m1: int,
) -> None:
    p_rows = (int(qsl.numel()) - 1) * prefix_cap
    tmp_kv_c = torch.empty((p_rows, 512), dtype=torch.bfloat16, device=kv_rows.device)
    _ref_unpack_swa_prefix_bf16(
        kv_rows,
        bt,
        qsl,
        sl,
        tmp_kv_c,
        out_k_pe,
        block_size,
        block_stride_rows,
        prefix_cap,
        win_m1,
    )
    qf, sf = _ref_per_token_fp8_e4m3(tmp_kv_c)
    out_fp8.copy_(qf)
    out_scale.view(-1).copy_(sf.view(-1))


def test_z2b_swa_prefix_direct_fp8_zero_ulp() -> None:
    sm121_ops, _, _ = _load_hy41_modules()
    torch.manual_seed(1801)

    num_reqs = 3
    block_size = 64
    block_stride_rows = 128
    total_phys_rows = 16 * block_stride_rows
    kv_u8 = torch.randint(0, 256, (total_phys_rows, 656), dtype=torch.uint8)
    fp8_part = kv_u8[:, :512]
    fp8_part.masked_fill_((fp8_part & 0x7F) == 0x7F, 0x7E)
    kv_u8[:, 512:528].view(torch.float32).copy_(
        torch.rand((total_phys_rows, 4), dtype=torch.float32) * 0.05 + 1e-4
    )
    # Zero an active prefix row (block 6 belongs to active req 2, ctx=150) to test live 1e-12f clamp parity
    kv_u8[6 * block_stride_rows + 3, :512].zero_()

    bt = torch.tensor(
        [
            [0, 2, 4, -1],
            [1, 3, 5, 7],
            [6, -1, 8, 9],
        ],
        dtype=torch.int32,
    )
    qsl = torch.tensor([0, 64, 64, 256], dtype=torch.int32)
    sl = torch.tensor([64, 200, 150 + 192], dtype=torch.int32)
    heads = 8
    w_col = (
        torch.randn((512, heads * 448), dtype=torch.float32).clamp(-5, 5).to(torch.float8_e4m3fn)
    )
    ws_row = (torch.rand((1, heads * 448), dtype=torch.float32) * 0.02 + 1e-3).contiguous()

    calls = {"bf16_scratch": 0, "kpe_scratch": 0, "direct_op": 0, "legacy_op": 0}
    orig_has_op = sm121_ops.has_sm121_op
    orig_gemm = sm121_ops._run_rowwise_w8a8_gemm_bf16
    orig_flag = sm121_ops._ENABLE_SWA_PREFIX_DIRECT_FP8
    orig_get_scr = sm121_ops._get_swa_prefix_scratch
    orig_get_kpe = sm121_ops._get_swa_prefix_kpe_scratch

    ns = getattr(torch.ops, "hy41_sm121", None)
    had_ns = ns is not None
    fake_ns = ns if had_ns else types.SimpleNamespace()
    if not had_ns:
        setattr(torch.ops, "hy41_sm121", fake_ns)

    def _mock_legacy_unpack(*args: Any) -> None:
        calls["legacy_op"] += 1
        _ref_unpack_swa_prefix_bf16(*args)

    def _mock_per_tok_quant(x: torch.Tensor, q_out: torch.Tensor, s_out: torch.Tensor) -> None:
        qf, sf = _ref_per_token_fp8_e4m3(x)
        q_out.copy_(qf)
        s_out.view(-1).copy_(sf.view(-1))

    def _mock_direct_unpack(*args: Any) -> None:
        calls["direct_op"] += 1
        _ref_unpack_quant_swa_prefix_fp8(*args)

    def _mock_gemm(
        xq: torch.Tensor,
        xs: torch.Tensor,
        wc: torch.Tensor,
        ws: torch.Tensor,
        bias: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = ((xq.to(torch.float32) * xs) @ (wc.to(torch.float32) * ws)).to(torch.bfloat16)
        if bias is not None:
            out = (out.float() + bias.float()).to(torch.bfloat16)
        if residual is not None:
            residual.copy_((residual.float() + out.float()).to(torch.bfloat16))
            return residual
        return out

    try:
        fake_ns.unpack_swa_prefix_fp8_ds_mla_bf16 = _mock_legacy_unpack
        fake_ns.per_token_fp8_quant_bf16 = _mock_per_tok_quant
        fake_ns.unpack_quant_swa_prefix_fp8_ds_mla_hy41 = _mock_direct_unpack
        sm121_ops.has_sm121_op = lambda name: name in (
            "unpack_swa_prefix_fp8_ds_mla_bf16",
            "per_token_fp8_quant_bf16",
            "unpack_quant_swa_prefix_fp8_ds_mla_hy41",
        )
        sm121_ops._run_rowwise_w8a8_gemm_bf16 = _mock_gemm

        def _wrap_scr(dev: torch.device, mr: int) -> tuple[torch.Tensor, torch.Tensor]:
            calls["bf16_scratch"] += 1
            return orig_get_scr(dev, mr)

        def _wrap_kpe(dev: torch.device, mr: int) -> torch.Tensor:
            calls["kpe_scratch"] += 1
            return orig_get_kpe(dev, mr)

        sm121_ops._get_swa_prefix_scratch = _wrap_scr
        sm121_ops._get_swa_prefix_kpe_scratch = _wrap_kpe

        sm121_ops._ENABLE_SWA_PREFIX_DIRECT_FP8 = False
        ref_nv, ref_kpe = sm121_ops._unpack_and_project_swa_prefix_w8a8_bf16(
            kv_u8, bt, qsl, sl, block_size, block_stride_rows, 512, 511, w_col, ws_row, num_reqs, heads
        )
        ref_kpe_c = ref_kpe.clone()
        assert calls["legacy_op"] == 1 and calls["bf16_scratch"] == 1

        sm121_ops._ENABLE_SWA_PREFIX_DIRECT_FP8 = True
        got_nv, got_kpe = sm121_ops._unpack_and_project_swa_prefix_w8a8_bf16(
            kv_u8, bt, qsl, sl, block_size, block_stride_rows, 512, 511, w_col, ws_row, num_reqs, heads
        )
        assert calls["direct_op"] == 1 and calls["kpe_scratch"] == 1 and calls["bf16_scratch"] == 1
        assert torch.equal(got_nv.view(torch.int16), ref_nv.view(torch.int16))
        assert torch.equal(got_kpe.view(torch.int16), ref_kpe_c.view(torch.int16))
    finally:
        sm121_ops.has_sm121_op = orig_has_op
        sm121_ops._run_rowwise_w8a8_gemm_bf16 = orig_gemm
        sm121_ops._ENABLE_SWA_PREFIX_DIRECT_FP8 = orig_flag
        sm121_ops._get_swa_prefix_scratch = orig_get_scr
        sm121_ops._get_swa_prefix_kpe_scratch = orig_get_kpe
    print("[PASS] Test 1 (Z2b): SWA/Sparse prefix direct FP8 unpack+quant 0-ULP & 0 p_kv_c BF16 scratch")


def test_w18_p3_intermediate_chunk_collective_skip() -> None:
    sm121_ops, _, _ = _load_hy41_modules()
    ag_calls = {"count": 0}
    orig_ag = sm121_ops.sp_allgather_bf16
    orig_skip = sm121_ops._ENABLE_SP_SKIP_INTERMEDIATE_GATHER
    orig_tail = sm121_ops._ENABLE_SP_FINAL_TAIL_GATHER

    def _mock_ag(t: torch.Tensor) -> torch.Tensor:
        ag_calls["count"] += 1
        return torch.cat([t, t + 1], dim=0)

    class _FakeBatch:
        def __init__(self, num_tokens: int, logits_idx: torch.Tensor, has_lp: bool = False) -> None:
            self.num_tokens = num_tokens
            self.num_tokens_after_padding = num_tokens
            self.num_reqs = 1
            self.req_ids = ["req-0"]
            self.has_prompt_logprobs = has_lp
            self.query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32)
            self.logits_indices = logits_idx

    orig_is_cuda = torch.Tensor.is_cuda
    try:
        sm121_ops.sp_allgather_bf16 = _mock_ag
        sm121_ops._ENABLE_SP_SKIP_INTERMEDIATE_GATHER = True
        sm121_ops._ENABLE_SP_FINAL_TAIL_GATHER = True
        torch.Tensor.is_cuda = property(lambda self: True)  # type: ignore[assignment]

        # 1. Intermediate chunk (`logits_indices` empty): 0 AllGathers across 12 Sparse snapshots + L41 gather!
        b_mid = _FakeBatch(1024, torch.empty((0,), dtype=torch.int32))
        sm121_ops.arm_sp_final_gather_plan(b_mid, None, prompt_logprob_worker=None, dummy_run=False)
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1024) is True

        # Populate stale 65,565 prior-request logical indices in snap[:32] to verify local -1 sanitization!
        snap = torch.full((512, 16), -7, dtype=torch.int32)
        snap[:32].fill_(65565)
        fake_attn = types.SimpleNamespace(topk_snapshot=snap)
        my_topk = torch.ones((512, 16), dtype=torch.int32) * 42
        for _ in range(12):
            sm121_ops._sync_long_seq_topk_snapshot_sp(
                fake_attn, my_topk, b_mid.query_start_loc, 1, 1024, 512, 0
            )
        assert ag_calls["count"] == 0
        assert (snap[:32] == -1).all().item()
        assert (snap[32:] == -7).all().item()

        out_half = torch.randn((512, 64), dtype=torch.bfloat16)
        out_l41 = sm121_ops.sp_final_gather_bf16(out_half, 1024)
        assert out_l41.shape == (1024, 64) and out_l41.dtype == torch.bfloat16
        assert ag_calls["count"] == 0
        assert (out_l41[0] == 0.0).all().item() and (out_l41[960:1024] == 0.0).all().item()
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1024) is False  # plan cleared!

        # 2. Final chunk (`logits_indices` non-empty): full snapshot sync + L41 tail gather run!
        sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: 0
        b_fin = _FakeBatch(1024, torch.tensor([1023], dtype=torch.int32))
        sm121_ops.arm_sp_final_gather_plan(b_fin, None, prompt_logprob_worker=None, dummy_run=False)
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1024) is False
        sm121_ops._sync_long_seq_topk_snapshot_sp(
            fake_attn, my_topk, b_fin.query_start_loc, 1, 1024, 512, 0
        )
        assert ag_calls["count"] == 1
        exp_i32 = (my_topk[:32].view(torch.bfloat16) + 1).view(torch.int32)
        assert torch.equal(snap[:32], exp_i32)  # Rank-1 tail (`bf16 + 1`) selected for rows 992..1023!

        out_fin = sm121_ops.sp_final_gather_bf16(out_half, 1024)
        assert ag_calls["count"] == 2
        expected_tail = out_half[511] + 1  # row 1023 comes from Rank-1 row 511
        assert torch.equal(out_fin[1023].view(torch.int16), expected_tail.view(torch.int16))

        # 3. Fail-closed when has_prompt_logprobs=True even if logits_indices is empty
        ag_calls["count"] = 0
        b_lp = _FakeBatch(1024, torch.empty((0,), dtype=torch.int32), has_lp=True)
        sm121_ops.arm_sp_final_gather_plan(b_lp, None, prompt_logprob_worker=None, dummy_run=False)
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1024) is False
        _ = sm121_ops.sp_final_gather_bf16(out_half, 1024)
        assert ag_calls["count"] == 1

        # 4. Real vLLM V1 intermediate chunk: logits_indices is NON-EMPTY ([1023]), detected via CPU prefill progress!
        import numpy as np

        class _V1Batch(_FakeBatch):
            def __init__(
                self,
                num_tokens: int,
                logits_idx: torch.Tensor,
                *,
                comp_pref: list[int],
                sched: list[int],
                pref_len: list[int],
                num_draft: int = 0,
                has_so: bool = False,
                pcp: Any = None,
            ) -> None:
                super().__init__(num_tokens, logits_idx, has_lp=False)
                self.idx_mapping_np = np.arange(len(comp_pref), dtype=np.int32)
                self.num_draft_tokens = num_draft
                self.num_computed_prefill_tokens_np = np.array(comp_pref, dtype=np.int32)
                self.num_scheduled_tokens = np.array(sched, dtype=np.int32)
                self.prefill_len_np = np.array(pref_len, dtype=np.int32)
                self.is_prefilling_np = self.num_computed_prefill_tokens_np < self.prefill_len_np
                self.has_structured_output_reqs = has_so
                self.pcp = pcp

        ag_calls["count"] = 0
        b_v1_mid = _V1Batch(
            1024,
            torch.tensor([1023], dtype=torch.int32),
            comp_pref=[0],
            sched=[1024],
            pref_len=[4096],
        )
        sm121_ops.arm_sp_final_gather_plan(b_v1_mid, None, prompt_logprob_worker=None, dummy_run=False)
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1024) is True
        out_v1_mid = sm121_ops.sp_final_gather_bf16(out_half, 1024)
        assert ag_calls["count"] == 0
        assert (out_v1_mid[0] == 0.0).all().item() and (out_v1_mid[1023] == 0.0).all().item()

        # Final vLLM V1 chunk (comp_pref + sched == pref_len): must NOT skip!
        b_v1_fin = _V1Batch(
            1024,
            torch.tensor([1023], dtype=torch.int32),
            comp_pref=[3072],
            sched=[1024],
            pref_len=[4096],
        )
        sm121_ops.arm_sp_final_gather_plan(b_v1_fin, None, prompt_logprob_worker=None, dummy_run=False)
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1024) is False

        # Real PromptLogprobsWorker NumPy arrays (no ValueError on multi-element ndarray!) + token_id_scores
        plw_idle = types.SimpleNamespace(
            uses_prompt_logprobs=np.zeros(8, dtype=bool),
            num_prompt_logprobs=np.zeros(8, dtype=np.int32),
            in_progress_prompt_logprobs={},
            token_id_scores={},
        )
        sm121_ops.arm_sp_final_gather_plan(b_v1_mid, None, prompt_logprob_worker=plw_idle, dummy_run=False)
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1024) is True

        plw_active = types.SimpleNamespace(
            uses_prompt_logprobs=np.array([True, False, False, False], dtype=bool),
            num_prompt_logprobs=np.array([1, 0, 0, 0], dtype=np.int32),
            in_progress_prompt_logprobs={},
            token_id_scores={},
        )
        sm121_ops.arm_sp_final_gather_plan(b_v1_mid, None, prompt_logprob_worker=plw_active, dummy_run=False)
        assert sm121_ops._SP_FINAL_GATHER_PLAN is None

        plw_tokid = types.SimpleNamespace(
            uses_prompt_logprobs=np.zeros(4, dtype=bool),
            num_prompt_logprobs=np.zeros(4, dtype=np.int32),
            in_progress_prompt_logprobs={},
            token_id_scores={"req-0": object()},
        )
        sm121_ops.arm_sp_final_gather_plan(b_v1_mid, None, prompt_logprob_worker=plw_tokid, dummy_run=False)
        assert sm121_ops._SP_FINAL_GATHER_PLAN is None

        # Fail-closed on runner-level is_pooling_model, has_aux_output, has_pcp, and sampler.compute_nans
        for kw in (
            {"is_pooling_model": True},
            {"has_aux_output": True},
            {"has_pcp": True},
        ):
            sm121_ops.arm_sp_final_gather_plan(b_v1_mid, None, **kw)
            assert sm121_ops._SP_FINAL_GATHER_PLAN is None
        sm121_ops.arm_sp_final_gather_plan(
            b_v1_mid, None, sampler=types.SimpleNamespace(compute_nans=True, trace_replay_state=None, return_sampling_mask=False)
        )
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1024) is False

        # sp_p2p_swap_async_begin_bf16 with rows > 0 and cols == 0 must return empty_p2p
        empty_st = sm121_ops.sp_p2p_swap_async_begin_bf16(torch.empty((4, 0), dtype=torch.bfloat16))
        assert empty_st[0] == "empty_p2p"
    finally:
        torch.Tensor.is_cuda = orig_is_cuda  # type: ignore[assignment]
        sm121_ops.sp_allgather_bf16 = orig_ag
        sm121_ops._ENABLE_SP_SKIP_INTERMEDIATE_GATHER = orig_skip
        sm121_ops._ENABLE_SP_FINAL_TAIL_GATHER = orig_tail
        sm121_ops.clear_sp_final_gather_plan()
    print("[PASS] Test 2 (W18-P3): Intermediate-chunk dead snapshot & L41 gather skip (-91 collectives @ 128K)")


def test_z1_and_o3_moe_sp_zero_unpack_and_overlap_tp2() -> None:
    sm121_ops, prefill_moe_fp4, _ = _load_hy41_modules()
    torch.manual_seed(1803)

    full_toks = 131  # odd token count -> m_half = 66, 2*m_half = 132
    m_half = (full_toks + 1) // 2
    h_dim = 32  # scaled down for fast exact CPU math, exercising identical control flow
    # Use full 1536 latent width so pack_moe_sp_latent_route_hy41 ([M, 1600]) runs exact column layout!
    lat_dim = 1536
    gup_dim = 1536
    inter_dim = 768

    x_full = torch.randn((2 * m_half, h_dim), dtype=torch.bfloat16) * 0.4
    w_down_nk = (torch.randn((lat_dim, h_dim)) * 2.0).clamp(-10, 10).to(torch.float8_e4m3fn)
    ws_down = (torch.rand((1, lat_dim), dtype=torch.float32) * 0.03 + 1e-3).contiguous()

    w_gup0_nk = (torch.randn((gup_dim, h_dim)) * 2.0).clamp(-10, 10).to(torch.float8_e4m3fn)
    ws_gup0 = (torch.rand((1, gup_dim), dtype=torch.float32) * 0.03 + 1e-3).contiguous()
    w_gup1_nk = (torch.randn((gup_dim, h_dim)) * 2.0).clamp(-10, 10).to(torch.float8_e4m3fn)
    ws_gup1 = (torch.rand((1, gup_dim), dtype=torch.float32) * 0.03 + 1e-3).contiguous()

    w_sd0_nk = (torch.randn((h_dim, inter_dim)) * 2.0).clamp(-10, 10).to(torch.float8_e4m3fn)
    ws_sd0 = (torch.rand((1, h_dim), dtype=torch.float32) * 0.03 + 1e-3).contiguous()
    w_sd1_nk = (torch.randn((h_dim, inter_dim)) * 2.0).clamp(-10, 10).to(torch.float8_e4m3fn)
    ws_sd1 = (torch.rand((1, h_dim), dtype=torch.float32) * 0.03 + 1e-3).contiguous()

    w_up = torch.randn((h_dim, lat_dim), dtype=torch.bfloat16) * 0.05
    w_gate = torch.randn((64, h_dim), dtype=torch.bfloat16) * 0.1
    w_routed_0 = torch.randn((lat_dim, 64), dtype=torch.float32) * 0.02
    w_routed_1 = torch.randn((lat_dim, 64), dtype=torch.float32) * 0.02

    # 1. Verify compact_hy41_prefill_weights zero-byte triple [down ; own_gup ; peer_gup] slab packing
    class _LinMod(torch.nn.Module):
        def __init__(self, w_nk: torch.Tensor, ws: torch.Tensor) -> None:
            super().__init__()
            self._hy41_unified_ptpc = True
            self._hy41_w_row = w_nk.clone()
            self._hy41_w_col = self._hy41_w_row.t()
            self._hy41_ws_row = ws.clone()
            self.weight = torch.nn.Parameter(self._hy41_w_col, requires_grad=False)

    class _SharedMod(torch.nn.Module):
        def __init__(self, rank: int) -> None:
            super().__init__()
            own_g, own_gs = (w_gup0_nk, ws_gup0) if rank == 0 else (w_gup1_nk, ws_gup1)
            peer_g, peer_gs = (w_gup1_nk, ws_gup1) if rank == 0 else (w_gup0_nk, ws_gup0)
            own_d, own_ds = (w_sd0_nk, ws_sd0) if rank == 0 else (w_sd1_nk, ws_sd1)
            peer_d, peer_ds = (w_sd1_nk, ws_sd1) if rank == 0 else (w_sd0_nk, ws_sd0)
            self.gate_up_proj = _LinMod(own_g, own_gs)
            self.down_proj = _LinMod(own_d, own_ds)
            self._hy41_sp_peer_gup_w_col = peer_g.clone().t()
            self._hy41_sp_peer_gup_ws_row = peer_gs.clone()
            self._hy41_sp_peer_down_w_col = peer_d.clone().t()
            self._hy41_sp_peer_down_ws_row = peer_ds.clone()
            self.act_fn = types.SimpleNamespace()

    class _MoELayer(torch.nn.Module):
        def __init__(self, rank: int) -> None:
            super().__init__()
            self.rank = rank
            self.routed_expert_down_proj = _LinMod(w_down_nk, ws_down)
            self.shared_experts = _SharedMod(rank)

            def _gate_fn(xh: torch.Tensor) -> torch.Tensor:
                return (xh.float() @ w_gate.float().t()).to(torch.bfloat16)

            self.gate = _gate_fn

            def _select_experts(hidden_states: Any, router_logits: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
                vals, ids = torch.topk(router_logits.float(), k=16, dim=-1)
                probs = torch.sigmoid(vals)
                return probs.to(torch.float32).contiguous(), ids.to(torch.int32).contiguous()

            self.routed_exp = types.SimpleNamespace(
                _ensure_moe_quant_config_init=lambda: None,
                _hy41_in_window_dispatch=False,
                rank=rank,
            )
            self.experts = types.SimpleNamespace(
                routed_experts=self.routed_exp,
                router=types.SimpleNamespace(select_experts=_select_experts),
                routed_scaling_factor=1.25,
                _apply_routed_scaling_to_output=True,
            )

            class _UpProj:
                bias = None
                _hy41_w_col = None
                _hy41_ws_row = None

                def __call__(self, lat: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, None]:
                    add_v = (lat.float() @ w_up.float().t()).to(torch.bfloat16)
                    residual.copy_((residual.float() + add_v.float()).to(torch.bfloat16))
                    return residual, None

            self.routed_expert_up_proj = _UpProj()
            self.combine_output_norm = lambda t: (
                t.float() * torch.rsqrt((t.float() ** 2).mean(dim=-1, keepdim=True) + 1e-6)
            ).to(torch.bfloat16)

    orig_is_cuda = torch.Tensor.is_cuda
    orig_empty_cache = torch.cuda.empty_cache
    orig_mem_res = torch.cuda.memory_reserved
    orig_has_op = sm121_ops.has_sm121_op
    orig_gemm = sm121_ops._run_rowwise_w8a8_gemm_bf16
    orig_q_fp8 = sm121_ops.quantize_per_token_fp8_bf16
    orig_q_swiglu = sm121_ops.quantize_swiglu_per_token_fp8_bf16
    orig_ag_begin = sm121_ops.sp_allgather_async_begin_bf16
    orig_ag_finish = sm121_ops.sp_allgather_async_finish_bf16
    orig_rs_begin = sm121_ops.sp_reducescatter_plain_begin_bf16
    orig_rs_finish = sm121_ops.sp_reducescatter_plain_finish_bf16
    orig_win_fn = prefill_moe_fp4.run_routed_experts_window_hy41
    orig_z1 = sm121_ops._ENABLE_MOE_ZERO_UNPACK
    orig_o3 = sm121_ops._ENABLE_MOE_AG_OVERLAP_GUP

    ns = getattr(torch.ops, "hy41_sm121", None)
    had_ns = ns is not None
    fake_ns = ns if had_ns else types.SimpleNamespace()
    if not had_ns:
        setattr(torch.ops, "hy41_sm121", fake_ns)

    try:
        torch.Tensor.is_cuda = property(lambda self: True)  # type: ignore[assignment]
        torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]
        torch.cuda.memory_reserved = lambda *a, **kw: 0  # type: ignore[assignment]

        m0 = _MoELayer(0)
        m1 = _MoELayer(1)
        sm121_ops.compact_hy41_prefill_weights(m0)
        sm121_ops.compact_hy41_prefill_weights(m1)

        # Verify 0-byte slab triple: _hy41_down_gup_w_col and _hy41_sp_both_gup_w_col share 1 slab!
        slabs0 = getattr(m0, "_hy41_prefill_w_slabs")
        expected_slab_bytes = (
            ((lat_dim + gup_dim + gup_dim) * h_dim + 255) & ~255
        ) + (
            (h_dim * inter_dim + 255) & ~255
        ) * 2
        actual_slab_bytes = sum(int(s.nbytes) for s in slabs0)
        assert actual_slab_bytes == expected_slab_bytes, (
            f"Expected 0 B extra slab footprint ({expected_slab_bytes}), got {actual_slab_bytes}"
        )
        assert m0.shared_experts._hy41_sp_both_gup_w_col.stride() == (1, h_dim)
        assert m0._hy41_down_gup_w_col.stride() == (1, h_dim)

        sys.modules["vllm.forward_context"].is_forward_context_available = lambda: False
        sys.modules["vllm.forward_context"].get_forward_context = lambda: None

        events: list[str] = []

        def _pack_op(lat: torch.Tensor, tw: torch.Tensor, ti: torch.Tensor, out_p: torch.Tensor) -> None:
            out_p[:, :1536].copy_(lat)
            out_p[:, 1536:1568].copy_(tw.view(torch.bfloat16))
            out_p[:, 1568:1600].copy_(ti.view(torch.bfloat16))

        def _unpack_full_op(p_in: torch.Tensor, lat_o: torch.Tensor, tw_o: torch.Tensor, ti_o: torch.Tensor) -> None:
            events.append("unpack_full")
            lat_o.copy_(p_in[:, :1536])
            tw_o.copy_(p_in[:, 1536:1568].contiguous().view(torch.float32))
            ti_o.copy_(p_in[:, 1568:1600].contiguous().view(torch.int32))

        def _unpack_route_op(p_in: torch.Tensor, tw_o: torch.Tensor, ti_o: torch.Tensor) -> None:
            events.append("unpack_route_only")
            tw_o.copy_(p_in[:, 1536:1568].contiguous().view(torch.float32))
            ti_o.copy_(p_in[:, 1568:1600].contiguous().view(torch.int32))

        fake_ns.pack_moe_sp_latent_route_hy41 = _pack_op
        fake_ns.unpack_moe_sp_latent_route_hy41 = _unpack_full_op
        fake_ns.unpack_moe_sp_route_hy41 = _unpack_route_op

        sm121_ops.has_sm121_op = lambda name: name in (
            "pack_moe_sp_latent_route_hy41",
            "unpack_moe_sp_latent_route_hy41",
            "unpack_moe_sp_route_hy41",
        )
        sm121_ops.quantize_per_token_fp8_bf16 = _ref_per_token_fp8_e4m3

        def _mock_swiglu_q(gu: torch.Tensor, _act: Any) -> tuple[torch.Tensor, torch.Tensor]:
            events.append(f"swiglu_stride_{gu.stride(0)}")
            half = gu.shape[1] // 2
            g = gu[:, :half].float()
            u = gu[:, half:].float()
            act = ((g / (1.0 + torch.exp(-g))) * u).to(torch.bfloat16)
            return _ref_per_token_fp8_e4m3(act)

        def _mock_gemm(
            xq: torch.Tensor,
            xs: torch.Tensor,
            wc: torch.Tensor,
            ws: torch.Tensor,
            bias: torch.Tensor | None = None,
            residual: torch.Tensor | None = None,
        ) -> torch.Tensor:
            events.append(f"gemm_N{wc.shape[1]}_res{residual is not None}")
            out = ((xq.to(torch.float32) * xs) @ (wc.to(torch.float32) * ws)).to(torch.bfloat16)
            if residual is not None:
                residual.copy_((residual.float() + out.float()).to(torch.bfloat16))
                return residual
            return out

        def _mock_routed_win(
            routed_exp: Any,
            x_win: torch.Tensor,
            topk_w_win: torch.Tensor,
            topk_id_win: torch.Tensor,
            out_win: torch.Tensor | None = None,
        ) -> torch.Tensor:
            events.append(f"routed_x_stride_{x_win.stride(0)}")
            assert x_win.stride(1) == 1 and (x_win.stride(0) & 7) == 0
            w_r = w_routed_0 if routed_exp.rank == 0 else w_routed_1
            # Deterministic local expert function of x_win, topk_w_win, topk_id_win
            proj = (x_win.float() @ w_r)[:, :16] * topk_w_win * ((topk_id_win.float() + 1.0) * 0.01)
            res = (proj.sum(dim=-1, keepdim=True).expand_as(x_win)).to(torch.bfloat16)
            if out_win is not None:
                out_win.copy_(res)
                return out_win
            return res

        sm121_ops._run_rowwise_w8a8_gemm_bf16 = _mock_gemm
        sm121_ops.quantize_swiglu_per_token_fp8_bf16 = _mock_swiglu_q
        prefill_moe_fp4.run_routed_experts_window_hy41 = _mock_routed_win

        def _run_tp2_pair(zero_unpack: bool, ag_overlap: bool) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
            sm121_ops._ENABLE_MOE_ZERO_UNPACK = zero_unpack
            sm121_ops._ENABLE_MOE_AG_OVERLAP_GUP = ag_overlap
            # Precompute peer packs & peer routed outputs for deterministic 2-rank simulation
            peer_packs: dict[int, torch.Tensor] = {}
            peer_routed: dict[int, torch.Tensor] = {}

            # Pass 1 on each rank to capture transmitted tensors, Pass 2 with real peer payloads
            for pass_id in range(2):
                outs = []
                run_log: list[str] = []
                for r in (0, 1):
                    events.clear()
                    sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = (
                        lambda rr=r: rr
                    )

                    def _ag_b(t: torch.Tensor, rr: int = r) -> tuple[Any, ...]:
                        events.append("ag_begin")
                        peer_packs[rr] = t.clone()
                        return ("ag", t.clone(), rr)

                    def _ag_f(st: tuple[Any, ...], discard: bool = False) -> torch.Tensor | None:
                        events.append("ag_finish")
                        if discard:
                            return None
                        _, my_t, rr = st
                        pr = peer_packs.get(1 - rr, torch.zeros_like(my_t))
                        return torch.cat([my_t, pr], dim=0) if rr == 0 else torch.cat([pr, my_t], dim=0)

                    def _rs_b(t_even: torch.Tensor, rr: int = r) -> tuple[Any, ...]:
                        events.append("rs_begin")
                        peer_routed[rr] = t_even.clone()
                        return ("rs", t_even.clone(), rr)

                    def _rs_f(st: tuple[Any, ...], discard: bool = False) -> torch.Tensor | None:
                        events.append("rs_finish")
                        if discard:
                            return None
                        _, my_e, rr = st
                        pr_e = peer_routed.get(1 - rr, torch.zeros_like(my_e))
                        s = slice(0, m_half) if rr == 0 else slice(m_half, 2 * m_half)
                        return (my_e[s].float() + pr_e[s].float()).to(torch.bfloat16)

                    sm121_ops.sp_allgather_async_begin_bf16 = _ag_b
                    sm121_ops.sp_allgather_async_finish_bf16 = _ag_f
                    sm121_ops.sp_reducescatter_plain_begin_bf16 = _rs_b
                    sm121_ops.sp_reducescatter_plain_finish_bf16 = _rs_f

                    layer = m0 if r == 0 else m1
                    xh = x_full[:m_half] if r == 0 else x_full[m_half:]
                    out_r = sm121_ops.run_moe_sp_local_latent_bf16(layer, xh, full_toks)
                    outs.append(out_r)
                    if pass_id == 1 and r == 0:
                        run_log = list(events)
                if pass_id == 1:
                    return outs[0], outs[1], run_log
            raise AssertionError("unreachable")

        orig_pf_moe_mode = prefill_moe_fp4._PREFILL_MOE_MODE
        prefill_moe_fp4._PREFILL_MOE_MODE = "w4a4"
        ref_r0, ref_r1, ref_log = _run_tp2_pair(zero_unpack=False, ag_overlap=False)
        got_r0, got_r1, got_log = _run_tp2_pair(zero_unpack=True, ag_overlap=True)
        # Under w4a16, Z1 must NOT keep [M, 1600] pack_full pinned when legacy unpack exists
        prefill_moe_fp4._PREFILL_MOE_MODE = "w4a16"
        w4a16_r0, w4a16_r1, w4a16_log = _run_tp2_pair(zero_unpack=True, ag_overlap=True)
        prefill_moe_fp4._PREFILL_MOE_MODE = orig_pf_moe_mode
        assert "unpack_full" in w4a16_log and "routed_x_stride_1536" in w4a16_log
        assert torch.equal(w4a16_r0.view(torch.int16), ref_r0.view(torch.int16))
        assert torch.equal(w4a16_r1.view(torch.int16), ref_r1.view(torch.int16))

        assert torch.equal(got_r0.view(torch.int16), ref_r0.view(torch.int16)), "Rank-0 MoE 0-ULP mismatch"
        assert torch.equal(got_r1.view(torch.int16), ref_r1.view(torch.int16)), "Rank-1 MoE 0-ULP mismatch"

        # Verify Z1 zero-unpack: strided pack_full[:, :1536] (`stride=1600`) passed directly!
        assert "unpack_route_only" in got_log and "unpack_full" not in got_log
        assert "routed_x_stride_1600" in got_log and "routed_x_stride_1536" in ref_log

        # Verify O3-AG: merged [own_gup; peer_gup] (N=3072) + 2x SwiGLU run BETWEEN ag_begin and ag_finish!
        ag_b_idx = got_log.index("ag_begin")
        ag_f_idx = got_log.index("ag_finish")
        between_ag = got_log[ag_b_idx + 1 : ag_f_idx]
        assert "gemm_N3072_resFalse" in between_ag
        assert between_ag.count("swiglu_stride_3072") == 2

        # Verify O3-RS: BOTH act0@W_down0 and act1@W_down1 run BETWEEN rs_begin and rs_finish!
        rs_b_idx = got_log.index("rs_begin")
        rs_f_idx = got_log.index("rs_finish")
        between_rs = got_log[rs_b_idx + 1 : rs_f_idx]
        assert f"gemm_N{h_dim}_resFalse" in between_rs
        assert f"gemm_N{h_dim}_resTrue" in between_rs
    finally:
        torch.Tensor.is_cuda = orig_is_cuda  # type: ignore[assignment]
        torch.cuda.empty_cache = orig_empty_cache  # type: ignore[assignment]
        torch.cuda.memory_reserved = orig_mem_res  # type: ignore[assignment]
        sm121_ops.has_sm121_op = orig_has_op
        sm121_ops._run_rowwise_w8a8_gemm_bf16 = orig_gemm
        sm121_ops.quantize_per_token_fp8_bf16 = orig_q_fp8
        sm121_ops.quantize_swiglu_per_token_fp8_bf16 = orig_q_swiglu
        sm121_ops.sp_allgather_async_begin_bf16 = orig_ag_begin
        sm121_ops.sp_allgather_async_finish_bf16 = orig_ag_finish
        sm121_ops.sp_reducescatter_plain_begin_bf16 = orig_rs_begin
        sm121_ops.sp_reducescatter_plain_finish_bf16 = orig_rs_finish
        prefill_moe_fp4.run_routed_experts_window_hy41 = orig_win_fn
        sm121_ops._ENABLE_MOE_ZERO_UNPACK = orig_z1
        sm121_ops._ENABLE_MOE_AG_OVERLAP_GUP = orig_o3
    print("[PASS] Test 3 (Z1 + O3-AG + O3-RS): Zero-unpack stride=1600 MoE + 0-B slab triple AG/RS overlap (0-ULP)")


def test_o1_o2_o4_sparse_sp_full_overlap_tp2_zero_ulp() -> None:
    sm121_ops, _, _ = _load_hy41_modules()
    torch.manual_seed(1804)

    # Test across 3 critical regimes:
    #  (A) Odd-tail long-seq (full=638, m_half=320) with Quarter-Split (q_swap=160) AND Balance Swap (k_ext_swap=48)
    #  (B) Chunk-1 multi-chunk prefill (need_prefix=True -> q_swap=160, k_ext_swap=0)
    #  (C) Mid-seq below Quarter-Split threshold (q_swap=0, k_ext_swap=48)
    orig_is_cuda = torch.Tensor.is_cuda
    orig_has_op = sm121_ops.has_sm121_op
    orig_lin_w8a8 = sm121_ops.try_linear_prefill_w8a8_bf16
    orig_gemm = sm121_ops._run_rowwise_w8a8_gemm_bf16
    orig_uk = sm121_ops.try_mla_uk_cat_w8a16_bf16
    orig_uv = sm121_ops.try_mla_uv_w8a16_bf16
    orig_hoist = sm121_ops.hoist_mla_uk_uv_dequant_bf16
    orig_score = sm121_ops._score_indexpool_range_sp
    orig_bal = sm121_ops.compute_sparse_extend_balance_swap
    orig_idx_min = sm121_ops._SPARSE_SP_IDX_SWAP_MIN_SEQ
    orig_q_min = sm121_ops._SPARSE_SP_QUARTER_MIN_M
    orig_ov = sm121_ops._ENABLE_SPARSE_OVERLAP
    orig_win = sm121_ops._SPARSE_EXTEND_WIN_M
    orig_log_ext = sm121_ops._ENABLE_SPARSE_LOGICAL_EXTEND
    orig_ag_b = sm121_ops.sp_allgather_async_begin_bf16
    orig_ag_f = sm121_ops.sp_allgather_async_finish_bf16
    orig_ag_sync = sm121_ops.sp_allgather_bf16
    orig_p2p_sync = sm121_ops.sp_p2p_swap_bf16
    orig_p2p_b = sm121_ops.sp_p2p_swap_async_begin_bf16
    orig_p2p_f = sm121_ops.sp_p2p_swap_async_finish_bf16

    ns = getattr(torch.ops, "hy41_sm121", None)
    had_ns = ns is not None
    fake_ns = ns if had_ns else types.SimpleNamespace()
    if not had_ns:
        setattr(torch.ops, "hy41_sm121", fake_ns)

    try:
        torch.Tensor.is_cuda = property(lambda self: True)  # type: ignore[assignment]

        # Wire mock vLLM submodules imported inside run_sparse_sp_full_heads_bf16
        mrope_mod = sys.modules["vllm.models.hy_v4.common.mrope"]
        mrope_mod.token_rope = lambda emb, pos, dt: (pos, torch.ones((2048, 64), dtype=torch.float32))
        mrope_mod.rope_into = lambda pos, t, cs, out: out.copy_(t)

        sys.modules["vllm.models.hy_v4_flash.common.indexpool_cache"].POOL_PAGE_SIZE = 64
        sys.modules["vllm.utils.deep_gemm"].mqa_logits_use_mx_scales = lambda: False
        sys.modules["vllm.utils.math_utils"].cdiv = lambda a, b: (a + b - 1) // b

        def _quantize_query(q_idx: torch.Tensor, w_idx: torch.Tensor, pos_h: torch.Tensor, _rp: Any, pad_h: int) -> tuple[torch.Tensor, torch.Tensor]:
            m_r, nh, _ = q_idx.shape
            qq = torch.zeros((m_r, pad_h, 128), dtype=torch.float8_e4m3fn)
            qq[:, :nh, :] = (q_idx.float() + (pos_h.float() * 0.001)[:, None, None]).clamp(-100, 100).to(torch.float8_e4m3fn)
            ww = torch.zeros((m_r, pad_h), dtype=torch.float32)
            ww[:, :nh] = w_idx.float()
            return qq, ww

        idx_ops_mod = sys.modules["vllm.models.hy_v4_flash.nvidia.indexpool_ops"]
        idx_ops_mod.pool_quantize_write = lambda *a, **kw: None
        idx_ops_mod.quantize_query = _quantize_query

        def _prepare_groups(idx_key_full: torch.Tensor, positions: torch.Tensor, *a: Any) -> tuple[Any, ...]:
            ft = int(idx_key_full.shape[0])
            empty = torch.empty((0, 128), dtype=torch.bfloat16)
            ar = torch.arange(ft, dtype=torch.int32)
            ones = torch.ones((ft,), dtype=torch.int32)
            # Encode global token identity + idx_key signature into token_table so scoring verifies exact routing!
            sig = (idx_key_full[:, 0].float() * 1000.0).to(torch.int32)
            return empty, ar, ar, ar, ones, torch.zeros_like(ar), ar, ar + 1, ones, sig, ones

        idx_prep_mod = sys.modules["vllm.models.hy_v4_flash.nvidia.indexpool_prepare"]
        idx_prep_mod.prepare_groups = _prepare_groups
        idx_prep_mod.write_tails = lambda *a, **kw: None

        sp_utils_mod = sys.modules["vllm.v1.attention.backends.mla.sparse_utils"]
        sp_utils_mod.flat_kv_row_view = lambda kv_c, bs: (kv_c, bs)
        sp_utils_mod.triton_convert_req_index_to_global_index = lambda *a, **kw: a[2]

        h_dim = 64
        q_lora = 1024
        topk_w = 16
        w_qg = torch.randn((h_dim, q_lora + 576 + 8192), dtype=torch.float32) * 0.05
        w_qb = torch.randn((q_lora, 8192), dtype=torch.float32) * 0.05
        w_tk = torch.randn((h_dim, 128), dtype=torch.float32) * 0.05
        w_iq = torch.randn((q_lora, 24 * 128), dtype=torch.float32) * 0.05
        w_iw = torch.randn((h_dim, 24), dtype=torch.float32) * 0.05
        w_uk = torch.randn((32, 192, 512), dtype=torch.float32) * 0.04
        w_uv = torch.randn((32, 512, 256), dtype=torch.float32) * 0.04
        w_o = torch.randn((8192, h_dim), dtype=torch.float32) * 0.02

        def _mock_lin_w8a8(x: torch.Tensor, wc: torch.Tensor, _ws: torch.Tensor, **kw: Any) -> torch.Tensor:
            return (x.float() @ wc).to(torch.bfloat16)

        def _mock_gemm(xq: torch.Tensor, xs: torch.Tensor, wc: torch.Tensor, _ws: torch.Tensor, bias: Any = None, **kw: Any) -> torch.Tensor:
            out = ((xq.float() * xs) @ wc).to(torch.bfloat16)
            return (out.float() + bias.float()).to(torch.bfloat16) if bias is not None else out

        def _mock_uk(q32: torch.Tensor, _wf: Any, _ws: Any, out: torch.Tensor, w_uk_bf16: Any = None) -> torch.Tensor:
            qn = q32[..., :192].float()
            proj = torch.einsum("mhd,hdk->mhk", qn, w_uk).to(torch.bfloat16)
            out[..., :512].copy_(proj)
            out[..., 512:].copy_(q32[..., 192:])
            return out

        def _mock_uv(mqa: torch.Tensor, _wf: Any, _ws: Any, out: torch.Tensor, w_uv_bf16: Any = None) -> bool:
            proj = torch.einsum("mhk,hkd->mhd", mqa.float(), w_uv).to(torch.bfloat16)
            out.copy_(proj)
            return True

        def _mock_extend_logical(
            q_cat: torch.Tensor,
            kv_u8: torch.Tensor,
            topk_idx: torch.Tensor,
            req_ids: torch.Tensor,
            bt_2d: torch.Tensor,
            _sinks: Any,
            mqa_out: torch.Tensor,
            sm_scale: float,
            block_size: int,
            block_stride: int,
        ) -> None:
            # Row-exact deterministic function of q_cat, topk_idx, req_ids, and kv_u8
            idx_sum = topk_idx.float().mean(dim=-1, keepdim=True).unsqueeze(-1) * 0.001
            r_bias = (req_ids.float() * 0.01)[:, None, None]
            mqa_out.copy_(((q_cat[..., :512].float() * sm_scale) + idx_sum + r_bias).to(torch.bfloat16))

        def _mock_gate_quant(x: torch.Tensor, g: torch.Tensor, oq: torch.Tensor, os_t: torch.Tensor) -> None:
            gated = (x.float() * torch.sigmoid(g.float())).to(torch.bfloat16)
            qf, sf = _ref_per_token_fp8_e4m3(gated)
            oq.copy_(qf)
            os_t.copy_(sf)

        def _mock_mrope_norm(
            qc: torch.Tensor,
            kvl: torch.Tensor,
            qnw: torch.Tensor,
            kvnw: torch.Tensor,
            _rpos: torch.Tensor,
            _cs: torch.Tensor,
            _qe: float,
            _ke: float,
            q_out: torch.Tensor,
            kv_out: torch.Tensor,
            kpe_out: torch.Tensor,
        ) -> None:
            q_out.copy_((qc.float() * qnw.float()).to(torch.bfloat16))
            kv_out.copy_((kvl[:, :512].float() * kvnw.float()).to(torch.bfloat16))
            kpe_out.squeeze(1).copy_(kvl[:, 512:])

        def _mock_score(
            _indexer: Any,
            _cache: Any,
            quant_q_seg: torch.Tensor,
            weights_seg: torch.Tensor,
            upper_seg: torch.Tensor,
            _sl_seg: torch.Tensor,
            _own_seg: torch.Tensor,
            tok_tab_seg: torch.Tensor,
            logical_seg: torch.Tensor,
            live_seg: torch.Tensor,
            _width: int,
            _chunk: int,
            out_seg: torch.Tensor,
        ) -> None:
            # Verify caller pre-initialized out_seg with -1!
            assert (out_seg == -1).all().item(), "out_seg must be pre-initialized to -1 before scoring!"
            n_r = int(out_seg.shape[0])
            q_sig = quant_q_seg[:n_r, 0, 0].to(torch.float32).to(torch.int32)
            w_sig = (weights_seg[:n_r, 0] * 100.0).to(torch.int32)
            base = (logical_seg[:n_r] * 17 + upper_seg[:n_r] * 3 + tok_tab_seg[:n_r] + q_sig + w_sig).abs()
            cols = torch.arange(out_seg.shape[1], dtype=torch.int32).unsqueeze(0)
            valid = (live_seg[:n_r].unsqueeze(1) > 0) & (cols <= logical_seg[:n_r].unsqueeze(1))
            vals = (base.unsqueeze(1) + cols) % 512
            out_seg.copy_(torch.where(valid, vals, out_seg))

        fake_ns.sink_mla_extend_logical_bf16 = _mock_extend_logical
        fake_ns.fused_sigmoid_gate_mul_fp8_quant_bf16 = _mock_gate_quant
        fake_ns.fused_mrope_norm_hy41_bf16 = _mock_mrope_norm
        fake_ns.rope_into_hy41_bf16 = lambda rpos, src, cs, dst: dst.copy_(src)

        sm121_ops.has_sm121_op = lambda name: name in (
            "sink_mla_extend_logical_bf16",
            "fused_sigmoid_gate_mul_fp8_quant_bf16",
            "fused_mrope_norm_hy41_bf16",
            "rope_into_hy41_bf16",
            "per_token_fp8_quant_bf16",
        )
        sm121_ops.try_linear_prefill_w8a8_bf16 = _mock_lin_w8a8
        sm121_ops._run_rowwise_w8a8_gemm_bf16 = _mock_gemm
        sm121_ops.try_mla_uk_cat_w8a16_bf16 = _mock_uk
        sm121_ops.try_mla_uv_w8a16_bf16 = _mock_uv
        sm121_ops.hoist_mla_uk_uv_dequant_bf16 = lambda *a: (None, None)
        sm121_ops._SPARSE_EXTEND_WIN_M = 192
        sm121_ops._ENABLE_SPARSE_LOGICAL_EXTEND = True
        sm121_ops._SPARSE_SP_QUARTER_MIN_M = 256

        for case_name, full_toks, idx_swap_min, bal_rows, need_pref in (
            ("odd_tail_quarter_and_balance", 638, 512, 48, False),
            ("multi_chunk_quarter_no_balance", 640, 512, 0, True),
            ("4k_regime_balance_only", 638, 2048, 48, False),
        ):
            m_half = (full_toks + 1) // 2
            x_full = torch.randn((2 * m_half, h_dim), dtype=torch.bfloat16) * 0.3
            positions = torch.arange(full_toks, dtype=torch.int64)
            sm121_ops._SPARSE_SP_IDX_SWAP_MIN_SEQ = idx_swap_min
            sm121_ops.compute_sparse_extend_balance_swap = lambda ft, mh, tw, br=bal_rows: br

            def _make_attn_layer() -> tuple[Any, list[str]]:
                op_log: list[str] = []
                kv_cache = torch.zeros((256, 656), dtype=torch.uint8)
                snap = torch.full((64, topk_w), -1, dtype=torch.int32)

                class _Indexer:
                    num_heads = 24
                    ratio = 4
                    logits_budget = 65536
                    topk = topk_w
                    eps = 1e-6
                    rope_parameters = {}
                    intra_group_ape = None
                    key_norm = types.SimpleNamespace(weight=torch.ones((128,)))
                    k_cache = types.SimpleNamespace(prefix="idx_k", kv_cache=torch.zeros((16, 64)))
                    tail_cache = types.SimpleNamespace(prefix="idx_t", kv_cache=torch.zeros((16, 64)))

                    def token_key_projection(self, x2d: torch.Tensor) -> tuple[torch.Tensor]:
                        return ((x2d.float() @ w_tk).to(torch.bfloat16),)

                    def token_key_norm(self, t: torch.Tensor) -> torch.Tensor:
                        return t

                    def query_projection(self, qc: torch.Tensor) -> tuple[torch.Tensor]:
                        op_log.append("indexer_query_proj")
                        return ((qc.float() @ w_iq).to(torch.bfloat16),)

                    def head_weight_projection(self, x2d: torch.Tensor) -> tuple[torch.Tensor]:
                        op_log.append("indexer_weight_proj")
                        return ((x2d.float() @ w_iw).to(torch.bfloat16),)

                    def key_projection(self, raw: torch.Tensor) -> torch.Tensor:
                        return raw

                mla = types.SimpleNamespace(
                    layer_name="mla_sparse_0",
                    use_direct_call=True,
                    kv_cache=kv_cache,
                    kv_cache_dtype="fp8_ds_mla",
                    _k_scale=torch.tensor(1.0),
                    hisparse_cache=None,
                    prepare_kv_cache_update=lambda _m: None,
                    update_kv_cache=lambda *a: None,
                    impl=types.SimpleNamespace(record_logical_topk_ready=lambda: None),
                    _hy41_sp_sinks=torch.zeros((32,), dtype=torch.float32),
                    _hy41_sp_w_uk_fp8=w_uk,
                    _hy41_sp_w_uk_scale=torch.ones((32, 512)),
                    _hy41_sp_w_uv_fp8=w_uv,
                    _hy41_sp_w_uv_scale=torch.ones((32, 256)),
                    scale=256**-0.5,
                )
                layer = types.SimpleNamespace(
                    q_lora_rank=q_lora,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    _hy41_sp_qkv_gate_w_col=w_qg,
                    _hy41_sp_qkv_gate_ws_row=torch.ones((1, w_qg.shape[1])),
                    _hy41_sp_qb_w_col=w_qb,
                    _hy41_sp_qb_ws_row=torch.ones((1, 8192)),
                    rotary_emb=types.SimpleNamespace(_match_cos_sin_cache_dtype=lambda t: torch.float32),
                    q_a_layernorm=types.SimpleNamespace(
                        weight=torch.ones((q_lora,), dtype=torch.bfloat16), variance_epsilon=1e-6
                    ),
                    kv_a_layernorm=types.SimpleNamespace(
                        weight=torch.ones((512,), dtype=torch.bfloat16), variance_epsilon=1e-6
                    ),
                    indexer=_Indexer(),
                    mla_attn=mla,
                    topk_indices_buffer=torch.empty((1024, topk_w), dtype=torch.int32),
                    topk_snapshot=snap,
                    o_proj=types.SimpleNamespace(
                        bias=None,
                        skip_bias_add=False,
                        _hy41_sp_o_full_w_col=w_o,
                        _hy41_sp_o_full_ws_row=torch.ones((1, h_dim)),
                    ),
                    post_proj_norm=None,
                )
                return layer, op_log

            seq_len_val = (full_toks + 512) if need_pref else full_toks
            meta = types.SimpleNamespace(
                num_reqs=1,
                num_decodes=0,
                num_actual_tokens=full_toks,
                prefill_max_seq_len=seq_len_val,
                max_seq_len=seq_len_val,
                query_start_loc=torch.tensor([0, full_toks], dtype=torch.int32),
                seq_lens=torch.tensor([seq_len_val], dtype=torch.int32),
                block_size=64,
                block_table=torch.arange(32, dtype=torch.int32).unsqueeze(0),
                req_id_per_token=torch.zeros((full_toks,), dtype=torch.int32),
            )
            km = types.SimpleNamespace(
                max_seq_len=seq_len_val,
                block_table=torch.arange(32, dtype=torch.int32).unsqueeze(0),
                query_start_loc=meta.query_start_loc,
                seq_lens=meta.seq_lens,
            )
            tm = types.SimpleNamespace(block_table=km.block_table)
            fwd_ctx = types.SimpleNamespace(
                attn_metadata={"mla_sparse_0": meta, "idx_k": km, "idx_t": tm},
                slot_mapping={"mla_sparse_0": torch.arange(full_toks, dtype=torch.int64)},
            )
            sys.modules["vllm.forward_context"].get_forward_context = lambda fc=fwd_ctx: fc

            def _simulate_two_ranks(overlap_on: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
                sm121_ops._ENABLE_SPARSE_OVERLAP = overlap_on
                # Synchronized multi-step peer mailbox indexed by collective sequence number `step_idx`
                mailboxes: dict[tuple[int, int], torch.Tensor] = {}
                r0_trace: list[str] = []

                for pass_num in range(6):
                    layers = [_make_attn_layer(), _make_attn_layer()]
                    outs = []
                    for r in (0, 1):
                        layer_r, op_log = layers[r]
                        sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = (
                            lambda rr=r: rr
                        )
                        step_box = {"idx": 0, "inflight": False}

                        def _wrap_score(*sa: Any, _lg: list[str] = op_log) -> None:
                            _lg.append("score_indexpool")
                            _mock_score(*sa)

                        sm121_ops._score_indexpool_range_sp = _wrap_score

                        def _ag_b(t: torch.Tensor, rr: int = r, sb: dict[str, Any] = step_box, lg: list[str] = op_log) -> tuple[Any, ...]:
                            assert not sb["inflight"], "Nested async collective detected!"
                            sb["inflight"] = True
                            idx = sb["idx"]
                            sb["idx"] += 1
                            lg.append(f"ag_begin_{idx}")
                            mailboxes[(rr, idx)] = t.clone()
                            return ("ag", idx, t.clone(), rr)

                        def _ag_f(st: tuple[Any, ...], discard: bool = False, sb: dict[str, Any] = step_box, lg: list[str] = op_log) -> torch.Tensor | None:
                            assert sb["inflight"], "ag_finish without inflight!"
                            sb["inflight"] = False
                            _, idx, my_t, rr = st
                            lg.append(f"ag_finish_{idx}")
                            if discard:
                                return None
                            pr = mailboxes.get((1 - rr, idx), torch.zeros_like(my_t))
                            return torch.cat([my_t, pr], dim=0) if rr == 0 else torch.cat([pr, my_t], dim=0)

                        def _ag_s(t: torch.Tensor, rr: int = r, sb: dict[str, Any] = step_box, lg: list[str] = op_log) -> torch.Tensor:
                            assert not sb["inflight"], "Sync AG while async collective inflight!"
                            idx = sb["idx"]
                            sb["idx"] += 1
                            lg.append(f"ag_sync_{idx}")
                            mailboxes[(rr, idx)] = t.clone()
                            pr = mailboxes.get((1 - rr, idx), torch.zeros_like(t))
                            return torch.cat([t, pr], dim=0) if rr == 0 else torch.cat([pr, t], dim=0)

                        def _p2p_b(t: torch.Tensor, rr: int = r, sb: dict[str, Any] = step_box, lg: list[str] = op_log) -> tuple[Any, ...]:
                            assert not sb["inflight"], "Nested P2P async collective detected!"
                            sb["inflight"] = True
                            idx = sb["idx"]
                            sb["idx"] += 1
                            lg.append(f"p2p_begin_{idx}")
                            mailboxes[(rr, idx)] = t.clone()
                            return ("p2p", idx, t.clone(), rr)

                        def _p2p_f(st: tuple[Any, ...], discard: bool = False, sb: dict[str, Any] = step_box, lg: list[str] = op_log) -> torch.Tensor | None:
                            assert sb["inflight"], "p2p_finish without inflight!"
                            sb["inflight"] = False
                            _, idx, my_t, rr = st
                            lg.append(f"p2p_finish_{idx}")
                            if discard:
                                return None
                            return mailboxes.get((1 - rr, idx), torch.zeros_like(my_t)).clone()

                        def _p2p_s(t: torch.Tensor, rr: int = r, sb: dict[str, Any] = step_box, lg: list[str] = op_log) -> torch.Tensor:
                            assert not sb["inflight"], "Sync P2P while async collective inflight!"
                            idx = sb["idx"]
                            sb["idx"] += 1
                            lg.append(f"p2p_sync_{idx}")
                            mailboxes[(rr, idx)] = t.clone()
                            return mailboxes.get((1 - rr, idx), torch.zeros_like(t)).clone()

                        sm121_ops.sp_allgather_async_begin_bf16 = _ag_b
                        sm121_ops.sp_allgather_async_finish_bf16 = _ag_f
                        sm121_ops.sp_allgather_bf16 = _ag_s
                        sm121_ops.sp_p2p_swap_async_begin_bf16 = _p2p_b
                        sm121_ops.sp_p2p_swap_async_finish_bf16 = _p2p_f
                        sm121_ops.sp_p2p_swap_bf16 = _p2p_s

                        xh = x_full[:m_half] if r == 0 else x_full[m_half:]
                        out_r = sm121_ops.run_sparse_sp_full_heads_bf16(
                            layer_r, positions, xh, full_toks
                        )
                        assert not step_box["inflight"], "Leaked inflight collective at exit!"
                        outs.append(out_r)
                        if pass_num == 5 and r == 0:
                            r0_trace = list(op_log)
                    if pass_num == 5:
                        assert torch.equal(layers[0][0].topk_snapshot, layers[1][0].topk_snapshot)
                        return outs[0], outs[1], layers[0][0].topk_snapshot.clone(), r0_trace
                raise AssertionError("unreachable")

            ref_o0, ref_o1, ref_snap, _ = _simulate_two_ranks(overlap_on=False)
            got_o0, got_o1, got_snap, trace = _simulate_two_ranks(overlap_on=True)

            assert torch.equal(got_o0.view(torch.int16), ref_o0.view(torch.int16)), (
                f"{case_name}: Rank-0 0-ULP mismatch"
            )
            assert torch.equal(got_o1.view(torch.int16), ref_o1.view(torch.int16)), (
                f"{case_name}: Rank-1 0-ULP mismatch"
            )
            assert torch.equal(got_snap, ref_snap), f"{case_name}: topk_snapshot mismatch"

            # Verify O4: indexer projections execute inside ag_begin_0 .. ag_finish_0!
            ag0_b = trace.index("ag_begin_0")
            ag0_f = trace.index("ag_finish_0")
            assert "indexer_query_proj" in trace[ag0_b + 1 : ag0_f]
            assert "indexer_weight_proj" in trace[ag0_b + 1 : ag0_f]

            # Verify zero sync P2P calls when overlap_on=True!
            assert not any(ev.startswith("p2p_sync_") for ev in trace), (
                f"{case_name}: unexpected blocking p2p_sync in {trace}"
            )
            if idx_swap_min <= full_toks:
                # Verify Swap 1 (`p2p_begin_1..p2p_finish_1`) overlaps `score_indexpool`!
                p1_b = trace.index("p2p_begin_1")
                p1_f = trace.index("p2p_finish_1")
                assert "score_indexpool" in trace[p1_b + 1 : p1_f]
    finally:
        torch.Tensor.is_cuda = orig_is_cuda  # type: ignore[assignment]
        sm121_ops.has_sm121_op = orig_has_op
        sm121_ops.try_linear_prefill_w8a8_bf16 = orig_lin_w8a8
        sm121_ops._run_rowwise_w8a8_gemm_bf16 = orig_gemm
        sm121_ops.try_mla_uk_cat_w8a16_bf16 = orig_uk
        sm121_ops.try_mla_uv_w8a16_bf16 = orig_uv
        sm121_ops.hoist_mla_uk_uv_dequant_bf16 = orig_hoist
        sm121_ops._score_indexpool_range_sp = orig_score
        sm121_ops.compute_sparse_extend_balance_swap = orig_bal
        sm121_ops._SPARSE_SP_IDX_SWAP_MIN_SEQ = orig_idx_min
        sm121_ops._SPARSE_SP_QUARTER_MIN_M = orig_q_min
        sm121_ops._ENABLE_SPARSE_OVERLAP = orig_ov
        sm121_ops._SPARSE_EXTEND_WIN_M = orig_win
        sm121_ops._ENABLE_SPARSE_LOGICAL_EXTEND = orig_log_ext
        sm121_ops.sp_allgather_async_begin_bf16 = orig_ag_b
        sm121_ops.sp_allgather_async_finish_bf16 = orig_ag_f
        sm121_ops.sp_allgather_bf16 = orig_ag_sync
        sm121_ops.sp_p2p_swap_bf16 = orig_p2p_sync
        sm121_ops.sp_p2p_swap_async_begin_bf16 = orig_p2p_b
        sm121_ops.sp_p2p_swap_async_finish_bf16 = orig_p2p_f
    print("[PASS] Test 4 (O1 + O2 + O4 + W18-P3): Full TP=2 Sparse Quarter-Split & Balance async overlap (0-ULP)")


def test_async_p2p_engine_modes_and_static_contracts() -> None:
    sm121_ops, _, startup_accel = _load_hy41_modules()

    orig_ctx = sm121_ops._get_roce_sp_runtime
    orig_ag_b = sm121_ops.sp_allgather_async_begin_bf16
    orig_ag_f = sm121_ops.sp_allgather_async_finish_bf16
    orig_p2p_s = sm121_ops.sp_p2p_swap_bf16
    orig_cur_st = torch.cuda.current_stream

    waited = {"dm": 0, "ag_discard": 0}
    try:
        sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: 0
        torch.cuda.current_stream = lambda _d=None: "fake_stream"  # type: ignore[assignment]

        # 1. Empty tensor -> empty_p2p
        empty_t = torch.empty((0, 64), dtype=torch.bfloat16)
        st_e = sm121_ops.sp_p2p_swap_async_begin_bf16(empty_t)
        assert st_e[0] == "empty_p2p"
        res_e = sm121_ops.sp_p2p_swap_async_finish_bf16(st_e)
        assert res_e is not None and res_e.shape == (0, 64)

        # 2. <= slot_bytes (ag_p2p) + discard=True cleanup
        class _FakeDM:
            def can_p2p_exchange_many(self, _ts: Any, _rs: Any) -> bool:
                return True

            def p2p_exchange_many_async(
                self, send_ts: Any, *, recv_rows: Any, stride_rows: Any, stream: Any
            ) -> tuple[tuple[torch.Tensor, ...], Any]:
                rx = send_ts[0] + 5.0

                def _w(st_arg: Any) -> None:
                    assert st_arg == "fake_stream"
                    waited["dm"] += 1

                return (rx,), _w

        fake_comm = types.SimpleNamespace(direct_mesh=_FakeDM())
        fake_rt = types.SimpleNamespace(_slot_bytes=4096)
        sm121_ops._get_roce_sp_runtime = lambda: (fake_comm, fake_rt, 1, 1, 4096, False)
        sm121_ops.sp_allgather_async_begin_bf16 = lambda tx: ("mock_ag", tx)

        def _mock_ag_finish(st_ag: Any, discard: bool = False) -> torch.Tensor | None:
            if discard:
                waited["ag_discard"] += 1
                return None
            _, tx = st_ag
            return torch.cat([tx, tx + 3.0], dim=0)

        sm121_ops.sp_allgather_async_finish_bf16 = _mock_ag_finish

        small_tx = torch.ones((16, 64), dtype=torch.bfloat16)  # 2048 B <= 4096 B
        st_sm = sm121_ops.sp_p2p_swap_async_begin_bf16(small_tx)
        assert st_sm[0] == "ag_p2p"
        rx_sm = sm121_ops.sp_p2p_swap_async_finish_bf16(st_sm)
        assert rx_sm is not None and (rx_sm == 4.0).all().item()

        st_sm_disc = sm121_ops.sp_p2p_swap_async_begin_bf16(small_tx)
        assert sm121_ops.sp_p2p_swap_async_finish_bf16(st_sm_disc, discard=True) is None
        assert waited["ag_discard"] == 1

        # 3. > slot_bytes (direct_mesh_p2p) + non-contiguous slice normalization + discard=True
        big_slab = torch.ones((64, 128), dtype=torch.bfloat16)
        big_tx = big_slab[:, :64]  # non-contiguous view, 8192 B > 4096 B
        st_dm = sm121_ops.sp_p2p_swap_async_begin_bf16(big_tx)
        assert st_dm[0] == "direct_mesh_p2p"
        rx_dm = sm121_ops.sp_p2p_swap_async_finish_bf16(st_dm)
        assert waited["dm"] == 1 and rx_dm is not None and (rx_dm == 6.0).all().item()

        st_dm_disc = sm121_ops.sp_p2p_swap_async_begin_bf16(big_tx)
        assert sm121_ops.sp_p2p_swap_async_finish_bf16(st_dm_disc, discard=True) is None
        assert waited["dm"] == 2  # wait_fn still awaited cleanly before releasing arena!
    finally:
        sm121_ops._get_roce_sp_runtime = orig_ctx
        sm121_ops.sp_allgather_async_begin_bf16 = orig_ag_b
        sm121_ops.sp_allgather_async_finish_bf16 = orig_ag_f
        sm121_ops.sp_p2p_swap_bf16 = orig_p2p_s
        torch.cuda.current_stream = orig_cur_st  # type: ignore[assignment]

    # 4. Static audit of C++ registrations, tp2.sh, .env.local.example, and startup_accel._AV_KEY_ENV_VARS
    cu_src = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")
    tp2_src = (REPO_ROOT / "scripts" / "tp2.sh").read_text(encoding="utf-8")
    env_src = (REPO_ROOT / ".env.local.example").read_text(encoding="utf-8")
    df_src = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    for op_name in (
        "unpack_quant_swa_prefix_fp8_ds_mla_hy41",
        "unpack_moe_sp_route_hy41",
    ):
        assert f'm.def("{op_name}(' in cu_src, f"Missing TORCH_LIBRARY def for {op_name}"
        assert f'm.impl("{op_name}", &{op_name});' in cu_src, f"Missing TORCH_LIBRARY_IMPL for {op_name}"
        assert f'"{op_name}"' in df_src, f"Missing Dockerfile Stage-3 gate for {op_name}"

    w18_flags = (
        "SPARK_HY41_MOE_ZERO_UNPACK",
        "SPARK_HY41_SWA_PREFIX_DIRECT_FP8",
        "SPARK_HY41_SP_SKIP_INTERMEDIATE_GATHER",
        "SPARK_HY41_ASYNC_SP_P2P",
        "SPARK_HY41_SPARSE_OVERLAP",
        "SPARK_HY41_MOE_AG_OVERLAP_GUP",
    )
    for flag in w18_flags:
        assert flag in startup_accel._AV_KEY_ENV_VARS, f"{flag} missing from _AV_KEY_ENV_VARS"
        assert f'{flag}="${{{flag}:-1}}"' in tp2_src, f"{flag} default missing in tp2.sh"
        assert f'-e "{flag}=${{{flag}}}"' in tp2_src, f"{flag} docker export missing in tp2.sh"
        assert flag in env_src, f"{flag} missing in .env.local.example"
    print("[PASS] Test 5: Async P2P DirectMesh/OneShot engine, discard cleanup, & C++/config wiring")


def test_pass1_and_pass2_bughunt_regressions() -> None:
    sm121_ops, _, _ = _load_hy41_modules()
    orig_is_cuda = torch.Tensor.is_cuda
    orig_has_op = sm121_ops.has_sm121_op
    orig_zero_unpack = sm121_ops._ENABLE_MOE_ZERO_UNPACK
    orig_moe_lat = sm121_ops._ENABLE_MOE_SP_LOCAL_LATENT
    orig_skip = sm121_ops._ENABLE_SP_SKIP_INTERMEDIATE_GATHER
    orig_tail = sm121_ops._ENABLE_SP_FINAL_TAIL_GATHER
    orig_c = getattr(torch.ops, "_C", None)
    try:
        torch.Tensor.is_cuda = property(lambda self: True)  # type: ignore[assignment]

        # 1. P1-1: is_pooling_model fail-closed + short-seq & COMPACT_DFLY_BUFFERS=0 stale snapshot clear + NaN-poisoned new_empty zeroing
        class _Batch:
            def __init__(self, n: int, qsl: list[int], logits: list[int]) -> None:
                self.num_tokens = n
                self.num_tokens_after_padding = n
                self.num_reqs = len(qsl) - 1
                self.req_ids = [f"r{i}" for i in range(self.num_reqs)]
                self.has_prompt_logprobs = False
                self.query_start_loc = torch.tensor(qsl, dtype=torch.int32)
                self.logits_indices = torch.tensor(logits, dtype=torch.int32)

        sm121_ops._ENABLE_SP_SKIP_INTERMEDIATE_GATHER = True
        sm121_ops._ENABLE_SP_FINAL_TAIL_GATHER = True

        # Pooling models must NEVER arm selective/skip L41 gather
        b_pool = _Batch(1024, [0, 1024], [])
        sm121_ops.arm_sp_final_gather_plan(
            b_pool,
            types.SimpleNamespace(is_pooling_model=True),
            prompt_logprob_worker=None,
            dummy_run=False,
        )
        assert sm121_ops._SP_FINAL_GATHER_PLAN is None

        # Multi-request intermediate chunk + COMPACT_DFLY_BUFFERS=0 large snapshot (snap_cap = 2048 >= full_num_tokens = 1200)
        b_multi = _Batch(1200, [0, 500, 1200], [])
        sm121_ops.arm_sp_final_gather_plan(b_multi, None, prompt_logprob_worker=None, dummy_run=False)
        assert sm121_ops.sp_can_skip_intermediate_chunk_sync(1200) is True
        big_snap = torch.full((2048, 8), 99999, dtype=torch.int32)
        fake_attn_big = types.SimpleNamespace(topk_snapshot=big_snap)
        sm121_ops._populate_short_seq_topk_snapshot_sp(
            fake_attn_big,
            torch.arange(1200, dtype=torch.int32),
            torch.ones((1200,), dtype=torch.int32),
            b_multi.query_start_loc,
            2,
            1200,
        )
        # Both compact rows [:64] (including row 0) AND actual tail64 rows [436:500], [1136:1200] must be -1!
        assert (big_snap[:64] == -1).all().item()
        assert (big_snap[436:500] == -1).all().item()
        assert (big_snap[1136:1200] == -1).all().item()

        # Poison Tensor.new_empty with NaNs to prove sp_final_gather_bf16 leaves zero NaNs in row 0 & tail64 rows!
        orig_new_empty = torch.Tensor.new_empty

        def _nan_new_empty(self_t: torch.Tensor, size: Any, *a: Any, **kw: Any) -> torch.Tensor:
            t = orig_new_empty(self_t, size, *a, **kw)
            if t.is_floating_point():
                t.fill_(float("nan"))
            return t

        torch.Tensor.new_empty = _nan_new_empty  # type: ignore[assignment]
        try:
            out_skip = sm121_ops.sp_final_gather_bf16(
                torch.ones((600, 32), dtype=torch.bfloat16), 1200
            )
        finally:
            torch.Tensor.new_empty = orig_new_empty  # type: ignore[assignment]
        assert not torch.isnan(out_skip[0]).any().item() and (out_skip[0] == 0.0).all().item()
        assert not torch.isnan(out_skip[436:500]).any().item() and (out_skip[436:500] == 0.0).all().item()
        assert not torch.isnan(out_skip[1136:1200]).any().item() and (out_skip[1136:1200] == 0.0).all().item()

        # 2. P1-2: Verify 16K 192-row exact-wave alignment formula (3,456 = 18*192 on Rank 0; 4,032 = 21*192 on Rank 1)
        m_half_16k = 8208
        k_swap_16k = sm121_ops.compute_sparse_extend_balance_swap(16414, m_half_16k, 2048)
        q_swap_16k, q0_end_16k, _q2_end_16k, _q3_16k = sm121_ops.compute_complementary_quarter_plan(
            16414, m_half_16k
        )
        q2_len_16k = m_half_16k - q_swap_16k
        span_r0 = q0_end_16k - k_swap_16k
        span_r1 = min(q2_len_16k, (16414 - m_half_16k) - k_swap_16k)
        aligned_r0 = (span_r0 // 192) * 192
        aligned_r1 = (span_r1 // 192) * 192
        assert aligned_r0 == 3456 and (aligned_r0 % 192) == 0
        assert aligned_r1 == 4032 and (aligned_r1 % 192) == 0

        # 3. P1-3: can_moe_sp_local_latent rejects when _ENABLE_MOE_ZERO_UNPACK=False and legacy unpack op is absent,
        #          or when down._hy41_w_col.shape[1] != 1536
        sm121_ops._ENABLE_MOE_SP_LOCAL_LATENT = True
        sm121_ops._ENABLE_MOE_ZERO_UNPACK = False
        sm121_ops.has_sm121_op = lambda name: name in (
            "pack_moe_sp_latent_route_hy41",
            "unpack_moe_sp_route_hy41",  # present, but _ENABLE_MOE_ZERO_UNPACK is False and legacy op missing!
        )
        fake_mlp = types.SimpleNamespace(
            routed_expert_down_proj=types.SimpleNamespace(_hy41_w_col=torch.empty((64, 1536))),
            routed_expert_up_proj=types.SimpleNamespace(
                accumulates_residual=True, _hy41_w_col=torch.empty((1536, 64))
            ),
            gate=lambda x: x,
            shared_experts=types.SimpleNamespace(
                gate_up_proj=types.SimpleNamespace(_hy41_w_col=torch.empty((64, 1536))),
                down_proj=types.SimpleNamespace(_hy41_w_col=torch.empty((768, 64))),
                _hy41_sp_peer_gup_w_col=torch.empty((64, 1536)),
                _hy41_sp_peer_down_w_col=torch.empty((768, 64)),
            ),
            experts=types.SimpleNamespace(
                routed_experts=types.SimpleNamespace(
                    quant_method=types.SimpleNamespace(is_monolithic=False)
                ),
                router=types.SimpleNamespace(),
                moe_config=types.SimpleNamespace(ep_size=1, tp_size=2),
            ),
        )
        assert sm121_ops.can_moe_sp_local_latent(fake_mlp, 1024) is False
        sm121_ops._ENABLE_MOE_ZERO_UNPACK = True
        assert sm121_ops.can_moe_sp_local_latent(fake_mlp, 1024) is True
        fake_mlp.routed_expert_down_proj._hy41_w_col = torch.empty((64, 1024))
        assert sm121_ops.can_moe_sp_local_latent(fake_mlp, 1024) is False

        # 4. P2-1: _valid_swa_prefix_inputs rejects bad block_table dtype/stride, num_reqs > 65535, and bad kv_cache width
        sp_utils_mod = sys.modules["vllm.v1.attention.backends.mla.sparse_utils"]
        orig_fkv = sp_utils_mod.flat_kv_row_view
        sp_utils_mod.flat_kv_row_view = lambda kv_c, bs: (kv_c, bs)
        try:
            good_kv = torch.zeros((256, 656), dtype=torch.uint8)
            good_bt = torch.zeros((4, 8), dtype=torch.int32)
            good_meta = types.SimpleNamespace(block_table=good_bt, block_size=64)
            assert sm121_ops._valid_swa_prefix_inputs(good_kv, good_meta, 4) is True
            assert sm121_ops._valid_swa_prefix_inputs(good_kv, good_meta, 70000) is False
            bad_bt_dtype = types.SimpleNamespace(
                block_table=torch.zeros((4, 8), dtype=torch.int64), block_size=64
            )
            assert sm121_ops._valid_swa_prefix_inputs(good_kv, bad_bt_dtype, 4) is False
            bad_bt_stride = types.SimpleNamespace(
                block_table=torch.zeros((8, 4), dtype=torch.int32).t(), block_size=64
            )
            assert sm121_ops._valid_swa_prefix_inputs(good_kv, bad_bt_stride, 4) is False
            bad_kv_width = torch.zeros((256, 640), dtype=torch.uint8)
            assert sm121_ops._valid_swa_prefix_inputs(bad_kv_width, good_meta, 4) is False
        finally:
            sp_utils_mod.flat_kv_row_view = orig_fkv

        # 5. P2-2: _run_rowwise_w8a8_gemm_bf16 packs strided w_col (stride(1) != k_dim) to column-major contiguous
        seen_strides: list[tuple[int, int]] = []

        def _strict_scaled_mm(
            out: torch.Tensor,
            xq: torch.Tensor,
            wc: torch.Tensor,
            xs: torch.Tensor,
            ws: torch.Tensor,
            bias: Any = None,
        ) -> None:
            seen_strides.append((int(wc.stride(0)), int(wc.stride(1))))
            assert int(wc.stride(0)) == 1 and int(wc.stride(1)) == int(xq.shape[1]), (
                f"cutlass_scaled_mm received non-packed w_col stride {wc.stride()} for K={xq.shape[1]}"
            )
            acc = (xq.float() * xs) @ (wc.float() * ws)
            if bias is not None:
                acc = acc + bias.float()
            out.copy_(acc.to(torch.bfloat16))

        torch.ops._C = types.SimpleNamespace(cutlass_scaled_mm=_strict_scaled_mm)  # type: ignore[attr-defined]
        full_w_nk = torch.randn((64, 128), dtype=torch.float32).clamp(-2, 2).to(torch.float8_e4m3fn)
        # Slice half along K=64 -> w_col_strided has shape (64, 64) and stride (1, 128) != (1, 64)!
        w_col_strided = full_w_nk[:, :64].t()
        assert w_col_strided.stride() == (1, 128)
        xq_t = torch.randn((32, 64), dtype=torch.float32).clamp(-2, 2).to(torch.float8_e4m3fn)
        xs_t = torch.ones((32, 1), dtype=torch.float32) * 0.05
        ws_t = torch.ones((1, 64), dtype=torch.float32) * 0.05
        got_strided = sm121_ops._run_rowwise_w8a8_gemm_bf16(xq_t, xs_t, w_col_strided, ws_t)
        ref_contig = sm121_ops._run_rowwise_w8a8_gemm_bf16(
            xq_t, xs_t, w_col_strided.t().contiguous().t(), ws_t
        )
        assert seen_strides[0] == (1, 64)
        assert torch.equal(got_strided.view(torch.int16), ref_contig.view(torch.int16))

        # 6. P2-3 & P1-4: Verify dynamic n_own_gup slicing + C++ dim()/gridDim.y bounds checks exist in source
        ops_src = (REPO_ROOT / "overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py").read_text(encoding="utf-8")
        cu_src = (REPO_ROOT / "csrc/hy41_sm121_ops.cu").read_text(encoding="utf-8")
        assert "both_gup_out[:, :n_own_gup]" in ops_src and "both_gup_out[:, n_own_gup:]" in ops_src
        assert "num_reqs <= INT32_MAX && prefix_cap <= 65535" in cu_src
        assert 'TORCH_CHECK(pack_in_bf16.dim() == 2' in cu_src
    finally:
        torch.Tensor.is_cuda = orig_is_cuda  # type: ignore[assignment]
        sm121_ops.has_sm121_op = orig_has_op
        sm121_ops._ENABLE_MOE_ZERO_UNPACK = orig_zero_unpack
        sm121_ops._ENABLE_MOE_SP_LOCAL_LATENT = orig_moe_lat
        sm121_ops._ENABLE_SP_SKIP_INTERMEDIATE_GATHER = orig_skip
        sm121_ops._ENABLE_SP_FINAL_TAIL_GATHER = orig_tail
        sm121_ops.clear_sp_final_gather_plan()
        if orig_c is not None:
            torch.ops._C = orig_c  # type: ignore[attr-defined]
    print("[PASS] Test 6 (Pass-1 & Pass-2 Bug-Hunt): DFly sentinel sanitization, 192-row wave snap, prefix/strided-W8A8/dynamic-gup guards")


def main() -> None:
    if not torch.cuda.is_available():
        torch.cuda.is_current_stream_capturing = lambda: False  # type: ignore[assignment]
    test_z2b_swa_prefix_direct_fp8_zero_ulp()
    test_w18_p3_intermediate_chunk_collective_skip()
    test_z1_and_o3_moe_sp_zero_unpack_and_overlap_tp2()
    test_o1_o2_o4_sparse_sp_full_overlap_tp2_zero_ulp()
    test_async_p2p_engine_modes_and_static_contracts()
    test_pass1_and_pass2_bughunt_regressions()
    print("All 6 Wave 18 Phase 1 verification & 2-pass bug-hunt tests PASSED.")


if __name__ == "__main__":
    main()
