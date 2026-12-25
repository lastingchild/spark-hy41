# SPDX-License-Identifier: Apache-2.0
"""Runtime dispatchers for zero-spill AOT SM121 native CUDA kernels (`hy41_sm121_ops.so`).

Every custom path is opt-in via `SPARK_HY41_SM121_*` environment flags so
`PROFILE=lossless` can freeze an untouched 0-ULP stock reference while
`PROFILE=fast` (or selective flags) activates SM121 Tensor-Core / RoCE fusions.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import torch


@functools.cache
def _load_hy41_sm121_library() -> bool:
    ns = getattr(torch.ops, "hy41_sm121", None)
    if ns is not None and hasattr(ns, "ihc_fold_mean_f32"):
        return True
    so_dir = Path(os.environ.get("VLLM_NATIVE_CACHE_DIR", "/opt/spark-hy41/native"))
    so_path = so_dir / "hy41_sm121_ops.so"
    if so_path.is_file():
        torch.ops.load_library(str(so_path))
        return hasattr(getattr(torch.ops, "hy41_sm121", None), "ihc_fold_mean_f32")
    return False


@functools.cache
def has_sm121_op(op_name: str) -> bool:
    if not _load_hy41_sm121_library():
        return False
    ns = getattr(torch.ops, "hy41_sm121", None)
    return ns is not None and hasattr(ns, op_name)


@functools.cache
def _mla_extend_settings() -> tuple[int, int, int]:
    """Return `(mode, swa_min_rows, sparse_min_rows)`.

    mode:
      0 -> disabled (stock FlashInfer)
      1 -> 32-head SWA layers only (`capacity < 2048`, where FlashInfer 0.7.7
           lacks a prefill kernel and falls back to K-split decode)
      2 -> all 42 layers (`32h` SWA + `16h` Sparse, active-chunk `-1` compaction)
    """
    raw_mode = os.environ.get("SPARK_HY41_SM121_MLA_EXTEND", "0").strip()
    mode = int(raw_mode) if raw_mode.lstrip("-").isdigit() else 0
    swa_min = max(1, int(os.environ.get("SPARK_HY41_SM121_MLA_SWA_MIN_ROWS", "16")))
    sparse_min = max(
        1, int(os.environ.get("SPARK_HY41_SM121_MLA_SPARSE_MIN_ROWS", "32"))
    )
    return mode, swa_min, sparse_min


@functools.cache
def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def try_sink_mla_extend_bf16(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices_physical: torch.Tensor,
    sinks: torch.Tensor | None,
    sm_scale: float,
) -> torch.Tensor | None:
    """Run SM121 Tensor-Core sink-aware MLA prefill extend if eligible."""
    mode, swa_min_rows, sparse_min_rows = _mla_extend_settings()
    if mode <= 0 or not has_sm121_op("sink_mla_extend_bf16"):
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


@functools.cache
def _sparknet_topology_meta(stripe_count: int, ring4: bool) -> tuple[int, int, int]:
    from sparknet.oneshot._device import default_single_lane_max_bytes
    from sparknet.oneshot._oneshot_tilelang import _lanes

    lanes, neighbor_lanes = _lanes(int(stripe_count), bool(ring4))
    single_lane_max = default_single_lane_max_bytes(int(stripe_count), bool(ring4))
    return int(lanes), int(neighbor_lanes), int(single_lane_max)


def _select_oneshot_norm_grid(num_rows: int, max_blocks: int) -> int:
    cap_pow2 = 1 << (max(1, min(int(max_blocks), 64)).bit_length() - 1)
    want = min(max(1, int(num_rows)), cap_pow2)
    grid = 1 << (want - 1).bit_length()
    return min(grid, cap_pow2)


def try_roce_oneshot_allreduce_rmsnorm_bf16(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    return_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse SparkNet ABI v10 one-shot TP=2 AllReduce + optional residual + H=3072 RMSNorm."""
    if not _env_flag("SPARK_HY41_SM121_ONESHOT_NORM") or not has_sm121_op(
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
    if nbytes <= 0 or nbytes > int(rt.max_size):
        return None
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

    norm_out = torch.empty_like(hidden_states)
    if (norm_out.data_ptr() & 15) != 0:
        return None
    res_out = hidden_states if return_residual else None
    grid_x = _select_oneshot_norm_grid(num_rows, int(rt._blocks))

    with rt._lock:
        rt.check_health()
        if not rt._accepts_allreduce(hidden_states, rt.max_size):
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        rt._order_stream(capturing)
        launch = rt._launch(
            hidden_states,
            norm_out,
            nbytes,
            explicit_grid_blocks=grid_x,
        )
        torch.ops.hy41_sm121.roce_oneshot_allreduce_rmsnorm_bf16(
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

    return norm_out, (hidden_states if return_residual else norm_out)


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
    """Single-warp SM121 512-expert Top-16 sigmoid + bias router."""
    if not _env_flag("SPARK_HY41_SM121_ROUTER_TOPK") or not has_sm121_op(
        "topk16_sigmoid_bias_512"
    ):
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
        return None
    if (
        not correction_bias.is_cuda
        or correction_bias.dtype != torch.float32
        or correction_bias.numel() != 512
        or not correction_bias.is_contiguous()
        or (correction_bias.data_ptr() & 15) != 0
        or indices_dtype not in (torch.int32, torch.int64)
    ):
        return None
    num_tokens = int(gating_output.shape[0])
    if is_padding is not None and (
        not is_padding.is_cuda
        or not is_padding.is_contiguous()
        or is_padding.element_size() != 1
        or is_padding.numel() < num_tokens
    ):
        return None

    topk_weights = torch.empty(
        (num_tokens, 16), dtype=torch.float32, device=gating_output.device
    )
    topk_ids = torch.empty(
        (num_tokens, 16), dtype=indices_dtype, device=gating_output.device
    )
    if num_tokens == 0:
        return topk_weights, topk_ids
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
    if not _env_flag("SPARK_HY41_SM121_GATE_MUL") or not has_sm121_op(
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
    """Zero-spill SM121 FlashEngram table gather + FP8 dequant + per-head RMSNorm."""
    if not _env_flag("SPARK_HY41_SM121_ENGRAM") or not has_sm121_op(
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
    num_tokens, heads = hashes.shape
    if out is None:
        out = torch.empty(
            (num_tokens, heads * 96), dtype=torch.bfloat16, device=hashes.device
        )
    elif (
        not out.is_cuda
        or not out.is_contiguous()
        or out.dtype != torch.bfloat16
        or out.shape != (num_tokens, heads * 96)
    ):
        return None

    torch.ops.hy41_sm121.engram_lookup_norm_bf16(
        table,
        scales,
        hashes,
        int(vocab_start),
        int(vocab_end),
        gamma,
        float(torch.finfo(torch.float32).eps),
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
    if not _env_flag("SPARK_HY41_SM121_ENGRAM") or not has_sm121_op(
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
