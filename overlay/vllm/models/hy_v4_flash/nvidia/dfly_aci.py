# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 20 DFly2.1-ACI (Adjacent Causal Injection v2) SM121 PTPC FP8 inference runtime.

Integrates zero-initialized DSpine-style horizontal causal state transfer at DFly2.1
inter-layer boundaries `l = 0..3` inside `HYV4DFlyModel.forward`:
  - Direct SM121 native kernel dispatch via `try_linear_w8a16_ptpc_bf16` (`K % 64 == 0`
    across `R_proj` `[512, 3072]`, fused `[G_q; G_p; A]` `[768, 512]`, and `W_write` `[3072, 256]`),
    with exact PTPC FP8 dequant fallback only when running on CPU / non-SM121 hosts.
  - Zero-clone, zero-hook, CUDA-Graph-safe in-place residual update (`apply_inplace`) using
    pre-allocated static scratch buffers (`M = C * 8`, `C = 1..8`, immediate no-op when
    `M == 0` or `M % 8 != 0`).
  - Bit-exact `0-ULP` Step-0 identity (including IEEE-754 `-0.0` sign bit `0x8000`) via
    `int16` bitcast `where` (`selp.b16`).
  - `TP=2` replicated PTPC FP8 weights (`9.83 MB` in GB10 24 MiB L2, `0` extra RoCEv2 collectives).
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import re
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from vllm.models.hy_v4_flash.nvidia.sm121_ops import try_linear_w8a16_ptpc_bf16
except Exception:  # pragma: no cover - standalone exec fallback
    try_linear_w8a16_ptpc_bf16 = None  # type: ignore[assignment]

try:
    from vllm.triton_utils import tl, triton

    HAS_TRITON = True
except Exception:
    try:
        import triton  # type: ignore[no-redef]
        import triton.language as tl  # type: ignore[no-redef]

        HAS_TRITON = True
    except Exception:
        triton = None  # type: ignore[assignment]
        tl = None  # type: ignore[assignment]
        HAS_TRITON = False

_logger = logging.getLogger(__name__)

DFLY_BLOCK_SIZE = 8
DFLY_NUM_PRED_SLOTS = 7
ACI_DEFAULT_ACTIVE_LAYERS = 4
ACI_DEFAULT_STATIC_MAX_ROWS = 256  # 32 concurrent 8-token draft blocks (4x M=64 CUDAGraph cap)

_ACI_PREFIXES: tuple[str, ...] = (
    "language_model.model.dfly_layers.",
    "language_model.dfly_layers.",
    "model.dfly_layers.",
    "dfly_layers.",
    "model.",
)

_ACI_SHARED_SUBKEYS: frozenset[str] = frozenset(
    {
        "aci_shared.G_q.weight",
        "aci_shared.G_p.weight",
        "aci_shared.G_bias",
        "aci_shared.A.weight",
    }
)

_ACI_LAYER_RE = re.compile(
    r"^(?:layers\.)?(\d+)\.adj_inject\.(R_proj|W_write)\.weight$"
)


def resolve_aci_mode(env_val: str | None = None) -> str:
    """Parse `SPARK_HY41_DFLY_ACI` into `'0'`, `'1'`, or `'auto'` (default `'auto'`)."""
    raw = (
        env_val
        if env_val is not None
        else os.environ.get("SPARK_HY41_DFLY_ACI", "auto")
    )
    norm = raw.strip().lower()
    if norm in ("0", "off", "false", "no", "disable", "disabled"):
        return "0"
    if norm in ("1", "on", "true", "yes", "force", "enable", "enabled"):
        return "1"
    if norm in ("", "auto"):
        return "auto"
    raise ValueError(
        f"Invalid SPARK_HY41_DFLY_ACI={raw!r}; expected 'auto', '0', or '1'."
    )


def get_expected_aci_sidecar_keys(
    num_active_layers: int = ACI_DEFAULT_ACTIVE_LAYERS,
) -> list[str]:
    """Return canonical inference sidecar keys (`12` keys for 4 active boundaries `l = 0..3`)."""
    if num_active_layers <= 0:
        raise ValueError(f"num_active_layers must be >= 1, got {num_active_layers}")
    keys = [
        "model.dfly_layers.aci_shared.G_q.weight",
        "model.dfly_layers.aci_shared.G_p.weight",
        "model.dfly_layers.aci_shared.G_bias",
        "model.dfly_layers.aci_shared.A.weight",
    ]
    for l_idx in range(num_active_layers):
        keys.append(f"model.dfly_layers.layers.{l_idx}.adj_inject.R_proj.weight")
        keys.append(f"model.dfly_layers.layers.{l_idx}.adj_inject.W_write.weight")
    return keys


def normalize_aci_sidecar_key(raw_key: str) -> str | None:
    """Canonicalize an ACI tensor key to `model.dfly_layers.*`, or return `None` if not an ACI key."""
    sub = raw_key.strip()
    for pfx in _ACI_PREFIXES:
        if sub.startswith(pfx):
            sub = sub[len(pfx) :]
            break
    if sub in _ACI_SHARED_SUBKEYS:
        return "model.dfly_layers." + sub
    m = _ACI_LAYER_RE.match(sub)
    if m is not None:
        layer_idx = int(m.group(1))
        proj_name = m.group(2)
        return f"model.dfly_layers.layers.{layer_idx}.adj_inject.{proj_name}.weight"
    return None


def is_aci_sidecar_key(raw_key: str) -> bool:
    """Return `True` when `raw_key` belongs to the DFly2.1-ACI namespace."""
    return normalize_aci_sidecar_key(raw_key) is not None


def quantize_weight_ptpc_fp8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel (row-wise) symmetric FP8 (`e4m3fn`) quantization matching `sm121_ops`.

    Returns `(w_row_fp8 [N, K] float8_e4m3fn contiguous, ws_row [N] float32 contiguous)`.
    All-zero rows produce exact `0x00` FP8 bytes and `1.0` scale (`0.0 * 1.0 == 0.0` with no `0 * Inf`).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2-D weight [N, K], got shape={tuple(weight.shape)}")
    wf = weight.detach().to(dtype=torch.float32)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    amax = wf.abs().amax(dim=1)  # [N]
    nonzero = amax > 0.0
    ws_row = torch.where(nonzero, amax / fp8_max, torch.ones_like(amax)).contiguous()
    scaled = torch.where(
        nonzero.unsqueeze(1),
        (wf / ws_row.unsqueeze(1)).clamp(-fp8_max, fp8_max),
        torch.zeros_like(wf),
    )
    w_fp8 = scaled.to(dtype=torch.float8_e4m3fn).contiguous()
    return w_fp8, ws_row


def fallback_ptpc_fp8_linear_bf16(
    x_2d: torch.Tensor,
    w_row_fp8: torch.Tensor,
    ws_row: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU / non-SM121 reference fallback for `try_linear_w8a16_ptpc_bf16`."""
    w_deq = w_row_fp8.to(dtype=torch.float32) * ws_row.unsqueeze(1)
    b_f32 = bias.to(dtype=torch.float32) if bias is not None else None
    out_f32 = F.linear(x_2d.to(dtype=torch.float32), w_deq, b_f32)
    return out_f32.to(dtype=x_2d.dtype)


if HAS_TRITON:

    @triton.jit
    def _dfly_aci_sum_rms_kernel(
        hidden_ptr,
        res_ptr,
        u_out_ptr,
        rms_out_ptr,
        stride_hm,
        stride_rm,
        stride_um,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        row = tl.program_id(0)
        sq_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for off in range(0, H, BLOCK_H):
            cols = off + tl.arange(0, BLOCK_H)
            mask = cols < H
            h_val = tl.load(
                hidden_ptr + row * stride_hm + cols, mask=mask, other=0.0
            ).to(tl.float32)
            if HAS_RESIDUAL:
                r_val = tl.load(
                    res_ptr + row * stride_rm + cols, mask=mask, other=0.0
                ).to(tl.float32)
                u_bf16 = (h_val + r_val).to(tl.bfloat16)
                tl.store(u_out_ptr + row * stride_um + cols, u_bf16, mask=mask)
                u_f32 = u_bf16.to(tl.float32)
            else:
                u_f32 = h_val
            sq_acc += tl.where(mask, u_f32 * u_f32, 0.0)
        rms = tl.sqrt(tl.sum(sq_acc, axis=0) / H + 1e-6)
        tl.store(rms_out_ptr + row, rms)

    @triton.jit
    def _dfly_aci_l2norm_scale_kernel(
        raw_z_ptr,
        z_out_ptr,
        stride_zm,
        R_DIM: tl.constexpr,
        BLOCK_R: tl.constexpr,
        SQRT_R: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_R)
        mask = cols < R_DIM
        rz = tl.load(raw_z_ptr + row * stride_zm + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        sq_sum = tl.sum(tl.where(mask, rz * rz, 0.0), axis=0)
        inv_norm = tl.rsqrt(sq_sum + 1e-12)
        z_norm = (rz * (SQRT_R * inv_norm)).to(tl.bfloat16)
        tl.store(z_out_ptr + row * stride_zm + cols, z_norm, mask=mask)

    @triton.jit
    def _dfly_aci_fused_gate_msg_kernel(
        gqa_ptr,
        g_bias_ptr,
        msg_out_ptr,
        stride_gqa_m,
        stride_msg_m,
        A_DIM: tl.constexpr,
        BLOCK_A: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        NUM_SLOTS: tl.constexpr,
    ):
        row = tl.program_id(0)
        slot = row % BLOCK_SIZE
        active = (slot >= 1) & (slot < NUM_SLOTS)
        prev_row = tl.where(active, row - 1, row)

        cols = tl.arange(0, BLOCK_A)
        col_mask = cols < A_DIM
        act_mask = col_mask & active

        gq_curr = tl.load(
            gqa_ptr + row * stride_gqa_m + cols, mask=act_mask, other=0.0
        ).to(tl.float32)
        gp_prev = tl.load(
            gqa_ptr + prev_row * stride_gqa_m + A_DIM + cols,
            mask=act_mask,
            other=0.0,
        ).to(tl.float32)
        a_prev = tl.load(
            gqa_ptr + prev_row * stride_gqa_m + 2 * A_DIM + cols,
            mask=act_mask,
            other=0.0,
        ).to(tl.float32)
        gb = tl.load(g_bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

        gate = tl.sigmoid(gq_curr + gp_prev + gb)
        gated = tl.where(active, gate * a_prev, 0.0).to(tl.bfloat16)
        tl.store(msg_out_ptr + row * stride_msg_m + cols, gated, mask=col_mask)

    @triton.jit
    def _dfly_aci_inplace_rms_write_kernel(
        hidden_bf16_ptr,
        hidden_i16_ptr,
        rms_ptr,
        delta_ptr,
        stride_hm,
        stride_dm,
        H: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ACTIVE_SLOTS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_active = tl.program_id(0)
        pid_h = tl.program_id(1)
        blk = pid_active // ACTIVE_SLOTS
        slot = 1 + (pid_active % ACTIVE_SLOTS)
        row = blk * BLOCK_SIZE + slot

        cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H

        h_bits = tl.load(hidden_i16_ptr + row * stride_hm + cols, mask=mask, other=0)
        h_val = tl.load(
            hidden_bf16_ptr + row * stride_hm + cols, mask=mask, other=0.0
        ).to(tl.float32)
        d_val = tl.load(delta_ptr + row * stride_dm + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        rms = tl.load(rms_ptr + row)

        upd_bf16 = (h_val + rms * d_val).to(tl.bfloat16)
        upd_bits = upd_bf16.to(tl.int16, bitcast=True)
        out_bits = tl.where(d_val != 0.0, upd_bits, h_bits)
        tl.store(hidden_i16_ptr + row * stride_hm + cols, out_bits, mask=mask)


class DFly21ACIRuntime(nn.Module):
    """CUDA-Graph-safe, zero-clone PTPC FP8 inference runtime for DFly2.1-ACI (`l = 0..3`)."""

    def __init__(
        self,
        hidden_size: int = 3072,
        r: int = 512,
        a: int = 256,
        *,
        num_active_layers: int = ACI_DEFAULT_ACTIVE_LAYERS,
        block_size: int = DFLY_BLOCK_SIZE,
        num_pred_slots: int = DFLY_NUM_PRED_SLOTS,
        max_static_rows: int = ACI_DEFAULT_STATIC_MAX_ROWS,
        ptpc_linear_fn: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None
        ]
        | None = None,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if num_active_layers <= 0:
            raise ValueError(f"num_active_layers must be >= 1, got {num_active_layers}")
        if block_size < 3 or not (2 <= num_pred_slots <= block_size):
            raise ValueError(
                f"Invalid block_size={block_size}, num_pred_slots={num_pred_slots}"
            )
        if max_static_rows <= 0 or (max_static_rows % block_size) != 0:
            max_static_rows = ((max(1, max_static_rows) + block_size - 1) // block_size) * block_size

        self.hidden_size = int(hidden_size)
        self.r = int(r)
        self.a = int(a)
        self.num_active_layers = int(num_active_layers)
        self.block_size = int(block_size)
        self.num_pred_slots = int(num_pred_slots)
        self.active_slots_per_block = self.num_pred_slots - 1
        self._custom_ptpc_linear_fn = ptpc_linear_fn
        self.use_triton = bool(use_triton and HAS_TRITON)
        self._sqrt_r = float(math.sqrt(self.r))

        # Shared fused [G_q; G_p; A] PTPC FP8 buffer ([3*a, r]) + BF16 gate bias ([a])
        self.register_buffer(
            "gqa_w_fp8",
            torch.zeros((3 * self.a, self.r), dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "gqa_scale",
            torch.ones((3 * self.a,), dtype=torch.float32),
        )
        self.register_buffer(
            "g_bias",
            torch.zeros((self.a,), dtype=torch.bfloat16),
        )

        # Per-boundary R_proj ([r, H]) & W_write ([H, a]) PTPC FP8 buffers
        for l_idx in range(self.num_active_layers):
            self.register_buffer(
                f"r_w_fp8_{l_idx}",
                torch.zeros((self.r, self.hidden_size), dtype=torch.float8_e4m3fn),
            )
            self.register_buffer(
                f"r_scale_{l_idx}",
                torch.ones((self.r,), dtype=torch.float32),
            )
            self.register_buffer(
                f"w_w_fp8_{l_idx}",
                torch.zeros((self.hidden_size, self.a), dtype=torch.float8_e4m3fn),
            )
            self.register_buffer(
                f"w_scale_{l_idx}",
                torch.ones((self.hidden_size,), dtype=torch.float32),
            )

        self._max_static_rows = 0
        self._allocate_static_scratch(max_static_rows, torch.device("cpu"))

    def _allocate_static_scratch(
        self, max_rows: int, device: torch.device | str
    ) -> None:
        rows = ((max(self.block_size, int(max_rows)) + self.block_size - 1) // self.block_size) * self.block_size
        row_ids = torch.arange(rows, device=device, dtype=torch.long)
        slots = row_ids % self.block_size
        active = (slots >= 1) & (slots < self.num_pred_slots)
        safe_prev = torch.where(active, row_ids - 1, row_ids)

        self.register_buffer(
            "_u_buf",
            torch.empty((rows, self.hidden_size), dtype=torch.bfloat16, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_rms_buf",
            torch.empty((rows, 1), dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_znorm_buf",
            torch.empty((rows, self.r), dtype=torch.bfloat16, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_msg_buf",
            torch.empty((rows, self.a), dtype=torch.bfloat16, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_active_row_mask",
            active.unsqueeze(1).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "_safe_prev_idx",
            safe_prev.contiguous(),
            persistent=False,
        )
        self._max_static_rows = rows

    def _get_scratch_views(
        self, m_rows: int, device: torch.device
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if m_rows > self._max_static_rows or self._u_buf.device != device:
            is_capturing = (
                device.type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_current_stream_capturing()
            )
            if not is_capturing:
                self._allocate_static_scratch(
                    max(m_rows, self._max_static_rows), device
                )
            else:
                # Never mutate module buffers mid-capture if an oversized graph is ever requested
                row_ids = torch.arange(m_rows, device=device, dtype=torch.long)
                slots = row_ids % self.block_size
                active = (slots >= 1) & (slots < self.num_pred_slots)
                return (
                    torch.empty((m_rows, self.hidden_size), dtype=torch.bfloat16, device=device),
                    torch.empty((m_rows, 1), dtype=torch.float32, device=device),
                    torch.empty((m_rows, self.r), dtype=torch.bfloat16, device=device),
                    torch.empty((m_rows, self.a), dtype=torch.bfloat16, device=device),
                    active.unsqueeze(1),
                    torch.where(active, row_ids - 1, row_ids),
                )
        return (
            self._u_buf[:m_rows],
            self._rms_buf[:m_rows],
            self._znorm_buf[:m_rows],
            self._msg_buf[:m_rows],
            self._active_row_mask[:m_rows],
            self._safe_prev_idx[:m_rows],
        )

    def ptpc_weight_bytes(self) -> int:
        total = int(self.gqa_w_fp8.numel() * self.gqa_w_fp8.element_size())
        total += int(self.g_bias.numel() * self.g_bias.element_size())
        for l_idx in range(self.num_active_layers):
            rw = getattr(self, f"r_w_fp8_{l_idx}")
            ww = getattr(self, f"w_w_fp8_{l_idx}")
            total += int(rw.numel() * rw.element_size())
            total += int(ww.numel() * ww.element_size())
        return total

    def _ptpc_linear(
        self,
        x_2d: torch.Tensor,
        w_row_fp8: torch.Tensor,
        ws_row: torch.Tensor,
    ) -> torch.Tensor:
        """Dispatch directly to `sm121_ops.try_linear_w8a16_ptpc_bf16` on SM121 CUDA."""
        if self._custom_ptpc_linear_fn is not None:
            out = self._custom_ptpc_linear_fn(x_2d, w_row_fp8, ws_row)
            if out is not None:
                return out
        if try_linear_w8a16_ptpc_bf16 is not None and x_2d.is_cuda:
            out = try_linear_w8a16_ptpc_bf16(x_2d, w_row_fp8, ws_row)
            if out is not None:
                return out
        return fallback_ptpc_fp8_linear_bf16(x_2d, w_row_fp8, ws_row)

    @classmethod
    def from_sidecar_dict(
        cls,
        tensors: dict[str, torch.Tensor],
        *,
        device: str | torch.device = "cuda",
        env_mode: str | None = None,
        num_active_layers: int = ACI_DEFAULT_ACTIVE_LAYERS,
        block_size: int = DFLY_BLOCK_SIZE,
        num_pred_slots: int = DFLY_NUM_PRED_SLOTS,
        max_static_rows: int = ACI_DEFAULT_STATIC_MAX_ROWS,
        ptpc_linear_fn: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None
        ]
        | None = None,
        use_triton: bool = True,
    ) -> DFly21ACIRuntime | None:
        mode = resolve_aci_mode(env_mode)
        if mode == "0":
            return None

        canon: dict[str, torch.Tensor] = {}
        for raw_k, val in tensors.items():
            nk = normalize_aci_sidecar_key(raw_k)
            if nk is not None:
                canon[nk] = val

        expected_keys = get_expected_aci_sidecar_keys(num_active_layers)
        present = [k for k in expected_keys if k in canon]
        if not present:
            if mode == "1":
                raise RuntimeError(
                    "SPARK_HY41_DFLY_ACI=1 set, but no ACI sidecar tensors were found."
                )
            return None
        if len(present) != len(expected_keys):
            missing = sorted(set(expected_keys) - set(present))
            raise RuntimeError(
                f"Incomplete DFly2.1-ACI sidecar ({len(present)}/{len(expected_keys)} keys); "
                f"missing: {missing}"
            )

        g_q = canon["model.dfly_layers.aci_shared.G_q.weight"]
        g_p = canon["model.dfly_layers.aci_shared.G_p.weight"]
        g_b = canon["model.dfly_layers.aci_shared.G_bias"]
        mat_a = canon["model.dfly_layers.aci_shared.A.weight"]
        r0 = canon["model.dfly_layers.layers.0.adj_inject.R_proj.weight"]

        if g_q.ndim != 2 or r0.ndim != 2 or g_b.ndim != 1:
            raise ValueError("Invalid ACI tensor ranks in sidecar.")
        a_dim, r_dim = int(g_q.shape[0]), int(g_q.shape[1])
        r0_out, h_dim = int(r0.shape[0]), int(r0.shape[1])
        if (
            r0_out != r_dim
            or tuple(g_p.shape) != (a_dim, r_dim)
            or tuple(mat_a.shape) != (a_dim, r_dim)
            or tuple(g_b.shape) != (a_dim,)
        ):
            raise ValueError(
                f"Mismatched shared ACI tensor shapes: G_q={tuple(g_q.shape)}, "
                f"G_p={tuple(g_p.shape)}, G_bias={tuple(g_b.shape)}, A={tuple(mat_a.shape)}, "
                f"R0={tuple(r0.shape)}"
            )

        dev = torch.device(device)
        runtime = cls(
            hidden_size=h_dim,
            r=r_dim,
            a=a_dim,
            num_active_layers=num_active_layers,
            block_size=block_size,
            num_pred_slots=num_pred_slots,
            max_static_rows=max_static_rows,
            ptpc_linear_fn=ptpc_linear_fn,
            use_triton=use_triton,
        ).to(dev)
        runtime._allocate_static_scratch(max_static_rows, dev)

        gqa_cat = torch.cat(
            [g_q.to(dev), g_p.to(dev), mat_a.to(dev)],
            dim=0,
        )
        gqa_fp8, gqa_sc = quantize_weight_ptpc_fp8(gqa_cat)
        runtime.gqa_w_fp8.copy_(gqa_fp8)
        runtime.gqa_scale.copy_(gqa_sc)
        runtime.g_bias.copy_(g_b.to(device=dev, dtype=torch.bfloat16))

        for l_idx in range(num_active_layers):
            r_w = canon[
                f"model.dfly_layers.layers.{l_idx}.adj_inject.R_proj.weight"
            ].to(dev)
            w_w = canon[
                f"model.dfly_layers.layers.{l_idx}.adj_inject.W_write.weight"
            ].to(dev)
            if tuple(r_w.shape) != (r_dim, h_dim) or tuple(w_w.shape) != (
                h_dim,
                a_dim,
            ):
                raise ValueError(
                    f"Mismatched layer {l_idx} ACI shapes: R_proj={tuple(r_w.shape)}, "
                    f"W_write={tuple(w_w.shape)}"
                )
            r_fp8, r_sc = quantize_weight_ptpc_fp8(r_w)
            w_fp8, w_sc = quantize_weight_ptpc_fp8(w_w)
            getattr(runtime, f"r_w_fp8_{l_idx}").copy_(r_fp8)
            getattr(runtime, f"r_scale_{l_idx}").copy_(r_sc)
            getattr(runtime, f"w_w_fp8_{l_idx}").copy_(w_fp8)
            getattr(runtime, f"w_scale_{l_idx}").copy_(w_sc)
        return runtime

    @torch.no_grad()
    def apply_inplace(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> None:
        """Apply inter-layer adjacent causal injection in-place onto `hidden` (zero `.clone()`).

        Post-layer full state is `u_l = hidden + residual` (when `residual is not None`, else
        `hidden`). Updates `hidden` in-place on active receiver slots `1 .. num_pred_slots - 1`
        only where `raw_delta != 0.0`, preserving IEEE-754 `-0.0` (`0x8000`) bits everywhere
        `raw_delta == 0.0` and leaving `slot 0` (sender) and `slot >= num_pred_slots` (padding)
        completely untouched. Immediately returns as a zero-launch no-op if `M == 0` or
        `M % block_size != 0` (e.g., prefill, warmup, or non-block-aligned batches).
        """
        if layer_idx < 0 or layer_idx >= self.num_active_layers:
            return
        if not isinstance(hidden, torch.Tensor) or hidden.ndim < 2:
            return
        h_dim = int(hidden.shape[-1])
        if h_dim != self.hidden_size:
            return
        m_rows = int(hidden.numel() // h_dim)
        if m_rows <= 0 or (m_rows % self.block_size) != 0:
            return
        if residual is not None and residual.numel() != hidden.numel():
            return

        hidden_2d = hidden.view(m_rows, h_dim)
        res_2d = residual.view(m_rows, h_dim) if residual is not None else None
        (
            u_scratch,
            rms_scratch,
            znorm_scratch,
            msg_scratch,
            active_mask,
            safe_prev_idx,
        ) = self._get_scratch_views(m_rows, hidden_2d.device)

        r_w = getattr(self, f"r_w_fp8_{layer_idx}")
        r_sc = getattr(self, f"r_scale_{layer_idx}")
        w_w = getattr(self, f"w_w_fp8_{layer_idx}")
        w_sc = getattr(self, f"w_scale_{layer_idx}")

        if (
            self.use_triton
            and HAS_TRITON
            and hidden_2d.is_cuda
            and hidden_2d.dtype == torch.bfloat16
            and hidden_2d.stride(1) == 1
            and (res_2d is None or (res_2d.dtype == torch.bfloat16 and res_2d.stride(1) == 1))
        ):
            has_res = res_2d is not None
            u_2d = u_scratch if has_res else hidden_2d
            _dfly_aci_sum_rms_kernel[(m_rows,)](
                hidden_2d,
                res_2d if has_res else hidden_2d,
                u_scratch,
                rms_scratch,
                hidden_2d.stride(0),
                res_2d.stride(0) if has_res else hidden_2d.stride(0),
                u_scratch.stride(0),
                H=h_dim,
                BLOCK_H=1024,
                HAS_RESIDUAL=has_res,
                num_warps=4,
            )
            raw_z = self._ptpc_linear(u_2d, r_w, r_sc)
            block_r = max(16, int(triton.next_power_of_2(self.r)))
            _dfly_aci_l2norm_scale_kernel[(m_rows,)](
                raw_z,
                znorm_scratch,
                raw_z.stride(0),
                R_DIM=self.r,
                BLOCK_R=block_r,
                SQRT_R=self._sqrt_r,
                num_warps=4,
            )
            gqa = self._ptpc_linear(znorm_scratch, self.gqa_w_fp8, self.gqa_scale)
            block_a = max(16, int(triton.next_power_of_2(self.a)))
            _dfly_aci_fused_gate_msg_kernel[(m_rows,)](
                gqa,
                self.g_bias,
                msg_scratch,
                gqa.stride(0),
                msg_scratch.stride(0),
                A_DIM=self.a,
                BLOCK_A=block_a,
                BLOCK_SIZE=self.block_size,
                NUM_SLOTS=self.num_pred_slots,
                num_warps=4,
            )
            raw_delta = self._ptpc_linear(msg_scratch, w_w, w_sc)
            grid_write = (
                (m_rows // self.block_size) * self.active_slots_per_block,
                triton.cdiv(h_dim, 256),
            )
            _dfly_aci_inplace_rms_write_kernel[grid_write](
                hidden_2d,
                hidden_2d.view(torch.int16),
                rms_scratch,
                raw_delta,
                hidden_2d.stride(0),
                raw_delta.stride(0),
                H=h_dim,
                BLOCK_SIZE=self.block_size,
                ACTIVE_SLOTS=self.active_slots_per_block,
                BLOCK_H=256,
                num_warps=4,
            )
            return

        # CPU / non-Triton exact reference execution (zero `.clone()`, zero `torch.arange`)
        if res_2d is not None:
            u_f32 = hidden_2d.float() + res_2d.float()
            u_scratch.copy_(u_f32.to(dtype=hidden_2d.dtype))
            u_2d = u_scratch
            u_for_rms = u_scratch.float()
        else:
            u_2d = hidden_2d
            u_for_rms = hidden_2d.float()

        torch.sqrt(
            u_for_rms.pow(2).mean(dim=-1, keepdim=True) + 1e-6,
            out=rms_scratch,
        )
        raw_z = self._ptpc_linear(u_2d.to(torch.bfloat16) if u_2d.dtype != torch.bfloat16 else u_2d, r_w, r_sc)
        inv_norm = torch.rsqrt(raw_z.float().pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        znorm_scratch.copy_((raw_z.float() * (self._sqrt_r * inv_norm)).to(torch.bfloat16))

        gqa = self._ptpc_linear(znorm_scratch, self.gqa_w_fp8, self.gqa_scale)
        gq_all, gp_all, a_all = torch.split(gqa.float(), [self.a, self.a, self.a], dim=-1)
        gp_prev = gp_all.index_select(0, safe_prev_idx)
        a_prev = a_all.index_select(0, safe_prev_idx)
        gate = torch.sigmoid(gq_all + gp_prev + self.g_bias.float().unsqueeze(0))
        gated = torch.where(active_mask, gate * a_prev, torch.zeros_like(a_prev))
        msg_scratch.copy_(gated.to(torch.bfloat16))

        raw_delta = self._ptpc_linear(msg_scratch, w_w, w_sc)
        nonzero_delta = (raw_delta != 0) & active_mask
        updated = (hidden_2d.float() + rms_scratch * raw_delta.float()).to(hidden_2d.dtype)
        if hidden_2d.dtype == torch.bfloat16:
            h_i16 = hidden_2d.view(torch.int16)
            torch.where(nonzero_delta, updated.view(torch.int16), h_i16, out=h_i16)
        else:
            torch.where(nonzero_delta, updated, hidden_2d, out=hidden_2d)


def _infer_dfly_model_device(dfly_model: nn.Module) -> torch.device:
    for p in dfly_model.parameters():
        return p.device
    for b in dfly_model.buffers():
        return b.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_dfly_model_aci_onload(
    dfly_model: nn.Module,
    *,
    env_mode: str | None = None,
    sidecar_path: str | None = None,
    use_triton: bool = True,
) -> DFly21ACIRuntime | None:
    """Attach `aci_runtime` onto `HYV4DFlyModel` after override load & PTPC FP8 quantization.

    Supports both:
      1. Unified override `.safetensors` (`SPARK_HY41_DFLY_WEIGHTS_OVERRIDE`, where
         `_apply_dfly_weights_override` stashes recognized ACI tensors in `_pending_aci_tensors`), and
      2. Standalone ACI sidecar `.safetensors` (`SPARK_HY41_DFLY_ACI_SIDECAR`).

    When `SPARK_HY41_DFLY_ACI=0` (or `auto` with 0 ACI keys), sets `dfly_model.aci_runtime = None`
    with 0 bytes allocated and 0 runtime launches.
    """
    pending: dict[str, torch.Tensor] = dict(
        getattr(dfly_model, "_pending_aci_tensors", None) or {}
    )
    if hasattr(dfly_model, "_pending_aci_tensors"):
        delattr(dfly_model, "_pending_aci_tensors")

    mode = resolve_aci_mode(env_mode)
    if mode == "0":
        dfly_model.aci_runtime = None
        return None

    ext_path = (
        sidecar_path
        if sidecar_path is not None
        else (os.environ.get("SPARK_HY41_DFLY_ACI_SIDECAR") or "")
    ).strip()
    if ext_path:
        from safetensors import safe_open

        if not os.path.isfile(ext_path):
            raise FileNotFoundError(
                f"SPARK_HY41_DFLY_ACI_SIDECAR file not found: {ext_path!r}"
            )
        with safe_open(ext_path, framework="pt", device="cpu") as f:
            for rk in f.keys():
                nk = normalize_aci_sidecar_key(rk)
                if nk is not None:
                    pending[nk] = f.get_tensor(rk)

    layers = getattr(dfly_model, "layers", None)
    num_layers = len(layers) if layers is not None else (ACI_DEFAULT_ACTIVE_LAYERS + 1)
    num_active = max(1, num_layers - 1)

    if not pending:
        if mode == "1":
            raise RuntimeError(
                "SPARK_HY41_DFLY_ACI=1 set, but neither SPARK_HY41_DFLY_WEIGHTS_OVERRIDE "
                "nor SPARK_HY41_DFLY_ACI_SIDECAR supplied DFly2.1-ACI tensors."
            )
        dfly_model.aci_runtime = None
        return None

    dev = _infer_dfly_model_device(dfly_model)
    runtime = DFly21ACIRuntime.from_sidecar_dict(
        pending,
        device=dev,
        env_mode=mode,
        num_active_layers=num_active,
        use_triton=use_triton,
    )
    dfly_model.aci_runtime = runtime
    if runtime is not None:
        _logger.info(
            "HYV4 DFly2.1-ACI enabled across %d boundaries (r=%d, a=%d, %.2f MiB replicated PTPC FP8).",
            runtime.num_active_layers,
            runtime.r,
            runtime.a,
            runtime.ptpc_weight_bytes() / (1024.0 * 1024.0),
        )
    return runtime
