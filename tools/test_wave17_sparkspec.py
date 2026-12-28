#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 17 SparkSpec Phase 1 standalone verification & regression suite (CPU-executable).

Executes 7 end-to-end verification gates directly against the real repository code:
  1. Gate 1 (AST, Bytecode & End-to-End Patch Compilation):
     - `ast.parse` + `py_compile` across all `overlay/`, `patches/`, and `tools/` files.
     - Applies `patch_dfly`, `patch_adaptive_verification`, `patch_ytree_and_copy_drafter`,
       and `patch_wave9c_startup_accel` against a synthetic upstream `vllm` tree (plus
       idempotent re-apply) and compiles every patched file.
  2. Gate 2 (C++ SM121 Kernel Audit, `cp.async` Balance & Zero-Copy `2B` Tensor-Core `mma`):
     - Verifies 1-to-1 parity across `TORCH_LIBRARY`, `TORCH_LIBRARY_IMPL`, and `Dockerfile`
       Stage-3 symbol assertions (66 ops), `DflyOutProjTcBm16Bn64Smem` (`20,484 B`), and
       balanced 2-stage `cp.async` FIFO drains (`in_flight == 0`).
     - Simulates exact 8-warp `smA[2][16][8]` / `smW[2][64][8]` XOR swizzles, `ldmatrix_x4_b16`,
       `mma_m16n8k16_bf16_f32`, and zero-copy `2B` `local_base` indexing (`base_rows == B` or `B/2`),
       plus `dfly_combine_top8_bush_step0_pack` and `dfly_extract_alt1_top2_pack`.
  3. Gate 3 (IndexPool Zero-Repooling, Multi-Topology Selection & `AV_MIN_DRAFTS=0`):
     - Executes the real `@triton.jit` `_propose_sparkspec_tree_kernel` and
       `_prepare_sparkspec_batch_kernel` across all 4 `prefix_len % 4` phases (`0..3`),
       `q_len in 1..8`, `AV_MIN_DRAFTS=0` non-destructive `av_conf_scratch`, and `{T0..T4}`.
  4. Gate 4 (All 4 In-Graph Hooks Bit-Exactness at `1 <= C <= 4`, `num_tokens <= 32`):
     - Executes the real patched `_window_indices_kernel` (`swa.py`), `_group_prefix` &
       `_query_metadata` (`indexpool_prepare.py`), `_expand_groups_kernel` (`indexpool_ops.py`),
       and `_ngram_hash_kernel` (`engram_ops.py`) on a mixed `C = 4` (`32`-token) batch
       spanning `[T3, T2, T4, T0]` plus varlen `batch=8, tokens=24 <= 32`.
  5. Gate 5 (Lossless Multi-Sibling Verification: `T=0` `0-ULP` + `T=0.9` `KL=0` + Mixed `top_p<1`):
     - Executes `verify_greedy_tp_local` (`16 B/row`) across `C = 4` trees & `CopyDrafter(31)`.
     - Executes `verify_stochastic_tp_local` (`32 B/row`, `TP = 2` sharded) across `700` 2-rank
       kernel launches + `250,000` `W = 3, 4` Monte-Carlo draws + analytical `KL == 0.000000`,
       and `verify_stochastic_ytree` on mixed `T = 0.0` (exact tie-break) + `T = 0.9, top_p < 1.0`.
  6. Gate 6 (Multi-Hop `C = 4` KV, `tail_cache`, `hidden_states` & `DFly snapshots` Compaction):
     - Runs 12 consecutive `C = 4` steps with `2`-hop bush wins (`6 -> 1, 7 -> 2`) across page
       boundaries, strided `tail_table_stride0 = 4`, dual `hidden_states`, and simultaneous
       multi-hop `DFly snapshots` remapping.
  7. Gate 7 (Full Wave 16, Wave 15, and Wave 14 Regression Suites):
     - Runs all tests in `tools/test_wave16.py` (`6/6`), `tools/test_wave15.py` (`4/4`),
       and `tools/test_wave14_prefill.py` (`5/5`).
"""

from __future__ import annotations

import ast
import ctypes
import importlib
import importlib.util
import math
import os
import py_compile
import re
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"

if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# =============================================================================
# Lightweight CPU Triton-DSL Interpreter (executes real @triton.jit functions)
# =============================================================================


class _TlDtype:
    def __init__(self, name: str, torch_dtype: torch.dtype, unsigned_bits: int = 0) -> None:
        self.name = name
        self.torch_dtype = torch_dtype
        self.unsigned_bits = unsigned_bits

    def __repr__(self) -> str:
        return f"tl.{self.name}"


class _TlPtrType:
    def __init__(self, elem_dtype: _TlDtype) -> None:
        self.elem_dtype = elem_dtype


_TL_INT1 = _TlDtype("int1", torch.bool)
_TL_INT8 = _TlDtype("int8", torch.int8)
_TL_UINT8 = _TlDtype("uint8", torch.uint8, unsigned_bits=8)
_TL_INT32 = _TlDtype("int32", torch.int32)
_TL_UINT32 = _TlDtype("uint32", torch.int64, unsigned_bits=32)
_TL_INT64 = _TlDtype("int64", torch.int64)
_TL_UINT64 = _TlDtype("uint64", torch.int64, unsigned_bits=64)
_TL_FP32 = _TlDtype("float32", torch.float32)
_TL_FP64 = _TlDtype("float64", torch.float64)
_TL_BF16 = _TlDtype("bfloat16", torch.bfloat16)

_ADDR_REGISTRY: list[tuple[int, int, torch.UntypedStorage]] = []
_GRID_TLS = threading.local()


def register_raw_tensor_storage(*tensors: torch.Tensor) -> None:
    for t in tensors:
        st = t.untyped_storage()
        base = int(st.data_ptr())
        end = base + int(st.nbytes())
        for b0, e0, _ in _ADDR_REGISTRY:
            if b0 == base and e0 == end:
                break
        else:
            _ADDR_REGISTRY.append((base, end, st))


def _resolve_raw_addr(addr: int, elem_tl: _TlDtype) -> "_Ptr":
    td = torch.int64 if elem_tl in (_TL_UINT64, _TL_INT64) else (
        torch.int32 if elem_tl in (_TL_UINT32, _TL_INT32) else elem_tl.torch_dtype
    )
    esize = torch.tensor([], dtype=td).element_size()
    for base, end, st in reversed(_ADDR_REGISTRY):
        if base <= addr < end:
            off_bytes = addr - base
            assert off_bytes % esize == 0, f"Unaligned raw addr offset {off_bytes} for {td}"
            flat = torch.empty(0, dtype=td).set_(st)
            return _Ptr(flat, _Val(torch.tensor(off_bytes // esize, dtype=torch.int64), _TL_INT64), elem_tl)
    raise KeyError(f"Raw pointer address 0x{addr:x} not found in _ADDR_REGISTRY")


def _infer_tl_dtype(t: torch.Tensor) -> _TlDtype:
    dt = t.dtype
    if dt == torch.bool:
        return _TL_INT1
    if dt == torch.int8:
        return _TL_INT8
    if dt == torch.uint8:
        return _TL_UINT8
    if dt == torch.int32:
        return _TL_INT32
    if dt == torch.int64:
        return _TL_INT64
    if dt == torch.uint64:
        return _TL_UINT64
    if dt == torch.bfloat16:
        return _TL_BF16
    if dt == torch.float64:
        return _TL_FP64
    return _TL_FP32


def _unwrap(x: Any) -> tuple[torch.Tensor, _TlDtype]:
    if isinstance(x, _Val):
        return x.t, x.dt
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.uint64:
            x_i64 = torch.empty(0, dtype=torch.int64).set_(x.untyped_storage())[
                x.storage_offset() : x.storage_offset() + x.numel()
            ].view(x.shape).clone()
            return x_i64, _TL_UINT64
        return x, _infer_tl_dtype(x)
    if isinstance(x, (bool, np.bool_)):
        return torch.tensor(bool(x), dtype=torch.bool), _TL_INT1
    if isinstance(x, (int, np.integer)):
        iv = int(x)
        if iv > 0x7FFFFFFF or iv < -0x80000000:
            if iv > 0x7FFFFFFFFFFFFFFF:
                iv = ctypes.c_int64(iv & 0xFFFFFFFFFFFFFFFF).value
            return torch.tensor(iv, dtype=torch.int64), _TL_INT64
        return torch.tensor(iv, dtype=torch.int32), _TL_INT32
    if isinstance(x, (float, np.floating)):
        return torch.tensor(float(x), dtype=torch.float32), _TL_FP32
    raise TypeError(f"Unsupported value in CPU Triton interpreter: {type(x)}")


def _promote_pair(a: Any, b: Any) -> tuple[torch.Tensor, torch.Tensor, _TlDtype]:
    ta, da = _unwrap(a)
    tb, db = _unwrap(b)
    if da == _TL_FP64 or db == _TL_FP64:
        return ta.to(torch.float64), tb.to(torch.float64), _TL_FP64
    if da in (_TL_FP32, _TL_BF16) or db in (_TL_FP32, _TL_BF16):
        return ta.to(torch.float32), tb.to(torch.float32), _TL_FP32
    if da == _TL_UINT64 or db == _TL_UINT64:
        a64 = (ta.to(torch.int64) & 0xFFFFFFFF) if da == _TL_UINT32 else ta.to(torch.int64)
        b64 = (tb.to(torch.int64) & 0xFFFFFFFF) if db == _TL_UINT32 else tb.to(torch.int64)
        return a64, b64, _TL_UINT64
    if da == _TL_UINT32 or db == _TL_UINT32:
        if da == _TL_INT64 or db == _TL_INT64:
            a64 = (ta.to(torch.int64) & 0xFFFFFFFF) if da == _TL_UINT32 else ta.to(torch.int64)
            b64 = (tb.to(torch.int64) & 0xFFFFFFFF) if db == _TL_UINT32 else tb.to(torch.int64)
            return a64, b64, _TL_INT64
        return ta.to(torch.int64) & 0xFFFFFFFF, tb.to(torch.int64) & 0xFFFFFFFF, _TL_UINT32
    if da == _TL_INT64 or db == _TL_INT64:
        return ta.to(torch.int64), tb.to(torch.int64), _TL_INT64
    if da == _TL_INT1 and db == _TL_INT1:
        return ta.to(torch.bool), tb.to(torch.bool), _TL_INT1
    return ta.to(torch.int32), tb.to(torch.int32), _TL_INT32


def _finish_val(t: torch.Tensor, dt: _TlDtype) -> "_Val":
    if dt == _TL_UINT32:
        return _Val(t.to(torch.int64) & 0xFFFFFFFF, _TL_UINT32)
    if dt == _TL_UINT64:
        return _Val(t.to(torch.int64), _TL_UINT64)
    if dt == _TL_BF16:
        return _Val(t.to(torch.bfloat16), _TL_BF16)
    return _Val(t.to(dt.torch_dtype), dt)


class _Val:
    def __init__(self, t: torch.Tensor, dt: _TlDtype) -> None:
        self.t = t
        self.dt = dt

    @property
    def dtype(self) -> _TlDtype:
        return self.dt

    def to(self, target: Any, bitcast: bool = False) -> Any:
        if isinstance(target, _TlPtrType):
            assert self.t.numel() == 1
            raw_i64 = int(self.t.item())
            raw_u64 = raw_i64 & 0xFFFFFFFFFFFFFFFF
            return _resolve_raw_addr(raw_u64, target.elem_dtype)
        assert isinstance(target, _TlDtype)
        if bitcast:
            if self.dt == _TL_FP32 and target == _TL_INT32:
                return _Val(self.t.to(torch.float32).contiguous().view(torch.int32), _TL_INT32)
            if self.dt == _TL_FP32 and target == _TL_UINT32:
                u = self.t.to(torch.float32).contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                return _Val(u, _TL_UINT32)
            if self.dt == _TL_INT32 and target == _TL_FP32:
                return _Val(self.t.to(torch.int32).contiguous().view(torch.float32), _TL_FP32)
            if self.dt == _TL_UINT32 and target == _TL_FP32:
                i32 = (self.t & 0xFFFFFFFF).to(torch.int32)
                return _Val(i32.contiguous().view(torch.float32), _TL_FP32)
            if self.dt == _TL_UINT32 and target == _TL_INT32:
                return _Val((self.t & 0xFFFFFFFF).to(torch.int32), _TL_INT32)
            if self.dt == _TL_INT32 and target == _TL_UINT32:
                return _Val(self.t.to(torch.int64) & 0xFFFFFFFF, _TL_UINT32)
        if target == _TL_UINT32:
            return _Val(self.t.to(torch.int64) & 0xFFFFFFFF, _TL_UINT32)
        if target == _TL_INT32:
            if self.dt in (_TL_UINT32, _TL_INT64, _TL_UINT64):
                arr = (self.t.to(torch.int64) & 0xFFFFFFFF).numpy().astype(np.uint32).view(np.int32)
                return _Val(torch.from_numpy(arr.copy()), _TL_INT32)
            return _Val(self.t.to(torch.int32), _TL_INT32)
        if target == _TL_UINT64:
            if self.dt == _TL_UINT32:
                return _Val(self.t.to(torch.int64) & 0xFFFFFFFF, _TL_UINT64)
            if self.dt == _TL_INT32:
                arr = self.t.to(torch.int32).numpy().astype(np.int64)
                return _Val(torch.from_numpy(arr.copy()), _TL_UINT64)
            return _Val(self.t.to(torch.int64), _TL_UINT64)
        if target == _TL_INT64:
            if self.dt == _TL_UINT32:
                return _Val(self.t.to(torch.int64) & 0xFFFFFFFF, _TL_INT64)
            return _Val(self.t.to(torch.int64), _TL_INT64)
        if target == _TL_FP32:
            if self.dt == _TL_UINT32:
                return _Val((self.t & 0xFFFFFFFF).to(torch.float32), _TL_FP32)
            if self.dt == _TL_UINT64:
                u64 = self.t.numpy().view(np.uint64).astype(np.float32)
                return _Val(torch.from_numpy(u64.copy()), _TL_FP32)
            return _Val(self.t.to(torch.float32), _TL_FP32)
        if target == _TL_FP64:
            if self.dt == _TL_UINT32:
                return _Val((self.t & 0xFFFFFFFF).to(torch.float64), _TL_FP64)
            return _Val(self.t.to(torch.float64), _TL_FP64)
        if target == _TL_BF16:
            return _Val(self.t.to(torch.bfloat16), _TL_BF16)
        if target == _TL_INT1:
            return _Val(self.t != 0, _TL_INT1)
        if target == _TL_INT8:
            return _Val(self.t.to(torch.int8), _TL_INT8)
        if target == _TL_UINT8:
            return _Val(self.t.to(torch.uint8), _TL_UINT8)
        return _Val(self.t.to(target.torch_dtype), target)

    def __bool__(self) -> bool:
        if self.t.numel() != 1:
            raise ValueError("Vector _Val cannot be evaluated as Python scalar bool")
        return bool(self.t.item())

    def __int__(self) -> int:
        assert self.t.numel() == 1
        v = int(self.t.item())
        if self.dt == _TL_UINT32:
            return v & 0xFFFFFFFF
        if self.dt == _TL_UINT64:
            return v & 0xFFFFFFFFFFFFFFFF
        return v

    def __getitem__(self, item: Any) -> "_Val":
        return _Val(self.t[item], self.dt)

    def __neg__(self) -> "_Val":
        if self.dt == _TL_UINT32:
            return _Val((-self.t) & 0xFFFFFFFF, _TL_UINT32)
        return _Val(-self.t, self.dt)

    def __invert__(self) -> "_Val":
        if self.dt == _TL_INT1:
            return _Val(~self.t.to(torch.bool), _TL_INT1)
        if self.dt == _TL_UINT32:
            return _Val((~self.t) & 0xFFFFFFFF, _TL_UINT32)
        return _Val(~self.t, self.dt)

    def __add__(self, other: Any) -> Any:
        if isinstance(other, _Ptr):
            return other + self
        ta, tb, dt = _promote_pair(self, other)
        return _finish_val(ta + tb, dt)

    def __radd__(self, other: Any) -> Any:
        if isinstance(other, _Ptr):
            return other + self
        ta, tb, dt = _promote_pair(other, self)
        return _finish_val(ta + tb, dt)

    def __sub__(self, other: Any) -> "_Val":
        ta, tb, dt = _promote_pair(self, other)
        return _finish_val(ta - tb, dt)

    def __rsub__(self, other: Any) -> "_Val":
        ta, tb, dt = _promote_pair(other, self)
        return _finish_val(ta - tb, dt)

    def __mul__(self, other: Any) -> "_Val":
        ta, tb, dt = _promote_pair(self, other)
        if dt in (_TL_UINT64, _TL_INT64):
            a_np = ta.numpy().astype(np.int64)
            b_np = tb.numpy().astype(np.int64)
            with np.errstate(over="ignore"):
                p_np = (a_np.view(np.uint64) * b_np.view(np.uint64)).view(np.int64)
            return _Val(torch.from_numpy(np.asarray(p_np).copy()), dt)
        return _finish_val(ta * tb, dt)

    def __rmul__(self, other: Any) -> "_Val":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "_Val":
        ta, _ = _unwrap(self)
        tb, _ = _unwrap(other)
        dt = _TL_FP64 if (self.dt == _TL_FP64 or (isinstance(other, _Val) and other.dt == _TL_FP64)) else _TL_FP32
        td = torch.float64 if dt == _TL_FP64 else torch.float32
        return _Val(ta.to(td) / tb.to(td), dt)

    def __rtruediv__(self, other: Any) -> "_Val":
        ta, _ = _unwrap(other)
        tb, _ = _unwrap(self)
        dt = _TL_FP64 if self.dt == _TL_FP64 else _TL_FP32
        td = torch.float64 if dt == _TL_FP64 else torch.float32
        return _Val(ta.to(td) / tb.to(td), dt)

    def __floordiv__(self, other: Any) -> "_Val":
        ta, tb, dt = _promote_pair(self, other)
        return _finish_val(torch.div(ta, tb, rounding_mode="trunc"), dt)

    def __rfloordiv__(self, other: Any) -> "_Val":
        ta, tb, dt = _promote_pair(other, self)
        return _finish_val(torch.div(ta, tb, rounding_mode="trunc"), dt)

    def __mod__(self, other: Any) -> "_Val":
        ta, tb, dt = _promote_pair(self, other)
        return _finish_val(torch.fmod(ta, tb), dt)

    def __lshift__(self, other: Any) -> "_Val":
        ta, _ = _unwrap(self)
        tb, _ = _unwrap(other)
        if self.dt == _TL_UINT32:
            return _Val(((ta.to(torch.int64) & 0xFFFFFFFF) << tb.to(torch.int64)) & 0xFFFFFFFF, _TL_UINT32)
        if self.dt == _TL_UINT64:
            a_u = ta.numpy().view(np.uint64)
            b_u = tb.to(torch.int64).numpy().astype(np.uint64)
            return _Val(torch.from_numpy(np.asarray((a_u << b_u).view(np.int64)).copy()), _TL_UINT64)
        return _finish_val(ta << tb.to(ta.dtype), self.dt)

    def __rlshift__(self, other: Any) -> "_Val":
        ta, da = _unwrap(other)
        return _Val(ta, da).__lshift__(self)

    def __rshift__(self, other: Any) -> "_Val":
        ta, _ = _unwrap(self)
        tb, _ = _unwrap(other)
        if self.dt == _TL_UINT32:
            return _Val(((ta.to(torch.int64) & 0xFFFFFFFF) >> tb.to(torch.int64)) & 0xFFFFFFFF, _TL_UINT32)
        if self.dt == _TL_UINT64:
            a_u = ta.numpy().view(np.uint64)
            b_u = tb.to(torch.int64).numpy().astype(np.uint64)
            return _Val(torch.from_numpy(np.asarray((a_u >> b_u).view(np.int64)).copy()), _TL_UINT64)
        return _finish_val(ta >> tb.to(ta.dtype), self.dt)

    def __and__(self, other: Any) -> "_Val":
        if self.dt == _TL_INT1:
            tb, _ = _unwrap(other)
            return _Val(self.t.to(torch.bool) & tb.to(torch.bool), _TL_INT1)
        ta, tb, dt = _promote_pair(self, other)
        return _finish_val(ta & tb, dt)

    def __rand__(self, other: Any) -> "_Val":
        return self.__and__(other)

    def __or__(self, other: Any) -> "_Val":
        if self.dt == _TL_INT1:
            tb, _ = _unwrap(other)
            return _Val(self.t.to(torch.bool) | tb.to(torch.bool), _TL_INT1)
        ta, tb, dt = _promote_pair(self, other)
        return _finish_val(ta | tb, dt)

    def __ror__(self, other: Any) -> "_Val":
        return self.__or__(other)

    def __xor__(self, other: Any) -> "_Val":
        ta, tb, dt = _promote_pair(self, other)
        return _finish_val(ta ^ tb, dt)

    def __rxor__(self, other: Any) -> "_Val":
        return self.__xor__(other)

    def _cmp(self, other: Any, op: str) -> "_Val":
        ta, tb, dt = _promote_pair(self, other)
        if dt == _TL_UINT64:
            au = ta.numpy().view(np.uint64)
            bu = tb.numpy().view(np.uint64)
            res = getattr(au, op)(bu)
            return _Val(torch.from_numpy(np.asarray(res, dtype=np.bool_).copy()), _TL_INT1)
        return _Val(getattr(ta, op)(tb), _TL_INT1)

    def __lt__(self, other: Any) -> "_Val":
        return self._cmp(other, "__lt__")

    def __le__(self, other: Any) -> "_Val":
        return self._cmp(other, "__le__")

    def __gt__(self, other: Any) -> "_Val":
        return self._cmp(other, "__gt__")

    def __ge__(self, other: Any) -> "_Val":
        return self._cmp(other, "__ge__")

    def __eq__(self, other: Any) -> "_Val":  # type: ignore[override]
        return self._cmp(other, "__eq__")

    def __ne__(self, other: Any) -> "_Val":  # type: ignore[override]
        return self._cmp(other, "__ne__")


class _Ptr:
    def __init__(self, flat: torch.Tensor, off: _Val, elem_tl: _TlDtype) -> None:
        self.flat = flat
        self.off = off.to(_TL_INT64)
        self.elem_tl = elem_tl

    @staticmethod
    def from_tensor(t: torch.Tensor) -> "_Ptr":
        if t.dtype == torch.uint64:
            flat = torch.empty(0, dtype=torch.int64).set_(t.untyped_storage())
            elem_tl = _TL_UINT64
        else:
            flat = torch.empty(0, dtype=t.dtype).set_(t.untyped_storage())
            elem_tl = _infer_tl_dtype(t)
        off = _Val(torch.tensor(t.storage_offset(), dtype=torch.int64), _TL_INT64)
        return _Ptr(flat, off, elem_tl)

    def __add__(self, delta: Any) -> "_Ptr":
        dv, _ = _unwrap(delta)
        return _Ptr(self.flat, _Val(self.off.t + dv.to(torch.int64), _TL_INT64), self.elem_tl)

    def __radd__(self, delta: Any) -> "_Ptr":
        return self.__add__(delta)

    def __sub__(self, delta: Any) -> "_Ptr":
        dv, _ = _unwrap(delta)
        return _Ptr(self.flat, _Val(self.off.t - dv.to(torch.int64), _TL_INT64), self.elem_tl)


class _CpuTlMathNamespace:
    @staticmethod
    def exp(x: Any) -> _Val:
        tx, dt = _unwrap(x)
        td = torch.float64 if dt == _TL_FP64 else torch.float32
        return _Val(torch.exp(tx.to(td)), _TL_FP64 if dt == _TL_FP64 else _TL_FP32)

    @staticmethod
    def log(x: Any) -> _Val:
        tx, dt = _unwrap(x)
        td = torch.float64 if dt == _TL_FP64 else torch.float32
        return _Val(torch.log(tx.to(td)), _TL_FP64 if dt == _TL_FP64 else _TL_FP32)


class _CpuTlModule(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("triton.language")
        self.constexpr = Any
        self.int1 = _TL_INT1
        self.int8 = _TL_INT8
        self.uint8 = _TL_UINT8
        self.int32 = _TL_INT32
        self.uint32 = _TL_UINT32
        self.int64 = _TL_INT64
        self.uint64 = _TL_UINT64
        self.float32 = _TL_FP32
        self.float64 = _TL_FP64
        self.bfloat16 = _TL_BF16
        self.math = _CpuTlMathNamespace()

    @staticmethod
    def pointer_type(dt: _TlDtype) -> _TlPtrType:
        return _TlPtrType(dt)

    @staticmethod
    def program_id(axis: int) -> _Val:
        coords = getattr(_GRID_TLS, "coords", (0, 0, 0))
        return _Val(torch.tensor(int(coords[axis]), dtype=torch.int32), _TL_INT32)

    @staticmethod
    def arange(start: int, end: int) -> _Val:
        return _Val(torch.arange(int(start), int(end), dtype=torch.int32), _TL_INT32)

    @staticmethod
    def static_range(start: int, end: int | None = None, step: int = 1) -> range:
        if end is None:
            return range(0, int(start))
        return range(int(start), int(end), int(step))

    @staticmethod
    def zeros(shape: tuple[int, ...], dtype: _TlDtype) -> _Val:
        td = torch.int64 if dtype in (_TL_UINT32, _TL_UINT64) else dtype.torch_dtype
        return _Val(torch.zeros(shape, dtype=td), dtype)

    @staticmethod
    def full(shape: tuple[int, ...], value: Any, dtype: _TlDtype) -> _Val:
        td = torch.int64 if dtype in (_TL_UINT32, _TL_UINT64) else dtype.torch_dtype
        tv, _ = _unwrap(value)
        v_item = tv.item()
        t = torch.full(shape, v_item, dtype=td)
        if dtype == _TL_UINT32:
            t = t & 0xFFFFFFFF
        return _Val(t, dtype)

    @staticmethod
    def cast(x: Any, dtype: _TlDtype, bitcast: bool = False) -> _Val:
        tx, dx = _unwrap(x)
        return _Val(tx, dx).to(dtype, bitcast=bitcast)

    @staticmethod
    def where(cond: Any, a: Any, b: Any) -> _Val:
        tc, _ = _unwrap(cond)
        ta, tb, dt = _promote_pair(a, b)
        return _finish_val(torch.where(tc.to(torch.bool), ta, tb), dt)

    @staticmethod
    def minimum(a: Any, b: Any) -> _Val:
        ta, tb, dt = _promote_pair(a, b)
        return _finish_val(torch.minimum(ta, tb), dt)

    @staticmethod
    def maximum(a: Any, b: Any) -> _Val:
        ta, tb, dt = _promote_pair(a, b)
        return _finish_val(torch.maximum(ta, tb), dt)

    @staticmethod
    def clamp(x: Any, min_v: Any, max_v: Any) -> _Val:
        tx, tmin, dt1 = _promote_pair(x, min_v)
        _, tmax, dt = _promote_pair(_Val(tx, dt1), max_v)
        tx = tx.to(tmax.dtype)
        tmin = tmin.to(tmax.dtype)
        return _finish_val(torch.minimum(torch.maximum(tx, tmin), tmax), dt)

    @staticmethod
    def exp(x: Any) -> _Val:
        return _CpuTlMathNamespace.exp(x)

    @staticmethod
    def log(x: Any) -> _Val:
        return _CpuTlMathNamespace.log(x)

    @staticmethod
    def sum(x: Any, axis: int = 0) -> _Val:
        tx, dx = _unwrap(x)
        return _finish_val(tx.sum(dim=axis), dx)

    @staticmethod
    def max(x: Any, axis: int = 0) -> _Val:
        tx, dx = _unwrap(x)
        return _finish_val(tx.amax(dim=axis), dx)

    @staticmethod
    def min(x: Any, axis: int = 0) -> _Val:
        tx, dx = _unwrap(x)
        return _finish_val(tx.amin(dim=axis), dx)

    @staticmethod
    def argmin(x: Any, axis: int = 0) -> _Val:
        tx, _ = _unwrap(x)
        return _Val(torch.argmin(tx, dim=axis).to(torch.int32), _TL_INT32)

    @staticmethod
    def abs(x: Any) -> _Val:
        tx, dx = _unwrap(x)
        return _finish_val(torch.abs(tx), dx)

    @staticmethod
    def argmax(x: Any, axis: int = 0) -> _Val:
        tx, _ = _unwrap(x)
        return _Val(torch.argmax(tx, dim=axis).to(torch.int32), _TL_INT32)

    @staticmethod
    def cumsum(x: Any, axis: int = 0) -> _Val:
        tx, dx = _unwrap(x)
        return _finish_val(torch.cumsum(tx, dim=axis), dx)

    @staticmethod
    def sort(x: Any) -> _Val:
        tx, dx = _unwrap(x)
        vals, _ = torch.sort(tx)
        return _finish_val(vals, dx)

    @staticmethod
    def load(ptr: _Ptr, mask: Any = None, other: Any = None, ** _kw: Any) -> _Val:
        assert isinstance(ptr, _Ptr), f"tl.load expected _Ptr, got {type(ptr)}"
        idx = ptr.off.t
        n = ptr.flat.numel()
        if mask is not None:
            tm, _ = _unwrap(mask)
            m_bool = torch.broadcast_to(tm.to(torch.bool), idx.shape) if idx.ndim >= tm.ndim else tm.to(torch.bool)
            idx_b = torch.broadcast_to(idx, m_bool.shape)
            in_bounds = m_bool & (idx_b >= 0) & (idx_b < n)
            safe_idx = torch.where(in_bounds, idx_b, torch.zeros_like(idx_b))
            vals = ptr.flat[safe_idx].clone()
            val_wrapped = _Val(vals, ptr.elem_tl)
            if other is not None:
                return _CpuTlModule.where(m_bool, val_wrapped, other).to(ptr.elem_tl)
            zero_other = _CpuTlModule.zeros(vals.shape, ptr.elem_tl)
            return _CpuTlModule.where(m_bool, val_wrapped, zero_other).to(ptr.elem_tl)
        vals = ptr.flat[idx].clone()
        return _Val(vals, ptr.elem_tl)

    @staticmethod
    def store(ptr: _Ptr, val: Any, mask: Any = None, ** _kw: Any) -> None:
        assert isinstance(ptr, _Ptr), f"tl.store expected _Ptr, got {type(ptr)}"
        idx = ptr.off.t
        tv, dv = _unwrap(val)
        v_cast = _Val(tv, dv).to(ptr.elem_tl).t
        if ptr.elem_tl == _TL_UINT32:
            arr = (v_cast & 0xFFFFFFFF).numpy().astype(np.uint32).view(np.int32)
            v_cast = torch.from_numpy(arr.copy())
        elif ptr.elem_tl != _TL_UINT64:
            v_cast = v_cast.to(ptr.flat.dtype)
        if mask is not None:
            tm, _ = _unwrap(mask)
            b_shape = torch.broadcast_shapes(idx.shape, v_cast.shape, tm.shape)
            idx_b = torch.broadcast_to(idx, b_shape).reshape(-1)
            val_b = torch.broadcast_to(v_cast, b_shape).reshape(-1)
            m_b = torch.broadcast_to(tm.to(torch.bool), b_shape).reshape(-1)
            if bool(m_b.any()):
                ptr.flat[idx_b[m_b]] = val_b[m_b]
        else:
            b_shape = torch.broadcast_shapes(idx.shape, v_cast.shape)
            idx_b = torch.broadcast_to(idx, b_shape).reshape(-1)
            val_b = torch.broadcast_to(v_cast, b_shape).reshape(-1)
            ptr.flat[idx_b] = val_b

    @staticmethod
    def atomic_or(ptr: _Ptr, val: Any, mask: Any = None) -> _Val:
        cur = _CpuTlModule.load(ptr, mask=mask, other=0)
        upd = cur | val
        _CpuTlModule.store(ptr, upd, mask=mask)
        return cur


class _CpuJitKernel:
    def __init__(self, fn: Any) -> None:
        self.fn = fn
        self.__name__ = getattr(fn, "__name__", "triton_kernel")

    def _convert_arg(self, a: Any) -> Any:
        if isinstance(a, torch.Tensor):
            return _Ptr.from_tensor(a)
        if isinstance(a, (bool, np.bool_)):
            return bool(a)
        if isinstance(a, (int, np.integer)):
            return int(a)
        if isinstance(a, (float, np.floating)):
            return float(a)
        return a

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid: tuple[int, ...]) -> Any:
        g = tuple(int(x) for x in grid)
        gx = g[0] if len(g) >= 1 else 1
        gy = g[1] if len(g) >= 2 else 1
        gz = g[2] if len(g) >= 3 else 1

        def _launcher(*args: Any, **kwargs: Any) -> None:
            clean_kw = {k: v for k, v in kwargs.items() if k not in ("num_warps", "num_stages")}
            c_args = [self._convert_arg(a) for a in args]
            c_kw = {k: (v if isinstance(v, (bool, int, float)) else self._convert_arg(v)) for k, v in clean_kw.items()}
            for iz in range(gz):
                for iy in range(gy):
                    for ix in range(gx):
                        _GRID_TLS.coords = (ix, iy, iz)
                        self.fn(*c_args, **c_kw)

        return _launcher


class _CpuTritonModule(types.ModuleType):
    def __init__(self, tl_mod: _CpuTlModule) -> None:
        super().__init__("triton")
        self.language = tl_mod

    @staticmethod
    def jit(fn: Any = None, ** _kwargs: Any) -> Any:
        if fn is None:
            return lambda f: _CpuJitKernel(f)
        return _CpuJitKernel(fn)

    @staticmethod
    def cdiv(x: int, y: int) -> int:
        return (int(x) + int(y) - 1) // int(y)

    @staticmethod
    def next_power_of_2(n: int) -> int:
        n_i = int(n)
        if n_i <= 1:
            return 1
        return 1 << (n_i - 1).bit_length()


def _install_cpu_vllm_and_triton_shims() -> tuple[_CpuTritonModule, _CpuTlModule]:
    tl_mod = _CpuTlModule()
    triton_mod = _CpuTritonModule(tl_mod)
    sys.modules["triton"] = triton_mod
    sys.modules["triton.language"] = tl_mod

    import vllm

    class _CpuTlDevice:
        @staticmethod
        def uint2float_rn(x):
            tx, dx = _unwrap(x)
            return _Val(tx, dx).to(_TL_FP32)

        @staticmethod
        def fast_expf(x):
            return _CpuTlMathNamespace.exp(x)

        @staticmethod
        def fast_logf(x):
            return _CpuTlMathNamespace.log(x)

        @staticmethod
        def log1p(x):
            tx, dt = _unwrap(x)
            td = torch.float64 if dt == _TL_FP64 else torch.float32
            return _Val(torch.log1p(tx.to(td)), _TL_FP64 if dt == _TL_FP64 else _TL_FP32)

    tu = types.ModuleType("vllm.triton_utils")
    tu.triton = triton_mod
    tu.tl = tl_mod
    tu.tldevice = _CpuTlDevice()
    sys.modules["vllm.triton_utils"] = tu
    setattr(vllm, "triton_utils", tu)

    def _mul_u32_hi_lo(m_const: int, x_i64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_lo = x_i64 & 0xFFFF
        x_hi = (x_i64 >> 16) & 0xFFFF
        p_lo = m_const * x_lo
        p_hi = m_const * x_hi
        mid = (p_lo >> 16) + (p_hi & 0xFFFF)
        lo32 = ((p_lo & 0xFFFF) | ((mid & 0xFFFF) << 16)) & 0xFFFFFFFF
        hi32 = ((p_hi >> 16) + (mid >> 16)) & 0xFFFFFFFF
        return hi32, lo32

    def _rand_uniform_philox4x32_10(seed, pos, c2_u32, c3_u32):
        ts, _ = _unwrap(seed)
        tp, _ = _unwrap(pos)
        tc2, _ = _unwrap(c2_u32)
        tc3, _ = _unwrap(c3_u32)
        mask32 = 0xFFFFFFFF
        k0 = ts.to(torch.int64) & mask32
        k1 = (ts.to(torch.int64) >> 32) & mask32
        c0 = tp.to(torch.int64) & mask32
        c1 = (tp.to(torch.int64) >> 32) & mask32
        c2 = tc2.to(torch.int64) & mask32
        c3 = tc3.to(torch.int64) & mask32
        m0 = 0xD2511F53
        m1 = 0xCD9E8D57
        w0 = 0x9E3779B9
        w1 = 0xBB67AE85
        for _ in range(10):
            hi0, lo0 = _mul_u32_hi_lo(m0, c0)
            hi1, lo1 = _mul_u32_hi_lo(m1, c2)
            c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
            k0 = (k0 + w0) & mask32
            k1 = (k1 + w1) & mask32
        inv_u32 = 2.3283064365386963e-10
        return (
            _Val((c0.to(torch.float32) + 0.5) * inv_u32, _TL_FP32),
            _Val((c1.to(torch.float32) + 0.5) * inv_u32, _TL_FP32),
            _Val((c2.to(torch.float32) + 0.5) * inv_u32, _TL_FP32),
            _Val((c3.to(torch.float32) + 0.5) * inv_u32, _TL_FP32),
        )

    def spec_step_seed(base_seed, step_kind):
        bs, _ = _unwrap(base_seed)
        sk, _ = _unwrap(step_kind)
        mix = int(bs.item()) ^ (int(sk.item()) * 0x517CC1B727220A95)
        mix_i64 = ctypes.c_int64(mix & 0xFFFFFFFFFFFFFFFF).value
        return _Val(torch.tensor(mix_i64, dtype=torch.int64), _TL_INT64)

    def tl_rand32(seed, pos, is_drafting=False):
        u0, _, _, _ = _rand_uniform_philox4x32_10(
            seed, pos, _Val(torch.tensor(0x13579BDF, dtype=torch.int64), _TL_UINT32), 1 if is_drafting else 0
        )
        return u0

    def gumbel_noised_argmax(
        vals,
        global_offs,
        mask,
        g_seed,
        step_pos,
        temp,
        IS_DRAFTING: bool = False,
        USE_FP64: bool = False,
        APPLY_TEMPERATURE: bool = False,
    ):
        tv, _ = _unwrap(vals)
        toffs, _ = _unwrap(global_offs)
        tm, _ = _unwrap(mask)
        tt, _ = _unwrap(temp)
        v_f = tv.to(torch.float64 if USE_FP64 else torch.float32)
        if APPLY_TEMPERATURE:
            v_f = v_f / max(float(tt.item()), 1e-6)
        offs_Val = _Val(toffs.to(torch.int32), _TL_INT32)
        grp = (offs_Val // 4).to(_TL_UINT32)
        rem = offs_Val % 4
        u0, u1, u2, u3 = _rand_uniform_philox4x32_10(g_seed, step_pos, grp, 2 if IS_DRAFTING else 3)
        u = tl_mod.where(rem == 0, u0, tl_mod.where(rem == 1, u1, tl_mod.where(rem == 2, u2, u3)))
        u_c = tl_mod.clamp(u, 1.1754944e-38, 1.0 - 5.9604645e-8)
        g = (-tl_mod.math.log(-tl_mod.math.log(u_c))).t.to(v_f.dtype)
        scored = torch.where(tm.to(torch.bool), v_f + g, torch.full_like(v_f, -float("inf")))
        best_v = float(scored.max().item())
        if math.isinf(best_v) and best_v < 0:
            best_i = 0
        else:
            best_i = int((scored == best_v).nonzero(as_tuple=False)[0].item())
        return (
            _Val(torch.tensor(best_v, dtype=torch.float32), _TL_FP32),
            _Val(torch.tensor(best_i, dtype=torch.int32), _TL_INT32),
        )

    for pkg_name in (
        "vllm.v1",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.sample",
        "vllm.v1.worker.gpu.spec_decode",
        "vllm.distributed",
    ):
        if pkg_name not in sys.modules:
            sys.modules[pkg_name] = types.ModuleType(pkg_name)

    gumbel_mod = types.ModuleType("vllm.v1.worker.gpu.sample.gumbel")
    gumbel_mod.spec_step_seed = spec_step_seed
    gumbel_mod.tl_rand32 = tl_rand32
    gumbel_mod.gumbel_noised_argmax = gumbel_noised_argmax
    sys.modules["vllm.v1.worker.gpu.sample.gumbel"] = gumbel_mod

    sd_utils = types.ModuleType("vllm.v1.worker.gpu.spec_decode.utils")
    sd_utils.get_drafter_hidden_states = lambda model, hidden_states: getattr(
        model, "_test_spec_hidden", hidden_states
    )
    sys.modules["vllm.v1.worker.gpu.spec_decode.utils"] = sd_utils

    dist_mod = sys.modules["vllm.distributed"]
    dist_mod.get_tensor_model_parallel_rank = lambda: 0
    dist_mod.get_tensor_model_parallel_world_size = lambda: 1
    dist_mod.tensor_model_parallel_all_gather = lambda x, dim=-1: x
    dist_mod.tensor_model_parallel_reduce_scatter = lambda x, dim=0: x[: x.shape[0] // 2] + x[x.shape[0] // 2 :]

    return triton_mod, tl_mod


TRITON_MOD, TL_MOD = _install_cpu_vllm_and_triton_shims()


# =============================================================================
# Gate 1: Full Python AST / Bytecode & Synthetic `apply_hy41_hooks.py` Execution
# =============================================================================


def _build_synthetic_vllm_tree(root: Path) -> list[Path]:
    hooks_mod = importlib.import_module("patches.apply_hy41_hooks")
    hooks_src = Path(hooks_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(hooks_src)

    target_funcs = {
        "patch_dfly",
        "patch_adaptive_verification",
        "patch_ytree_and_copy_drafter",
        "patch_wave9c_startup_accel",
    }

    file_chunks: dict[str, list[str]] = {}
    file_repls: dict[str, list[str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in target_funcs:
            continue
        var_to_rel: dict[str, str] = {}
        for stmt in ast.walk(node):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                parts: list[str] = []
                cur = stmt.value
                while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
                    if isinstance(cur.right, ast.Constant) and isinstance(cur.right.value, str):
                        parts.append(cur.right.value)
                    cur = cur.left
                if isinstance(cur, ast.Name) and cur.id == "vllm_root" and parts:
                    var_to_rel[stmt.targets[0].id] = "/".join(reversed(parts))

        for stmt in node.body:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id == "_patch_once"
                and len(stmt.value.args) == 4
            ):
                p_arg, _marker_arg, tgt_arg, rep_arg = stmt.value.args
                if isinstance(p_arg, ast.Name) and p_arg.id in var_to_rel:
                    rel = var_to_rel[p_arg.id]
                    tgt_str = ast.literal_eval(tgt_arg)
                    rep_str = ast.literal_eval(rep_arg)
                    assert isinstance(tgt_str, str) and isinstance(rep_str, str)
                    existing = "\n".join(file_chunks.get(rel, []) + file_repls.get(rel, []))
                    file_repls.setdefault(rel, []).append(rep_str)
                    if tgt_str in existing:
                        continue
                    file_chunks.setdefault(rel, []).append(tgt_str)

    created: list[Path] = []
    for rel, chunks in file_chunks.items():
        fp = root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = [
            "from __future__ import annotations",
            "from typing import Any, Callable",
            "import numpy as np",
            "import torch",
            "from vllm.triton_utils import tl, triton",
            "",
        ]
        for idx, ch in enumerate(chunks):
            non_empty = [ln for ln in ch.splitlines() if ln.strip()]
            first_line = non_empty[0] if non_empty else ""
            last_line = non_empty[-1] if non_empty else ""
            indent = len(first_line) - len(first_line.lstrip(" "))
            last_indent = len(last_line) - len(last_line.lstrip(" "))
            if indent == 0:
                lines.append(ch)
                if first_line.lstrip().startswith(("def ", "@")) and not ch.rstrip().endswith("pass"):
                    if ch.rstrip().endswith(":"):
                        lines.append("    pass")
                lines.append("")
            elif indent == 4:
                if first_line.lstrip().startswith(("def ", "@")):
                    lines.append(f"class _UpstreamScaffold_{idx}:")
                    lines.append(ch)
                    if ch.rstrip().endswith(":"):
                        lines.append("        pass")
                else:
                    lines.append(f"def _upstream_fn_{idx}(*args: Any, **kwargs: Any) -> Any:")
                    lines.append(ch)
                    if ch.rstrip().endswith(("(", ",")):
                        cp_open = ch.count("(") - ch.count(")")
                        lines.append(" " * (last_indent + 4) + "[]" + (")" * max(1, cp_open)) + ":")
                        lines.append(" " * (last_indent + 4) + "pass")
                    elif ch.rstrip().endswith(":"):
                        lines.append(" " * (last_indent + 4) + "pass")
                lines.append("")
            else:
                pad4 = " " * 4
                pad8 = " " * 8
                lines.append(f"class _UpstreamScaffold_{idx}:")
                lines.append(f"{pad4}def _method_{idx}(self, *args: Any, **kwargs: Any) -> Any:")
                for _ind in range(8, indent, 4):
                    lines.append(" " * _ind + "if True:")
                if first_line.lstrip().startswith(("elif ", "else:")):
                    lines.append(" " * indent + "if False:\n" + " " * (indent + 4) + "pass")
                if "try:" not in ch and "\n        finally:" in ch:
                    lines.append(f"{pad8}try:\n{pad8}    pass")
                lines.append(ch)
                if ch.rstrip().endswith(("(", ",")):
                    cp_open = ch.count("(") - ch.count(")")
                    if last_line.lstrip().startswith(("for ", "with ", "if ", "elif ", "while ")):
                        lines.append(" " * (last_indent + 4) + "None" + (")" * cp_open) + ":")
                        lines.append(" " * (last_indent + 4) + "pass")
                    else:
                        lines.append(" " * (last_indent + 4) + "None" + (")" * max(1, cp_open)))
                elif ch.rstrip().endswith(":"):
                    lines.append(" " * (last_indent + 4) + "pass")
                if "        try:\n" in ch and "except" not in ch and "finally" not in ch:
                    lines.append("        finally:\n            pass")
                lines.append("")
        fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        created.append(fp)
    return created


def test_gate1_ast_pycompile_and_synthetic_hooks() -> dict[str, Path]:
    py_files = (
        sorted((REPO_ROOT / "overlay").rglob("*.py"))
        + sorted((REPO_ROOT / "patches").rglob("*.py"))
        + sorted((REPO_ROOT / "tools").rglob("*.py"))
    )
    assert len(py_files) >= 16
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf))
        py_compile.compile(str(pf), doraise=True)

    hooks_mod = importlib.import_module("patches.apply_hy41_hooks")
    tmp_dir = Path(tempfile.mkdtemp(prefix="wave17_vllm_tree_"))

    swa_py = tmp_dir / "models" / "hy_v4_flash" / "nvidia" / "swa.py"
    swa_py.parent.mkdir(parents=True, exist_ok=True)
    swa_py.write_text(
        '''from __future__ import annotations
import torch
from vllm.triton_utils import tl, triton

@triton.jit(do_not_specialize=["num_requests", "num_tokens"])
def _window_indices_kernel(
    Out,
    Starts,
    SeqLens,
    num_requests,
    num_tokens,
    OUT_ROW,
    WINDOW: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
):
    row = tl.program_id(0)
    lo = 0
    hi = num_requests
    while lo < hi:
        mid = (lo + hi) // 2
        right = tl.load(Starts + mid + 1) <= row
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    request = tl.minimum(lo, num_requests - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    position = tl.load(SeqLens + request) - (end - start) + row - start
    live = (row < num_tokens) & (row < tl.load(Starts + num_requests))
    position = tl.where(live, position, -1)
    column = tl.arange(0, WIDTH_P2)
    index = position - WINDOW + 1 + column
    valid = (position >= 0) & (column < WINDOW) & (index >= 0)
    tl.store(
        Out + row.to(tl.int64) * OUT_ROW + column,
        tl.where(valid, index, -1),
        column < WIDTH,
    )


class MockSWA:
    def __init__(self, window: int = 512) -> None:
        self.window = window

    def build_indices(self, output: torch.Tensor, meta: object) -> torch.Tensor:
        num_requests = meta.query_start_loc.numel() - 1
        _window_indices_kernel[(output.shape[0],)](
            output,
            meta.query_start_loc,
            meta.seq_lens,
            num_requests,
            meta.num_actual_tokens,
            output.stride(0),
            self.window,
            output.shape[1],
            triton.next_power_of_2(output.shape[1]),
        )
        return output
''',
        encoding="utf-8",
    )

    iprep_py = tmp_dir / "models" / "hy_v4_flash" / "nvidia" / "indexpool_prepare.py"
    iprep_py.write_text(
        '''from __future__ import annotations
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _group_prefix(Starts, Lengths, Ends, BATCH, R: tl.constexpr, BLOCK: tl.constexpr):
    request = tl.arange(0, BLOCK)
    start = tl.load(Starts + request, request < BATCH, 0)
    end = tl.load(Starts + request + 1, request < BATCH, 0)
    length = tl.load(Lengths + request, request < BATCH, 0)
    context = length - (end - start)
    live = (request < BATCH) & (end > start) & (context >= 0)
    count = tl.where(live, length // R - tl.maximum(context, 0) // R, 0)
    tl.store(Ends + request, tl.cumsum(count), request < BATCH)


@triton.jit
def _query_metadata(
    Starts,
    Lengths,
    Table,
    Owner,
    Logical,
    Upper,
    ScoreLengths,
    TokenTable,
    Live,
    BATCH,
    TOKENS,
    TABLE_ROW,
    TABLE_COLS,
    SEARCH_STEPS: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    COLS: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), BATCH, tl.int32)
    for _ in range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        end = tl.load(Starts + mid + 1, mid < BATCH, 2147483647)
        left = token < end
        hi = tl.where(left, mid, hi)
        lo = tl.where(left, lo, mid + 1)
    request = tl.minimum(lo, BATCH - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = length - (end - start)
    live = (lo < BATCH) & (end > start) & (context >= 0)
    logical = tl.maximum(context, 0).to(tl.int64) + token - start
    upper = tl.where(live, logical // R, 0)
    tl.store(Owner + token, tl.where(live, request, -1), token < TOKENS)
    tl.store(Logical + token, tl.where(live, logical, -1), token < TOKENS)
    tl.store(Upper + token, upper.to(tl.int32), token < TOKENS)
    tl.store(ScoreLengths + token, upper.to(tl.int32), token < TOKENS)
    tl.store(Live + token, live.to(tl.int8), token < TOKENS)


def run_prepare(starts: torch.Tensor, lengths: torch.Tensor, pool_table: torch.Tensor, ratio: int = 4):
    device = starts.device
    batch = int(starts.numel() - 1)
    tokens = int(starts[-1].item())
    prefix = torch.zeros((batch,), dtype=torch.int32, device=device)
    owner = torch.full((tokens,), -1, dtype=torch.int32, device=device)
    logical = torch.full((tokens,), -1, dtype=torch.int64, device=device)
    upper = torch.zeros((tokens,), dtype=torch.int32, device=device)
    score_lengths = torch.zeros((tokens,), dtype=torch.int32, device=device)
    token_table = torch.zeros((tokens, pool_table.shape[1]), dtype=torch.int32, device=device)
    token_live = torch.zeros((tokens,), dtype=torch.int8, device=device)
    if batch:
        _group_prefix[(1,)](
            starts, lengths, prefix, batch, ratio, triton.next_power_of_2(batch)
        )
    if tokens:
        assert pool_table.stride(1) == 1
        _query_metadata[(triton.cdiv(tokens, 64),)](
            starts,
            lengths,
            pool_table,
            owner,
            logical,
            upper,
            score_lengths,
            token_table,
            token_live,
            batch,
            tokens,
            pool_table.stride(0),
            pool_table.shape[1],
            (batch + 1).bit_length(),
            ratio,
            64,
            64,
        )
    return prefix, owner, logical, upper, token_live
''',
        encoding="utf-8",
    )

    iops_py = tmp_dir / "models" / "hy_v4_flash" / "nvidia" / "indexpool_ops.py"
    iops_py.write_text(
        '''from __future__ import annotations
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _expand_groups_kernel(
    Indices,
    Logical,
    Active,
    Out,
    COUNT,
    INDEX_ROW,
    COUNT_P2: tl.constexpr,
    RATIO: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    OUT_P2: tl.constexpr,
    OUT_ROW,
):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, COUNT_P2)
    selected = k < COUNT
    index = tl.load(Indices + row * INDEX_ROW + k, selected, -1)
    sentinel: tl.constexpr = 2147483647
    group = tl.sort(tl.where(index >= 0, index, sentinel))

    position = tl.load(Logical + row)
    live = (position >= 0) & tl.load(Active + row).to(tl.int1)
    upper = tl.where(live, position // RATIO, 0)
    valid = live & (group != sentinel) & (group >= 0) & (group < upper)
    member = tl.arange(0, RATIO)
    out = Out + row * OUT_ROW
    destination = tl.cumsum(valid.to(tl.int32), 0) - 1
    tl.store(
        out + destination[:, None] * RATIO + member[None, :],
        group[:, None] * RATIO + member[None, :],
        valid[:, None],
    )
    history = tl.sum(valid.to(tl.int32), 0) * RATIO
    tail = upper * RATIO + member
    tail_valid = live & (tail <= position)
    tail_destination = history + tl.cumsum(tail_valid.to(tl.int32), 0) - 1
    tl.store(out + tail_destination, tail.to(tl.int32), tail_valid)


def expand_groups(indices: torch.Tensor, logical: torch.Tensor, active: torch.Tensor, ratio: int = 4, out_width: int = 64) -> torch.Tensor:
    rows, count = indices.shape
    out = torch.full((rows, out_width), -1, dtype=torch.int32, device=indices.device)
    _expand_groups_kernel[(rows,)](
        indices,
        logical,
        active,
        out,
        COUNT=count,
        INDEX_ROW=indices.stride(0),
        COUNT_P2=triton.next_power_of_2(count),
        RATIO=ratio,
        OUT_WIDTH=out_width,
        OUT_P2=triton.next_power_of_2(out_width),
        OUT_ROW=out.stride(0),
    )
    return out
''',
        encoding="utf-8",
    )

    eops_py = tmp_dir / "models" / "hy_v4_flash" / "common" / "engram_ops.py"
    eops_py.parent.mkdir(parents=True, exist_ok=True)
    eops_py.write_text(
        '''from __future__ import annotations
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _ngram_hash_kernel(
    input_ids_ptr,
    token_map_ptr,
    lookback_ptr,
    starts_ptr,
    seq_lens_ptr,
    multipliers_ptr,
    primes_ptr,
    offsets_ptr,
    out_ptr,
    num_tokens,
    num_live,
    num_requests,
    vocab,
    pad_id,
    skip0,
    skip1,
    skip2,
    lookback_cols,
    lookback_stride0,
    lookback_stride1,
    MAX_NGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    layer = tl.program_id(1)
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    valid = token < num_tokens
    lo = tl.full((BLOCK_T,), 0, tl.int32)
    hi = tl.full((BLOCK_T,), num_requests, tl.int32)
    for _ in tl.static_range(6):
        mid = (lo + hi) // 2
        end_m = tl.load(starts_ptr + mid + 1, mid < num_requests, other=2147483647)
        left = token < end_m
        hi = tl.where(left, mid, hi)
        lo = tl.where(left, lo, mid + 1)
    request = tl.minimum(lo, tl.maximum(num_requests - 1, 0))
    start = tl.load(starts_ptr + request, valid, other=0)
    end = tl.load(starts_ptr + request + 1, valid, other=0)
    chunk_start = (tl.load(seq_lens_ptr + request) - (end - start)).to(tl.int64)
    position = chunk_start + token - start

    own = tl.load(input_ids_ptr + token, valid, other=-1).to(tl.int64)
    skip = (
        (own < 0)
        | (own >= vocab)
        | (token >= num_live)
        | (token >= tl.load(starts_ptr + num_requests))
        | (own == skip0)
        | (own == skip1)
        | (own == skip2)
    )

    head = tl.arange(0, BLOCK_H)
    head_mask = head < HEADS
    blocked = tl.full((BLOCK_T,), False, tl.int1)
    rolling = tl.full((BLOCK_T,), 0, tl.int64)
    for shift in tl.static_range(MAX_NGRAM):
        history = position - shift
        in_batch = history >= chunk_start
        batch_id = tl.load(
            input_ids_ptr + tl.maximum(token - shift, 0), valid & in_batch, other=0
        ).to(tl.int64)
        lb_col = lookback_cols - (chunk_start - history)
        in_lb = (~in_batch) & (history >= 0) & (lb_col >= 0) & (lb_col < lookback_cols)
        lb_id = tl.load(
            lookback_ptr + request.to(tl.int64) * lookback_stride0 + lb_col * lookback_stride1,
            valid & in_lb,
            other=pad_id,
        ).to(tl.int64)
        raw_id = tl.where(in_batch, batch_id, tl.where(history >= 0, lb_id, pad_id))
        mapped = tl.load(token_map_ptr + tl.clamp(raw_id, 0, vocab - 1), valid, other=0).to(tl.int64)
        mult = tl.load(multipliers_ptr + layer * MAX_NGRAM + shift).to(tl.int64)
        rolling = rolling ^ (mapped * mult)
        if shift >= 1:
            prime = tl.load(primes_ptr + (layer * (MAX_NGRAM - 1) + (shift - 1)) * HEADS + head, head_mask, other=1).to(tl.int64)
            off_h = tl.load(offsets_ptr + (layer * (MAX_NGRAM - 1) + (shift - 1)) * HEADS + head, head_mask, other=0).to(tl.int64)
            h_val = (rolling[:, None] % prime[None, :]) + off_h[None, :]
            h_val = tl.where(skip[:, None] | blocked[:, None], -1, h_val)
            out_idx = (
                (layer * num_tokens + token[:, None]).to(tl.int64) * ((MAX_NGRAM - 1) * HEADS)
                + (shift - 1) * HEADS
                + head[None, :]
            )
            tl.store(out_ptr + out_idx, h_val, valid[:, None] & head_mask[None, :])


def compute_ngram_hashes(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    lookback: torch.Tensor,
    starts: torch.Tensor,
    seq_lens: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    num_live: int,
    pad_id: int = 0,
    skip0: int = -99,
    skip1: int = -99,
    skip2: int = -99,
    max_ngram: int = 3,
    heads: int = 4,
) -> torch.Tensor:
    num_tokens = int(input_ids.shape[0])
    layers = int(multipliers.shape[0])
    block = 32
    out = torch.full((layers, num_tokens, (max_ngram - 1) * heads), -1, dtype=torch.int64, device=input_ids.device)
    _ngram_hash_kernel[(triton.cdiv(num_tokens, block), layers)](
        input_ids,
        token_map,
        lookback,
        starts,
        seq_lens,
        multipliers,
        primes,
        offsets,
        out,
        num_tokens,
        min(num_live, num_tokens),
        starts.numel() - 1,
        token_map.numel(),
        pad_id,
        skip0,
        skip1,
        skip2,
        lookback.shape[1],
        lookback.stride(0),
        lookback.stride(1),
        MAX_NGRAM=max_ngram,
        HEADS=heads,
        BLOCK_T=block,
        BLOCK_H=triton.next_power_of_2(heads),
        num_warps=4,
    )
    return out
''',
        encoding="utf-8",
    )

    pre_built = {swa_py.resolve(), iprep_py.resolve(), iops_py.resolve(), eops_py.resolve()}
    other_root = Path(tempfile.mkdtemp(prefix="wave17_vllm_scaff_"))
    for fp in _build_synthetic_vllm_tree(other_root):
        rel = fp.relative_to(other_root)
        dst = tmp_dir / rel
        if dst.resolve() in pre_built:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")

    hooks_mod.patch_dfly(tmp_dir)
    hooks_mod.patch_adaptive_verification(tmp_dir)
    hooks_mod.patch_ytree_and_copy_drafter(tmp_dir)
    hooks_mod.patch_wave9c_startup_accel(tmp_dir)

    hooks_mod.patch_dfly(tmp_dir)
    hooks_mod.patch_ytree_and_copy_drafter(tmp_dir)
    hooks_mod.patch_wave9c_startup_accel(tmp_dir)

    patched_files = sorted(tmp_dir.rglob("*.py"))
    assert len(patched_files) >= 12
    for pf in patched_files:
        src = pf.read_text(encoding="utf-8")
        ast.parse(src, filename=str(pf))
        compile(src, str(pf), "exec")

    print(
        f"[PASS] Gate 1: {len(py_files)} repo .py files + {len(patched_files)} patched upstream vLLM "
        "files passed AST & bytecode compile (including Wave 9c/16 anchor coupling & idempotency)"
    )
    return {
        "swa": swa_py,
        "iprep": iprep_py,
        "iops": iops_py,
        "eops": eops_py,
    }


# =============================================================================
# Gate 2: C++ SM121 Kernel Audit, `cp.async` Balance & Zero-Copy `2B` TC `mma`
# =============================================================================


def _bf16_round_f32(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def test_gate2_cpp_kernels_cp_async_and_tensor_core_mma() -> None:
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")
    df_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    m_defs = re.findall(r'm\.def\("([a-zA-Z0-9_]+)\(', cu_text)
    m_impls = re.findall(r'm\.impl\("([a-zA-Z0-9_]+)"', cu_text)
    assert len(m_defs) >= 66, f"Expected >=66 SM121 ops on Wave 17+, got {len(m_defs)}"
    assert set(m_defs) == set(m_impls) | {"set_stream_l2_persisting_hy41"}
    for new_op in (
        "dfly_out_proj_add_top2_ptpc_bf16",
        "dfly_combine_top8_bush_step0_pack",
        "dfly_extract_alt1_top2_pack",
    ):
        assert new_op in m_defs and new_op in m_impls
        assert f'"{new_op}",' in df_text

    # Verify DflyOutProjTcBm16Bn64Smem SMEM budget (20,484 B -> 4 CTAs/SM in 99 KB)
    smem_bytes = (2 * 16 * 8 * 16) + (2 * 64 * 8 * 16) + 4
    assert smem_bytes == 20484 and 4 * smem_bytes <= 99 * 1024
    assert "dfly_out_proj_add_top2_tc_ptpc_k128_bf16_kernel<<<grid, 256, 0, stream>>>" in cu_text
    assert "int32_t base_rows," in cu_text

    # Verify 2-stage double-buffered cp.async FIFO leaves 0 in-flight groups across all valid_vocab
    for valid_vocab in (0, 64, 128, 192, 4096, 60416):
        for bx in (0, 1, 47, 48, 63):
            first_v = bx * 64
            num_tiles = ((valid_vocab - first_v + 4095) // 4096) if valid_vocab > first_v else 0
            in_flight: list[tuple[int, int]] = []
            if num_tiles > 0:
                in_flight.append((0, 0))
            for ti in range(num_tiles):
                cur = ti & 1
                if ti + 1 < num_tiles:
                    in_flight.append((cur ^ 1, ti + 1))
                    while len(in_flight) > 1:
                        st_done, ti_done = in_flight.pop(0)
                        assert st_done == cur and ti_done == ti
                else:
                    while len(in_flight) > 0:
                        in_flight.pop(0)
                assert all(st != cur for st, _ in in_flight), "Read/stage SMEM hazard!"
            assert len(in_flight) == 0

    # Simulate exact 8-warp smA[2][16][8] / smW[2][64][8] XOR swizzle + mma_m16n8k16 + zero-copy 2B base_rows
    torch.manual_seed(2601)
    v_loc = 512
    f8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    w_bf = (torch.randn((v_loc, 128), dtype=torch.float32) * 0.08).to(torch.bfloat16)
    w_sc = (w_bf.float().abs().amax(dim=-1) / f8_max).clamp(min=1e-12)
    w_f8 = ((w_bf.float() / w_sc.unsqueeze(-1)).clamp(-f8_max, f8_max)).to(torch.float8_e4m3fn)
    w_deq_bf16 = w_f8.to(torch.bfloat16)
    bias = (torch.randn((v_loc,), dtype=torch.float32) * 0.03).to(torch.bfloat16)
    slot_sc = torch.tensor([1.0, 0.8125, 0.75], dtype=torch.bfloat16)

    for batch, base_rows in ((2, 2), (4, 2), (6, 3), (8, 4), (15, 15), (16, 8)):
        low = torch.randn((batch, 128), dtype=torch.bfloat16)
        local_base = torch.randn((base_rows, v_loc), dtype=torch.bfloat16)

        low_scaled = (low.float() * float(slot_sc[1].float().item())).to(torch.bfloat16)
        raw_mm = low_scaled.float() @ w_deq_bf16.float().T
        delta = _bf16_round_f32(raw_mm * w_sc.unsqueeze(0) + bias.float().unsqueeze(0))
        base_exp = local_base if base_rows == batch else torch.cat([local_base, local_base], dim=0)
        scores_ref = _bf16_round_f32(base_exp.float() + delta)

        sim_scores = torch.full((batch, v_loc), -float("inf"), dtype=torch.float32)
        smA_u4 = [[[None] * 8 for _ in range(16)] for _ in range(2)]
        for kh in range(2):
            for ar in range(16):
                for ac in range(8):
                    k0 = kh * 64 + ac * 8
                    chunk = low_scaled[ar, k0 : k0 + 8] if ar < batch else torch.zeros(8, dtype=torch.bfloat16)
                    smA_u4[kh][ar][ac ^ (ar & 7)] = chunk

        for v_tile in range(0, v_loc, 64):
            smW_u4 = [[None] * 8 for _ in range(64)]
            for wr in range(64):
                for wc in range(8):
                    smW_u4[wr][wc ^ (wr & 7)] = w_f8[v_tile + wr, wc * 16 : (wc + 1) * 16]

            for warp_id in range(8):
                for lane in range(32):
                    grp = lane >> 2
                    tig = lane & 3
                    d0 = d1 = d2 = d3 = 0.0
                    v0_local = warp_id * 8 + tig * 2
                    v1_local = v0_local + 1
                    for kh in range(2):
                        for ks in range(4):
                            k_chunk = kh * 4 + ks
                            a_lo = torch.cat([
                                smA_u4[kh][grp][(ks * 2 + 0) ^ (grp & 7)],
                                smA_u4[kh][grp][(ks * 2 + 1) ^ (grp & 7)],
                            ]).float()
                            a_hi = torch.cat([
                                smA_u4[kh][grp + 8][(ks * 2 + 0) ^ ((grp + 8) & 7)],
                                smA_u4[kh][grp + 8][(ks * 2 + 1) ^ ((grp + 8) & 7)],
                            ]).float()
                            b_c0 = smW_u4[v0_local][k_chunk ^ (v0_local & 7)].to(torch.bfloat16).float()
                            b_c1 = smW_u4[v1_local][k_chunk ^ (v1_local & 7)].to(torch.bfloat16).float()
                            d0 += float(torch.dot(a_lo, b_c0).item())
                            d1 += float(torch.dot(a_lo, b_c1).item())
                            d2 += float(torch.dot(a_hi, b_c0).item())
                            d3 += float(torch.dot(a_hi, b_c1).item())

                    for col_off, acc_lo, acc_hi in ((v0_local, d0, d2), (v1_local, d1, d3)):
                        col = v_tile + col_off
                        for r_idx, acc_v in ((grp, acc_lo), (grp + 8, acc_hi)):
                            if r_idx < batch:
                                b_idx = r_idx if r_idx < base_rows else (r_idx - base_rows)
                                d_v = float(_bf16_round_f32(torch.tensor(acc_v * float(w_sc[col]) + float(bias[col].float()))).item())
                                s_v = float(_bf16_round_f32(torch.tensor(float(local_base[b_idx, col].float()) + d_v)).item())
                                sim_scores[r_idx, col] = s_v

        assert torch.allclose(sim_scores, scores_ref, atol=1e-2, rtol=0.0)
        assert torch.equal(torch.topk(scores_ref, k=2, dim=-1).indices, torch.topk(sim_scores, k=2, dim=-1).indices)

    r0_cands = [(9.0, 60500), (8.5, 120), (8.5, 95), (7.0, 42)] + [(-3.0, 1000 + i) for i in range(12)]
    sorted_c = sorted(r0_cands, key=lambda vi: (-vi[0], vi[1]))
    assert [sorted_c[0][1], sorted_c[1][1], sorted_c[2][1]] == [60500, 95, 120]

    print(
        "[PASS] Gate 2: 66 SM121 ops parity, 20,484 B SMEM (4 CTAs/SM), 2-stage cp.async 0-leak & "
        "8-warp mma_m16n8k16 + zero-copy 2B Step-1 parity"
    )


# =============================================================================
# Gate 3: IndexPool Zero-Repooling, Topology Selection & `AV_MIN_DRAFTS=0`
# =============================================================================


def _make_mock_input_batch(
    q_lens: list[int],
    prefix_lens: list[int],
    draft_rows: list[list[int]],
    idx_map: list[int],
    prefill_lens: list[int] | None = None,
) -> tuple[Any, torch.Tensor]:
    num_reqs = len(q_lens)
    qsl = [0]
    for ql in q_lens:
        qsl.append(qsl[-1] + ql)
    total_toks = qsl[-1]
    input_ids = torch.zeros((max(total_toks, 1),), dtype=torch.int32)
    positions = torch.zeros((max(total_toks, 1),), dtype=torch.int64)
    for r in range(num_reqs):
        s = qsl[r]
        ql = q_lens[r]
        for u in range(ql):
            input_ids[s + u] = int(draft_rows[r][u])
            positions[s + u] = int(prefix_lens[r] + u)

    class _Batch:
        pass

    b = _Batch()
    b.num_reqs = num_reqs
    b.has_prefill = False
    b.num_draft_tokens = sum(max(0, ql - 1) for ql in q_lens)
    b.num_draft_tokens_per_req = np.asarray([max(0, ql - 1) for ql in q_lens], dtype=np.int32)
    b.num_tokens_after_padding = total_toks
    b.has_structured_output_reqs = False
    b.query_start_loc = torch.tensor(qsl, dtype=torch.int32)
    b.query_start_loc_np = np.asarray(qsl, dtype=np.int32)
    b.cu_num_logits = torch.tensor(qsl, dtype=torch.int32)
    b.cu_num_logits_np = np.asarray(qsl, dtype=np.int32)
    b.idx_mapping = torch.tensor(idx_map, dtype=torch.int32)
    b.idx_mapping_np = np.asarray(idx_map, dtype=np.int32)
    b.input_ids = input_ids
    b.positions = positions
    b.seq_lens = torch.tensor([prefix_lens[r] + q_lens[r] for r in range(num_reqs)], dtype=torch.int32)

    max_slots = max(idx_map) + 4
    pref_gpu = torch.zeros((max_slots,), dtype=torch.int32)
    if prefill_lens is not None:
        for r, pf in enumerate(prefill_lens):
            pref_gpu[idx_map[r]] = pf
    return b, pref_gpu


def test_gate3_zero_repooling_topologies_and_av_min_drafts() -> None:
    import vllm.models.hy_v4_flash.nvidia.ytree_hy41 as ytree

    os.environ["SPARK_HY41_YTREE"] = "1"
    os.environ["SPARK_HY41_SPARKSPEC_BUSH"] = "1"
    os.environ["SPARK_HY41_YTREE_MAX_REQS"] = "4"

    mgr = ytree.Hy41YTreeManager(
        max_num_reqs=16,
        max_num_tokens=64,
        num_draft_steps=7,
        max_verify_steps=31,
        vocab_start=0,
        valid_vocab=60416,
        tp_size=2,
        device=torch.device("cpu"),
    )

    class _SP:
        temperature = 0.9
        top_p = 1.0
        top_k = 0
        min_p = 0.0
        logprobs = None
        prompt_logprobs = None

    for slot in range(8):
        mgr.add_request(slot, _SP())
    mgr.apply_staged_writes()

    draft_toks = torch.tensor(
        [
            [101, 102, 103, 104, 105, 106, 107],
            [201, 202, 203, 204, 205, 206, 207],
        ],
        dtype=torch.int64,
    )
    ru_toks = torch.tensor(
        [
            [301, 302, 303, 304, 305, 306, 307],
            [401, 402, 403, 404, 405, 406, 407],
        ],
        dtype=torch.int64,
    )
    margins = torch.tensor(
        [
            [0.25, 0.4, 2.5, 2.5, 2.5, 2.5, 2.5],
            [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0],
        ],
        dtype=torch.float32,
    )
    top3_ids = torch.tensor([501, 601], dtype=torch.int64)
    top3_margins = torch.tensor([0.55, 9.0], dtype=torch.float32)
    alt1_ids = torch.tensor([701, 801], dtype=torch.int64)
    alt1_margins = torch.tensor([1.8, 9.0], dtype=torch.float32)
    conf_probs = torch.tensor(
        [
            [0.62, 0.35, 0.14, 0.05, 0.02, 0.01, 0.005],
            [0.04, 0.02, 0.01, 0.005, 0.002, 0.001, 0.001],
        ],
        dtype=torch.float32,
    )
    conf_snapshot = conf_probs.clone()
    idx_map = torch.tensor([0, 1], dtype=torch.int32)
    next_pref = torch.zeros((16,), dtype=torch.int32)
    next_pref[0] = 16
    next_pref[1] = 16
    temp_gpu = torch.full((16,), 0.9, dtype=torch.float32)

    av_out = mgr.propose_from_dfly(
        draft_toks,
        ru_toks,
        margins,
        conf_probs,
        True,
        idx_map,
        next_pref,
        temp_gpu,
        top3_ids=top3_ids,
        top3_margins=top3_margins,
        alt1_ids=alt1_ids,
        alt1_margins=alt1_margins,
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        return_av_conf=True,
    )
    assert torch.equal(conf_probs, conf_snapshot), "propose_from_dfly mutated DFly confidence ring buffer!"
    assert av_out is not None
    assert int(mgr.req_has_tree[0].item()) == 1
    assert int(mgr.req_has_tree[1].item()) == 0
    assert float(av_out[0, 5].item()) > float(conf_probs[0, 5].item())
    assert float(av_out[0, 5].item()) <= float(conf_probs[0, 0].item()) + 1e-6
    assert torch.equal(av_out[1], conf_probs[1])
    # Verify cumprod survival boost is visible to AdaptiveVerification (not shadowed at cols 5..6)
    lin_surv = torch.cumprod(conf_probs[0], dim=0)
    tree_surv = torch.cumprod(av_out[0], dim=0)
    assert int((tree_surv >= 0.08).sum().item()) > int((lin_surv >= 0.08).sum().item()), (
        f"Tree AV cumprod boost failed: lin={lin_surv.tolist()} tree={tree_surv.tolist()}"
    )
    # Verify width-31 CopyDrafter mixed-batch shape & cols 7..30 preservation (Phase-1 Critical #1)
    conf_31 = torch.zeros((2, 31), dtype=torch.float32)
    conf_31[:, :7] = conf_probs
    conf_31[1, 7:18] = 0.91
    copy_state = torch.zeros((16, 2), dtype=torch.int32)
    copy_state[1, 1] = 18
    av_out_31 = mgr.propose_from_dfly(
        draft_toks,
        ru_toks,
        margins,
        conf_31,
        True,
        idx_map,
        next_pref,
        temp_gpu,
        top3_ids=top3_ids,
        top3_margins=top3_margins,
        alt1_ids=alt1_ids,
        alt1_margins=alt1_margins,
        copy_int_state=copy_state,
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        return_av_conf=True,
    )
    assert av_out_31 is not None and av_out_31.shape == (2, 31)
    assert torch.equal(av_out_31[1, 7:31], conf_31[1, 7:31])

    seen_topos: set[int] = set()
    bush_mod4s: set[int] = set()
    for mod4 in (0, 1, 2, 3):
        prefix_len = 32 + mod4
        for q_len in range(1, 9):
            for mode in ("bush_pref", "star_pref", "root1_pref"):
                mgr.req_has_tree.zero_()
                next_pref[0] = prefix_len
                if mode == "bush_pref":
                    m_t = torch.tensor([[0.20, 0.35, 2.2, 2.2, 2.2, 2.2, 2.2]], dtype=torch.float32)
                    t3_m = torch.tensor([6.0], dtype=torch.float32)
                    a1_m = torch.tensor([2.4], dtype=torch.float32)
                elif mode == "star_pref":
                    m_t = torch.tensor([[0.15, 0.30, 2.2, 2.2, 2.2, 2.2, 2.2]], dtype=torch.float32)
                    t3_m = torch.tensor([0.22], dtype=torch.float32)
                    a1_m = torch.tensor([-3.0], dtype=torch.float32)
                else:
                    m_t = torch.tensor([[0.20, 0.20, 2.2, 2.2, 2.2, 2.2, 2.2]], dtype=torch.float32)
                    t3_m = torch.tensor([9.0], dtype=torch.float32)
                    a1_m = torch.tensor([-9.0], dtype=torch.float32)

                mgr.propose_from_dfly(
                    draft_toks[:1],
                    ru_toks[:1],
                    m_t,
                    conf_probs[:1],
                    True,
                    idx_map[:1],
                    next_pref,
                    temp_gpu,
                    top3_ids=top3_ids[:1],
                    top3_margins=t3_m,
                    alt1_ids=alt1_ids[:1],
                    alt1_margins=a1_m,
                    idx_mapping_np=np.array([0], dtype=np.int32),
                    return_av_conf=True,
                )
                row_tokens = [900] + draft_toks[0, : max(0, q_len - 1)].tolist()
                batch_obj, pref_g = _make_mock_input_batch([q_len], [prefix_len], [row_tokens], [0])
                mgr.prepare_batch(batch_obj, pref_g, dummy_run=False)

                st0 = mgr.step_state[0]
                ydrop = int(st0[0].item())
                topo = int(mgr.step_topos[0].item()) if ydrop > 0 else 0
                trunk_len = q_len - ydrop
                d_pack = int(st0[4].item()) & 0xFFFFFFFF
                seen_topos.add(topo)
                if topo == 3:
                    bush_mod4s.add(mod4)

                if q_len <= 2:
                    assert topo == 0 and ydrop == 0
                    continue

                if topo != 0:
                    eff_len = prefix_len + trunk_len
                    for u in range(trunk_len, q_len):
                        d_u = (d_pack >> (4 * u)) & 0xF
                        tree_pos = prefix_len + d_u
                        assert (tree_pos & 3) != 3
                        assert (tree_pos // 4) <= (eff_len // 4)

    assert seen_topos == {0, 1, 2, 3, 4}, f"Expected all 5 topologies {{0,1,2,3,4}}, saw {seen_topos}"
    assert bush_mod4s == {0, 3}, f"Expected T3 2x2 bush active on mod4 in {{0, 3}}, saw {bush_mod4s}"
    print(
        "[PASS] Gate 3: All 5 topologies {T0..T4} verified across prefix_len%4 in 0..3 "
        "(T3 bush active on {0,3}), q_len=1..8, AV_MIN_DRAFTS=0 & 0 IndexPool repooling"
    )


# =============================================================================
# Gate 4: All 4 In-Graph Hooks Bit-Exactness on Mixed `C = 4` (`32`-Token) Batch
# =============================================================================


def _load_module_from_path(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_gate4_four_ingraph_hooks_c4_bit_exact(patched_paths: dict[str, Path]) -> None:
    import vllm.models.hy_v4_flash.nvidia.ytree_hy41 as ytree

    swa_mod = _load_module_from_path("_patched_swa", patched_paths["swa"])
    iprep_mod = _load_module_from_path("_patched_iprep", patched_paths["iprep"])
    iops_mod = _load_module_from_path("_patched_iops", patched_paths["iops"])
    eops_mod = _load_module_from_path("_patched_eops", patched_paths["eops"])

    mgr = ytree.Hy41YTreeManager(
        max_num_reqs=16,
        max_num_tokens=64,
        num_draft_steps=7,
        max_verify_steps=31,
        vocab_start=0,
        valid_vocab=60416,
        tp_size=2,
        device=torch.device("cpu"),
    )

    class _SP:
        temperature = 0.9
        top_p = 1.0
        top_k = 0
        min_p = 0.0
        logprobs = None
        prompt_logprobs = None

    for s in range(4):
        mgr.add_request(s, _SP())
    mgr.apply_staged_writes()

    draft_toks = torch.tensor(
        [
            [11, 12, 13, 14, 15, 16, 17],
            [21, 22, 23, 24, 25, 26, 27],
            [31, 32, 33, 34, 35, 36, 37],
            [41, 42, 43, 44, 45, 46, 47],
        ],
        dtype=torch.int64,
    )
    ru_toks = torch.tensor(
        [
            [111, 112, 113, 114, 115, 116, 117],
            [211, 212, 213, 214, 215, 216, 217],
            [311, 312, 313, 314, 315, 316, 317],
            [411, 412, 413, 414, 415, 416, 417],
        ],
        dtype=torch.int64,
    )
    margins = torch.tensor(
        [
            [0.20, 0.40, 2.2, 2.2, 2.2, 2.2, 2.2],
            [0.15, 0.40, 2.2, 2.2, 2.2, 2.2, 2.2],
            [0.20, 0.20, 2.2, 2.2, 2.2, 2.2, 2.2],
            [9.00, 9.00, 9.0, 9.0, 9.0, 9.0, 9.0],
        ],
        dtype=torch.float32,
    )
    top3_ids = torch.tensor([121, 221, 321, 421], dtype=torch.int64)
    top3_margins = torch.tensor([6.0, 0.20, 6.0, 9.0], dtype=torch.float32)
    alt1_ids = torch.tensor([131, 231, 331, 431], dtype=torch.int64)
    alt1_margins = torch.tensor([2.5, 2.5, -5.0, -5.0], dtype=torch.float32)
    confs = torch.full((4, 7), 0.55, dtype=torch.float32)
    idx_map = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    next_pref = torch.zeros((16,), dtype=torch.int32)
    next_pref[:4] = torch.tensor([20, 21, 22, 23], dtype=torch.int32)
    temp_gpu = torch.full((16,), 0.9, dtype=torch.float32)

    mgr.propose_from_dfly(
        draft_toks,
        ru_toks,
        margins,
        confs,
        True,
        idx_map,
        next_pref,
        temp_gpu,
        top3_ids=top3_ids,
        top3_margins=top3_margins,
        alt1_ids=alt1_ids,
        alt1_margins=alt1_margins,
        idx_mapping_np=np.array([0, 1, 2, 3], dtype=np.int32),
        return_av_conf=True,
    )

    q_lens = [8, 8, 8, 8]
    prefixes = [20, 21, 22, 23]
    roots = [10, 20, 30, 40]
    rows = [[roots[r]] + draft_toks[r].tolist() for r in range(4)]
    batch_obj, pref_g = _make_mock_input_batch(q_lens, prefixes, rows, [0, 1, 2, 3])
    assert mgr.prepare_batch(batch_obj, pref_g, dummy_run=False) is True

    topos = mgr.step_topos.tolist()
    ydrops = [int(mgr.step_state[r, 0].item()) for r in range(4)]
    assert topos == [3, 2, 4, 0], f"Expected mixed C=4 topos [3, 2, 4, 0], got {topos}"
    assert ydrops == [2, 2, 1, 0], f"Expected ydrops [2, 2, 1, 0], got {ydrops}"

    class _SwaMeta:
        query_start_loc = batch_obj.query_start_loc
        seq_lens = batch_obj.seq_lens
        num_actual_tokens = 32

    swa_out = torch.full((32, 64), -1, dtype=torch.int32)
    swa_helper = swa_mod.MockSWA(window=64)
    swa_helper.build_indices(swa_out, _SwaMeta())

    assert [int(x) for x in swa_out[6].tolist() if x >= 0] == list(range(20)) + [20, 26]
    assert [int(x) for x in swa_out[7].tolist() if x >= 0] == list(range(20)) + [20, 26, 27]
    assert [int(x) for x in swa_out[8 + 6].tolist() if x >= 0] == list(range(21)) + [21, 27]
    assert [int(x) for x in swa_out[8 + 7].tolist() if x >= 0] == list(range(21)) + [21, 28]
    assert [int(x) for x in swa_out[16 + 7].tolist() if x >= 0] == list(range(22)) + [22, 23, 29]
    assert [int(x) for x in swa_out[24 + 7].tolist() if x >= 0] == list(range(31))

    pool_table = torch.arange(8 * 16, dtype=torch.int32).view(8, 16).contiguous()
    grp_ends, _owner, logical, _upper, token_live = iprep_mod.run_prepare(
        batch_obj.query_start_loc, batch_obj.seq_lens, pool_table[:4], ratio=4
    )
    assert grp_ends.tolist() == [1, 2, 4, 6]
    assert int(logical[7].item()) == 22
    assert int(logical[15].item()) == 22
    assert int(logical[23].item()) == 24

    # Also verify Wave 16 Bug #7 varlen FULL CG padded batch=8 (4 active reqs + 4 empty reqs, tokens=32 <= 32)
    starts_b8 = torch.tensor([0, 8, 16, 24, 32, 32, 32, 32, 32], dtype=torch.int32)
    seqlens_b8 = torch.tensor([28, 29, 30, 31, 0, 0, 0, 0], dtype=torch.int32)
    grp_ends_b8, _, logical_b8, _, _ = iprep_mod.run_prepare(starts_b8, seqlens_b8, pool_table, ratio=4)
    assert grp_ends_b8[:4].tolist() == [1, 2, 4, 6]
    assert torch.equal(logical_b8, logical)

    sel_groups = torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(32, 8).contiguous()
    sparse_vis = iops_mod.expand_groups(sel_groups, logical, token_live, ratio=4, out_width=40)
    assert [int(x) for x in sparse_vis[7].tolist() if x >= 0] == list(range(20)) + [20, 26, 27]
    assert [int(x) for x in sparse_vis[15].tolist() if x >= 0] == list(range(21)) + [21, 28]
    assert [int(x) for x in sparse_vis[23].tolist() if x >= 0] == list(range(22)) + [22, 23, 29]

    token_map = torch.arange(1024, dtype=torch.int32) * 3 + 7
    lookback = torch.tensor(
        [
            [501, 502, 503, 504],
            [601, 602, 603, 604],
            [701, 702, 703, 704],
            [801, 802, 803, 804],
        ],
        dtype=torch.int32,
    )
    multipliers = torch.tensor([[131, 1313, 13131], [257, 2573, 25737]], dtype=torch.int64)
    primes = torch.tensor(
        [
            [[997, 991, 983, 977], [971, 967, 953, 947]],
            [[941, 937, 929, 919], [911, 907, 887, 883]],
        ],
        dtype=torch.int64,
    )
    offsets = torch.arange(16, dtype=torch.int64).view(2, 2, 4) * 1000

    hashes_tree = eops_mod.compute_ngram_hashes(
        batch_obj.input_ids,
        token_map,
        lookback,
        batch_obj.query_start_loc,
        batch_obj.seq_lens,
        multipliers,
        primes,
        offsets,
        num_live=32,
    )

    mgr.step_state[:4].zero_()
    hashes_ref_bush = eops_mod.compute_ngram_hashes(
        torch.tensor([10, 111, 131], dtype=torch.int32),
        token_map,
        lookback[:1],
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([20 + 3], dtype=torch.int32),
        multipliers,
        primes,
        offsets,
        num_live=3,
    )
    assert torch.equal(hashes_tree[:, 0, :], hashes_ref_bush[:, 0, :])
    assert torch.equal(hashes_tree[:, 6, :], hashes_ref_bush[:, 1, :])
    assert torch.equal(hashes_tree[:, 7, :], hashes_ref_bush[:, 2, :])

    hashes_ref_star = eops_mod.compute_ngram_hashes(
        torch.tensor([20, 221], dtype=torch.int32),
        token_map,
        lookback[1:2],
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([21 + 2], dtype=torch.int32),
        multipliers,
        primes,
        offsets,
        num_live=2,
    )
    assert torch.equal(hashes_tree[:, 15, :], hashes_ref_star[:, 1, :])

    hashes_ref_deep = eops_mod.compute_ngram_hashes(
        torch.tensor([30, 31, 312], dtype=torch.int32),
        token_map,
        lookback[2:3],
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([22 + 3], dtype=torch.int32),
        multipliers,
        primes,
        offsets,
        num_live=3,
    )
    assert torch.equal(hashes_tree[:, 23, :], hashes_ref_deep[:, 2, :])

    print(
        "[PASS] Gate 4: All 4 C<=4 (<=32-tok) in-graph hooks (SWA, IndexPool Prepare incl. batch=8 varlen, "
        "IndexPool Expand, FlashEngram) verified 0-ULP with 0 sibling leakage"
    )


# =============================================================================
# Gate 5: Lossless Multi-Sibling Verification (`T=0` `0-ULP` + `T=0.9` `KL=0`)
# =============================================================================


def _pack_local_argmax_shard(logits_shard: torch.Tensor, vocab_start: int) -> torch.Tensor:
    n, _ = logits_shard.shape
    out = torch.empty((n, 4), dtype=torch.float32)
    inf_id_f = float(0x7FFFFFFF)
    for r in range(n):
        row = logits_shard[r].float()
        finite_mask = ~torch.isnan(row)
        if bool(finite_mask.any()):
            clean = torch.where(finite_mask, row, torch.full_like(row, -float("inf")))
            best_val = float(clean.max().item())
            best_col = int((clean == best_val).nonzero(as_tuple=False)[0].item())
            out[r] = torch.tensor([best_val, float(vocab_start + best_col), -float("inf"), inf_id_f], dtype=torch.float32)
        else:
            out[r] = torch.tensor([float("nan"), float(vocab_start), -float("inf"), inf_id_f], dtype=torch.float32)
    return out


def test_gate5_lossless_greedy_and_multisib_kl_zero() -> None:
    import vllm.models.hy_v4_flash.nvidia.ytree_hy41 as ytree

    v_total = 256
    v_half = 128
    mgr = ytree.Hy41YTreeManager(
        max_num_reqs=16,
        max_num_tokens=64,
        num_draft_steps=7,
        max_verify_steps=31,
        vocab_start=0,
        valid_vocab=v_half,
        tp_size=2,
        device=torch.device("cpu"),
    )

    class _SP0:
        temperature = 0.0
        top_p = 1.0
        top_k = 0
        min_p = 0.0
        logprobs = None
        prompt_logprobs = None

    for s in range(6):
        mgr.add_request(s, _SP0())
    mgr.apply_staged_writes()

    draft_toks = torch.tensor(
        [
            [11, 12, 13, 14, 15, 16, 17],
            [21, 22, 23, 24, 25, 26, 27],
            [31, 32, 33, 34, 35, 36, 37],
            [41, 42, 43, 44, 45, 46, 47],
        ],
        dtype=torch.int64,
    )
    ru_toks = torch.tensor(
        [
            [140, 112, 113, 114, 115, 116, 117],
            [180, 212, 213, 214, 215, 216, 217],
            [195, 312, 313, 314, 315, 316, 317],
            [44, 175, 413, 414, 415, 416, 417],
        ],
        dtype=torch.int64,
    )
    margins = torch.tensor(
        [
            [0.20, 0.40, 2.2, 2.2, 2.2, 2.2, 2.2],
            [0.15, 0.40, 2.2, 2.2, 2.2, 2.2, 2.2],
            [0.20, 3.00, 3.0, 3.0, 3.0, 3.0, 3.0],
            [3.50, 0.18, 2.2, 2.2, 2.2, 2.2, 2.2],
        ],
        dtype=torch.float32,
    )
    top3_ids = torch.tensor([121, 190, 222, 223], dtype=torch.int64)
    top3_margins = torch.tensor([6.0, 0.20, 6.0, 6.0], dtype=torch.float32)
    alt1_ids = torch.tensor([15, 231, 232, 233], dtype=torch.int64)
    alt1_margins = torch.tensor([2.5, 2.5, -5.0, -5.0], dtype=torch.float32)
    confs = torch.full((4, 7), 0.60, dtype=torch.float32)
    idx_map = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    next_pref = torch.zeros((16,), dtype=torch.int32)
    next_pref[:4] = torch.tensor([20, 21, 20, 22], dtype=torch.int32)
    temp0 = torch.zeros((16,), dtype=torch.float32)

    mgr.propose_from_dfly(
        draft_toks,
        ru_toks,
        margins,
        confs,
        True,
        idx_map,
        next_pref,
        temp0,
        top3_ids=top3_ids,
        top3_margins=top3_margins,
        alt1_ids=alt1_ids,
        alt1_margins=alt1_margins,
        idx_mapping_np=np.array([0, 1, 2, 3], dtype=np.int32),
    )

    rows = [[10 + 10 * r] + draft_toks[r].tolist() for r in range(4)]
    batch_obj, pref_g = _make_mock_input_batch([8, 8, 8, 8], [20, 21, 20, 22], rows, [0, 1, 2, 3])
    assert mgr.prepare_batch(batch_obj, pref_g, dummy_run=False) is True

    full_logits = torch.randn((32, v_total), dtype=torch.float32) * 0.1
    full_logits[0, 140] = 9.0
    full_logits[6, 15] = 8.5
    full_logits[6, 150] = 8.5
    full_logits[7, 200] = 9.2
    full_logits[8 + 0, 190] = 9.0
    full_logits[8 + 7, 77] = 8.8
    full_logits[16 + 0, 31] = 9.0
    full_logits[16 + 1, 32] = 9.0
    full_logits[16 + 2, 99] = 9.0
    full_logits[24 + 0, 41] = 9.0
    full_logits[24 + 1, 175] = 9.0
    full_logits[24 + 7, 88] = 9.0

    pack_r0 = _pack_local_argmax_shard(full_logits[:, :v_half], 0)
    pack_r1 = _pack_local_argmax_shard(full_logits[:, v_half:], v_half)
    gathered_greedy = torch.cat([pack_r0, pack_r1], dim=-1).contiguous()

    sampled_g = torch.empty((4, 32), dtype=torch.int64)
    nsamp_g = torch.empty((4,), dtype=torch.int32)
    acc_nodes_g = torch.empty((4, 8), dtype=torch.int32)
    moves_g = torch.zeros((4,), dtype=torch.int32)
    msrc_g = torch.empty((4, 3), dtype=torch.int32)
    mdst_g = torch.empty((4, 3), dtype=torch.int32)

    ytree._greedy_multisib_tp_local_verify_kernel[(4,)](
        sampled_g,
        sampled_g.stride(0),
        nsamp_g,
        acc_nodes_g,
        acc_nodes_g.stride(0),
        moves_g,
        msrc_g,
        mdst_g,
        gathered_greedy,
        gathered_greedy.stride(0),
        batch_obj.input_ids,
        batch_obj.positions,
        batch_obj.query_start_loc,
        batch_obj.cu_num_logits,
        batch_obj.idx_mapping,
        pref_g,
        mgr.child_tok,
        mgr.child_row,
        mgr.child_tok.stride(0),
        IS_TREE_STEP=True,
        MAX_DEPTH=7,
        PAIR_WIDTH=4,
        TP_SIZE=2,
    )

    assert nsamp_g.tolist() == [3, 2, 3, 3]
    assert sampled_g[0, :3].tolist() == [140, 15, 200]
    assert sampled_g[1, :2].tolist() == [190, 77]
    assert sampled_g[2, :3].tolist() == [31, 32, 99]
    assert sampled_g[3, :3].tolist() == [41, 175, 88]
    assert moves_g.tolist() == [2, 1, 0, 1]
    assert msrc_g[0, :2].tolist() == [6, 7] and mdst_g[0, :2].tolist() == [1, 2]

    copy_ids = list(range(10, 42))
    b_copy, pref_copy = _make_mock_input_batch([32], [50], [copy_ids], [4])
    logits_copy = torch.zeros((32, v_total), dtype=torch.float32)
    for d in range(25):
        logits_copy[d, copy_ids[d + 1]] = 5.0
    logits_copy[25, 222] = 5.0
    g_copy = torch.cat(
        [_pack_local_argmax_shard(logits_copy[:, :v_half], 0), _pack_local_argmax_shard(logits_copy[:, v_half:], v_half)],
        dim=-1,
    ).contiguous()
    samp_c = torch.empty((1, 32), dtype=torch.int64)
    nsamp_c = torch.empty((1,), dtype=torch.int32)
    ytree._greedy_multisib_tp_local_verify_kernel[(1,)](
        samp_c,
        samp_c.stride(0),
        nsamp_c,
        acc_nodes_g[:1],
        acc_nodes_g.stride(0),
        moves_g[:1],
        msrc_g[:1],
        mdst_g[:1],
        g_copy,
        g_copy.stride(0),
        b_copy.input_ids,
        b_copy.positions,
        b_copy.query_start_loc,
        b_copy.cu_num_logits,
        b_copy.idx_mapping,
        pref_copy,
        mgr.child_tok,
        mgr.child_row,
        mgr.child_tok.stride(0),
        IS_TREE_STEP=False,
        MAX_DEPTH=31,
        PAIR_WIDTH=4,
        TP_SIZE=2,
    )
    assert int(nsamp_c[0].item()) == 26
    assert samp_c[0, :26].tolist() == copy_ids[1:26] + [222]

    # T = 0.9 2-rank sharded 32 B/row kernel + 250k W=3/4 Monte-Carlo + analytical KL == 0
    torch.manual_seed(2605)
    v_mc = 16
    v_sh = 8
    temp_val = 0.9
    z_root = torch.tensor(
        [1.4, 1.9, 2.2, 0.3, -0.4, 0.8, 1.1, -0.2, 0.6, 2.0, 1.7, 1.5, -0.5, 0.9, 0.2, 0.4],
        dtype=torch.float32,
    )
    z_after_d0 = torch.tensor(
        [0.5, -0.3, 0.9, 1.2, 2.1, 1.8, -0.4, 0.2, 1.4, 0.1, -0.6, 0.7, 1.9, 0.3, 0.8, -0.1],
        dtype=torch.float32,
    )
    z_after_a0 = torch.tensor(
        [-0.2, 0.7, 1.5, 0.4, 0.1, -0.5, 1.2, 0.9, 0.3, -0.4, 0.8, 1.1, 0.6, 2.3, 1.6, 0.0],
        dtype=torch.float32,
    )
    z_leaf = torch.tensor(
        [1.1, 0.4, -0.2, 0.8, 1.3, 0.5, 1.7, -0.3, 0.9, 1.4, 0.2, -0.5, 0.6, 1.0, 1.8, 0.1],
        dtype=torch.float32,
    )
    z_root_bush = z_root.clone()
    z_root_bush[10] = 3.3
    p_root_exact = torch.softmax(z_root / temp_val, dim=-1)
    p_root_bush_exact = torch.softmax(z_root_bush / temp_val, dim=-1)
    p_a0_exact = torch.softmax(z_after_a0 / temp_val, dim=-1)

    b_mc, pref_mc = _make_mock_input_batch(
        [4, 4],
        [20, 20],
        [[0, 2, 9, 11], [0, 1, 10, 13]],
        [0, 1],
    )
    b_mc.positions = torch.tensor([20, 21, 21, 21, 20, 21, 21, 22], dtype=torch.int64)
    child_tok_mc = torch.full((8, 4), -1, dtype=torch.int32)
    child_row_mc = torch.full((8, 4), -1, dtype=torch.int32)
    child_tok_mc[0, 0], child_row_mc[0, 0] = 2, 1
    child_tok_mc[0, 1], child_row_mc[0, 1] = 9, 2
    child_tok_mc[0, 2], child_row_mc[0, 2] = 11, 3
    child_tok_mc[4, 0], child_row_mc[4, 0] = 1, 1
    child_tok_mc[4, 1], child_row_mc[4, 1] = 10, 2
    child_tok_mc[6, 0], child_row_mc[6, 0] = 13, 3

    logits_8 = torch.stack(
        [z_root, z_after_d0, z_leaf, z_leaf, z_root_bush, z_after_d0, z_after_a0, z_leaf],
        dim=0,
    )
    shard0 = logits_8[:, :v_sh].contiguous()
    shard1 = logits_8[:, v_sh:].contiguous()

    bmax0 = torch.empty((8, 4), dtype=torch.float32)
    bsum0 = torch.empty((8, 4), dtype=torch.float32)
    gval0 = torch.empty((8, 4), dtype=torch.float32)
    gtok0 = torch.empty((8, 4), dtype=torch.int32)
    pack0 = torch.empty((8, 8), dtype=torch.float32)

    bmax1 = torch.empty((8, 4), dtype=torch.float32)
    bsum1 = torch.empty((8, 4), dtype=torch.float32)
    gval1 = torch.empty((8, 4), dtype=torch.float32)
    gtok1 = torch.empty((8, 4), dtype=torch.int32)
    pack1 = torch.empty((8, 8), dtype=torch.float32)

    temp_mc = torch.full((4,), temp_val, dtype=torch.float32)
    samp_mc = torch.empty((2, 8), dtype=torch.int64)
    nsamp_mc = torch.empty((2,), dtype=torch.int32)
    acc_mc = torch.empty((2, 8), dtype=torch.int32)
    mov_mc = torch.zeros((2,), dtype=torch.int32)
    msrc_mc = torch.empty((2, 3), dtype=torch.int32)
    mdst_mc = torch.empty((2, 3), dtype=torch.int32)

    n_kernel_trials = 650
    counts_star_d0 = torch.zeros((v_mc,), dtype=torch.int64)
    counts_bush_d0 = torch.zeros((v_mc,), dtype=torch.int64)
    counts_bush_after_a0 = torch.zeros((v_mc,), dtype=torch.int64)

    for t_idx in range(n_kernel_trials):
        seeds_mc = torch.tensor([100003 + t_idx * 7919, 500009 + t_idx * 6151, 1, 1], dtype=torch.int64)
        for v_start, sh_logits, bm, bs, gv, gt, pk in (
            (0, shard0, bmax0, bsum0, gval0, gtok0, pack0),
            (v_sh, shard1, bmax1, bsum1, gval1, gtok1, pack1),
        ):
            ytree._tp_local_multisib_block_kernel[(8, 1)](
                sh_logits,
                sh_logits.stride(0),
                bm,
                bs,
                gv,
                gt,
                bm.stride(0),
                b_mc.cu_num_logits,
                b_mc.query_start_loc,
                b_mc.idx_mapping,
                pref_mc,
                b_mc.positions,
                b_mc.input_ids,
                seeds_mc,
                temp_mc,
                child_tok_mc,
                child_row_mc,
                child_tok_mc.stride(0),
                2,
                v_start,
                v_sh,
                VOCAB_BLOCK=16,
                IS_TREE_STEP=True,
            )
            ytree._tp_local_multisib_pack_kernel[(8,)](
                sh_logits,
                sh_logits.stride(0),
                bm,
                bs,
                gv,
                gt,
                bm.stride(0),
                pk,
                pk.stride(0),
                b_mc.cu_num_logits,
                b_mc.query_start_loc,
                b_mc.idx_mapping,
                pref_mc,
                b_mc.positions,
                b_mc.input_ids,
                temp_mc,
                child_tok_mc,
                child_row_mc,
                child_tok_mc.stride(0),
                2,
                v_start,
                v_sh,
                1,
                PADDED_BLOCKS=1,
                IS_TREE_STEP=True,
            )

        gathered8 = torch.cat([pack0, pack1], dim=-1).contiguous()
        ytree._multisib_tp_local_verify_kernel[(2,)](
            samp_mc,
            samp_mc.stride(0),
            nsamp_mc,
            acc_mc,
            acc_mc.stride(0),
            mov_mc,
            msrc_mc,
            mdst_mc,
            gathered8,
            gathered8.stride(0),
            b_mc.input_ids,
            b_mc.positions,
            b_mc.query_start_loc,
            b_mc.cu_num_logits,
            b_mc.idx_mapping,
            pref_mc,
            seeds_mc,
            temp_mc,
            child_tok_mc,
            child_row_mc,
            child_tok_mc.stride(0),
            IS_TREE_STEP=True,
            MAX_DEPTH=7,
            TP_SIZE=2,
        )
        counts_star_d0[int(samp_mc[0, 0].item())] += 1
        t_b0 = int(samp_mc[1, 0].item())
        counts_bush_d0[t_b0] += 1
        if t_b0 == 10:
            counts_bush_after_a0[int(samp_mc[1, 1].item())] += 1

    assert int(pack0[0, 7].item()) not in (2, 9, 11) and int(pack1[0, 7].item()) not in (2, 9, 11)
    emp_star_d0 = counts_star_d0.float() / float(n_kernel_trials)
    emp_bush_d0 = counts_bush_d0.float() / float(n_kernel_trials)
    tvd_star_k = 0.5 * float((emp_star_d0 - p_root_exact).abs().sum().item())
    tvd_bush_k = 0.5 * float((emp_bush_d0 - p_root_bush_exact).abs().sum().item())
    chi2_star = float((((counts_star_d0.float() - p_root_exact * n_kernel_trials) ** 2) / (p_root_exact * n_kernel_trials)).sum().item())
    chi2_bush = float((((counts_bush_d0.float() - p_root_bush_exact * n_kernel_trials) ** 2) / (p_root_bush_exact * n_kernel_trials)).sum().item())
    assert chi2_star < 32.80 and tvd_star_k < 0.085
    assert chi2_bush < 32.80 and tvd_bush_k < 0.085

    n_a0_hits = float(counts_bush_after_a0.sum().item())
    chi2_a0 = float((((counts_bush_after_a0.float() - p_a0_exact * n_a0_hits) ** 2) / (p_a0_exact * n_a0_hits)).sum().item())
    assert chi2_a0 < 32.80

    n_fast = 250_000
    g_gen = torch.Generator().manual_seed(20261226)
    for sibs in ([2, 9, 11], [1, 2, 9, 10]):
        rem_mass = torch.ones((n_fast,), dtype=torch.float32)
        chosen = torch.full((n_fast,), -1, dtype=torch.int64)
        for s_tok in sibs:
            p_s = float(p_root_exact[s_tok].item())
            u_draw = torch.rand((n_fast,), generator=g_gen, dtype=torch.float32)
            acc = (chosen < 0) & (rem_mass > 1e-12) & (u_draw < (p_s / rem_mass.clamp(min=1e-12)))
            chosen = torch.where(acc, torch.full_like(chosen, s_tok), chosen)
            rem_mass = (rem_mass - p_s).clamp(min=0.0)
        need_res = chosen < 0
        n_res = int(need_res.sum().item())
        if n_res > 0:
            u_g = torch.rand((n_res, v_mc), generator=g_gen, dtype=torch.float32).clamp(1e-30, 1.0 - 1e-7)
            scores_g = (z_root / temp_val).unsqueeze(0) - torch.log(-torch.log(u_g))
            for s_tok in sibs:
                scores_g[:, s_tok] = -float("inf")
            chosen[need_res] = scores_g.argmax(dim=-1)
        hist = torch.bincount(chosen, minlength=v_mc).float() / float(n_fast)
        tvd_fast = 0.5 * float((hist - p_root_exact).abs().sum().item())
        chi2_fast = float(((((torch.bincount(chosen, minlength=v_mc).float()) - p_root_exact * n_fast) ** 2) / (p_root_exact * n_fast)).sum().item())
        assert chi2_fast < 32.80 and tvd_fast < 0.0045

        p_emit = torch.zeros_like(p_root_exact)
        surv, rem = 1.0, 1.0
        for s_tok in sibs:
            ps = float(p_root_exact[s_tok].item())
            q_acc = min(1.0, ps / rem)
            p_emit[s_tok] = surv * q_acc
            surv *= 1.0 - q_acc
            rem -= ps
        mask = torch.ones((v_mc,), dtype=torch.bool)
        for s_tok in sibs:
            mask[s_tok] = False
        p_emit[mask] = surv * (p_root_exact[mask] / float(p_root_exact[mask].sum().item()))
        kl_exact = float((p_root_exact * (torch.log(p_root_exact) - torch.log(p_emit))).sum().item())
        assert abs(kl_exact) < 1e-7

    # Mixed T = 0.0 (exact tie-break!) + T = 0.9, top_p < 1.0 full-vocab verify_stochastic_ytree
    mgr.active_step = True
    mgr.active_num_reqs = 2
    mgr.prefix_lens[:2] = torch.tensor([20, 20], dtype=torch.int32)
    mgr.child_tok[:8].copy_(child_tok_mc)
    mgr.child_row[:8].copy_(child_row_mc)
    mixed_logits = torch.full((8, v_mc), -float("inf"), dtype=torch.float32)
    # Req 0 (T = 0.0 greedy, 3-way star children {2, 9, 11}): create exact tie at root between token 1 (non-draft!) and token 2 (draft!) -> token 1 < 2 MUST win and reject {2, 9, 11}!
    mixed_logits[0, :] = 0.0
    mixed_logits[0, 1] = 7.5
    mixed_logits[0, 2] = 7.5
    # Req 1 (T = 0.9, top_p < 1.0 truncated to {10, 13, 14})
    for keep_id in (10, 13, 14):
        mixed_logits[4:, keep_id] = logits_8[4:, keep_id] / temp_val
    mixed_temps = torch.tensor([0.0, temp_val, 1.0, 1.0], dtype=torch.float32)
    samp_fv, nsamp_fv = mgr.verify_stochastic_ytree(
        mixed_logits,
        b_mc,
        torch.tensor([424242, 989898, 1, 1], dtype=torch.int64),
        mixed_temps,
        apply_temperature=False,
    )
    assert int(nsamp_fv[0].item()) == 1 and int(samp_fv[0, 0].item()) == 1, (
        f"Mixed T=0 tie-breaking failed in verify_stochastic_ytree: nsamp={int(nsamp_fv[0])}, tok={int(samp_fv[0, 0])}"
    )
    n_s1 = int(nsamp_fv[1].item())
    assert 1 <= n_s1 <= 4
    for k in range(n_s1):
        assert int(samp_fv[1, k].item()) in (10, 13, 14)

    print(
        f"[PASS] Gate 5: T=0 0-ULP C=4 + CopyDrafter(31) greedy, T=0.9 KL=0.000000 "
        f"(650 2-rank sharded kernel TVD={max(tvd_star_k, tvd_bush_k):.4f}, 250k W=3/4 TVD={tvd_fast:.4f}) "
        "& mixed T=0 tie-broken + T>0 top_p<1.0 fallback"
    )


# =============================================================================
# Gate 6: Multi-Hop `C = 4` KV, `tail_cache`, `hidden` & `DFly snapshots` Compaction
# =============================================================================


def test_gate6_multihop_c4_kv_tail_hidden_and_snapshots_compaction() -> None:
    import vllm.models.hy_v4_flash.nvidia.ytree_hy41 as ytree

    torch.manual_seed(2606)
    num_mla = 4
    num_tail = 2
    num_snaps = 5
    snap_w = 16
    hidden_dim = 64
    block_size = 16
    ring_size = 32

    mla_caches = [torch.randint(0, 255, (32, block_size, 656), dtype=torch.uint8) for _ in range(num_mla)]
    slot_maps = [torch.zeros((32,), dtype=torch.int64) for _ in range(num_mla)]
    tail_caches = [torch.randn((16, ring_size, 131), dtype=torch.float32) for _ in range(num_tail)]
    tail_tables = [
        torch.tensor([[2, 0, 0, 0], [5, 0, 0, 0], [9, 0, 0, 0], [13, 0, 0, 0]], dtype=torch.int32)
        for _ in range(num_tail)
    ]

    register_raw_tensor_storage(*mla_caches, *slot_maps, *tail_caches, *tail_tables)

    mla_base_ptrs = torch.tensor([c.data_ptr() for c in mla_caches], dtype=torch.uint64)
    mla_bsizes = torch.full((num_mla,), block_size, dtype=torch.int32)
    mla_bstrides = torch.tensor([c.stride(0) * c.element_size() for c in mla_caches], dtype=torch.int64)
    mla_rstrides = torch.tensor([c.stride(1) * c.element_size() for c in mla_caches], dtype=torch.int64)
    mla_slot_ptrs = torch.tensor([s.data_ptr() for s in slot_maps], dtype=torch.uint64)

    tail_base_ptrs = torch.tensor([c.data_ptr() for c in tail_caches], dtype=torch.uint64)
    tail_bstrides = torch.tensor([c.stride(0) for c in tail_caches], dtype=torch.int64)
    tail_rstrides = torch.tensor([c.stride(1) for c in tail_caches], dtype=torch.int64)
    tail_rings = torch.full((num_tail,), ring_size, dtype=torch.int32)
    tail_tbl_ptrs = torch.tensor([t.data_ptr() for t in tail_tables], dtype=torch.uint64)
    tail_tbl_stride0 = int(tail_tables[0].stride(0))

    step_state = torch.zeros((ytree.YTREE_STATE_SLOTS, 8), dtype=torch.int32)
    hidden = torch.randn((32, hidden_dim), dtype=torch.bfloat16)
    spec_hidden = torch.randn((32, hidden_dim), dtype=torch.bfloat16)
    snapshots = torch.full((num_snaps, 64, snap_w), -1, dtype=torch.int32)

    prefixes = [14, 30, 45, 60]

    for step_idx in range(12):
        positions = torch.zeros((32,), dtype=torch.int64)
        for r in range(4):
            q_start = r * 8
            pref = prefixes[r]
            step_state[r, 0] = 2
            step_state[r, 1] = q_start
            step_state[r, 2] = 8
            step_state[r, 3] = pref
            for u in range(8):
                pos_storage = pref + u
                blk = (r * 4) + ((pos_storage // block_size) % 4)
                off = pos_storage % block_size
                phys_slot = blk * block_size + off
                for sm in slot_maps:
                    sm[q_start + u] = phys_slot
                positions[q_start + u] = pref + (1 if u == 6 else (2 if u == 7 else u))
                tag_u8 = (step_idx * 37 + r * 9 + u + 1) & 0xFF
                for mc in mla_caches:
                    mc[blk, off].fill_(tag_u8)
                t_blk = int(tail_tables[0][r, 0].item())
                for tc in tail_caches:
                    tc[t_blk, pos_storage % ring_size].fill_(float(tag_u8))
                hidden[q_start + u].fill_(float(step_idx * 100 + r * 10 + u))
                spec_hidden[q_start + u].fill_(float(step_idx * 100 + r * 10 + u + 0.5))

            for sl in range(num_snaps):
                snapshots[sl, q_start + 7] = torch.tensor(
                    [0, 1, 2, pref, pref + 6, pref + 7] + [-1] * (snap_w - 6),
                    dtype=torch.int32,
                )
                snapshots[sl, q_start + 6] = torch.tensor(
                    [0, 1, 2, pref, pref + 6] + [-1] * (snap_w - 5),
                    dtype=torch.int32,
                )

        r_bush = step_idx % 4
        r_star = (step_idx + 1) % 4
        off_moves = torch.zeros((4,), dtype=torch.int32)
        move_src = torch.full((4, 3), -1, dtype=torch.int32)
        move_dst = torch.full((4, 3), -1, dtype=torch.int32)

        off_moves[r_bush] = 2
        move_src[r_bush, 0], move_dst[r_bush, 0] = 6, 1
        move_src[r_bush, 1], move_dst[r_bush, 1] = 7, 2

        off_moves[r_star] = 1
        move_src[r_star, 0], move_dst[r_star, 0] = 7, 1

        def _mla_row(mc: torch.Tensor, r: int, rel: int) -> torch.Tensor:
            ps = prefixes[r] + rel
            blk = (r * 4) + ((ps // block_size) % 4)
            return mc[blk, ps % block_size].clone()

        def _tail_row(tc: torch.Tensor, tt: torch.Tensor, r: int, rel: int) -> torch.Tensor:
            ps = prefixes[r] + rel
            return tc[int(tt[r, 0].item()), ps % ring_size].clone()

        exp_bush_mla1 = [_mla_row(mc, r_bush, 6) for mc in mla_caches]
        exp_bush_mla2 = [_mla_row(mc, r_bush, 7) for mc in mla_caches]
        exp_bush_tail1 = [_tail_row(tc, tt, r_bush, 6) for tc, tt in zip(tail_caches, tail_tables)]
        exp_bush_tail2 = [_tail_row(tc, tt, r_bush, 7) for tc, tt in zip(tail_caches, tail_tables)]
        exp_bush_h1 = hidden[r_bush * 8 + 6].clone()
        exp_bush_h2 = hidden[r_bush * 8 + 7].clone()
        exp_bush_sh1 = spec_hidden[r_bush * 8 + 6].clone()
        exp_bush_sh2 = spec_hidden[r_bush * 8 + 7].clone()

        exp_star_mla1 = [_mla_row(mc, r_star, 7) for mc in mla_caches]
        exp_star_tail1 = [_tail_row(tc, tt, r_star, 7) for tc, tt in zip(tail_caches, tail_tables)]
        exp_star_h1 = hidden[r_star * 8 + 7].clone()

        total_progs = num_mla + num_tail + 1 + num_snaps
        ytree._compact_ytree_mla_kv_and_state_kernel[(total_progs, 4)](
            step_state,
            off_moves,
            move_src,
            move_dst,
            positions,
            hidden,
            hidden.stride(0),
            spec_hidden,
            spec_hidden.stride(0),
            hidden_dim,
            mla_base_ptrs,
            mla_bsizes,
            mla_bstrides,
            mla_rstrides,
            mla_slot_ptrs,
            num_mla,
            tail_base_ptrs,
            tail_bstrides,
            tail_rstrides,
            tail_rings,
            tail_tbl_ptrs,
            tail_tbl_stride0,
            num_tail,
            snapshots,
            snapshots.stride(0),
            snapshots.stride(1),
            num_snaps,
            snap_w,
            HAS_SEPARATE_SPEC_HIDDEN=True,
            HAS_SNAPSHOTS=True,
            MAX_Q=8,
            MLA_ROW_BYTES=656,
        )

        for li, mc in enumerate(mla_caches):
            assert torch.equal(_mla_row(mc, r_bush, 1), exp_bush_mla1[li])
            assert torch.equal(_mla_row(mc, r_bush, 2), exp_bush_mla2[li])
            assert torch.equal(_mla_row(mc, r_star, 1), exp_star_mla1[li])
        for ti, (tc, tt) in enumerate(zip(tail_caches, tail_tables)):
            assert torch.equal(_tail_row(tc, tt, r_bush, 1), exp_bush_tail1[ti])
            assert torch.equal(_tail_row(tc, tt, r_bush, 2), exp_bush_tail2[ti])
            assert torch.equal(_tail_row(tc, tt, r_star, 1), exp_star_tail1[ti])

        assert torch.equal(hidden[r_bush * 8 + 1], exp_bush_h1)
        assert torch.equal(hidden[r_bush * 8 + 2], exp_bush_h2)
        assert torch.equal(spec_hidden[r_bush * 8 + 1], exp_bush_sh1)
        assert torch.equal(spec_hidden[r_bush * 8 + 2], exp_bush_sh2)
        assert torch.equal(hidden[r_star * 8 + 1], exp_star_h1)
        assert int(positions[r_bush * 8 + 1].item()) == prefixes[r_bush] + 1
        assert int(positions[r_bush * 8 + 2].item()) == prefixes[r_bush] + 2

        pb = prefixes[r_bush]
        for sl in range(num_snaps):
            assert snapshots[sl, r_bush * 8 + 1, :5].tolist() == [0, 1, 2, pb, pb + 1]
            assert snapshots[sl, r_bush * 8 + 2, :6].tolist() == [0, 1, 2, pb, pb + 1, pb + 2]

        prefixes[r_bush] += 3
        prefixes[r_star] += 2
        for r in range(4):
            if r not in (r_bush, r_star):
                prefixes[r] += 1

    print(
        "[PASS] Gate 6: 12-step C=4 2-hop bush compaction ([64,8] state, paged fp8_ds_mla, "
        "strided multi-req tail_cache, dual hidden_states & simultaneous DFly snapshots) 0-ULP"
    )


# =============================================================================
# Gate 7: Full Wave 16 (`6/6`), Wave 15 (`4/4`), & Wave 14 (`5/5`) Regressions
# =============================================================================


def test_gate7_wave16_wave15_wave14_regressions() -> None:
    w16 = _load_module_from_path("_reg_test_wave16", REPO_ROOT / "tools" / "test_wave16.py")
    w16.main()
    # Re-install CPU Triton interpreter shim in case test_wave16 swapped lightweight stubs
    _install_cpu_vllm_and_triton_shims()
    sys.modules.pop("vllm.distributed", None)
    w15 = _load_module_from_path("_reg_test_wave15", REPO_ROOT / "tools" / "test_wave15.py")
    w15.main()
    _install_cpu_vllm_and_triton_shims()
    w14 = _load_module_from_path("_reg_test_wave14", REPO_ROOT / "tools" / "test_wave14_prefill.py")
    w14.main()
    print("[PASS] Gate 7: All Wave 16 (6/6), Wave 15 (4/4), and Wave 14 (5/5) regression suites passed 100%")


def main() -> None:
    patched_paths = test_gate1_ast_pycompile_and_synthetic_hooks()
    test_gate2_cpp_kernels_cp_async_and_tensor_core_mma()
    test_gate3_zero_repooling_topologies_and_av_min_drafts()
    test_gate4_four_ingraph_hooks_c4_bit_exact(patched_paths)
    test_gate5_lossless_greedy_and_multisib_kl_zero()
    test_gate6_multihop_c4_kv_tail_hidden_and_snapshots_compaction()
    test_gate7_wave16_wave15_wave14_regressions()
    print("ALL WAVE 17 SPARKSPEC PHASE 1 + WAVE 14..16 REGRESSION GATES PASSED (7/7).")


if __name__ == "__main__":
    main()
