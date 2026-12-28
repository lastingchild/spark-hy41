# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Zero-spill AOT SM121 native CopyDrafter hybrid for Tencent Hy4.1-flash
(`min_match=16, max_drafts=31, initial_drafts=8`).

Couples per-request N-gram history suffix matching (`torch.ops.hy41_sm121`
`copy_match_hy41` / `copy_alloc_hy41` / `copy_apply_hy41`) with DFly2.1 and
`AdaptiveVerificationManager`:
  - Each request matches strictly within its own committed token history
    `req_states.all_token_ids.gpu[slot, :total_len]` (zero cross-request state).
  - When a request enters a confirmed wide copy burst (`scheduled_drafts > 7`
    for all requests in the batch) and `copy_alloc_hy41` proves
    `offered * estimate >= 7.0`, `DFly2.1`'s 5-layer `propose()` is skipped
    completely (`0.00 ms` drafter time, `0 B` drafter weight reads) with 100%
    bit-identical proposal selection.
  - Verification always commits only target-verified tokens (`0` ULP text drift).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.states import RequestState

COPY_CHUNKS = 32
COPY_MAX_LEVEL = 256
COPY_STATE_COLS = 2
COPY_CHOSEN_COLS = 3


def spark_hy41_copy_drafter_enabled() -> bool:
    return os.environ.get("SPARK_HY41_COPY_DRAFTER", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def spark_hy41_copy_max_drafts() -> int:
    return max(7, min(31, int(os.environ.get("SPARK_HY41_COPY_MAX_DRAFTS", "31"))))


def spark_hy41_copy_min_match() -> int:
    return max(8, min(64, int(os.environ.get("SPARK_HY41_COPY_MIN_MATCH", "16"))))


def spark_hy41_copy_initial_drafts() -> int:
    return max(4, min(16, int(os.environ.get("SPARK_HY41_COPY_INITIAL_DRAFTS", "8"))))


def compute_copy_levels(min_match: int) -> tuple[int, ...]:
    levels: list[int] = []
    cur = int(min_match)
    while cur <= COPY_MAX_LEVEL and len(levels) < 6:
        levels.append(cur)
        cur *= 2
    if not levels:
        levels.append(min(max(1, int(min_match)), COPY_MAX_LEVEL))
    return tuple(levels)


class Hy41CopyDrafter:
    """Zero-spill SM121 CUDA CopyDrafter beside DFly2.1 (`max_drafts <= 31`)."""

    def __init__(
        self,
        req_states: RequestState,
        num_draft_steps: int,
        device: torch.device,
        *,
        min_match: int | None = None,
        initial_drafts: int | None = None,
    ) -> None:
        self.req_states = req_states
        self.device = device
        self.num_draft_steps = int(num_draft_steps)
        self.lookahead = int(req_states.num_speculative_steps)
        self.min_match = (
            spark_hy41_copy_min_match() if min_match is None else int(min_match)
        )
        self.initial = (
            spark_hy41_copy_initial_drafts()
            if initial_drafts is None
            else int(initial_drafts)
        )
        self.levels = compute_copy_levels(self.min_match)
        self.num_levels = len(self.levels)

        max_reqs = int(req_states.max_num_reqs)
        self.int_state = torch.zeros(
            (max_reqs, COPY_STATE_COLS), dtype=torch.int32, device=device
        )
        self.float_state = torch.zeros(
            (max_reqs, COPY_STATE_COLS), dtype=torch.float32, device=device
        )
        self.sources = torch.full(
            (max_reqs, COPY_CHUNKS, self.num_levels),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.drafts = torch.full(
            (max_reqs, self.lookahead), -1, dtype=torch.int64, device=device
        )
        self.confidences = torch.zeros(
            (max_reqs, self.lookahead), dtype=torch.float32, device=device
        )
        self.planned = torch.zeros_like(self.confidences)
        self._zero_dfly_drafts = torch.full(
            (max_reqs, self.num_draft_steps), -1, dtype=torch.int64, device=device
        )
        self._zero_dfly_confs = torch.zeros(
            (max_reqs, self.num_draft_steps), dtype=torch.float32, device=device
        )

        self._ring_size = 3
        self._ring_idx = 0
        self._alloc_buffers = [
            CpuGpuBuffer(max_reqs, dtype=torch.int32, device=device)
            for _ in range(self._ring_size)
        ]
        self._ring_events = [
            torch.cuda.Event(blocking=False) for _ in range(self._ring_size)
        ]
        self._ring_event_armed = [False] * self._ring_size
        self.alloc = self._alloc_buffers[0].gpu

        self.chosen = torch.zeros(
            (max_reqs, COPY_CHOSEN_COLS), dtype=torch.int32, device=device
        )
        self.estimates = torch.zeros(max_reqs, dtype=torch.float32, device=device)
        self._no_drafts = torch.zeros(max_reqs, dtype=torch.int32, device=device)

        # Device->pinned-host scalar checked ONLY when `all(scheduled_drafts > num_draft_steps)`
        # so normal DFly2.1 decode steps incur 0 GPU->CPU syncs.
        self._skip_dfly_flag = CpuGpuBuffer(1, dtype=torch.int32, device=device)
        self._skip_dfly_event = torch.cuda.Event(blocking=False)
        self._skip_check_armed = False
        self._new_rows: list[int] = []

    def add_request(self, req_idx: int) -> None:
        self._new_rows.append(int(req_idx))

    def apply_staged_writes(self) -> None:
        if self._new_rows:
            rows = async_tensor_h2d(
                self._new_rows, dtype=torch.int64, device=self.device
            )
            self.int_state.index_fill_(0, rows, 0)
            self.float_state.index_fill_(0, rows, 0.0)
            self._new_rows.clear()

    def prepare_alloc(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        verified: torch.Tensor | None,
        *,
        scheduled_drafts_np: np.ndarray | None = None,
        allow_skip_dfly: bool = True,
    ) -> None:
        self._ring_idx = (self._ring_idx + 1) % self._ring_size
        if self._ring_event_armed[self._ring_idx]:
            torch.cuda.current_stream(self.device).wait_event(
                self._ring_events[self._ring_idx]
            )
            self._ring_event_armed[self._ring_idx] = False
        self.alloc = self._alloc_buffers[self._ring_idx].gpu
        num_reqs = int(idx_mapping.shape[0])
        if num_reqs <= 0:
            self._skip_check_armed = False
            return
        if verified is None:
            verified_i32 = self._no_drafts[:num_reqs]
        else:
            verified_i32 = verified[:num_reqs]
            if verified_i32.dtype != torch.int32:
                verified_i32 = verified_i32.to(dtype=torch.int32)
            if not verified_i32.is_contiguous():
                verified_i32 = verified_i32.contiguous()

        num_sampled_i32 = num_sampled[:num_reqs]
        if num_sampled_i32.dtype != torch.int32:
            num_sampled_i32 = num_sampled_i32.to(dtype=torch.int32)
        if not num_sampled_i32.is_contiguous():
            num_sampled_i32 = num_sampled_i32.contiguous()

        check_skip = bool(
            allow_skip_dfly
            and scheduled_drafts_np is not None
            and scheduled_drafts_np.size == num_reqs
            and np.all(scheduled_drafts_np > self.num_draft_steps)
        )
        self._skip_check_armed = check_skip
        skip_out = self._skip_dfly_flag.gpu if check_skip else None
        if check_skip:
            self._skip_dfly_flag.np[0] = 0

        total_len = self.req_states.total_len.gpu
        sources = self.sources[:num_reqs]
        torch.ops.hy41_sm121.copy_match_hy41(
            idx_mapping,
            self.req_states.all_token_ids.gpu,
            total_len,
            sources,
            self.min_match,
            self.lookahead,
        )
        torch.ops.hy41_sm121.copy_alloc_hy41(
            idx_mapping,
            total_len,
            sources,
            num_sampled_i32,
            verified_i32,
            verified_i32,
            self.int_state,
            self.float_state,
            self.chosen[:num_reqs],
            self.estimates[:num_reqs],
            self.alloc[:num_reqs],
            skip_out,
            self.lookahead,
            self.num_draft_steps,
            self.initial,
        )
        if check_skip:
            self._skip_dfly_flag.copy_to_cpu()
            self._skip_dfly_event.record(torch.cuda.current_stream(self.device))

    def should_skip_dfly(self) -> bool:
        """Return True iff every request in the current batch is in an active
        wide copy burst whose expected yield already beats DFly2.1's theoretical
        upper bound (`offered * estimate >= num_draft_steps`)."""
        if not self._skip_check_armed:
            return False
        self._skip_check_armed = False
        self._skip_dfly_event.synchronize()
        return bool(int(self._skip_dfly_flag.np[0]) == 1)

    def attach_async_output(
        self,
        async_output: Any,
        num_reqs: int,
        copy_stream: torch.cuda.Stream,
        main_stream: torch.cuda.Stream,
    ) -> None:
        idx = self._ring_idx
        attach_fn = getattr(async_output, "attach_copy_draft_alloc", None)
        if attach_fn is not None:
            attach_fn(
                self._alloc_buffers[idx],
                copy_stream,
                main_stream,
                num_reqs=num_reqs,
                alloc_event=self._ring_events[idx],
            )
            self._ring_event_armed[idx] = True

    def propose(
        self,
        idx_mapping: torch.Tensor,
        dfly_drafts: torch.Tensor | None,
        dfly_confidences: torch.Tensor | None,
        *,
        force_copy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_reqs = int(idx_mapping.shape[0])
        drafts = self.drafts[:num_reqs]
        confidences = self.confidences[:num_reqs]
        planned = self.planned[:num_reqs]
        if force_copy or dfly_drafts is None:
            d_in = self._zero_dfly_drafts[:num_reqs]
        else:
            d_in = dfly_drafts[:num_reqs, : self.num_draft_steps]
            if d_in.dtype != torch.int64:
                d_in = d_in.to(dtype=torch.int64)
            if d_in.stride(-1) != 1:
                d_in = d_in.contiguous()
        if force_copy or dfly_confidences is None:
            c_in = self._zero_dfly_confs[:num_reqs]
        else:
            c_in = dfly_confidences[:num_reqs, : self.num_draft_steps]
            if c_in.dtype != torch.float32:
                c_in = c_in.to(dtype=torch.float32)
            if c_in.stride(-1) != 1:
                c_in = c_in.contiguous()
        torch.ops.hy41_sm121.copy_apply_hy41(
            idx_mapping,
            self.req_states.all_token_ids.gpu,
            self.chosen[:num_reqs],
            self.estimates[:num_reqs],
            self.int_state,
            d_in,
            c_in,
            drafts,
            confidences,
            planned,
            bool(force_copy),
        )
        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (
            get_active_sparse_prob_draft_state,
        )
        _sp_state = get_active_sparse_prob_draft_state()
        if _sp_state is not None and _sp_state.enabled:
            if force_copy or dfly_drafts is None:
                _sp_state.clear_batch_slots(idx_mapping)
            else:
                _sp_state.mask_copy_overrides(idx_mapping, self.int_state)
        return drafts, confidences, planned
