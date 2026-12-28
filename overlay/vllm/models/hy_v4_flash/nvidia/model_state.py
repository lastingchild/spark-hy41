# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Worker ModelState for Hy4.1-flash: DeepseekV41ModelState + GLP row marking.

Subclasses ``DeepseekV41ModelState`` so FlashEngram's ``lookback_token_ids``
(depth=2 trigram context across chunked prefill & decode) and SWA bounded
replay remain active while adding per-request UVA-backed GLP row marking.
Intentionally does NOT override ``prepare_attn`` beyond ``DeepseekV41ModelState``
so full compact CUDA-graph capture eligibility is preserved.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from vllm import weightless
from vllm.config import VllmConfig
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.states import RequestState


class HYV4FlashModelState(DeepseekV41ModelState):
    """DeepseekV41ModelState plus GPU row marking when GLP steering is active."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.steering = next(
            (
                getattr(module, "glp", None)
                for module in model.modules()
                if getattr(module, "glp", None) is not None
            ),
            None,
        )
        self.steered_requests: UvaBackedTensor | None = None
        self._steered_req_ids: set[str] = set()
        self._prompt_lp_req_ids: set[str] = set()
        self._steering_rows_dirty_len: int = 0
        if self.steering is not None:
            self.steered_requests = UvaBackedTensor(self.max_num_reqs, torch.int32)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        sp = getattr(new_req_data, "sampling_params", None)
        if getattr(sp, "prompt_logprobs", None) is not None or bool(
            getattr(sp, "prompt_logprob_token_ids", None)
        ):
            self._prompt_lp_req_ids.add(new_req_data.req_id)
        else:
            self._prompt_lp_req_ids.discard(new_req_data.req_id)
        if self.steered_requests is not None:
            steered = weightless.is_marked(new_req_data.sampling_params)
            self.steered_requests.np[req_index] = int(steered)
            if steered:
                self._steered_req_ids.add(new_req_data.req_id)
            else:
                self._steered_req_ids.discard(new_req_data.req_id)

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self._steered_req_ids.discard(req_id)
        self._prompt_lp_req_ids.discard(req_id)

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self.steering is not None:
            num_reqs = input_batch.num_reqs
            num_tokens_padded = input_batch.num_tokens_after_padding
            if self._steered_req_ids:
                has_steered = any(
                    req_id in self._steered_req_ids
                    for req_id in input_batch.req_ids[:num_reqs]
                )
            else:
                idx_np = getattr(input_batch, "idx_mapping_np", None)
                has_steered = bool(
                    idx_np is not None
                    and self.steered_requests is not None
                    and self.steered_requests.np[idx_np[:num_reqs]].any()
                )
            self.steering.step_active = has_steered
            if has_steered and self.steered_requests is not None:
                from vllm.models.hy_v4_flash.tilelang_glp import mark_rows

                mark_rows(
                    self.steering.step_rows(num_tokens_padded),
                    input_batch.idx_mapping[:num_reqs],
                    input_batch.query_start_loc[: num_reqs + 1],
                    self.steered_requests.copy_to_uva(),
                )
                self._steering_rows_dirty_len = max(
                    self._steering_rows_dirty_len,
                    num_tokens_padded,
                )
            elif self._steering_rows_dirty_len > 0:
                self.steering.rows[: self._steering_rows_dirty_len].zero_()
                self._steering_rows_dirty_len = 0
        return model_inputs
