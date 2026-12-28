#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Fail-closed surgical hook installer for spark-hy41 on top of vllm/vllm-openai:hy41-flash.

Verified against literal container rootfs (sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1).
Wires:
  1. vllm/envs.py: WEIGHTLESS_STEER_*, VLLM_ROCE_ALLREDUCE, VLLM_SHARE_PYNCCL_COMMS
  2. vllm/v1/core/kv_cache_utils.py: prefix-cache block hash isolation (MLA KV + IndexPoolCache)
  3. vllm/entrypoints/{serve/engine,openai/chat_completion,openai/completion}/serving.py:
     dual-alias GLP request marking & sampling defaults (covers Anthropic /v1/messages via inheritance)
  4. vllm/distributed/device_communicators/cuda_communicator.py:
     SparkNet v0.9.4 one-shot + Zero-SM DirectMesh RoCEv2 + TP2 commutative PyNCCL >2 MiB dispatch
  5. vllm/utils/{mem_utils,gc_utils}.py + vllm/v1/worker/gpu_worker.py:
     GB10 UMA host-heap trim (malloc_trim + c10::mi_collect), CPU 19/18/9 core isolation,
     AOT hy41_sm121_ops.so preload, and L2 discard warmup
  6. vllm/v1/worker/gpu/sample/prompt_logprob.py:
     fixed 128-row padded chunking to prevent UMA allocator fragmentation on 32K teacher-forced NLL
  7. vllm/models/hy_v4/{dfly_config.py,nvidia/dfly.py} + spec_decode/dfly/config.py:
     ModelOpt NVFP4 + DFly2.1 draft quant fix, logit_correction_num_slots clamp, and
     SPARK_HY41_DFLY_ONLOAD_FP8=1 in-memory PTPC FP8 draft quantization
  8. vllm/models/hy_v4/nvidia/moe.py + quantization/modelopt.py:
     SPARK_HY41_BF16_ROUTER_GEMM (SM121 cuBLAS BF16->FP32 Tensor Core router) and
     SPARK_HY41_NVFP4_MOE_MODE (w4a16 Marlin KL=0.0179 vs w4a4 Cutlass/FlashInfer vs per_token)
  9. vllm/models/hy_v4_flash/nvidia/model.py + vllm/models/hy_v4/nvidia/model.py:
     HYV4FlashModelState (DeepseekV41ModelState subclass), fused + unfused GLP iHC steering,
     and GLPActivationCapture at hc_fold_pre_engram
  10. Zero-spill SM121 layer kernel hooks (`vllm.models.hy_v4_flash.nvidia.sm121_ops`):
     - `sm120.py`: `sink_mla_extend_bf16` (32h SWA + 16h Sparse prefill extend with `-1` chunk compaction)
     - `fused_allreduce_rms_norm.py` + `hy_v4_flash/nvidia/{attention,moe}.py`:
       `roce_oneshot_allreduce_rmsnorm_bf16` (1-launch SparkNet one-shot AllReduce + H=3072 RMSNorm)
     - `grouped_topk_router.py` + `fused_topk_bias_router.py`: `topk16_sigmoid_bias_512`
     - `fused_sigmoid_gate_mul.py`: `fused_sigmoid_gate_mul_bf16`
     - `engram_ops.py`: `engram_lookup_norm_bf16` + `engram_gated_update_bf16`
"""

from __future__ import annotations

import sys
from pathlib import Path


def _patch_once(path: Path, marker: str, target: str, replacement: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        print(f"[skip] already patched ({marker[:36]}): {path}")
        return
    if target not in text:
        raise RuntimeError(f"Anchor not found in {path}: {target[:160]!r}")
    if text.count(target) != 1:
        raise RuntimeError(
            f"Anchor not unique ({text.count(target)}x) in {path}: {target[:120]!r}"
        )
    path.write_text(text.replace(target, replacement, 1), encoding="utf-8")
    print(f"[ok] patched: {path}")


def patch_envs(vllm_root: Path) -> None:
    p = vllm_root / "envs.py"
    text = p.read_text(encoding="utf-8")
    if "WEIGHTLESS_STEER_PATH" in text:
        print(f"[skip] already patched: {p}")
        return
    anchor = "environment_variables: dict[str, Callable[[], Any]] = {"
    if anchor not in text:
        raise RuntimeError(f"Cannot locate environment_variables dict in {p}")
    extra_entries = [
        '    "WEIGHTLESS_STEER_PATH": lambda: os.getenv("WEIGHTLESS_STEER_PATH") or None,',
        '    "WEIGHTLESS_STEER_MODEL": lambda: os.getenv("WEIGHTLESS_STEER_MODEL") or None,',
        '    "WEIGHTLESS_STEER_ALPHA": lambda: os.getenv("WEIGHTLESS_STEER_ALPHA") or None,',
        '    "WEIGHTLESS_STEER_GENERATION_DEFAULTS": lambda: (',
        '        os.getenv("WEIGHTLESS_STEER_GENERATION_DEFAULTS") or None',
        "    ),",
        '    "SPARK_HY41_DFLY_WEIGHTS_OVERRIDE": lambda: (',
        '        os.getenv("SPARK_HY41_DFLY_WEIGHTS_OVERRIDE") or None',
        "    ),",
        '    "SPARK_HY41_DFLY_OVERRIDE_STRICT": lambda: bool(',
        '        int(os.getenv("SPARK_HY41_DFLY_OVERRIDE_STRICT", "1"))',
        "    ),",
        '    "SPARK_HY41_DFLY_ACI": lambda: os.getenv("SPARK_HY41_DFLY_ACI", "auto"),',
        '    "SPARK_HY41_DFLY_ACI_SIDECAR": lambda: (',
        '        os.getenv("SPARK_HY41_DFLY_ACI_SIDECAR") or None',
        "    ),",
    ]
    if '"VLLM_ROCE_ALLREDUCE":' not in text:
        extra_entries.append(
            '    "VLLM_ROCE_ALLREDUCE": lambda: bool(int(os.getenv("VLLM_ROCE_ALLREDUCE", "0"))),'
        )
    if '"VLLM_SHARE_PYNCCL_COMMS":' not in text:
        extra_entries.append(
            '    "VLLM_SHARE_PYNCCL_COMMS": lambda: bool(int(os.getenv("VLLM_SHARE_PYNCCL_COMMS", "0"))),'
        )
    add_dict = anchor + "\n" + "\n".join(extra_entries)
    p.write_text(text.replace(anchor, add_dict, 1), encoding="utf-8")
    print(f"[ok] patched: {p}")


def patch_kv_cache_utils(vllm_root: Path) -> None:
    p = vllm_root / "v1" / "core" / "kv_cache_utils.py"
    text = p.read_text(encoding="utf-8")
    if "weightless.BLOCK_HASH_KEY" in text:
        print(f"[skip] already patched: {p}")
        return
    imp_anchor = "import vllm.envs as envs"
    if imp_anchor in text:
        text = text.replace(imp_anchor, imp_anchor + "\nfrom vllm import weightless", 1)
    else:
        text = "from vllm import weightless\n" + text
    salt_target = (
        "    cache_salt_keys: list[tuple[str, str]] = (\n"
        '        [("cache_salt", request.cache_salt)]\n'
        "        if (start_token_idx == 0 and request.cache_salt)\n"
        "        else []\n"
        "    )"
    )
    if salt_target not in text:
        raise RuntimeError(f"Cannot locate cache_salt_keys block in {p}")
    salt_replacement = (
        "    cache_salt_keys: list[tuple[str, ...]] = (\n"
        '        [("cache_salt", request.cache_salt)]\n'
        "        if (start_token_idx == 0 and request.cache_salt)\n"
        "        else []\n"
        "    )\n"
        "    if start_token_idx == 0 and weightless.is_marked(request.sampling_params):\n"
        "        cache_salt_keys.append(weightless.BLOCK_HASH_KEY)"
    )
    text = text.replace(salt_target, salt_replacement, 1)
    p.write_text(text, encoding="utf-8")
    print(f"[ok] patched: {p}")


def patch_entrypoints(vllm_root: Path) -> None:
    # 1. BaseServing
    p_base = vllm_root / "entrypoints" / "serve" / "engine" / "serving.py"
    _patch_once(
        p_base,
        "from vllm import PromptType, SamplingParams, envs, weightless",
        "from vllm import PromptType, SamplingParams, envs",
        "from typing import Any, ClassVar\nfrom vllm import PromptType, SamplingParams, envs, weightless",
    )
    _patch_once(
        p_base,
        "serves_steered_model: ClassVar[bool] = False",
        "class BaseServing:\n    def __init__(",
        "class BaseServing:\n    serves_steered_model: ClassVar[bool] = False\n\n    def __init__(",
    )
    _patch_once(
        p_base,
        "if weightless.is_steered_model(request.model)",
        "        error_response = None\n\n        if self._is_model_supported(request.model):",
        "        error_response = None\n\n"
        "        if weightless.is_steered_model(request.model) and (\n"
        '            not self.serves_steered_model or getattr(request, "use_beam_search", False)\n'
        "        ):\n"
        "            return self.create_error_response(\n"
        '                message=f"The model `{request.model}` is served by chat completions, "\n'
        '                "completions, responses and messages, without beam search.",\n'
        '                param="model",\n'
        "            )\n"
        "        if self._is_model_supported(request.model):",
    )
    _patch_once(
        p_base,
        "def _mark_steering(",
        "    def _is_model_supported(self, model_name: str | None) -> bool:",
        "    def _default_sampling_params_for(self, request: AnyRequest) -> dict[str, Any]:\n"
        "        return weightless.sampling_defaults(\n"
        '            getattr(request, "model", None), self.default_sampling_params\n'
        "        )\n\n"
        "    def _mark_steering(\n"
        "        self, request: AnyRequest, sampling_params: SamplingParams | BeamSearchParams\n"
        "    ) -> None:\n"
        "        if weightless.steered_model() is None or not isinstance(\n"
        "            sampling_params, SamplingParams\n"
        "        ):\n"
        "            return\n"
        "        sampling_params.extra_args = weightless.mark(\n"
        "            sampling_params.extra_args, weightless.is_steered_model(request.model)\n"
        "        )\n\n"
        "    def _served_model_name(\n"
        "        self, request: AnyRequest, lora_request: LoRARequest | None\n"
        "    ) -> str:\n"
        "        if lora_request is None and weightless.is_steered_model(request.model):\n"
        "            return request.model\n"
        "        return self.models.model_name(lora_request)\n\n"
        "    def _is_model_supported(self, model_name: str | None) -> bool:",
    )

    # 2. OpenAIServingChat (and AnthropicServingMessages via inheritance)
    p_chat = vllm_root / "entrypoints" / "openai" / "chat_completion" / "serving.py"
    _patch_once(
        p_chat,
        "serves_steered_model = True",
        "    async def create_chat_completion(\n",
        "    serves_steered_model = True\n\n    async def create_chat_completion(\n",
    )
    _patch_once(
        p_chat,
        "self._served_model_name(request, lora_request)",
        "        lora_request = self._maybe_get_adapters(request, supports_default_mm_loras=True)\n\n"
        "        model_name = self.models.model_name(lora_request)",
        "        lora_request = self._maybe_get_adapters(request, supports_default_mm_loras=True)\n\n"
        "        model_name = self._served_model_name(request, lora_request)",
    )
    _patch_once(
        p_chat,
        "self._mark_steering(request, sampling_params)",
        "            else:\n"
        "                sampling_params = request.to_sampling_params(\n"
        "                    max_tokens,\n"
        "                    self.default_sampling_params,\n"
        "                )\n",
        "            else:\n"
        "                sampling_params = request.to_sampling_params(\n"
        "                    max_tokens,\n"
        "                    self._default_sampling_params_for(request),\n"
        "                )\n"
        "            self._mark_steering(request, sampling_params)\n",
    )

    # 3. OpenAIServingCompletion
    p_comp = vllm_root / "entrypoints" / "openai" / "completion" / "serving.py"
    _patch_once(
        p_comp,
        "serves_steered_model = True",
        "    async def create_completion(\n",
        "    serves_steered_model = True\n\n    async def create_completion(\n",
    )
    _patch_once(
        p_comp,
        "self._mark_steering(request, sampling_params)",
        "            else:\n"
        "                sampling_params = request.to_sampling_params(\n"
        "                    max_tokens,\n"
        "                    self.default_sampling_params,\n"
        "                )\n"
        "                if len(engine_inputs) > 1:\n"
        "                    self._set_prompt_transfer_id(sampling_params, i)\n",
        "            else:\n"
        "                sampling_params = request.to_sampling_params(\n"
        "                    max_tokens,\n"
        "                    self._default_sampling_params_for(request),\n"
        "                )\n"
        "                if len(engine_inputs) > 1:\n"
        "                    self._set_prompt_transfer_id(sampling_params, i)\n"
        "            self._mark_steering(request, sampling_params)\n",
    )
    _patch_once(
        p_comp,
        "self._served_model_name(request, lora_request)",
        "        result_generator = merge_async_iterators(*generators)\n\n"
        "        model_name = self.models.model_name(lora_request)",
        "        result_generator = merge_async_iterators(*generators)\n\n"
        "        model_name = self._served_model_name(request, lora_request)",
    )

    # 4. OpenAIServingResponses & ServingTokenization (fail-safe when present in rootfs)
    p_resp = vllm_root / "entrypoints" / "openai" / "responses" / "serving.py"
    if p_resp.is_file():
        r_txt = p_resp.read_text(encoding="utf-8")
        if "serves_steered_model = True" not in r_txt:
            t_cls = "class OpenAIServingResponses("
            t_mn = "        lora_request = self._maybe_get_adapters(request)\n        model_name = self.models.model_name(lora_request)"
            t_sp = (
                "            sampling_params = request.to_sampling_params(\n"
                "                default_max_tokens, self.default_sampling_params\n"
                "            )\n"
            )
            if t_cls in r_txt and t_mn in r_txt and t_sp in r_txt:
                idx_nl = r_txt.find("\n", r_txt.find(t_cls))
                if idx_nl != -1:
                    r_txt = (
                        r_txt[: idx_nl + 1]
                        + "    serves_steered_model = True\n"
                        + r_txt[idx_nl + 1 :]
                    )
                    r_txt = r_txt.replace(
                        t_mn,
                        "        lora_request = self._maybe_get_adapters(request)\n"
                        "        model_name = self._served_model_name(request, lora_request)",
                        1,
                    )
                    r_txt = r_txt.replace(
                        t_sp,
                        "            sampling_params = request.to_sampling_params(\n"
                        "                default_max_tokens, self._default_sampling_params_for(request)\n"
                        "            )\n"
                        "            self._mark_steering(request, sampling_params)\n",
                        1,
                    )
                    p_resp.write_text(r_txt, encoding="utf-8")
                    print(f"[ok] patched: {p_resp}")

    p_tok = vllm_root / "entrypoints" / "serve" / "tokenize" / "serving.py"
    if p_tok.is_file():
        t_txt = p_tok.read_text(encoding="utf-8")
        if (
            "serves_steered_model = True" not in t_txt
            and "class ServingTokenization(BaseServing):\n" in t_txt
        ):
            t_txt = t_txt.replace(
                "class ServingTokenization(BaseServing):\n",
                "class ServingTokenization(BaseServing):\n    serves_steered_model = True\n",
                1,
            )
            p_tok.write_text(t_txt, encoding="utf-8")
            print(f"[ok] patched: {p_tok}")


def patch_cuda_communicator(vllm_root: Path) -> None:
    p = vllm_root / "distributed" / "device_communicators" / "cuda_communicator.py"
    _patch_once(
        p,
        "_SHARED_ROCE: dict[tuple, list] = {}",
        "NCCL_DIRECT_SYMM_RS_OUTPUT_MIN_VERSION = 22902\n",
        "NCCL_DIRECT_SYMM_RS_OUTPUT_MIN_VERSION = 22902\n\n"
        "import os\n\n"
        "_SHARED_PYNCCL: dict[tuple, list] = {}\n"
        "_SHARED_ROCE: dict[tuple, list] = {}\n\n\n"
        "def _roce_only_requested() -> bool:\n"
        '    if os.environ.get("VLLM_DISABLE_PYNCCL", "0").strip() != "1":\n'
        "        return False\n"
        '    raw = os.environ.get("SPARKNET_ROCE_DIRECT_MESH_MB", "0").strip()\n'
        "    return bool(raw) and int(raw) > 0\n\n\n"
        "def _acquire_pynccl(group, device: torch.device):\n"
        "    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator\n\n"
        "    if not getattr(envs, 'VLLM_SHARE_PYNCCL_COMMS', False) or isinstance(group, StatelessProcessGroup):\n"
        "        return PyNcclCommunicator(group=group, device=device), None, True\n"
        "    import torch.distributed as dist\n\n"
        "    key = (tuple(dist.get_process_group_ranks(group)), str(device))\n"
        "    entry = _SHARED_PYNCCL.get(key)\n"
        "    if entry is not None:\n"
        "        entry[1] += 1\n"
        '        logger.info("Reusing the PyNCCL communicator of ranks %s", key[0])\n'
        "        return entry[0], key, False\n"
        "    comm = PyNcclCommunicator(group=group, device=device)\n"
        "    _SHARED_PYNCCL[key] = [comm, 1]\n"
        "    return comm, key, True\n",
    )
    _patch_once(
        p,
        "self.roce_ar_comm = None",
        "        # Created by symm_mem_all_gather(), which routes all_gather through it.\n"
        "        self.symm_mem_gather: SymmMemAllGather | None = None\n"
        "        self._all_gather_via_symm_mem = False\n"
        "        self.pynccl_comm: PyNcclCommunicator | None = None\n"
        "        if self.world_size > 1:\n"
        "            self.pynccl_comm = PyNcclCommunicator(\n"
        "                group=self.cpu_group if tcp_store_group is None else tcp_store_group,\n"
        "                device=self.device,\n"
        "            )\n"
        "            if is_symmetric_memory_enabled():\n"
        "                register_nccl_symmetric_ops(self.pynccl_comm)",
        "        # Created by symm_mem_all_gather(), which routes all_gather through it.\n"
        "        self.symm_mem_gather: SymmMemAllGather | None = None\n"
        "        self._all_gather_via_symm_mem = False\n"
        "        self.pynccl_comm: PyNcclCommunicator | None = None\n"
        "        self._pynccl_share_key: tuple | None = None\n"
        "        self.roce_ar_comm = None\n"
        "        self._roce_policy = False\n"
        "        self._roce_only_policy = False\n"
        "        use_sparknet_roce = (\n"
        "            self.world_size > 1\n"
        "            and current_platform.is_cuda()\n"
        "            and not current_platform.is_rocm()\n"
        "            and (_roce_only_requested() or bool(getattr(envs, 'VLLM_ROCE_ALLREDUCE', False)))\n"
        "        )\n"
        "        if use_sparknet_roce and _roce_only_requested():\n"
        "            roce_key = (tuple(self.ranks), str(self.device))\n"
        "            shared = _SHARED_ROCE.get(roce_key)\n"
        "            if shared is not None:\n"
        "                shared[1] += 1\n"
        "                self.roce_ar_comm = shared[0]\n"
        "            else:\n"
        "                from sparknet.integration.vllm import SparknetOneShotAllReduce\n"
        "                from vllm.distributed.parallel_state import in_the_same_node_as\n"
        "                roce_comm = SparknetOneShotAllReduce(\n"
        "                    group=self.cpu_group,\n"
        "                    device_group=self.device_group,\n"
        "                    device=self.device,\n"
        "                    global_ranks=self.ranks,\n"
        "                    nccl_available=False,\n"
        "                    in_the_same_node=in_the_same_node_as(self.cpu_group, source_rank=0),\n"
        "                )\n"
        "                if roce_comm.disabled or roce_comm.direct_mesh is None:\n"
        "                    raise RuntimeError('SparkNet RoCE-only policy requires active multi-node DirectMesh')\n"
        "                _SHARED_ROCE[roce_key] = [roce_comm, 1]\n"
        "                self.roce_ar_comm = roce_comm\n"
        "            self._roce_policy = True\n"
        "            self._roce_only_policy = True\n"
        "            use_custom_allreduce = self.use_custom_allreduce = False\n"
        "            use_torch_symm_mem = self.use_torch_symm_mem = False\n"
        "            self.use_flashinfer_allreduce = False\n"
        "            self.use_flashinfer_pcie_ipc_allreduce = False\n"
        "        if self.world_size > 1 and not self._roce_only_policy:\n"
        "            _grp = self.cpu_group if tcp_store_group is None else tcp_store_group\n"
        "            self.pynccl_comm, self._pynccl_share_key, _created = _acquire_pynccl(_grp, self.device)\n"
        "            if _created and is_symmetric_memory_enabled():\n"
        "                register_nccl_symmetric_ops(self.pynccl_comm)\n"
        "        if (\n"
        "            use_sparknet_roce\n"
        "            and not self._roce_only_policy\n"
        "            and unique_name.split(':')[0] == 'tp'\n"
        "        ):\n"
        "            from sparknet.integration.vllm import SparknetOneShotAllReduce\n"
        "            from vllm.distributed.parallel_state import in_the_same_node_as\n"
        "            self.roce_ar_comm = SparknetOneShotAllReduce(\n"
        "                group=self.cpu_group,\n"
        "                device_group=self.device_group,\n"
        "                device=self.device,\n"
        "                global_ranks=self.ranks,\n"
        "                nccl_available=self.pynccl_comm is not None and not self.pynccl_comm.disabled,\n"
        "                in_the_same_node=in_the_same_node_as(self.cpu_group, source_rank=0),\n"
        "            )\n"
        "            self._roce_policy = not self.roce_ar_comm.disabled\n"
        "            if self._roce_policy:\n"
        "                use_custom_allreduce = self.use_custom_allreduce = False\n"
        "                use_torch_symm_mem = self.use_torch_symm_mem = False\n"
        "                self.use_flashinfer_allreduce = False\n"
        "                self.use_flashinfer_pcie_ipc_allreduce = False",
    )
    _patch_once(
        p,
        "getattr(self, '_roce_only_policy', False)",
        "    @property\n"
        "    def supports_sharded_sequential_sampling(self) -> bool:\n"
        "        return self.pynccl_comm is not None and not self.pynccl_comm.disabled",
        "    @property\n"
        "    def supports_sharded_sequential_sampling(self) -> bool:\n"
        "        return getattr(self, '_roce_only_policy', False) or (\n"
        "            self.pynccl_comm is not None and not self.pynccl_comm.disabled\n"
        "        )",
    )
    _patch_once(
        p,
        "roce_ar_comm = self.roce_ar_comm",
        "    def all_reduce(self, input_):\n        fi_ar_comm = self.fi_ar_comm",
        "    def all_reduce(self, input_):\n"
        "        roce_ar_comm = self.roce_ar_comm\n"
        "        if (\n"
        "            roce_ar_comm is not None\n"
        "            and not roce_ar_comm.disabled\n"
        "            and roce_ar_comm.should_custom_ar(input_)\n"
        "        ):\n"
        "            out = roce_ar_comm.custom_all_reduce(input_)\n"
        "            if out is None:\n"
        "                raise RuntimeError('SparkNet one-shot all-reduce returned None')\n"
        "            return out\n"
        "        if getattr(self, '_roce_only_policy', False):\n"
        "            raise RuntimeError(\n"
        "                f'SparkNet RoCE-only policy cannot all-reduce {tuple(input_.shape)} {input_.dtype}'\n"
        "            )\n"
        "        if getattr(self, '_roce_policy', False) and self.world_size == 2 and self.pynccl_comm is not None and not self.pynccl_comm.disabled:\n"
        "            src = input_ if input_.is_contiguous() else input_.contiguous()\n"
        "            out = self.pynccl_comm.all_reduce(src)\n"
        "            if out is not None:\n"
        "                return out\n"
        "        fi_ar_comm = self.fi_ar_comm",
    )
    _patch_once(
        p,
        "should_all_gather = getattr(roce_ar_comm, 'should_all_gather', None)",
        "        if dim < 0:\n"
        "            dim += input_.dim()\n"
        "        if dim == 0 and should_nccl_symm_mem_ag_rs():",
        "        if dim < 0:\n"
        "            dim += input_.dim()\n"
        "        roce_ar_comm = self.roce_ar_comm\n"
        "        should_all_gather = getattr(roce_ar_comm, 'should_all_gather', None)\n"
        "        roce_ag = getattr(roce_ar_comm, 'all_gather', None)\n"
        "        if (\n"
        "            roce_ar_comm is not None\n"
        "            and not roce_ar_comm.disabled\n"
        "            and should_all_gather is not None\n"
        "            and should_all_gather(input_, dim)\n"
        "        ):\n"
        "            assert roce_ag is not None\n"
        "            return roce_ag(input_, dim)\n"
        "        if getattr(self, '_roce_only_policy', False):\n"
        "            raise RuntimeError(\n"
        "                f'SparkNet RoCE-only policy cannot all-gather {tuple(input_.shape)} along dim {dim}'\n"
        "            )\n"
        "        if not getattr(self, '_roce_policy', False) and dim == 0 and should_nccl_symm_mem_ag_rs():",
    )


def patch_uma_and_cpu_affinity(vllm_root: Path) -> None:
    # 1. mem_utils.py: add trim_host_heap() (malloc_trim(0) + c10::mi_collect)
    p_mem = vllm_root / "utils" / "mem_utils.py"
    _patch_once(
        p_mem,
        "def trim_host_heap() -> bool:",
        "_UMA_PRESSURE_THRESHOLD = 0.8\n_UMA_MIN_RELEASE_BYTES = 512 * MiB_bytes\n",
        "_UMA_PRESSURE_THRESHOLD = 0.8\n_UMA_MIN_RELEASE_BYTES = 512 * MiB_bytes\n\n"
        "import ctypes\n"
        "import struct\n"
        "import sys\n"
        "from pathlib import Path\n\n\n"
        "@cache\n"
        "def _get_malloc_trim():\n"
        "    if sys.platform != 'linux':\n"
        "        return None\n"
        "    with contextlib.suppress(Exception):\n"
        "        libc = ctypes.CDLL('libc.so.6')\n"
        "        fn = libc.malloc_trim\n"
        "        fn.argtypes = [ctypes.c_size_t]\n"
        "        fn.restype = ctypes.c_int\n"
        "        return fn\n"
        "    return None\n\n\n"
        "@cache\n"
        "def _get_c10_mi_collect():\n"
        "    if sys.platform != 'linux':\n"
        "        return None\n"
        "    with contextlib.suppress(Exception):\n"
        "        p_c10 = Path(torch.__file__).resolve().parent / 'lib' / 'libc10.so'\n"
        "        if not p_c10.is_file():\n"
        "            return None\n"
        "        lib = ctypes.CDLL(str(p_c10))\n"
        "        mi = getattr(lib, 'mi_collect', None)\n"
        "        if mi is not None:\n"
        "            mi.argtypes = [ctypes.c_bool]\n"
        "            mi.restype = None\n"
        "            return mi\n"
        "        free_ptr = ctypes.cast(lib._ZN3c108free_cpuEPv, ctypes.c_void_p).value\n"
        "        if not free_ptr:\n"
        "            return None\n"
        "        with p_c10.open('rb') as f:\n"
        "            ident = f.read(64)\n"
        "            if len(ident) < 64 or ident[:4] != b'\\x7fELF':\n"
        "                return None\n"
        "            e_shoff = struct.unpack_from('<Q', ident, 40)[0]\n"
        "            e_shentsize, e_shnum = struct.unpack_from('<HH', ident, 58)\n"
        "            f.seek(e_shoff)\n"
        "            shdrs = f.read(e_shentsize * e_shnum)\n"
        "            sym_sh = next(\n"
        "                (struct.unpack_from('<IIQQQQIIQQ', shdrs, i * e_shentsize)\n"
        "                 for i in range(e_shnum)\n"
        "                 if struct.unpack_from('<IIQQQQIIQQ', shdrs, i * e_shentsize)[1] == 2),\n"
        "                None,\n"
        "            )\n"
        "            if sym_sh is None or sym_sh[9] != 24:\n"
        "                return None\n"
        "            str_sh = struct.unpack_from('<IIQQQQIIQQ', shdrs, sym_sh[6] * e_shentsize)\n"
        "            f.seek(str_sh[4]); strtab = f.read(str_sh[5])\n"
        "            f.seek(sym_sh[4]); symtab = f.read(sym_sh[5])\n"
        "        f_val = m_val = 0\n"
        "        for off in range(0, len(symtab) - 23, 24):\n"
        "            st_name, st_info, _, _, st_value, _ = struct.unpack_from('<IBBHQQ', symtab, off)\n"
        "            if st_value == 0 or (st_info & 0xF) != 2:\n"
        "                continue\n"
        "            if strtab[st_name:st_name + 20] == b'_ZN3c108free_cpuEPv\\x00':\n"
        "                f_val = st_value\n"
        "            elif strtab[st_name:st_name + 11] == b'mi_collect\\x00':\n"
        "                m_val = st_value\n"
        "            if f_val and m_val:\n"
        "                return ctypes.CFUNCTYPE(None, ctypes.c_bool)(free_ptr - f_val + m_val)\n"
        "    return None\n\n\n"
        "def trim_host_heap() -> bool:\n"
        "    trimmed = False\n"
        "    mi = _get_c10_mi_collect()\n"
        "    if mi is not None:\n"
        "        with contextlib.suppress(Exception):\n"
        "            mi(True)\n"
        "            trimmed = True\n"
        "    mt = _get_malloc_trim()\n"
        "    if mt is not None:\n"
        "        with contextlib.suppress(Exception):\n"
        "            mt(0)\n"
        "            trimmed = True\n"
        "    return trimmed\n",
    )
    _patch_once(
        p_mem,
        "torch.accelerator.empty_cache()\n    trim_host_heap()",
        "    torch.accelerator.synchronize(device)\n"
        "    torch.accelerator.empty_cache()\n"
        "    logger.debug(",
        "    gc.collect()\n"
        "    torch.accelerator.synchronize(device)\n"
        "    torch.accelerator.empty_cache()\n"
        "    trim_host_heap()\n"
        "    logger.debug(",
    )
    _patch_once(
        p_mem,
        "gc.collect()\n    torch.accelerator.empty_cache()\n    trim_host_heap()",
        "    gc.collect()\n"
        "    torch.accelerator.empty_cache()\n\n"
        "    result.after_profile.measure()",
        "    gc.collect()\n"
        "    torch.accelerator.empty_cache()\n"
        "    trim_host_heap()\n\n"
        "    result.after_profile.measure()",
    )

    # 2. gc_utils.py: return host arenas on GC freeze
    p_gc = vllm_root / "utils" / "gc_utils.py"
    _patch_once(
        p_gc,
        "from vllm.utils.mem_utils import trim_host_heap",
        "from vllm.logger import init_logger\n",
        "from vllm.logger import init_logger\nfrom vllm.utils.mem_utils import trim_host_heap\n",
    )
    _patch_once(
        p_gc,
        "gc.collect(0)\n    trim_host_heap()\n    # Freeze all GC tracked objects",
        "    gc.collect()\n    gc.collect(0)\n    # Freeze all GC tracked objects",
        "    gc.collect()\n    gc.collect(0)\n    trim_host_heap()\n    # Freeze all GC tracked objects",
    )

    # 3. gpu_worker.py: GB10 CPU 19/18/9 isolation + SM121 ops preload + L2 discard warmup + UMA trim
    p_wk = vllm_root / "v1" / "worker" / "gpu_worker.py"
    _patch_once(
        p_wk,
        "configure_worker_cpu_affinity",
        "            init_worker_distributed_environment(\n"
        "                self.vllm_config,\n"
        "                self.rank,\n"
        "                self.distributed_init_method,\n"
        "                self.local_rank,\n"
        "                current_platform.dist_backend,\n"
        "            )",
        "            from pathlib import Path as _Hy41Path\n"
        "            from vllm.utils.cpu_affinity import (\n"
        "                apply_worker_thread_affinity,\n"
        "                configure_worker_cpu_affinity,\n"
        "            )\n"
        "            _hy41_cpu_plan = configure_worker_cpu_affinity(self.local_rank)\n"
        "            _hy41_so = _Hy41Path(os.environ.get('VLLM_NATIVE_CACHE_DIR', '/opt/spark-hy41/native')) / 'hy41_sm121_ops.so'\n"
        "            if _hy41_so.is_file():\n"
        "                torch.ops.load_library(str(_hy41_so))\n"
        "            init_worker_distributed_environment(\n"
        "                self.vllm_config,\n"
        "                self.rank,\n"
        "                self.distributed_init_method,\n"
        "                self.local_rank,\n"
        "                current_platform.dist_backend,\n"
        "            )\n"
        "            apply_worker_thread_affinity(_hy41_cpu_plan)\n"
        "            from vllm.models.hy_v4_flash.nvidia.l2_discard import warmup_l2_discard\n"
        "            warmup_l2_discard(self.device)",
    )
    _patch_once(
        p_wk,
        "trim_host_heap()  # spark-hy41 post-load UMA reclaim",
        "        set_torch_threads_for_runtime()",
        "        set_torch_threads_for_runtime()\n"
        "        from vllm.utils.cpu_affinity import apply_worker_thread_affinity\n"
        "        from vllm.utils.mem_utils import trim_host_heap\n"
        "        apply_worker_thread_affinity()\n"
        "        gc.collect()\n"
        "        torch.accelerator.empty_cache()\n"
        "        trim_host_heap()  # spark-hy41 post-load UMA reclaim",
    )
    _patch_once(
        p_wk,
        "self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB),  # spark-hy41 kv_cache_memory_bytes",
        "        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:\n"
        "            # still need a profile run which compiles the model for\n"
        "            # max_num_batched_tokens\n"
        "            with set_current_vllm_config(self.vllm_config):\n"
        "                self.model_runner.profile_run(\n"
        "                    randomize_inputs=self.randomize_dummy_inputs\n"
        "                )\n"
        "                self._reserve_dbo_workspaces()",
        "        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:\n"
        "            # still need a profile run which compiles the model for\n"
        "            # max_num_batched_tokens\n"
        "            with (\n"
        "                self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB),  # spark-hy41 kv_cache_memory_bytes\n"
        "                set_current_vllm_config(self.vllm_config),\n"
        "            ):\n"
        "                self.model_runner.profile_run(\n"
        "                    randomize_inputs=self.randomize_dummy_inputs\n"
        "                )\n"
        "                self._reserve_dbo_workspaces()\n"
        "            gc.collect()\n"
        "            torch.accelerator.empty_cache()",
    )
    _patch_once(
        p_wk,
        "kernel_warmup(self)  # spark-hy41 post-warmup empty_cache",
        "        kernel_warmup(self)\n\n"
        "        # An extensible KV cache is sized from the peak of these full-batch\n"
        "        # steps, so they also run when JIT warmup is off (enforce_eager).\n"
        "        if (\n"
        "            self.vllm_config.kernel_config.enable_jit_warmup\n"
        "            or self.cache_config.enable_extensible_kv_cache\n"
        "        ):\n"
        "            # A workspace resize after capture frees what the graphs point at.\n"
        "            warmup_kernels(self.model_runner, self.execute_model, self.sample_tokens)",
        "        kernel_warmup(self)  # spark-hy41 post-warmup empty_cache\n"
        "        gc.collect()\n"
        "        torch.accelerator.empty_cache()\n\n"
        "        # An extensible KV cache is sized from the peak of these full-batch\n"
        "        # steps, so they also run when JIT warmup is off (enforce_eager).\n"
        "        if (\n"
        "            self.vllm_config.kernel_config.enable_jit_warmup\n"
        "            or self.cache_config.enable_extensible_kv_cache\n"
        "        ):\n"
        "            # A workspace resize after capture frees what the graphs point at.\n"
        "            warmup_kernels(self.model_runner, self.execute_model, self.sample_tokens)\n"
        "            gc.collect()\n"
        "            torch.accelerator.empty_cache()\n"
        "        from vllm.models.hy_v4_flash.nvidia.startup_accel import (\n"
        "            maybe_warmup_prefill_kernels_hy41,\n"
        "        )\n"
        "        if maybe_warmup_prefill_kernels_hy41(self.model_runner):\n"
        "            gc.collect()\n"
        "            torch.accelerator.empty_cache()",
    )
    _patch_once(
        p_wk,
        "cuda_graph_memory_bytes = self.model_runner.capture_model()  # spark-hy41 post-capture empty_cache",
        "                cuda_graph_memory_bytes = self.model_runner.capture_model()",
        "                cuda_graph_memory_bytes = self.model_runner.capture_model()  # spark-hy41 post-capture empty_cache\n"
        "            gc.collect()\n"
        "            torch.accelerator.empty_cache()",
    )


def patch_prompt_logprob(vllm_root: Path) -> None:
    p = vllm_root / "v1" / "worker" / "gpu" / "sample" / "prompt_logprob.py"
    _patch_once(
        p,
        "SPARK_HY41_PROMPT_LOGPROB_CHUNK",
        "CHUNK_SIZE = 1024",
        "import os\nCHUNK_SIZE = max(32, int(os.getenv('SPARK_HY41_PROMPT_LOGPROB_CHUNK', '128')))",
    )
    _patch_once(
        p,
        "_pad_hidden_buf",
        "    for start_idx in range(0, num_tokens, CHUNK_SIZE):\n"
        "        end_idx = start_idx + CHUNK_SIZE\n"
        "        # NOTE(woosuk): logits_fn can be slow because it involves all-gather.\n"
        "        prompt_logits = logits_fn(prompt_hidden_states[start_idx:end_idx])",
        "    _pad_hidden_buf: torch.Tensor | None = None\n"
        "    if num_tokens > 0 and num_tokens % CHUNK_SIZE != 0:\n"
        "        _pad_hidden_buf = torch.zeros(\n"
        "            (CHUNK_SIZE, *prompt_hidden_states.shape[1:]),\n"
        "            dtype=prompt_hidden_states.dtype,\n"
        "            device=prompt_hidden_states.device,\n"
        "        )\n"
        "    for start_idx in range(0, num_tokens, CHUNK_SIZE):\n"
        "        end_idx = min(start_idx + CHUNK_SIZE, num_tokens)\n"
        "        _n_rows = end_idx - start_idx\n"
        "        # Pad tail chunk to fixed CHUNK_SIZE so GB10 UMA reuses one [CHUNK_SIZE, vocab] FP32 slab.\n"
        "        if _n_rows == CHUNK_SIZE:\n"
        "            prompt_logits = logits_fn(prompt_hidden_states[start_idx:end_idx])\n"
        "        else:\n"
        "            assert _pad_hidden_buf is not None\n"
        "            _pad_hidden_buf[:_n_rows].copy_(prompt_hidden_states[start_idx:end_idx])\n"
        "            _pad_hidden_buf[_n_rows:].zero_()\n"
        "            prompt_logits = logits_fn(_pad_hidden_buf)[:_n_rows]",
    )


def patch_dfly(vllm_root: Path) -> None:
    # 1. Allow unquantized BF16 DFly2.1 draft layers inside a ModelOpt NVFP4 target checkpoint
    p_cfg = vllm_root / "models" / "hy_v4" / "dfly_config.py"
    _patch_once(
        p_cfg,
        "draft.quantization = None  # spark-hy41 modelopt_fp4 draft clear",
        "        elif target.quantization == \"modelopt_fp4\":\n"
        "            # ModelOpt NVFP4 target; its exclude list keeps the draft layers BF16\n"
        "            pass",
        "        elif target.quantization == \"modelopt_fp4\":\n"
        "            # ModelOpt NVFP4 target; its exclude list keeps the draft layers BF16.\n"
        "            # Clear draft.quantization auto-detected from hf_quant_config.json.\n"
        "            if spec.quantization is None and draft.quantization == \"modelopt_fp4\":\n"
        "                draft.quantization = None  # spark-hy41 modelopt_fp4 draft clear",
    )

    # 2. Clamp default num_speculative_tokens to dfly_logit_correction_num_slots (e.g. 7 on Hy4.1-flash)
    #    and enable dense GPU token history (`prefer_dense_token_history = True`) for zero-spill CopyDrafter.
    p_dcfg = vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "dfly" / "config.py"
    _patch_once(
        p_dcfg,
        "prefer_dense_token_history = True",
        "    parallel_drafting = True\n"
        "    supports_adaptive_verification = False",
        "    parallel_drafting = True\n"
        "    prefer_dense_token_history = True\n"
        "    supports_adaptive_verification = False",
    )
    _patch_once(
        p_dcfg,
        "dfly_logit_correction_num_slots",
        "                if type(block_size) is not int or not 1 <= block_size <= 16:\n"
        "                    raise ValueError(\n"
        '                        "DFly with sample_from_anchor requires dfly_block_size "\n'
        '                        "in [1, 16]"\n'
        "                    )\n"
        "                n = block_size",
        "                if type(block_size) is not int or not 1 <= block_size <= 16:\n"
        "                    raise ValueError(\n"
        '                        "DFly with sample_from_anchor requires dfly_block_size "\n'
        '                        "in [1, 16]"\n'
        "                    )\n"
        "                n = block_size\n"
        "                if getattr(hf_config, 'dfly_enable_logit_correction', False):\n"
        "                    lc_slots = getattr(hf_config, 'dfly_logit_correction_num_slots', None)\n"
        "                    if type(lc_slots) is int and 1 <= lc_slots < n:\n"
        "                        n = lc_slots",
    )

    # 3. Optional on-load PTPC FP8 quantization of DFly2.1 dense projections (SPARK_HY41_DFLY_ONLOAD_FP8=1)
    p_dfly = vllm_root / "models" / "hy_v4" / "nvidia" / "dfly.py"
    _patch_once(
        p_dfly,
        "def _quantize_dfly_linears_onload(",
        "def _flatten_config_groups(groups: Mapping[str, Any]) -> dict[str, Any]:",
        "import hashlib\nimport os\nimport sys\nfrom vllm.logger import init_logger as _hy41_init_logger\n\n"
        "def _load_hy41_dfly_aci_module() -> Any:\n"
        "    try:\n"
        "        from vllm.models.hy_v4_flash.nvidia import dfly_aci as _aci_mod\n"
        "        return _aci_mod\n"
        "    except ModuleNotFoundError:\n"
        "        import importlib.util as _ilu\n"
        "        for _sp in sys.path:\n"
        "            _cand = os.path.join(_sp, 'vllm', 'models', 'hy_v4_flash', 'nvidia', 'dfly_aci.py')\n"
        "            if os.path.isfile(_cand):\n"
        "                _spec = _ilu.spec_from_file_location('_hy41_dfly_aci_fallback', _cand)\n"
        "                if _spec is not None and _spec.loader is not None:\n"
        "                    _m = _ilu.module_from_spec(_spec)\n"
        "                    sys.modules[_spec.name] = _m\n"
        "                    _spec.loader.exec_module(_m)\n"
        "                    return _m\n"
        "        return None\n\n"
        "_dfly_logger = _hy41_init_logger(__name__)\n\n"
        "_DFLY_OVERRIDE_PREFIXES = (\n"
        "    'language_model.model.dfly_layers.',\n"
        "    'language_model.dfly_layers.',\n"
        "    'model.dfly_layers.',\n"
        "    'dfly_layers.',\n"
        "    'model.',\n"
        ")\n\n"
        "_DFLY_OVERRIDE_STACKED = (\n"
        "    ('.self_attn.q_a_proj.', '.self_attn.fused_qkv_a_proj.', 0),\n"
        "    ('.self_attn.kv_a_proj_with_mqa.', '.self_attn.fused_qkv_a_proj.', 1),\n"
        "    ('.mlp.gate_proj.', '.mlp.gate_up_proj.', 0),\n"
        "    ('.mlp.up_proj.', '.mlp.gate_up_proj.', 1),\n"
        "    ('logit_correction.gate_proj.', 'logit_correction.gate_up_proj.', 0),\n"
        "    ('logit_correction.up_proj.', 'logit_correction.gate_up_proj.', 1),\n"
        "    ('.hidden_correction.gate_proj.', '.hidden_correction.gate_up_proj.', 0),\n"
        "    ('.hidden_correction.up_proj.', '.hidden_correction.gate_up_proj.', 1),\n"
        ")\n\n\n"
        "def _dfly_override_sha256_prefix(path: str) -> str:\n"
        "    h = hashlib.sha256()\n"
        "    with open(path, 'rb') as f:\n"
        "        while True:\n"
        "            chunk = f.read(1 << 20)\n"
        "            if not chunk:\n"
        "                break\n"
        "            h.update(chunk)\n"
        "    return h.hexdigest()[:16]\n\n\n"
        "def _candidate_dfly_param_names(raw_key: str) -> list[str]:\n"
        "    sub = raw_key.strip()\n"
        "    for pfx in _DFLY_OVERRIDE_PREFIXES:\n"
        "        if sub.startswith(pfx):\n"
        "            sub = sub[len(pfx):]\n"
        "            break\n"
        "    cands: list[str] = [sub]\n"
        "    head_tok = sub.split('.', 1)[0]\n"
        "    if head_tok.isdigit():\n"
        "        cands.append('layers.' + sub)\n"
        "    elif sub.startswith('layers.'):\n"
        "        cands.append(sub[len('layers.'):])\n"
        "    if sub == 'final_norm.weight':\n"
        "        cands.append('norm.weight')\n"
        "    elif sub == 'norm.weight':\n"
        "        cands.append('final_norm.weight')\n"
        "    elif sub == 'confidence_head.weight':\n"
        "        cands.append('confidence_head.proj.weight')\n"
        "    elif sub == 'confidence_head.bias':\n"
        "        cands.append('confidence_head.proj.bias')\n"
        "    elif sub == 'confidence_head.proj.weight':\n"
        "        cands.append('confidence_head.weight')\n"
        "    elif sub == 'confidence_head.proj.bias':\n"
        "        cands.append('confidence_head.bias')\n"
        "    return cands\n\n\n"
        "def _load_one_dfly_param(param: nn.Parameter, tensor: torch.Tensor, shard_id: int | None = None) -> None:\n"
        "    from vllm.model_executor.model_loader.weight_utils import default_weight_loader\n"
        "    if param.dtype in (torch.bfloat16, torch.float16, torch.float32) and tensor.dtype != param.dtype:\n"
        "        tensor = tensor.to(dtype=param.dtype)\n"
        "    loader = getattr(param, 'weight_loader', None)\n"
        "    if shard_id is not None:\n"
        "        if loader is None:\n"
        "            raise ValueError(f'Stacked DFly parameter shape={tuple(param.shape)} missing weight_loader')\n"
        "        loader(param, tensor, shard_id)\n"
        "        return\n"
        "    if loader is not None:\n"
        "        loader(param, tensor)\n"
        "        return\n"
        "    if tuple(param.shape) == tuple(tensor.shape):\n"
        "        default_weight_loader(param, tensor)\n"
        "        return\n"
        "    if param.ndim == 1 and tensor.ndim == 1 and param.shape[0] > 0 and tensor.shape[0] % param.shape[0] == 0:\n"
        "        from vllm.distributed import (\n"
        "            get_tensor_model_parallel_rank,\n"
        "            get_tensor_model_parallel_world_size,\n"
        "        )\n"
        "        tp_size = get_tensor_model_parallel_world_size()\n"
        "        tp_rank = get_tensor_model_parallel_rank()\n"
        "        if tensor.shape[0] == param.shape[0] * tp_size:\n"
        "            lo = tp_rank * param.shape[0]\n"
        "            param.data.copy_(tensor[lo : lo + param.shape[0]].to(device=param.device, dtype=param.dtype))\n"
        "            return\n"
        "    raise ValueError(\n"
        "        f'DFly override shape mismatch: param={tuple(param.shape)} vs loaded={tuple(tensor.shape)}'\n"
        "    )\n\n\n"
        "def _refresh_dfly_mla_views_if_needed(model: nn.Module) -> None:\n"
        "    for _n, mod in model.named_modules():\n"
        "        kv_b = getattr(mod, 'kv_b_proj', None)\n"
        "        if kv_b is None:\n"
        "            continue\n"
        "        w = getattr(kv_b, 'weight', None)\n"
        "        if w is None or w.ndim != 2:\n"
        "            continue\n"
        "        w_uk_t = getattr(mod, 'W_UK_T', None)\n"
        "        w_uv = getattr(mod, 'W_UV', None)\n"
        "        if w_uk_t is not None and w_uv is not None:\n"
        "            nh, nope_d, kv_r = int(w_uk_t.shape[0]), int(w_uk_t.shape[1]), int(w_uk_t.shape[2])\n"
        "            v_d = int(w_uv.shape[2])\n"
        "            if tuple(w.shape) == (nh * (nope_d + v_d), kv_r):\n"
        "                wv = w.view(nh, nope_d + v_d, kv_r)\n"
        "                w_uk_t.data.copy_(wv[:, :nope_d, :].contiguous().to(w_uk_t.dtype))\n"
        "                w_uv.data.copy_(wv[:, nope_d:, :].transpose(1, 2).contiguous().to(w_uv.dtype))\n"
        "                if getattr(mod, '_hy41_w_uk_fp8', None) is not None:\n"
        "                    from vllm.models.hy_v4_flash.nvidia.sm121_ops import maybe_quantize_mla_bmm_fp8\n"
        "                    mod._hy41_w_uk_fp8 = None\n"
        "                    mod._hy41_w_uv_fp8 = None\n"
        "                    maybe_quantize_mla_bmm_fp8(mod)\n\n\n"
        "def _apply_dfly_weights_override(\n"
        "    dfly_causal_lm: nn.Module,\n"
        "    override_path: str,\n"
        "    *,\n"
        "    strict: bool = True,\n"
        ") -> set[str]:\n"
        "    \"\"\"Hot-overlay consolidated BF16/FP32 DFly2.1 sidecar safetensors onto HYV4DFlyForCausalLM.\n\n"
        "    Runs AFTER base checkpoint load and BEFORE _quantize_dfly_linears_onload and MLA\n"
        "    process_weights_after_loading, leaving on-disk target shards untouched and delegating\n"
        "    TP=2 sharding to each parameter's native vLLM weight_loader.\n"
        "    \"\"\"\n"
        "    from safetensors import safe_open\n"
        "    if not os.path.isfile(override_path):\n"
        "        raise FileNotFoundError(\n"
        "            f'SPARK_HY41_DFLY_WEIGHTS_OVERRIDE file not found: {override_path!r}'\n"
        "        )\n"
        "    inner = getattr(dfly_causal_lm, 'model', dfly_causal_lm)\n"
        "    params_dict: dict[str, Any] = dict(inner.named_buffers())\n"
        "    params_dict.update(dict(inner.named_parameters()))\n"
        "    _aci_mod = _load_hy41_dfly_aci_module()\n"
        "    aci_tensors: dict[str, torch.Tensor] = {}\n"
        "    updated_params: set[str] = set()\n"
        "    unmatched_keys: list[str] = []\n"
        "    loaded_tensors = 0\n"
        "    touched_kv_b = False\n"
        "    with safe_open(override_path, framework='pt', device='cpu') as f:\n"
        "        all_keys = sorted(f.keys())\n"
        "        for raw_key in all_keys:\n"
        "            if _aci_mod is not None:\n"
        "                _aci_key = _aci_mod.normalize_aci_sidecar_key(raw_key)\n"
        "                if _aci_key is not None:\n"
        "                    aci_tensors[_aci_key] = f.get_tensor(raw_key)\n"
        "                    continue\n"
        "            cands = _candidate_dfly_param_names(raw_key)\n"
        "            if any(c in ('embed_tokens.weight', 'lm_head.weight') for c in cands):\n"
        "                continue\n"
        "            tensor = f.get_tensor(raw_key)\n"
        "            matched = False\n"
        "            for cand in cands:\n"
        "                if cand in params_dict:\n"
        "                    _load_one_dfly_param(params_dict[cand], tensor)\n"
        "                    updated_params.add(cand)\n"
        "                    loaded_tensors += 1\n"
        "                    if 'kv_b_proj' in cand:\n"
        "                        touched_kv_b = True\n"
        "                    matched = True\n"
        "                    break\n"
        "            if matched:\n"
        "                continue\n"
        "            for cand in cands:\n"
        "                for old_tok, new_tok, shard_id in _DFLY_OVERRIDE_STACKED:\n"
        "                    if old_tok in cand:\n"
        "                        stacked_name = cand.replace(old_tok, new_tok, 1)\n"
        "                        if stacked_name in params_dict:\n"
        "                            _load_one_dfly_param(params_dict[stacked_name], tensor, shard_id=shard_id)\n"
        "                            updated_params.add(stacked_name)\n"
        "                            loaded_tensors += 1\n"
        "                            matched = True\n"
        "                            break\n"
        "                if matched:\n"
        "                    break\n"
        "            if not matched:\n"
        "                unmatched_keys.append(raw_key)\n"
        "    if loaded_tensors == 0 and not aci_tensors:\n"
        "        raise ValueError(\n"
        "            f'SPARK_HY41_DFLY_WEIGHTS_OVERRIDE={override_path!r} matched 0 DFly parameters! '\n"
        "            f'Sample keys: {unmatched_keys[:6]}'\n"
        "        )\n"
        "    if strict and unmatched_keys:\n"
        "        raise ValueError(\n"
        "            f'SPARK_HY41_DFLY_WEIGHTS_OVERRIDE={override_path!r} contains {len(unmatched_keys)} '\n"
        "            f'unmatched keys (set SPARK_HY41_DFLY_OVERRIDE_STRICT=0 to ignore): {unmatched_keys[:8]}'\n"
        "        )\n"
        "    if aci_tensors:\n"
        "        inner._pending_aci_tensors = aci_tensors\n"
        "    if touched_kv_b:\n"
        "        _refresh_dfly_mla_views_if_needed(inner)\n"
        "    digest = _dfly_override_sha256_prefix(override_path)\n"
        "    _dfly_logger.info(\n"
        "        'HYV4 DFly2.1 sidecar override loaded %d tensors (%d params updated, aci=%d, unmatched=%d) from %s [sha256=%s].',\n"
        "        loaded_tensors,\n"
        "        len(updated_params),\n"
        "        len(aci_tensors),\n"
        "        len(unmatched_keys),\n"
        "        override_path,\n"
        "        digest,\n"
        "    )\n"
        "    return updated_params | {f'model.{k}' for k in updated_params}\n\n\n"
        "def _quantize_dfly_linears_onload(model: nn.Module) -> None:\n"
        "    \"\"\"Convert BF16 DFly2.1 dense FFN/MLA/fusion/correction linears to PTPC FP8 in memory.\n\n"
        "    Leaves checkpoint files untouched on disk, skips kv_b_proj (whose W_UK_T/W_UV\n"
        "    views were already extracted by MLA), skips indexer/confidence_head, and keeps\n"
        "    target verification 0-ULP lossless.\n"
        "    \"\"\"\n"
        "    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel\n"
        "    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod\n"
        "    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod\n"
        "    from vllm.models.hy_v4_flash.nvidia.sm121_ops import set_dfly_quant_ctx\n\n"
        "    converted = 0\n"
        "    saved_bytes = 0\n"
        "    set_dfly_quant_ctx(True)\n"
        "    try:\n"
        "        for name, mod in model.named_modules():\n"
        "            if not isinstance(mod, LinearBase):\n"
        "                continue\n"
        "            if not isinstance(getattr(mod, 'quant_method', None), UnquantizedLinearMethod):\n"
        "                continue\n"
        "            if '.indexer.' in name or name.endswith('kv_b_proj') or 'confidence_head' in name:\n"
        "                continue\n"
        "            w = getattr(mod, 'weight', None)\n"
        "            if w is None or w.dtype != torch.bfloat16 or w.ndim != 2:\n"
        "                continue\n"
        "            if (w.shape[0] % 16 != 0) or (w.shape[1] % 16 != 0):\n"
        "                continue\n"
        "            before_bytes = w.numel() * w.element_size()\n"
        "            method = Fp8PtpcOnlineLinearMethod()\n"
        "            mod.logical_widths = list(getattr(mod, 'output_sizes', None) or [int(w.shape[0])])\n"
        "            mod.input_size_per_partition = int(w.shape[1])\n"
        "            mod.output_size_per_partition = int(w.shape[0])\n"
        "            mod.orig_dtype = w.dtype\n"
        "            mod.weight_block_size = None\n"
        "            if not hasattr(mod, 'quant_config'):\n"
        "                mod.quant_config = None\n"
        "            method.fp8_linear = init_fp8_linear_kernel(\n"
        "                activation_quant_key=method.activation_quant_key,\n"
        "                weight_quant_key=method.weight_quant_key,\n"
        "                weight_shape=w.shape,\n"
        "                input_dtype=method.input_dtype,\n"
        "                out_dtype=method.out_dtype,\n"
        "                module_name=method.__class__.__name__,\n"
        "            )\n"
        "            mod.quant_method = method\n"
        "            method.process_weights_after_loading(mod)\n"
        "            after_bytes = mod.weight.numel() * mod.weight.element_size()\n"
        "            saved_bytes += max(0, before_bytes - after_bytes)\n"
        "            converted += 1\n"
        "    finally:\n"
        "        set_dfly_quant_ctx(False)\n"
        "    if converted > 0:\n"
        "        torch.cuda.empty_cache()\n"
        "        _dfly_logger.info(\n"
        "            'HYV4 DFly2.1 on-load PTPC FP8 quantized %d linear modules (freed %.1f MiB/rank).',\n"
        "            converted,\n"
        "            saved_bytes / (1024.0 * 1024.0),\n"
        "        )\n\n\n"
        "def _flatten_config_groups(groups: Mapping[str, Any]) -> dict[str, Any]:",
    )
    _patch_once(
        p_dfly,
        "SPARK_HY41_DFLY_ONLOAD_FP8",
        "        self.has_own_embed_tokens = \"embed_tokens.weight\" in seen\n"
        "        if not self.has_own_embed_tokens:\n"
        "            self.model.embed_tokens = None\n"
        "        return loaded",
        "        self.has_own_embed_tokens = \"embed_tokens.weight\" in seen\n"
        "        if not self.has_own_embed_tokens:\n"
        "            self.model.embed_tokens = None\n"
        "        _override_path = (os.environ.get('SPARK_HY41_DFLY_WEIGHTS_OVERRIDE') or '').strip()\n"
        "        if _override_path:\n"
        "            _strict_ov = os.environ.get('SPARK_HY41_DFLY_OVERRIDE_STRICT', '1').strip() != '0'\n"
        "            _ov_loaded = _apply_dfly_weights_override(self, _override_path, strict=_strict_ov)\n"
        "            if isinstance(loaded, set):\n"
        "                _use_model_pfx = any(x.startswith('model.') for x in loaded)\n"
        "                loaded = loaded | {\n"
        "                    (f'model.{k}' if _use_model_pfx else k)\n"
        "                    for k in _ov_loaded\n"
        "                    if not k.startswith('model.')\n"
        "                }\n"
        "        if self.model.quant_config is None and os.environ.get('SPARK_HY41_DFLY_ONLOAD_FP8', '0') == '1':\n"
        "            with set_current_vllm_config(self.model._vllm_config):\n"
        "                _quantize_dfly_linears_onload(self.model)\n"
        "        _aci_mod_onload = _load_hy41_dfly_aci_module()\n"
        "        if _aci_mod_onload is not None:\n"
        "            _aci_mod_onload.configure_dfly_model_aci_onload(self.model)\n"
        "        return loaded",
    )
    _patch_once(
        p_dfly,
        "aci_rt.apply_inplace(",
        "        residual = None\n"
        "        for layer in self.layers:\n"
        "            hidden, residual = layer(positions, hidden, residual)\n"
        "        return self.norm(hidden + residual)",
        "        residual = None\n"
        "        aci_rt = getattr(self, 'aci_runtime', None)\n"
        "        for _aci_l_idx, layer in enumerate(self.layers):\n"
        "            hidden, residual = layer(positions, hidden, residual)\n"
        "            if aci_rt is not None and _aci_l_idx < aci_rt.num_active_layers:\n"
        "                aci_rt.apply_inplace(_aci_l_idx, hidden, residual)\n"
        "        return self.norm(hidden + residual)",
    )
    _patch_once(
        p_dfly,
        "def forward_local(",
        "        delta, _ = self.out_proj(low)\n"
        "        delta = delta.to(logits.dtype)\n"
        "        corrected = (\n"
        "            logits.add_(delta) if inplace and logits.is_contiguous() else logits + delta\n"
        "        )\n"
        "        return corrected, low",
        "        delta, _ = self.out_proj(low)\n"
        "        delta = delta.to(logits.dtype)\n"
        "        corrected = (\n"
        "            logits.add_(delta) if inplace and logits.is_contiguous() else logits + delta\n"
        "        )\n"
        "        return corrected, low\n\n"
        "    def forward_low(\n"
        "        self,\n"
        "        hidden: torch.Tensor,\n"
        "        previous_embed: torch.Tensor,\n"
        "        slot: int | None = None,\n"
        "        *,\n"
        "        apply_slot_scale: bool = False,\n"
        "        combined_buf: torch.Tensor | None = None,\n"
        "    ) -> torch.Tensor:\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            try_dfly_lc_dual_rmsnorm_cat_bf16,\n"
        "        )\n"
        "        combined = try_dfly_lc_dual_rmsnorm_cat_bf16(\n"
        "            hidden,\n"
        "            previous_embed.to(hidden.dtype)\n"
        "            if previous_embed.dtype != hidden.dtype\n"
        "            else previous_embed,\n"
        "            self.hidden_norm,\n"
        "            self.embed_norm,\n"
        "            out=combined_buf,\n"
        "        )\n"
        "        if combined is None:\n"
        "            combined = torch.cat(\n"
        "                (\n"
        "                    self.hidden_norm(hidden),\n"
        "                    self.embed_norm(previous_embed.to(hidden.dtype)),\n"
        "                ),\n"
        "                -1,\n"
        "            )\n"
        "        gate_up, _ = self.gate_up_proj(combined)\n"
        "        low, _ = self.down_proj(self.act(gate_up))\n"
        "        if apply_slot_scale and self.slot_scale is not None:\n"
        "            if slot is None:\n"
        '                raise ValueError("LogitCorrection with slot_scale requires slot")\n'
        "            low = low * self.slot_scale[slot].to(low.dtype)\n"
        "        return low\n\n"
        "    def forward_local(\n"
        "        self,\n"
        "        hidden: torch.Tensor,\n"
        "        previous_embed: torch.Tensor,\n"
        "        slot: int | None = None,\n"
        "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
        "        low = self.forward_low(\n"
        "            hidden, previous_embed, slot=slot, apply_slot_scale=True\n"
        "        )\n"
        "        bias_ = self.out_proj.bias if not self.out_proj.skip_bias_add else None\n"
        "        local_delta = self.out_proj.quant_method.apply(self.out_proj, low, bias=bias_)\n"
        "        return local_delta, low",
    )
    _patch_once(
        p_dfly,
        "def compute_logits_local(",
        "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
        "        if self.lm_head is None:\n"
        "            raise RuntimeError(\n"
        '                "DFly requires the target LM head before computing logits"\n'
        "            )\n"
        "        return self.logits_processor(self.lm_head, hidden_states)",
        "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
        "        if self.lm_head is None:\n"
        "            raise RuntimeError(\n"
        '                "DFly requires the target LM head before computing logits"\n'
        "            )\n"
        "        return self.logits_processor(self.lm_head, hidden_states)\n\n"
        "    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
        "        if self.lm_head is None:\n"
        "            raise RuntimeError(\n"
        '                "DFly requires the target LM head before computing logits"\n'
        "            )\n"
        "        if (\n"
        "            getattr(self.lm_head, '_hy41_unified_ptpc', False)\n"
        "            and self.logits_processor.soft_cap is None\n"
        "            and getattr(self.lm_head, 'bias', None) is None\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_linear_w8a16_ptpc_bf16,\n"
        "            )\n"
        "            fast_bf16 = try_linear_w8a16_ptpc_bf16(\n"
        "                hidden_states,\n"
        "                getattr(self.lm_head, '_hy41_w_row', None),\n"
        "                getattr(self.lm_head, '_hy41_ws_row', None),\n"
        "            )\n"
        "            if fast_bf16 is not None:\n"
        "                return fast_bf16\n"
        "        out = self.logits_processor(self.lm_head, hidden_states, skip_gather=True)\n"
        "        assert out is not None\n"
        "        return out if out.dtype == torch.bfloat16 else out.to(torch.bfloat16)\n\n"
        "    def compute_lc_low_local(\n"
        "        self,\n"
        "        hidden: torch.Tensor,\n"
        "        previous_ids: torch.Tensor,\n"
        "        step: int,\n"
        "        *,\n"
        "        apply_slot_scale: bool = False,\n"
        "        combined_buf: torch.Tensor | None = None,\n"
        "    ) -> torch.Tensor:\n"
        "        assert self.model.logit_correction is not None\n"
        "        return self.model.logit_correction.forward_low(\n"
        "            hidden,\n"
        "            self.embed_input_ids(previous_ids),\n"
        "            slot=step,\n"
        "            apply_slot_scale=apply_slot_scale,\n"
        "            combined_buf=combined_buf,\n"
        "        )\n\n"
        "    def apply_logit_correction_local(\n"
        "        self,\n"
        "        hidden: torch.Tensor,\n"
        "        previous_ids: torch.Tensor,\n"
        "        step: int,\n"
        "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
        "        assert self.model.logit_correction is not None\n"
        "        return self.model.logit_correction.forward_local(\n"
        "            hidden,\n"
        "            self.embed_input_ids(previous_ids),\n"
        "            slot=step,\n"
        "        )",
    )

    # 4. Untied FP8 copy of shared target lm_head for DFly2.1 draft logits
    p_dspec = vllm_root / "models" / "hy_v4" / "common" / "dfly_speculator.py"
    _patch_once(
        p_dspec,
        "SPARK_HY41_DFLY_LM_HEAD_FP8",
        "        if not draft.has_own_lm_head:\n"
        "            share_target_lm_head(\n"
        "                draft,\n"
        "                get_target_lm_head(target_model, language_model),\n"
        "                quantization=None,\n"
        "            )\n"
        "        head = draft.lm_head\n"
        "        if head is None or draft.model.embed_tokens is None:\n"
        '            raise ValueError("DFly requires compatible target embedding and LM head")\n'
        "        if draft.model.embed_tokens.weight.dtype != self.dtype or (\n"
        "            not draft.has_own_lm_head and head.weight.dtype != self.dtype\n"
        "        ):\n"
        '            raise ValueError("DFly requires BF16 shared embedding and LM head weights")',
        "        import os as _hy41_os\n"
        "        from vllm.config import set_current_vllm_config as _hy41_set_vcfg\n"
        "        from vllm.config.quantization import QuantizationConfigArgs as _Hy41QArgs\n"
        "        from vllm.model_executor.layers.linear import UnquantizedLinearMethod as _Hy41UnqLin\n"
        "        from vllm.model_executor.layers.vocab_parallel_embedding import (\n"
        "            UnquantizedEmbeddingMethod as _Hy41UnqEmb,\n"
        "        )\n"
        "        _tgt_head = get_target_lm_head(target_model, language_model)\n"
        "        _tgt_head_unq = isinstance(\n"
        "            getattr(_tgt_head, 'quant_method', None), (_Hy41UnqEmb, _Hy41UnqLin)\n"
        "        )\n"
        "        _dfly_head_qspec = None\n"
        "        if (\n"
        "            _tgt_head_unq\n"
        "            and _hy41_os.environ.get('SPARK_HY41_DFLY_ONLOAD_FP8', '0') == '1'\n"
        "            and _hy41_os.environ.get('SPARK_HY41_DFLY_LM_HEAD_FP8', '1') == '1'\n"
        "        ):\n"
        "            _dfly_head_qspec = _Hy41QArgs(lm_head='fp8_per_channel').lm_head\n"
        "        if not draft.has_own_lm_head:\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                set_dfly_quant_ctx as _hy41_set_dfly_qctx,\n"
        "            )\n"
        "            _hy41_set_dfly_qctx(True)\n"
        "            try:\n"
        "                with _hy41_set_vcfg(self.vllm_config):\n"
        "                    share_target_lm_head(\n"
        "                        draft,\n"
        "                        _tgt_head,\n"
        "                        quantization=_dfly_head_qspec,\n"
        "                    )\n"
        "            finally:\n"
        "                _hy41_set_dfly_qctx(False)\n"
        "        head = draft.lm_head\n"
        "        if head is None or draft.model.embed_tokens is None:\n"
        '            raise ValueError("DFly requires compatible target embedding and LM head")\n'
        "        _head_unq = isinstance(\n"
        "            getattr(head, 'quant_method', None), (_Hy41UnqEmb, _Hy41UnqLin)\n"
        "        )\n"
        "        if draft.model.embed_tokens.weight.dtype != self.dtype or (\n"
        "            not draft.has_own_lm_head and _head_unq and head.weight.dtype != self.dtype\n"
        "        ):\n"
        '            raise ValueError("DFly requires BF16 shared embedding and LM head weights")',
    )
    _patch_once(
        p_dspec,
        "self.use_tp_local_argmax",
        "    def __init__(\n"
        "        self,\n"
        '        model: "HYV4DFlyForCausalLM",\n'
        "        draft_tokens: torch.Tensor,\n"
        "        sample_fn: Callable[..., torch.Tensor],\n"
        "        num_speculative_steps: int,\n"
        "    ):\n"
        "        super().__init__()\n"
        "        self.model = model\n"
        "        self.query_width = model.model.query_width\n"
        "        self.sample_from_anchor = model.model.sample_from_anchor\n"
        "        self.use_logit_correction = model.model.logit_correction is not None\n"
        "        self.num_speculative_steps = num_speculative_steps\n"
        "        self.sample_fn = sample_fn\n"
        '        self.register_buffer("draft_tokens", draft_tokens, persistent=False)\n\n'
        "    def forward(\n"
        "        self,\n"
        "        input_ids: torch.Tensor,\n"
        "        positions: torch.Tensor,\n"
        "        target_hidden: torch.Tensor,\n"
        "        active: torch.Tensor,\n"
        "    ) -> torch.Tensor:\n"
        "        batch = active.shape[0]\n"
        "        embeddings = self.model.embed_input_ids(input_ids)\n"
        "        blocks = embeddings.view(batch, self.query_width, -1)\n"
        "        blocks = self.model.model.mtp_fusion(blocks, target_hidden)\n"
        "        hidden = self.model(\n"
        "            input_ids=input_ids,\n"
        "            positions=positions,\n"
        "            inputs_embeds=blocks.reshape(embeddings.shape),\n"
        "        ).view(batch, self.query_width, -1)\n"
        "        previous = input_ids.view(batch, self.query_width)[:, 0].long()\n"
        "        slot_offset = 0 if self.sample_from_anchor else 1\n"
        "        num_steps = self.num_speculative_steps\n"
        "        if self.use_logit_correction:\n"
        "            step_hiddens = (\n"
        "                hidden[:, slot_offset : slot_offset + num_steps]\n"
        "                .transpose(0, 1)\n"
        "                .contiguous()\n"
        "            )\n"
        "            base_logits = self.model.compute_logits(\n"
        "                step_hiddens.reshape(num_steps * batch, -1)\n"
        "            ).view(num_steps, batch, -1)\n"
        "            for step in range(num_steps):\n"
        "                slot_hidden = step_hiddens[step]\n"
        "                corrected_logits, lc_low = self.model.apply_logit_correction(\n"
        "                    base_logits[step],\n"
        "                    slot_hidden,\n"
        "                    previous,\n"
        "                    step=step,\n"
        "                    inplace=True,\n"
        "                )\n"
        "                previous = self.sample_fn(\n"
        "                    step,\n"
        "                    corrected_logits,\n"
        "                    slot_hidden=slot_hidden,\n"
        "                    lc_low=lc_low,\n"
        "                    logits_as_input=True,\n"
        "                )\n"
        "                self.draft_tokens[:batch, step] = torch.where(active, previous, -1)",
        "    def __init__(\n"
        "        self,\n"
        '        model: "HYV4DFlyForCausalLM",\n'
        "        draft_tokens: torch.Tensor,\n"
        "        sample_fn: Callable[..., torch.Tensor],\n"
        "        num_speculative_steps: int,\n"
        "        *,\n"
        "        use_tp_local_argmax: bool = False,\n"
        "        vocab_start: int = 0,\n"
        "        valid_vocab: int = 0,\n"
        "        confidence_probs: torch.Tensor | None = None,\n"
        "        confidence_with_lc: bool = False,\n"
        "        sparse_prob_draft: Any = None,\n"
        "        draft_idx_mapping: torch.Tensor | None = None,\n"
        "        draft_temperature: torch.Tensor | None = None,\n"
        "        draft_seeds: torch.Tensor | None = None,\n"
        "        draft_anchors: torch.Tensor | None = None,\n"
        "    ):\n"
        "        super().__init__()\n"
        "        self.model = model\n"
        "        self.query_width = model.model.query_width\n"
        "        self.sample_from_anchor = model.model.sample_from_anchor\n"
        "        self.use_logit_correction = model.model.logit_correction is not None\n"
        "        self.num_speculative_steps = num_speculative_steps\n"
        "        self.sample_fn = sample_fn\n"
        "        self.use_tp_local_argmax = bool(use_tp_local_argmax)\n"
        "        self._vocab_start = int(vocab_start)\n"
        "        self._valid_vocab = int(valid_vocab)\n"
        "        self.confidence_with_lc = bool(confidence_with_lc)\n"
        "        self.sparse_prob_draft = sparse_prob_draft\n"
        "        self.use_sparse_top8 = bool(\n"
        "            use_tp_local_argmax\n"
        "            and sparse_prob_draft is not None\n"
        "            and getattr(sparse_prob_draft, 'enabled', False)\n"
        "            and draft_idx_mapping is not None\n"
        "            and draft_temperature is not None\n"
        "            and draft_seeds is not None\n"
        "            and draft_anchors is not None\n"
        "        )\n"
        "        self._draft_idx_mapping = draft_idx_mapping\n"
        "        self._draft_temperature = draft_temperature\n"
        "        self._draft_seeds = draft_seeds\n"
        "        self._draft_anchors = draft_anchors\n"
        '        self.register_buffer("draft_tokens", draft_tokens, persistent=False)\n'
        "        if confidence_probs is not None:\n"
        '            self.register_buffer("confidence_probs", confidence_probs, persistent=False)\n'
        "        else:\n"
        "            self.confidence_probs = None\n"
        "        max_reqs = int(draft_tokens.shape[0])\n"
        "        dev = draft_tokens.device\n"
        "        self.register_buffer(\n"
        '            "_previous_buf",\n'
        "            torch.zeros(max_reqs, dtype=torch.int64, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_local_top2_pack",\n'
        "            torch.zeros((max_reqs, 4), dtype=torch.float32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_local_top8_pack",\n'
        "            torch.zeros((max_reqs, 16), dtype=torch.float32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "draft_top2_ids",\n'
        "            torch.full(\n"
        "                (max_reqs, num_speculative_steps),\n"
        "                -1,\n"
        "                dtype=torch.int64,\n"
        "                device=dev,\n"
        "            ),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "draft_top2_margin",\n'
        "            torch.full(\n"
        "                (max_reqs, num_speculative_steps),\n"
        "                1.0e9,\n"
        "                dtype=torch.float32,\n"
        "                device=dev,\n"
        "            ),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_lc_combined_buf",\n'
        "            torch.empty((max_reqs, 6144), dtype=torch.bfloat16, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_lc_cum_surv",\n'
        "            torch.ones((max_reqs,), dtype=torch.float32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_lc_alive_flag",\n'
        "            torch.ones((1,), dtype=torch.int32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_lc_cta_scratch",\n'
        "            torch.empty((max(max_reqs, 1), 64, 16), dtype=torch.float32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_lc_done_cnt",\n'
        "            torch.zeros((max(max_reqs, 2),), dtype=torch.int32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        _bush_cap = max(8, 2 * min(max(max_reqs, 1), 4))\n"
        "        from vllm.models.hy_v4_flash.nvidia.ytree_hy41 import (\n"
        "            spark_hy41_sparkspec_bush_enabled,\n"
        "            spark_hy41_sparkspec_phase_gate_enabled,\n"
        "            spark_hy41_sparkspec_prob_tree_enabled,\n"
        "            spark_hy41_ytree_enabled,\n"
        "            spark_hy41_ytree_max_reqs,\n"
        "        )\n"
        "        self._bush_max_reqs = spark_hy41_ytree_max_reqs()\n"
        "        self._enable_sparkspec_bush = (\n"
        "            spark_hy41_ytree_enabled()\n"
        "            and spark_hy41_sparkspec_bush_enabled()\n"
        "            and hasattr(torch.ops, 'hy41_sm121')\n"
        "            and hasattr(torch.ops.hy41_sm121, 'dfly_combine_top8_bush_step0_pack')\n"
        "            and hasattr(torch.ops.hy41_sm121, 'dfly_extract_alt1_top2_pack')\n"
        "        )\n"
        "        self._enable_sparkspec_prob_tree = (\n"
        "            spark_hy41_ytree_enabled()\n"
        "            and spark_hy41_sparkspec_prob_tree_enabled()\n"
        "            and hasattr(torch.ops, 'hy41_sm121')\n"
        "            and hasattr(torch.ops.hy41_sm121, 'dfly_combine_top8_prob_bush_pack')\n"
        "        )\n"
        "        self._enable_sparkspec_phase_gate = (\n"
        "            self._enable_sparkspec_bush\n"
        "            and spark_hy41_sparkspec_phase_gate_enabled()\n"
        "            and hasattr(torch.ops.hy41_sm121, 'dfly_update_step1_phase_gate')\n"
        "        )\n"
        "        self._hy41_num_computed_gpu: torch.Tensor | None = None\n"
        "        self.register_buffer(\n"
        '            "_bush_s1_flag",\n'
        "            torch.ones((2,), dtype=torch.int32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "draft_top3_ids",\n'
        "            torch.full((max_reqs,), -1, dtype=torch.int64, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "draft_top3_margin",\n'
        "            torch.full((max_reqs,), 1.0e9, dtype=torch.float32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "draft_alt1_ids",\n'
        "            torch.full((max_reqs,), -1, dtype=torch.int64, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "draft_alt1_margin",\n'
        "            torch.full((max_reqs,), 1.0e9, dtype=torch.float32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "draft_alt1_top2_ids",\n'
        "            torch.full((max_reqs,), -1, dtype=torch.int64, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self._alt1_has_top2 = False\n"
        "        if self._enable_sparkspec_bush:\n"
        "            try:\n"
        "                _alt1_sch = torch._C._dispatch_find_schema_or_throw(\n"
        "                    'hy41_sm121::dfly_extract_alt1_top2_pack', ''\n"
        "                )\n"
        "                self._alt1_has_top2 = len(_alt1_sch.arguments) >= 5\n"
        "            except Exception:\n"
        "                self._alt1_has_top2 = False\n"
        "        self.register_buffer(\n"
        '            "_bush_h1_2b",\n'
        "            torch.empty((_bush_cap, 3072), dtype=torch.bfloat16, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_bush_prev_2b",\n'
        "            torch.zeros((_bush_cap,), dtype=torch.int64, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_bush_comb_2b",\n'
        "            torch.empty((_bush_cap, 6144), dtype=torch.bfloat16, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_bush_pack_2b",\n'
        "            torch.zeros((_bush_cap, 4), dtype=torch.float32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n"
        "        self.register_buffer(\n"
        '            "_bush_cta_scratch",\n'
        "            torch.empty((_bush_cap, 64, 4), dtype=torch.float32, device=dev),\n"
        "            persistent=False,\n"
        "        )\n\n"
        "    def forward(\n"
        "        self,\n"
        "        input_ids: torch.Tensor,\n"
        "        positions: torch.Tensor,\n"
        "        target_hidden: torch.Tensor,\n"
        "        active: torch.Tensor,\n"
        "    ) -> torch.Tensor:\n"
        "        batch = active.shape[0]\n"
        "        embeddings = self.model.embed_input_ids(input_ids)\n"
        "        blocks = embeddings.view(batch, self.query_width, -1)\n"
        "        blocks = self.model.model.mtp_fusion(blocks, target_hidden)\n"
        "        hidden = self.model(\n"
        "            input_ids=input_ids,\n"
        "            positions=positions,\n"
        "            inputs_embeds=blocks.reshape(embeddings.shape),\n"
        "        ).view(batch, self.query_width, -1)\n"
        "        slot_offset = 0 if self.sample_from_anchor else 1\n"
        "        num_steps = self.num_speculative_steps\n"
        "        if self.use_logit_correction and self.use_tp_local_argmax:\n"
        "            from vllm.distributed import tensor_model_parallel_all_gather\n\n"
        "            previous = self._previous_buf[:batch]\n"
        "            previous.copy_(input_ids.view(batch, self.query_width)[:, 0])\n"
        "            step_hiddens = (\n"
        "                hidden[:, slot_offset : slot_offset + num_steps]\n"
        "                .transpose(0, 1)\n"
        "                .contiguous()\n"
        "            )\n"
        "            local_base = self.model.compute_logits_local(\n"
        "                step_hiddens.reshape(num_steps * batch, -1)\n"
        "            ).view(num_steps, batch, -1)\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                maybe_pin_dfly_out_proj_l2,\n"
        "                try_dfly_conf_survival_gate_f32,\n"
        "                try_dfly_out_proj_add_top2_ptpc_bf16,\n"
        "                try_dfly_out_proj_add_top8_ptpc_bf16,\n"
        "            )\n"
        "            _lc_mod = self.model.model.logit_correction\n"
        "            maybe_pin_dfly_out_proj_l2(getattr(_lc_mod, 'out_proj', None))\n"
        "            pack_buf = self._local_top2_pack[:batch]\n"
        "            pack8_buf = self._local_top8_pack[:batch]\n"
        "            comb_buf = self._lc_combined_buf[:batch]\n"
        "            _use_bush = bool(\n"
        "                self._enable_sparkspec_bush\n"
        "                and (not self.use_sparse_top8 or self._enable_sparkspec_prob_tree)\n"
        "                and 0 < batch <= self._bush_max_reqs\n"
        "                and num_steps == 7\n"
        "            )\n"
        "            if not _use_bush:\n"
        "                self.draft_top3_ids[:batch].fill_(-1)\n"
        "                self.draft_alt1_ids[:batch].fill_(-1)\n"
        "                self.draft_alt1_top2_ids[:batch].fill_(-1)\n"
        "            for step in range(num_steps):\n"
        "                slot_hidden = step_hiddens[step]\n"
        "                _is_bush_s1 = _use_bush and step == 1\n"
        "                if _is_bush_s1:\n"
        "                    _b2 = 2 * batch\n"
        "                    _h2b = self._bush_h1_2b[:_b2]\n"
        "                    _h2b[:batch].copy_(slot_hidden)\n"
        "                    _h2b[batch:_b2].copy_(slot_hidden)\n"
        "                    _p2b = self._bush_prev_2b[:_b2]\n"
        "                    _p2b[:batch].copy_(previous)\n"
        "                    _p2b[batch:_b2].copy_(torch.clamp(self.draft_top2_ids[:batch, 0], min=0))\n"
        "                    _lc_low_2b = self.model.compute_lc_low_local(\n"
        "                        _h2b,\n"
        "                        _p2b,\n"
        "                        step,\n"
        "                        apply_slot_scale=self.confidence_with_lc,\n"
        "                        combined_buf=self._bush_comb_2b[:_b2],\n"
        "                    )\n"
        "                    lc_low = _lc_low_2b[:batch]\n"
        "                else:\n"
        "                    lc_low = self.model.compute_lc_low_local(\n"
        "                        slot_hidden,\n"
        "                        previous,\n"
        "                        step,\n"
        "                        apply_slot_scale=self.confidence_with_lc,\n"
        "                        combined_buf=comb_buf,\n"
        "                    )\n"
        "                if self.confidence_probs is not None:\n"
        "                    self.confidence_probs[:batch, step] = (\n"
        "                        self.model.compute_confidence(\n"
        "                            slot_hidden,\n"
        "                            lc_low if self.confidence_with_lc else None,\n"
        "                        )\n"
        "                    )\n"
        "                alive_flag = try_dfly_conf_survival_gate_f32(\n"
        "                    self.confidence_probs,\n"
        "                    active,\n"
        "                    self._lc_cum_surv,\n"
        "                    self._lc_alive_flag,\n"
        "                    step,\n"
        "                )\n"
        "                slot_sc_t = (\n"
        "                    None\n"
        "                    if self.confidence_with_lc\n"
        "                    else getattr(_lc_mod, 'slot_scale', None)\n"
        "                )\n"
        "                if self.use_sparse_top8:\n"
        "                    fused8_ok = try_dfly_out_proj_add_top8_ptpc_bf16(\n"
        "                        lc_low,\n"
        "                        slot_sc_t,\n"
        "                        step,\n"
        "                        _lc_mod.out_proj,\n"
        "                        local_base[step],\n"
        "                        alive_flag,\n"
        "                        self._lc_cta_scratch[:batch],\n"
        "                        self._lc_done_cnt,\n"
        "                        self._vocab_start,\n"
        "                        self._valid_vocab,\n"
        "                        pack8_buf,\n"
        "                    )\n"
        "                    if not fused8_ok:\n"
        "                        _low_s = (\n"
        "                            lc_low * slot_sc_t[step].to(lc_low.dtype)\n"
        "                            if slot_sc_t is not None\n"
        "                            else lc_low\n"
        "                        )\n"
        "                        _bias = (\n"
        "                            _lc_mod.out_proj.bias\n"
        "                            if not _lc_mod.out_proj.skip_bias_add\n"
        "                            else None\n"
        "                        )\n"
        "                        local_delta = _lc_mod.out_proj.quant_method.apply(\n"
        "                            _lc_mod.out_proj, _low_s, bias=_bias\n"
        "                        )\n"
        "                        torch.ops.hy41_sm121.dfly_local_add_top8_bf16(\n"
        "                            local_base[step],\n"
        "                            local_delta.to(torch.bfloat16),\n"
        "                            1.0,\n"
        "                            self._vocab_start,\n"
        "                            self._valid_vocab,\n"
        "                            pack8_buf,\n"
        "                        )\n"
        "                    gathered8 = tensor_model_parallel_all_gather(pack8_buf, dim=-1)\n"
        "                    _spd = self.sparse_prob_draft\n"
        "                    if _use_bush or (self._enable_sparkspec_prob_tree and num_steps == 7):\n"
        "                        torch.ops.hy41_sm121.dfly_combine_top8_prob_bush_pack(\n"
        "                            gathered8,\n"
        "                            active,\n"
        "                            self._draft_idx_mapping[:batch],\n"
        "                            self._draft_temperature,\n"
        "                            self._draft_seeds,\n"
        "                            self._draft_anchors[:batch],\n"
        "                            step,\n"
        "                            float(_spd.temp_scale),\n"
        "                            True,\n"
        "                            previous,\n"
        "                            self.draft_tokens,\n"
        "                            self.draft_top2_ids,\n"
        "                            self.draft_top2_margin,\n"
        "                            self.draft_top3_ids if (_use_bush and step == 0) else None,\n"
        "                            self.draft_top3_margin if (_use_bush and step == 0) else None,\n"
        "                            _spd.sparse_ids,\n"
        "                            _spd.sparse_probs,\n"
        "                            _spd.sparse_chosen_prob,\n"
        "                            _spd.sparse_chosen_id,\n"
        "                        )\n"
        "                        if _is_bush_s1:\n"
        "                            _alt_low = _lc_low_2b[batch : 2 * batch]\n"
        "                            _pack_alt = self._bush_pack_2b[:batch]\n"
        "                            _s1_alt_alive = alive_flag\n"
        "                            if (\n"
        "                                self._enable_sparkspec_phase_gate\n"
        "                                and self._draft_idx_mapping is not None\n"
        "                                and self._hy41_num_computed_gpu is not None\n"
        "                            ):\n"
        "                                torch.ops.hy41_sm121.dfly_update_step1_phase_gate(\n"
        "                                    active,\n"
        "                                    self._draft_idx_mapping[:batch],\n"
        "                                    self._hy41_num_computed_gpu,\n"
        "                                    alive_flag,\n"
        "                                    True,\n"
        "                                    self._bush_s1_flag,\n"
        "                                )\n"
        "                                _s1_alt_alive = self._bush_s1_flag[1:2]\n"
        "                            _f_alt = try_dfly_out_proj_add_top2_ptpc_bf16(\n"
        "                                _alt_low,\n"
        "                                slot_sc_t,\n"
        "                                1,\n"
        "                                _lc_mod.out_proj,\n"
        "                                local_base[1],\n"
        "                                _s1_alt_alive,\n"
        "                                self._bush_cta_scratch[:batch],\n"
        "                                self._lc_done_cnt,\n"
        "                                self._vocab_start,\n"
        "                                self._valid_vocab,\n"
        "                                _pack_alt,\n"
        "                            )\n"
        "                            if not _f_alt:\n"
        "                                _ls_a = (\n"
        "                                    _alt_low * slot_sc_t[1].to(_alt_low.dtype)\n"
        "                                    if slot_sc_t is not None\n"
        "                                    else _alt_low\n"
        "                                )\n"
        "                                _b_a = (\n"
        "                                    _lc_mod.out_proj.bias\n"
        "                                    if not _lc_mod.out_proj.skip_bias_add\n"
        "                                    else None\n"
        "                                )\n"
        "                                _ld_a = _lc_mod.out_proj.quant_method.apply(\n"
        "                                    _lc_mod.out_proj, _ls_a, bias=_b_a\n"
        "                                ).to(torch.bfloat16)\n"
        "                                torch.ops.hy41_sm121.dfly_local_add_top2_bf16(\n"
        "                                    local_base[1], _ld_a, 1.0, self._vocab_start, self._valid_vocab, _pack_alt\n"
        "                                )\n"
        "                            _g_alt = tensor_model_parallel_all_gather(_pack_alt, dim=-1)\n"
        "                            if self._alt1_has_top2:\n"
        "                                torch.ops.hy41_sm121.dfly_extract_alt1_top2_pack(\n"
        "                                    _g_alt, active, self.draft_alt1_ids, self.draft_alt1_margin, self.draft_alt1_top2_ids\n"
        "                                )\n"
        "                            else:\n"
        "                                self.draft_alt1_top2_ids[:batch].fill_(-1)\n"
        "                                torch.ops.hy41_sm121.dfly_extract_alt1_top2_pack(\n"
        "                                    _g_alt, active, self.draft_alt1_ids, self.draft_alt1_margin\n"
        "                                )\n"
        "                    else:\n"
        "                        torch.ops.hy41_sm121.dfly_combine_top8_sample_pack(\n"
        "                            gathered8,\n"
        "                            active,\n"
        "                            self._draft_idx_mapping[:batch],\n"
        "                            self._draft_temperature,\n"
        "                            self._draft_seeds,\n"
        "                            self._draft_anchors[:batch],\n"
        "                            step,\n"
        "                            float(_spd.temp_scale),\n"
        "                            True,\n"
        "                            previous,\n"
        "                            self.draft_tokens,\n"
        "                            self.draft_top2_ids,\n"
        "                            self.draft_top2_margin,\n"
        "                            _spd.sparse_ids,\n"
        "                            _spd.sparse_probs,\n"
        "                            _spd.sparse_chosen_prob,\n"
        "                            _spd.sparse_chosen_id,\n"
        "                        )\n"
        "                    continue\n"
        "                if _use_bush and step == 0:\n"
        "                    fused8_b0 = try_dfly_out_proj_add_top8_ptpc_bf16(\n"
        "                        lc_low,\n"
        "                        slot_sc_t,\n"
        "                        0,\n"
        "                        _lc_mod.out_proj,\n"
        "                        local_base[0],\n"
        "                        alive_flag,\n"
        "                        self._lc_cta_scratch[:batch],\n"
        "                        self._lc_done_cnt,\n"
        "                        self._vocab_start,\n"
        "                        self._valid_vocab,\n"
        "                        pack8_buf,\n"
        "                    )\n"
        "                    if not fused8_b0:\n"
        "                        _low_s = (\n"
        "                            lc_low * slot_sc_t[0].to(lc_low.dtype)\n"
        "                            if slot_sc_t is not None\n"
        "                            else lc_low\n"
        "                        )\n"
        "                        _bias = (\n"
        "                            _lc_mod.out_proj.bias\n"
        "                            if not _lc_mod.out_proj.skip_bias_add\n"
        "                            else None\n"
        "                        )\n"
        "                        local_delta = _lc_mod.out_proj.quant_method.apply(\n"
        "                            _lc_mod.out_proj, _low_s, bias=_bias\n"
        "                        )\n"
        "                        torch.ops.hy41_sm121.dfly_local_add_top8_bf16(\n"
        "                            local_base[0],\n"
        "                            local_delta.to(torch.bfloat16),\n"
        "                            1.0,\n"
        "                            self._vocab_start,\n"
        "                            self._valid_vocab,\n"
        "                            pack8_buf,\n"
        "                        )\n"
        "                    gathered8_b0 = tensor_model_parallel_all_gather(pack8_buf, dim=-1)\n"
        "                    torch.ops.hy41_sm121.dfly_combine_top8_bush_step0_pack(\n"
        "                        gathered8_b0,\n"
        "                        active,\n"
        "                        0,\n"
        "                        previous,\n"
        "                        self.draft_tokens,\n"
        "                        self.draft_top2_ids,\n"
        "                        self.draft_top2_margin,\n"
        "                        self.draft_top3_ids,\n"
        "                        self.draft_top3_margin,\n"
        "                    )\n"
        "                    continue\n"
        "                if _is_bush_s1:\n"
        "                    _b2 = 2 * batch\n"
        "                    _pack2b = self._bush_pack_2b[:_b2]\n"
        "                    _s1_alive = alive_flag\n"
        "                    if (\n"
        "                        self._enable_sparkspec_phase_gate\n"
        "                        and self._draft_idx_mapping is not None\n"
        "                        and self._hy41_num_computed_gpu is not None\n"
        "                    ):\n"
        "                        torch.ops.hy41_sm121.dfly_update_step1_phase_gate(\n"
        "                            active,\n"
        "                            self._draft_idx_mapping[:batch],\n"
        "                            self._hy41_num_computed_gpu,\n"
        "                            alive_flag,\n"
        "                            True,\n"
        "                            self._bush_s1_flag,\n"
        "                        )\n"
        "                        _s1_alive = self._bush_s1_flag\n"
        "                    fused_2b = try_dfly_out_proj_add_top2_ptpc_bf16(\n"
        "                        _lc_low_2b,\n"
        "                        slot_sc_t,\n"
        "                        1,\n"
        "                        _lc_mod.out_proj,\n"
        "                        local_base[1],\n"
        "                        _s1_alive,\n"
        "                        self._bush_cta_scratch[:_b2],\n"
        "                        self._lc_done_cnt,\n"
        "                        self._vocab_start,\n"
        "                        self._valid_vocab,\n"
        "                        _pack2b,\n"
        "                    )\n"
        "                    if not fused_2b:\n"
        "                        _low_s2b = (\n"
        "                            _lc_low_2b * slot_sc_t[1].to(_lc_low_2b.dtype)\n"
        "                            if slot_sc_t is not None\n"
        "                            else _lc_low_2b\n"
        "                        )\n"
        "                        _bias = (\n"
        "                            _lc_mod.out_proj.bias\n"
        "                            if not _lc_mod.out_proj.skip_bias_add\n"
        "                            else None\n"
        "                        )\n"
        "                        local_delta_2b = _lc_mod.out_proj.quant_method.apply(\n"
        "                            _lc_mod.out_proj, _low_s2b, bias=_bias\n"
        "                        ).to(torch.bfloat16)\n"
        "                        _base_2b = torch.cat((local_base[1], local_base[1]), dim=0)\n"
        "                        torch.ops.hy41_sm121.dfly_local_add_top2_bf16(\n"
        "                            _base_2b,\n"
        "                            local_delta_2b,\n"
        "                            1.0,\n"
        "                            self._vocab_start,\n"
        "                            self._valid_vocab,\n"
        "                            _pack2b,\n"
        "                        )\n"
        "                    gathered_2b = tensor_model_parallel_all_gather(_pack2b, dim=-1)\n"
        "                    torch.ops.hy41_sm121.dfly_combine_top2_pack(\n"
        "                        gathered_2b[:batch],\n"
        "                        active,\n"
        "                        1,\n"
        "                        previous,\n"
        "                        self.draft_tokens,\n"
        "                        self.draft_top2_ids,\n"
        "                        self.draft_top2_margin,\n"
        "                    )\n"
        "                    if self._alt1_has_top2:\n"
        "                        torch.ops.hy41_sm121.dfly_extract_alt1_top2_pack(\n"
        "                            gathered_2b[batch:_b2],\n"
        "                            active,\n"
        "                            self.draft_alt1_ids,\n"
        "                            self.draft_alt1_margin,\n"
        "                            self.draft_alt1_top2_ids,\n"
        "                        )\n"
        "                    else:\n"
        "                        self.draft_alt1_top2_ids[:batch].fill_(-1)\n"
        "                        torch.ops.hy41_sm121.dfly_extract_alt1_top2_pack(\n"
        "                            gathered_2b[batch:_b2],\n"
        "                            active,\n"
        "                            self.draft_alt1_ids,\n"
        "                            self.draft_alt1_margin,\n"
        "                        )\n"
        "                    continue\n"
        "                fused_ok = try_dfly_out_proj_add_top2_ptpc_bf16(\n"
        "                    lc_low,\n"
        "                    slot_sc_t,\n"
        "                    step,\n"
        "                    _lc_mod.out_proj,\n"
        "                    local_base[step],\n"
        "                    alive_flag,\n"
        "                    self._lc_cta_scratch[:batch],\n"
        "                    self._lc_done_cnt,\n"
        "                    self._vocab_start,\n"
        "                    self._valid_vocab,\n"
        "                    pack_buf,\n"
        "                )\n"
        "                if not fused_ok:\n"
        "                    _low_s = (\n"
        "                        lc_low * slot_sc_t[step].to(lc_low.dtype)\n"
        "                        if slot_sc_t is not None\n"
        "                        else lc_low\n"
        "                    )\n"
        "                    _bias = (\n"
        "                        _lc_mod.out_proj.bias\n"
        "                        if not _lc_mod.out_proj.skip_bias_add\n"
        "                        else None\n"
        "                    )\n"
        "                    local_delta = _lc_mod.out_proj.quant_method.apply(\n"
        "                        _lc_mod.out_proj, _low_s, bias=_bias\n"
        "                    )\n"
        "                    torch.ops.hy41_sm121.dfly_local_add_top2_bf16(\n"
        "                        local_base[step],\n"
        "                        local_delta.to(torch.bfloat16),\n"
        "                        1.0,\n"
        "                        self._vocab_start,\n"
        "                        self._valid_vocab,\n"
        "                        pack_buf,\n"
        "                    )\n"
        "                gathered = tensor_model_parallel_all_gather(pack_buf, dim=-1)\n"
        "                torch.ops.hy41_sm121.dfly_combine_top2_pack(\n"
        "                    gathered,\n"
        "                    active,\n"
        "                    step,\n"
        "                    previous,\n"
        "                    self.draft_tokens,\n"
        "                    self.draft_top2_ids,\n"
        "                    self.draft_top2_margin,\n"
        "                )\n"
        "        elif self.use_logit_correction:\n"
        "            previous = input_ids.view(batch, self.query_width)[:, 0].long()\n"
        "            step_hiddens = (\n"
        "                hidden[:, slot_offset : slot_offset + num_steps]\n"
        "                .transpose(0, 1)\n"
        "                .contiguous()\n"
        "            )\n"
        "            base_logits = self.model.compute_logits(\n"
        "                step_hiddens.reshape(num_steps * batch, -1)\n"
        "            ).view(num_steps, batch, -1)\n"
        "            for step in range(num_steps):\n"
        "                slot_hidden = step_hiddens[step]\n"
        "                corrected_logits, lc_low = self.model.apply_logit_correction(\n"
        "                    base_logits[step],\n"
        "                    slot_hidden,\n"
        "                    previous,\n"
        "                    step=step,\n"
        "                    inplace=True,\n"
        "                )\n"
        "                previous = self.sample_fn(\n"
        "                    step,\n"
        "                    corrected_logits,\n"
        "                    slot_hidden=slot_hidden,\n"
        "                    lc_low=lc_low,\n"
        "                    logits_as_input=True,\n"
        "                )\n"
        "                self.draft_tokens[:batch, step] = torch.where(active, previous, -1)",
    )
    _patch_once(
        p_dspec,
        "else:\n            previous = input_ids.view(batch, self.query_width)[:, 0].long()",
        "        else:\n"
        "            for step in range(num_steps):",
        "        else:\n"
        "            previous = input_ids.view(batch, self.query_width)[:, 0].long()\n"
        "            for step in range(num_steps):",
    )
    _patch_once(
        p_dspec,
        "SPARK_HY41_DFLY_LOCAL_ARGMAX",
        "        self.query_model = HYV4DFlyQueryModel(\n"
        "            draft, self.draft_tokens, self._sample_step, self.num_speculative_steps\n"
        "        )",
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import has_sm121_op as _hy41_has_op\n"
        "        _lc = draft.model.logit_correction\n"
        "        _si = getattr(head, 'shard_indices', None)\n"
        "        _can_tp_local = (\n"
        "            _hy41_os.environ.get('SPARK_HY41_DFLY_LOCAL_ARGMAX', '1') == '1'\n"
        "            and self.use_logit_correction\n"
        "            and _lc is not None\n"
        "            and not self.use_draft_logits\n"
        "            and not self.use_acceptance_estimator\n"
        "            and draft.logits_processor.soft_cap is None\n"
        "            and draft.logits_processor.head_dtype in (None, torch.bfloat16)\n"
        "            and _si is not None\n"
        "            and getattr(head, 'tp_size', 1) > 1\n"
        "            and head.tp_size == _lc.out_proj.tp_size\n"
        "            and head.tp_rank == _lc.out_proj.tp_rank\n"
        "            and _si.num_added_elements == 0\n"
        "            and _si.num_org_vocab_padding == 0\n"
        "            and head.num_embeddings_per_partition == _lc.out_proj.output_size_per_partition\n"
        "            and _hy41_has_op('dfly_local_add_top2_bf16')\n"
        "            and _hy41_has_op('dfly_combine_top2_pack')\n"
        "        )\n"
        "        _v_start = int(_si.org_vocab_start_index) if _si is not None else 0\n"
        "        _v_valid = int(_si.num_org_elements) if _si is not None else 0\n"
        "        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (\n"
        "            HY41SparseProbDraftState as _Hy41SPDState,\n"
        "            set_active_sparse_prob_draft_state as _hy41_set_spd,\n"
        "        )\n"
        "        self.sparse_prob_draft = None\n"
        "        if (\n"
        "            _can_tp_local\n"
        "            and _hy41_has_op('dfly_local_add_top8_bf16')\n"
        "            and _hy41_has_op('dfly_combine_top8_sample_pack')\n"
        "        ):\n"
        "            self.sparse_prob_draft = _Hy41SPDState(\n"
        "                self.max_num_reqs, self.num_speculative_steps, self.device\n"
        "            )\n"
        "            _hy41_set_spd(self.sparse_prob_draft)\n"
        "        else:\n"
        "            _hy41_set_spd(None)\n"
        "        self.query_model = HYV4DFlyQueryModel(\n"
        "            draft,\n"
        "            self.draft_tokens,\n"
        "            self._sample_step,\n"
        "            self.num_speculative_steps,\n"
        "            use_tp_local_argmax=_can_tp_local,\n"
        "            vocab_start=_v_start,\n"
        "            valid_vocab=_v_valid,\n"
        "            confidence_probs=(\n"
        "                self.draft_token_confidence_probs if self.use_confidence_head else None\n"
        "            ),\n"
        "            confidence_with_lc=self.confidence_head_with_lc,\n"
        "            sparse_prob_draft=self.sparse_prob_draft,\n"
        "            draft_idx_mapping=self.idx_mapping,\n"
        "            draft_temperature=self.temperature,\n"
        "            draft_seeds=self.seeds,\n"
        "            draft_anchors=self.anchors,\n"
        "        )\n"
        "        self.draft_top2_ids = self.query_model.draft_top2_ids\n"
        "        self.draft_top2_margin = self.query_model.draft_top2_margin\n"
        "        self.draft_top3_ids = self.query_model.draft_top3_ids\n"
        "        self.draft_top3_margin = self.query_model.draft_top3_margin\n"
        "        self.draft_alt1_ids = self.query_model.draft_alt1_ids\n"
        "        self.draft_alt1_margin = self.query_model.draft_alt1_margin\n"
        "        self.draft_alt1_top2_ids = self.query_model.draft_alt1_top2_ids\n"
        "        if _can_tp_local:\n"
        "            logger.info(\n"
        "                'HYV4 DFly TP-local sharded LogitCorrection enabled '\n"
        "                '(vocab shard [%d, %d), sparse_top8_prob=%s, temp_scale=%.2f, confidence_head=%s).',\n"
        "                _v_start,\n"
        "                _v_start + _v_valid,\n"
        "                bool(self.sparse_prob_draft is not None and self.sparse_prob_draft.enabled),\n"
        "                float(self.sparse_prob_draft.temp_scale) if self.sparse_prob_draft is not None else 1.0,\n"
        "                self.use_confidence_head,\n"
        "            )",
    )


def patch_adaptive_verification(vllm_root: Path) -> None:
    p_av = vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "adaptive_verification.py"
    _patch_once(
        p_av,
        "ys = np.minimum.accumulate(ys[::-1])[::-1]",
        "        xs, ys = np.asarray(curve, dtype=np.float64).T\n"
        "        ys = np.maximum.accumulate(ys)",
        "        xs, ys = np.asarray(curve, dtype=np.float64).T\n"
        "        ys = np.minimum.accumulate(ys[::-1])[::-1]\n"
        "        ys = np.maximum.accumulate(ys)",
    )
    _patch_once(
        p_av,
        "SPARK_HY41_AV_RANDOMIZE_PROFILE",
        "                yield {\n"
        '                    "num_tokens": num_tokens,\n'
        '                    "context_len": envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN,\n'
        "                }",
        "                yield {\n"
        '                    "num_tokens": num_tokens,\n'
        '                    "context_len": envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN,\n'
        '                    "randomize_inputs": (\n'
        '                        __import__("os").environ.get(\n'
        '                            "SPARK_HY41_AV_RANDOMIZE_PROFILE", "1"\n'
        '                        )\n'
        '                        == "1"\n'
        "                    ),\n"
        "                }",
    )
    _patch_once(
        p_av,
        "HY41 AdaptiveVerification profiled curves",
        '        logger.debug("DSpark cost tables: %s", self.cost_tables)',
        '        logger.info(\n'
        '            "HY41 AdaptiveVerification profiled curves: draft=%s verify=%s",\n'
        "            draft_curve,\n"
        "            verify_curve,\n"
        "        )\n"
        '        logger.debug("DSpark cost tables: %s", self.cost_tables)',
    )
    _patch_once(
        p_av,
        "SPARK_HY41_AV_MIN_SURVIVAL",
        "        steps = np.arange(self.num_speculative_steps)\n"
        "        valid = steps[None, :] < scheduled_drafts[:, None]\n"
        "        scores = np.sort(survival_probability[valid])[::-1]\n"
        "        num_non_draft_tokens_total = int(num_non_draft_tokens.sum())\n"
        "        max_draft_budget = min(\n"
        "            int(scheduled_drafts.sum()),\n"
        "            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),\n"
        "        )\n"
        "        scores = scores[:max_draft_budget]\n"
        "        draft_cost_ms, verify_cost_ms = self.cost_tables\n"
        "        num_sampling_requests = np.count_nonzero(\n"
        "            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens\n"
        "            >= self.req_states.prefill_len.np[slots]\n"
        "        )\n"
        "        num_tokens_to_estimated_accepted_tokens = np.concatenate(\n"
        "            ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))\n"
        "        )\n"
        "        costs = (\n"
        "            draft_cost_ms[num_reqs]\n"
        "            + verify_cost_ms[\n"
        "                num_non_draft_tokens_total : num_non_draft_tokens_total\n"
        "                + max_draft_budget\n"
        "                + 1\n"
        "            ]\n"
        "        )\n"
        "        tokens_per_ms = num_tokens_to_estimated_accepted_tokens / costs\n"
        "        draft_budget = int(np.argmax(tokens_per_ms))",
        "        import os as _hy41_av_os\n"
        "        _av_min_surv = float(_hy41_av_os.environ.get('SPARK_HY41_AV_MIN_SURVIVAL', '0.0') or '0.0')\n"
        "        _av_v_scale = float(_hy41_av_os.environ.get('SPARK_HY41_AV_VERIFY_COST_SCALE', '1.0') or '1.0')\n"
        "        _av_min_drafts = int(_hy41_av_os.environ.get('SPARK_HY41_AV_MIN_DRAFTS', '0') or '0')\n"
        "        _av_t_beta = float(_hy41_av_os.environ.get('SPARK_HY41_AV_TEMP_BETA', '0.0') or '0.0')\n"
        "        _av_cg_cap = _hy41_av_os.environ.get('SPARK_HY41_AV_RESPECT_CUDAGRAPH_CAP', '1') == '1'\n"
        "        _surv_copied = False\n"
        "        if scheduled_drafts.size > 0 and int(scheduled_drafts.max()) > 7:\n"
        "            survival_probability = survival_probability.copy()\n"
        "            _surv_copied = True\n"
        "            for _r in range(int(scheduled_drafts.shape[0])):\n"
        "                _sd = int(scheduled_drafts[_r])\n"
        "                if _sd > 7:\n"
        "                    survival_probability[_r, :_sd] = np.maximum(\n"
        "                        survival_probability[_r, 0:1], _av_min_surv\n"
        "                    )\n"
        "        if _av_t_beta > 0.0 and scheduled_drafts.size > 0:\n"
        "            _req_t_np = getattr(self, '_hy41_req_temp_np', None)\n"
        "            if _req_t_np is not None:\n"
        "                _slot_t = _req_t_np[slots]\n"
        "                if np.any(_slot_t > 0.0):\n"
        "                    if not _surv_copied:\n"
        "                        survival_probability = survival_probability.copy()\n"
        "                        _surv_copied = True\n"
        "                    _exp_steps = np.arange(1, 8, dtype=survival_probability.dtype)\n"
        "                    for _r in range(int(scheduled_drafts.shape[0])):\n"
        "                        _sd = int(scheduled_drafts[_r])\n"
        "                        _tr = float(_slot_t[_r])\n"
        "                        if _tr > 0.0 and 0 < _sd <= 7:\n"
        "                            _alpha = 1.0 / (1.0 + _av_t_beta * _tr)\n"
        "                            survival_probability[_r, :_sd] *= _alpha ** _exp_steps[:_sd]\n"
        "        steps = np.arange(self.num_speculative_steps)\n"
        "        valid = steps[None, :] < scheduled_drafts[:, None]\n"
        "        if _av_min_surv > 0.0:\n"
        "            valid = valid & (survival_probability >= _av_min_surv)\n"
        "        scores = np.sort(survival_probability[valid])[::-1]\n"
        "        num_non_draft_tokens_total = int(num_non_draft_tokens.sum())\n"
        "        max_draft_budget = min(\n"
        "            int(scheduled_drafts.sum()),\n"
        "            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),\n"
        "        )\n"
        "        _cg_lim = int(getattr(self, '_cudagraph_limit', 0) or 0)\n"
        "        if (\n"
        "            _av_cg_cap\n"
        "            and num_reqs > 1\n"
        "            and _cg_lim > 0\n"
        "            and num_non_draft_tokens_total < _cg_lim\n"
        "            and not bool(np.all(scheduled_drafts > 7))\n"
        "        ):\n"
        "            max_draft_budget = min(\n"
        "                max_draft_budget, _cg_lim - num_non_draft_tokens_total\n"
        "            )\n"
        "        scores = scores[:max_draft_budget]\n"
        "        eff_max_budget = int(scores.shape[0])\n"
        "        draft_cost_ms, verify_cost_ms = self.cost_tables\n"
        "        num_sampling_requests = np.count_nonzero(\n"
        "            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens\n"
        "            >= self.req_states.prefill_len.np[slots]\n"
        "        )\n"
        "        num_tokens_to_estimated_accepted_tokens = np.concatenate(\n"
        "            ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))\n"
        "        )\n"
        "        verify_slice = verify_cost_ms[\n"
        "            num_non_draft_tokens_total : num_non_draft_tokens_total\n"
        "            + eff_max_budget\n"
        "            + 1\n"
        "        ]\n"
        "        if _av_v_scale != 1.0 and verify_slice.shape[0] > 1:\n"
        "            verify_slice = verify_slice[0] + (verify_slice - verify_slice[0]) * _av_v_scale\n"
        "        costs = draft_cost_ms[num_reqs] + verify_slice\n"
        "        tokens_per_ms = num_tokens_to_estimated_accepted_tokens / costs\n"
        "        draft_budget = int(np.argmax(tokens_per_ms))\n"
        "        if _av_min_drafts > 0 and max_draft_budget > 0:\n"
        "            draft_budget = max(draft_budget, min(max_draft_budget, num_reqs * _av_min_drafts))",
    )


def patch_moe_and_nvfp4(vllm_root: Path) -> None:
    # 1. GateLinear(3072, 512): allow BF16 weight -> cuBLAS BF16 Tensor Core FP32 epilogue on SM121
    p_moe = vllm_root / "models" / "hy_v4" / "nvidia" / "moe.py"
    _patch_once(
        p_moe,
        "SPARK_HY41_BF16_ROUTER_GEMM",
        "        self.gate = GateLinear(\n"
        "            config.hidden_size,\n"
        "            config.num_experts,\n"
        "            bias=False,\n"
        "            out_dtype=torch.float32,\n"
        "            params_dtype=torch.float32,\n"
        '            prefix=f"{prefix}.gate",\n'
        "        )",
        "        import os as _hy41_os\n"
        "        _router_bf16 = _hy41_os.environ.get('SPARK_HY41_BF16_ROUTER_GEMM', '0') == '1'\n"
        "        self.gate = GateLinear(\n"
        "            config.hidden_size,\n"
        "            config.num_experts,\n"
        "            bias=False,\n"
        "            out_dtype=torch.float32,\n"
        "            params_dtype=torch.bfloat16 if _router_bf16 else torch.float32,\n"
        '            prefix=f"{prefix}.gate",\n'
        "        )",
    )

    # 2. ModelOptNvFp4Config: SPARK_HY41_NVFP4_MOE_MODE={auto,w4a16,w4a4,per_token}
    p_mopt = vllm_root / "model_executor" / "layers" / "quantization" / "modelopt.py"
    _patch_once(
        p_mopt,
        "SPARK_HY41_NVFP4_MOE_MODE",
        "        if quant_method == \"NVFP4\":\n"
        "            config_groups = original_config.get(\"config_groups\")",
        "        import os as _hy41_os\n"
        "        _hy41_moe_mode = _hy41_os.environ.get('SPARK_HY41_NVFP4_MOE_MODE', 'auto').strip().lower()\n"
        "        if quant_method == \"NVFP4\" and _hy41_moe_mode == \"w4a16\":\n"
        "            logger.info_once('SPARK_HY41_NVFP4_MOE_MODE=w4a16: routing NVFP4 MoE through W4A16_NVFP4 (Marlin FP4xBF16, KL=0.0179).')\n"
        "            quant_method = \"W4A16_NVFP4\"\n"
        "        elif quant_method == \"NVFP4\":\n"
        "            config_groups = original_config.get(\"config_groups\")",
    )
    _patch_once(
        p_mopt,
        "_hy41_act_mode == 'per_token'",
        "        if quant_config.moe_activation_override is not None:",
        "        import os as _hy41_os\n"
        "        _hy41_act_mode = _hy41_os.environ.get('SPARK_HY41_NVFP4_MOE_MODE', 'auto').strip().lower()\n"
        "        if _hy41_act_mode == 'per_token' and not self.use_a16 and quant_config.moe_activation_override is None:\n"
        "            logger.info_once('SPARK_HY41_NVFP4_MOE_MODE=per_token: enabling dynamic per-token NVFP4 MoE activation scaling.')\n"
        "            activation_key = kNvfp4DynamicToken\n"
        "        if quant_config.moe_activation_override is not None:",
    )


def patch_hy41_models(vllm_root: Path) -> None:
    # 1. HYV4FlashForCausalLM + HYV4FlashModel: attach glp, glp_capture, HYV4FlashModelState
    # Note: vl_model.py already delegates get_model_state_cls() to HYV4FlashForCausalLM.
    p_model = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "model.py"
    _patch_once(
        p_model,
        "self.glp = glp_steering(",
        "        self.init_engram(vllm_config, prefix)",
        "        self.init_engram(vllm_config, prefix)\n"
        "        from vllm.models.hy_v4_flash.glp import (\n"
        "            glp_activation_capture,\n"
        "            glp_steering,\n"
        "        )\n"
        "        self.glp = glp_steering(\n"
        "            self.config.num_hidden_layers,\n"
        "            self.config.hidden_size,\n"
        "            self.config.hc_mult,\n"
        "            vllm_config.scheduler_config.max_num_batched_tokens,\n"
        "        )\n"
        "        self.glp_capture = glp_activation_capture(\n"
        "            self.config.num_hidden_layers,\n"
        "            self.config.hidden_size,\n"
        "        )",
    )
    _patch_once(
        p_model,
        "def _hy41_model_state_cls():",
        "class HYV4FlashForCausalLM(\n",
        "def _hy41_model_state_cls():\n"
        "    from vllm.models.hy_v4_flash.nvidia.model_state import HYV4FlashModelState\n"
        "    return HYV4FlashModelState\n\n\n"
        "def _capture_ihc_fold_mean(carry: IHCCarry, row_idx: int) -> torch.Tensor:\n"
        "    op = getattr(getattr(torch.ops, 'hy41_sm121', None), 'ihc_fold_mean_f32', None)\n"
        "    if op is not None and carry.mlp_out.is_contiguous() and carry.residual.is_contiguous() and carry.post_gates.is_contiguous():\n"
        "        return op(carry.mlp_out, carry.residual, carry.post_gates, row_idx)\n"
        "    x = carry.mlp_out[row_idx].float()\n"
        "    res = carry.residual[row_idx].float()\n"
        "    pg = carry.post_gates.view(carry.residual.shape[0], -1)[row_idx].float().unsqueeze(-1)\n"
        "    folded = (res + pg * x.unsqueeze(0)).to(torch.bfloat16).float()\n"
        "    return folded.mean(dim=0)\n\n\n"
        "class HYV4FlashForCausalLM(\n",
    )
    _patch_once(
        p_model,
        "return _hy41_model_state_cls()",
        "    requires_raw_input_tokens = True\n",
        "    requires_raw_input_tokens = True\n\n"
        "    @classmethod\n"
        "    def get_model_state_cls(cls):\n"
        "        return _hy41_model_state_cls()\n",
    )

    _patch_once(
        p_model,
        "def forward_ihc_fused(",
        "        self.init_ihc_boundaries()\n\n\nclass HYV4FlashModel(",
        "        self.init_ihc_boundaries()\n\n"
        "    def forward_ihc_fused(\n"
        "        self,\n"
        "        positions: torch.Tensor,\n"
        "        hidden_states: torch.Tensor,\n"
        "        carry: IHCCarry | None,\n"
        "        *,\n"
        "        glp=None,\n"
        "        steer_rows: torch.Tensor | None = None,\n"
        "        sequence_parallel: bool = False,\n"
        "        defer_mlp_ihc: bool = False,\n"
        "    ) -> IHCCarry:\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            arm_ihc_fp8_epilogue,\n"
        "            arm_roce_oneshot_ihc_defer,\n"
        "            can_dense_mlp_sp_hy41,\n"
        "            can_moe_sp_local_latent,\n"
        "            can_sparse_sp_full_heads,\n"
        "            can_swa_sp_full_heads,\n"
        "            clear_ihc_fp8_epilogue,\n"
        "            disarm_roce_oneshot_ihc_defer,\n"
        "            flush_pending_roce_oneshot_ihc,\n"
        "            sp_allgather_bf16,\n"
        "        )\n"
        "        assert self.ihc_attn_boundary is not None\n"
        "        assert self.ihc_mlp_boundary is not None\n"
        "        full_num_tokens = int(positions.shape[-1])\n"
        "        _sp_swa = sequence_parallel and can_swa_sp_full_heads(self.self_attn, full_num_tokens)\n"
        "        _sp_sparse = sequence_parallel and (not _sp_swa) and can_sparse_sp_full_heads(self.self_attn, full_num_tokens)\n"
        "        try:\n"
        "            if _sp_swa or _sp_sparse:\n"
        "                arm_ihc_fp8_epilogue(need_bf16=not _sp_swa)\n"
        "            if carry is None:\n"
        "                boundary = self.ihc_attn_boundary(\n"
        "                    self.hc_attn_layer.prepare_input(hidden_states)\n"
        "                )\n"
        "            else:\n"
        "                boundary = self.ihc_attn_boundary(\n"
        "                    carry.residual, carry.mlp_out, carry.post_gates\n"
        "                )\n"
        "            flush_pending_roce_oneshot_ihc()\n"
        "            residual, hidden_states, post_gates = boundary\n"
        "            if sequence_parallel:\n"
        "                if _sp_swa or _sp_sparse:\n"
        "                    hidden_states = self.self_attn(\n"
        "                        positions=positions,\n"
        "                        hidden_states=hidden_states,\n"
        "                        sequence_parallel=True,\n"
        "                        sp_local_input=True,\n"
        "                        full_num_tokens=full_num_tokens,\n"
        "                    )\n"
        "                else:\n"
        "                    clear_ihc_fp8_epilogue()\n"
        "                    attn_in = sp_allgather_bf16(hidden_states)[:full_num_tokens]\n"
        "                    hidden_states = self.self_attn(\n"
        "                        positions=positions,\n"
        "                        hidden_states=attn_in,\n"
        "                        sequence_parallel=True,\n"
        "                    )\n"
        "        finally:\n"
        "            if sequence_parallel:\n"
        "                clear_ihc_fp8_epilogue()\n"
        "        if not sequence_parallel:\n"
        "            _glp_steers_attn = (\n"
        "                glp is not None\n"
        "                and glp.steer_attn_enabled\n"
        "                and self.layer_idx in glp.layers\n"
        "                and glp.should_steer_now()\n"
        "            )\n"
        "            if not _glp_steers_attn:\n"
        "                arm_roce_oneshot_ihc_defer()\n"
        "            try:\n"
        "                hidden_states = self.self_attn(\n"
        "                    positions=positions, hidden_states=hidden_states\n"
        "                )\n"
        "            finally:\n"
        "                disarm_roce_oneshot_ihc_defer()\n"
        "            hidden_states = self._deferred_reduce(hidden_states, False)\n"
        "            if _glp_steers_attn:\n"
        "                flush_pending_roce_oneshot_ihc()\n"
        "                glp.steer_attn(self.layer_idx, hidden_states, steer_rows)\n"
        "        if sequence_parallel and glp is not None:\n"
        "            flush_pending_roce_oneshot_ihc()\n"
        "            glp.steer_attn(self.layer_idx, hidden_states, steer_rows)\n"
        "        _sp_moe = sequence_parallel and can_moe_sp_local_latent(self.mlp, full_num_tokens)\n"
        "        _sp_dense = sequence_parallel and (not _sp_moe) and can_dense_mlp_sp_hy41(self.mlp, full_num_tokens)\n"
        "        try:\n"
        "            if _sp_moe or _sp_dense:\n"
        "                arm_ihc_fp8_epilogue(need_bf16=not _sp_dense)\n"
        "            try:\n"
        "                residual, hidden_states, post_gates = self.ihc_mlp_boundary(\n"
        "                    residual, hidden_states, post_gates\n"
        "                )\n"
        "            finally:\n"
        "                flush_pending_roce_oneshot_ihc()\n"
        "            if sequence_parallel:\n"
        "                if _sp_moe or _sp_dense:\n"
        "                    hidden_states = self.mlp(\n"
        "                        hidden_states,\n"
        "                        sequence_parallel=True,\n"
        "                        sp_local_input=True,\n"
        "                        full_num_tokens=full_num_tokens,\n"
        "                    )\n"
        "                else:\n"
        "                    clear_ihc_fp8_epilogue()\n"
        "                    mlp_in = sp_allgather_bf16(hidden_states)[:full_num_tokens]\n"
        "                    hidden_states = self.mlp(mlp_in, sequence_parallel=True)\n"
        "        finally:\n"
        "            if sequence_parallel:\n"
        "                clear_ihc_fp8_epilogue()\n"
        "        if sequence_parallel:\n"
        "            pass\n"
        "        else:\n"
        "            if defer_mlp_ihc:\n"
        "                arm_roce_oneshot_ihc_defer()\n"
        "            try:\n"
        "                hidden_states = self._deferred_reduce(\n"
        "                    self.mlp(hidden_states), False\n"
        "                )\n"
        "            finally:\n"
        "                disarm_roce_oneshot_ihc_defer()\n"
        "        return IHCCarry(hidden_states, residual, post_gates)\n\n\n"
        "class HYV4FlashModel(",
    )
    _patch_once(
        p_model,
        "self.glp.steer_ihc(",
        "        fused = self.uses_fused_ihc()\n"
        "        carry: IHCCarry | None = None\n"
        "        for index in range(self.start_layer, self.end_layer):\n"
        "            layer = self.layers[index]\n"
        "            if index in hash_indices:\n"
        "                if carry is not None:\n"
        "                    hidden = self.layers[index - 1].hc_mlp_layer.post(*carry)\n"
        "                    carry = None\n"
        "                hidden = layer.hc_attn_layer.prepare_input(hidden)\n"
        "                hidden = layer.engram_layer(hidden, hashes[hash_indices[index]])\n"
        "            if fused:\n"
        "                carry = layer.forward_ihc_fused(positions, hidden, carry)\n"
        "            else:\n"
        "                hidden, _ = layer(positions, hidden, None)\n"
        "        is_last_rank = get_pp_group().is_last_rank\n"
        "        if carry is not None:\n"
        "            output = (\n"
        "                self.hc_head.fused_post(*carry, self.norm) if is_last_rank else None\n"
        "            )\n"
        "            if output is not None:\n"
        "                return output\n"
        "            hidden = layer.hc_mlp_layer.post(*carry)\n"
        "        if not is_last_rank:\n"
        "            buffers = {k: v[: positions.shape[-1]] for k, v in self.pp_buffers.items()}\n"
        '            return IntermediateTensors({"hidden_states": hidden.flatten(1), **buffers})\n'
        "        return self.norm(self.hc_head(hidden))",
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            arm_engram_lookup_prefetch,\n"
        "            can_engram_carry_fusion,\n"
        "            can_prefill_sp,\n"
        "            clear_sp_final_gather_plan,\n"
        "            flush_pending_roce_oneshot_ihc,\n"
        "            settle_engram_lookup_prefetch,\n"
        "            sp_final_gather_bf16,\n"
        "            sp_shard_rows,\n"
        "        )\n"
        "        fused = self.uses_fused_ihc()\n"
        "        num_toks = int(positions.shape[-1])\n"
        "        steer_rows = (\n"
        "            self.glp.step_rows(num_toks) if self.glp is not None else None\n"
        "        )\n"
        "        cap_slot = (\n"
        "            self.glp_capture.check_armed_slot(num_toks)\n"
        "            if self.glp_capture is not None\n"
        "            else -1\n"
        "        )\n"
        "        cap_row = (\n"
        "            self.glp_capture.resolve_capture_row(num_toks)\n"
        "            if (cap_slot >= 0 and self.glp_capture is not None)\n"
        "            else (num_toks - 1)\n"
        "        )\n"
        "        cap_vecs: list[torch.Tensor] | None = [] if cap_slot >= 0 else None\n"
        "        is_last_rank = get_pp_group().is_last_rank\n"
        "        use_sp = (\n"
        "            fused\n"
        "            and cap_slot < 0\n"
        "            and get_pp_group().is_first_rank\n"
        "            and is_last_rank\n"
        "            and can_prefill_sp(num_toks)\n"
        "        )\n"
        "        if use_sp:\n"
        "            hidden = sp_shard_rows(hidden, pad_value=0)\n"
        "            if steer_rows is not None:\n"
        "                steer_rows = sp_shard_rows(steer_rows, pad_value=0)\n"
        "        engram_carry_ok = can_engram_carry_fusion()\n"
        "        can_defer_decode_ihc = (\n"
        "            not use_sp and cap_vecs is None and num_toks <= 64\n"
        "        )\n"
        "        carry: IHCCarry | None = None\n"
        "        try:\n"
        "            for index in range(self.start_layer, self.end_layer):\n"
        "                layer = self.layers[index]\n"
        "                if index in hash_indices:\n"
        "                    flush_pending_roce_oneshot_ihc()\n"
        "                    if fused and layer.hc_attn_layer.enable_ihc and engram_carry_ok:\n"
        "                        hidden = layer.engram_layer(\n"
        "                            hidden if carry is None else carry.residual,\n"
        "                            hashes[hash_indices[index]],\n"
        "                            sequence_parallel=use_sp,\n"
        "                            carry=carry,\n"
        "                        )\n"
        "                        carry = None\n"
        "                    else:\n"
        "                        if carry is not None:\n"
        "                            hidden = self.layers[index - 1].hc_mlp_layer.post(*carry)\n"
        "                            carry = None\n"
        "                        hidden = layer.hc_attn_layer.prepare_input(hidden)\n"
        "                        hidden = layer.engram_layer(\n"
        "                            hidden,\n"
        "                            hashes[hash_indices[index]],\n"
        "                            sequence_parallel=use_sp,\n"
        "                        )\n"
        "                if fused:\n"
        "                    next_idx = index + 1\n"
        "                    next_has_engram = (\n"
        "                        next_idx < self.end_layer and next_idx in hash_indices\n"
        "                    )\n"
        "                    if next_has_engram:\n"
        "                        arm_engram_lookup_prefetch(\n"
        "                            self.layers[next_idx].engram_layer,\n"
        "                            hashes[hash_indices[next_idx]],\n"
        "                            use_sp=use_sp,\n"
        "                        )\n"
        "                    _glp_steers_mlp = (\n"
        "                        self.glp is not None\n"
        "                        and index in self.glp.layers\n"
        "                        and self.glp.should_steer_now()\n"
        "                    )\n"
        "                    defer_mlp = (\n"
        "                        can_defer_decode_ihc\n"
        "                        and not _glp_steers_mlp\n"
        "                        and (\n"
        "                            (next_idx < self.end_layer and not next_has_engram)\n"
        "                            or (next_idx == self.end_layer and is_last_rank)\n"
        "                        )\n"
        "                    )\n"
        "                    carry = layer.forward_ihc_fused(\n"
        "                        positions,\n"
        "                        hidden,\n"
        "                        carry,\n"
        "                        glp=self.glp,\n"
        "                        steer_rows=steer_rows,\n"
        "                        sequence_parallel=use_sp,\n"
        "                        defer_mlp_ihc=defer_mlp,\n"
        "                    )\n"
        "                    if cap_vecs is not None and carry is not None:\n"
        "                        flush_pending_roce_oneshot_ihc()\n"
        "                        cap_vecs.append(_capture_ihc_fold_mean(carry, cap_row))\n"
        "                    if _glp_steers_mlp and carry is not None:\n"
        "                        flush_pending_roce_oneshot_ihc()\n"
        "                        self.glp.steer_ihc(\n"
        "                            index,\n"
        "                            carry.mlp_out,\n"
        "                            carry.residual,\n"
        "                            carry.post_gates,\n"
        "                            steer_rows,\n"
        "                        )\n"
        "                else:\n"
        "                    hidden, _ = layer._forward_ihc(\n"
        "                        positions, hidden, glp=self.glp, steer_rows=steer_rows\n"
        "                    )\n"
        "                    if cap_vecs is not None:\n"
        "                        cap_vecs.append(\n"
        "                            layer.hc_attn_layer.prepare_input(hidden)[cap_row]\n"
        "                            .float()\n"
        "                            .mean(dim=0)\n"
        "                        )\n"
        "            if cap_vecs is not None and self.glp_capture is not None:\n"
        "                self.glp_capture.commit_slot(cap_slot, cap_row + 1, cap_vecs)\n"
        "            if carry is not None:\n"
        "                output = (\n"
        "                    self.hc_head.fused_post(*carry, self.norm) if is_last_rank else None\n"
        "                )\n"
        "                flush_pending_roce_oneshot_ihc()\n"
        "                if output is not None:\n"
        "                    return sp_final_gather_bf16(output, num_toks) if use_sp else output\n"
        "                hidden = layer.hc_mlp_layer.post(*carry)\n"
        "        finally:\n"
        "            flush_pending_roce_oneshot_ihc()\n"
        "            settle_engram_lookup_prefetch()\n"
        "            clear_sp_final_gather_plan()\n"
        "        if not is_last_rank:\n"
        "            buffers = {k: v[: positions.shape[-1]] for k, v in self.pp_buffers.items()}\n"
        '            return IntermediateTensors({"hidden_states": hidden.flatten(1), **buffers})\n'
        "        out_final = self.norm(self.hc_head(hidden))\n"
        "        return sp_final_gather_bf16(out_final, num_toks) if use_sp else out_final",
    )

    # 2. HYV4DecoderLayer: wire glp & steer_rows in BOTH forward_ihc_fused and _forward_ihc
    p_base = vllm_root / "models" / "hy_v4" / "nvidia" / "model.py"
    _patch_once(
        p_base,
        "glp=None,",
        "    def forward_ihc_fused(\n"
        "        self,\n"
        "        positions: torch.Tensor,\n"
        "        hidden_states: torch.Tensor,\n"
        "        carry: IHCCarry | None,\n"
        "    ) -> IHCCarry:",
        "    def forward_ihc_fused(\n"
        "        self,\n"
        "        positions: torch.Tensor,\n"
        "        hidden_states: torch.Tensor,\n"
        "        carry: IHCCarry | None,\n"
        "        *,\n"
        "        glp=None,\n"
        "        steer_rows: torch.Tensor | None = None,\n"
        "    ) -> IHCCarry:",
    )
    _patch_once(
        p_base,
        "glp.steer_attn(",
        "        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)\n"
        "        hidden_states = self._deferred_reduce(hidden_states, sequence_parallel)\n",
        "        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)\n"
        "        hidden_states = self._deferred_reduce(hidden_states, sequence_parallel)\n"
        "        if glp is not None:\n"
        "            glp.steer_attn(self.layer_idx, hidden_states, steer_rows)\n",
    )
    _patch_once(
        p_base,
        "def _forward_ihc(\n        self,\n        positions: torch.Tensor,\n        hidden_states: torch.Tensor,\n        *,\n        glp=None,",
        "    def _forward_ihc(\n"
        "        self,\n"
        "        positions: torch.Tensor,\n"
        "        hidden_states: torch.Tensor,\n"
        "    ) -> tuple[torch.Tensor, None]:",
        "    def _forward_ihc(\n"
        "        self,\n"
        "        positions: torch.Tensor,\n"
        "        hidden_states: torch.Tensor,\n"
        "        *,\n"
        "        glp=None,\n"
        "        steer_rows: torch.Tensor | None = None,\n"
        "    ) -> tuple[torch.Tensor, None]:",
    )
    _patch_once(
        p_base,
        "glp.steer_ihc(self.layer_idx, hidden_states, residual, post_gates, _eff_steer_rows)",
        "        hidden_states = self._deferred_reduce(hidden_states, use_ihc_sequence_parallel)\n"
        "        hidden_states = self.hc_attn_layer.post(hidden_states, residual, post_gates)\n\n"
        "        hidden_states = self.hc_mlp_layer.prepare_input(hidden_states)\n"
        "        hidden_states, post_gates, residual = self.hc_mlp_layer.pre(hidden_states)\n"
        "        hidden_states = self.post_attention_layernorm(hidden_states)\n"
        "        if use_ihc_sequence_parallel:\n"
        "            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]\n"
        "        hidden_states = self.mlp(hidden_states)\n"
        "        hidden_states = self._deferred_reduce(hidden_states, use_ihc_sequence_parallel)\n"
        "        hidden_states = self.hc_mlp_layer.post(hidden_states, residual, post_gates)",
        "        hidden_states = self._deferred_reduce(hidden_states, use_ihc_sequence_parallel)\n"
        "        _eff_steer_rows = steer_rows\n"
        "        if glp is not None and use_ihc_sequence_parallel and steer_rows is not None:\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import sp_shard_rows\n"
        "            _eff_steer_rows = sp_shard_rows(steer_rows, pad_value=0)\n"
        "        if glp is not None:\n"
        "            glp.steer_attn(self.layer_idx, hidden_states, _eff_steer_rows)\n"
        "        hidden_states = self.hc_attn_layer.post(hidden_states, residual, post_gates)\n\n"
        "        hidden_states = self.hc_mlp_layer.prepare_input(hidden_states)\n"
        "        hidden_states, post_gates, residual = self.hc_mlp_layer.pre(hidden_states)\n"
        "        hidden_states = self.post_attention_layernorm(hidden_states)\n"
        "        if use_ihc_sequence_parallel:\n"
        "            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]\n"
        "        hidden_states = self.mlp(hidden_states)\n"
        "        hidden_states = self._deferred_reduce(hidden_states, use_ihc_sequence_parallel)\n"
        "        if glp is not None:\n"
        "            glp.steer_ihc(self.layer_idx, hidden_states, residual, post_gates, _eff_steer_rows)\n"
        "        hidden_states = self.hc_mlp_layer.post(hidden_states, residual, post_gates)",
    )
    _patch_once(
        p_base,
        "hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)",
        "        if residual is not None:\n"
        "            hidden_states = hidden_states + residual\n"
        "        residual = hidden_states\n"
        "        hidden_states = self.input_layernorm(hidden_states)\n\n"
        "        hidden_states = self.self_attn(\n"
        "            positions=positions,\n"
        "            hidden_states=hidden_states,\n"
        "        )\n\n"
        "        hidden_states = hidden_states + residual\n"
        "        residual = hidden_states\n"
        "        hidden_states = self.post_attention_layernorm(hidden_states)",
        "        if residual is None:\n"
        "            residual = hidden_states\n"
        "            hidden_states = self.input_layernorm(hidden_states)\n"
        "        else:\n"
        "            hidden_states, residual = self.input_layernorm(hidden_states, residual)\n\n"
        "        hidden_states = self.self_attn(\n"
        "            positions=positions,\n"
        "            hidden_states=hidden_states,\n"
        "        )\n\n"
        "        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)",
    )
    _patch_once(
        p_base,
        "def compute_logits_local_hy41(",
        "    def compute_logits(\n"
        "        self,\n"
        "        hidden_states: torch.Tensor,\n"
        "    ) -> torch.Tensor | None:\n"
        "        logits = self.logits_processor(self.lm_head, hidden_states)\n\n"
        "        if getattr(self.config, \"soft_logits_capping\", False):\n"
        "            soft_cap = self.config.soft_logits_capping_logits\n"
        "            logits = soft_cap * torch.nn.functional.tanh(logits / soft_cap)\n\n"
        "        return logits",
        "    def compute_logits(\n"
        "        self,\n"
        "        hidden_states: torch.Tensor,\n"
        "    ) -> torch.Tensor | None:\n"
        "        logits = self.logits_processor(self.lm_head, hidden_states)\n\n"
        "        if getattr(self.config, \"soft_logits_capping\", False):\n"
        "            soft_cap = self.config.soft_logits_capping_logits\n"
        "            logits = soft_cap * torch.nn.functional.tanh(logits / soft_cap)\n\n"
        "        return logits\n\n"
        "    def compute_logits_local_hy41(\n"
        "        self,\n"
        "        hidden_states: torch.Tensor,\n"
        "    ) -> torch.Tensor | None:\n"
        "        if getattr(self.config, \"soft_logits_capping\", False):\n"
        "            return None\n"
        "        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)",
    )

    p_vl = vllm_root / "models" / "hy_v4" / "common" / "vl_model.py"
    _patch_once(
        p_vl,
        "def compute_logits_local_hy41(",
        "    def compute_logits(self, hidden_states):\n"
        "        return self.language_model.compute_logits(hidden_states)",
        "    def compute_logits(self, hidden_states):\n"
        "        return self.language_model.compute_logits(hidden_states)\n\n"
        "    def compute_logits_local_hy41(self, hidden_states):\n"
        "        return self.language_model.compute_logits_local_hy41(hidden_states)",
    )


def patch_sm121_layer_kernels(vllm_root: Path) -> None:
    # 1. Sink-aware SM121 MLA prefill extend (`32h` SWA + `16h` Sparse)
    p_sm120 = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "sm120.py"
    _patch_once(
        p_sm120,
        "try_sink_mla_extend_bf16",
        "    def _run_mqa_kernel(self, q, kv_cache, topk_indices_physical):\n"
        "        # FlashInfer's SM120 prefill has no instantiation below 8 heads (TP=8).",
        "    def _run_mqa_kernel(self, q, kv_cache, topk_indices_physical):\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            try_sink_mla_extend_bf16,\n"
        "        )\n"
        "        sm121_out = try_sink_mla_extend_bf16(\n"
        "            q, kv_cache, topk_indices_physical, self.sinks, self.scale\n"
        "        )\n"
        "        if sm121_out is not None:\n"
        "            return sm121_out\n"
        "        # FlashInfer's SM120 prefill has no instantiation below 8 heads (TP=8).",
    )

    # 2. SparkNet ABI v10 One-Shot RoCE AllReduce + Sandwich RMSNorm single-kernel fusion
    p_ar_norm = vllm_root / "models" / "common" / "ops" / "fused_allreduce_rms_norm.py"
    _patch_once(
        p_ar_norm,
        "return_residual: bool = True",
        "def fused_allreduce_rms_norm(\n"
        "    hidden_states: torch.Tensor,\n"
        "    residual: torch.Tensor | None,\n"
        "    norm: RMSNorm,\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:",
        "def fused_allreduce_rms_norm(\n"
        "    hidden_states: torch.Tensor,\n"
        "    residual: torch.Tensor | None,\n"
        "    norm: RMSNorm,\n"
        "    *,\n"
        "    return_residual: bool = True,\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:",
    )
    _patch_once(
        p_ar_norm,
        "try_roce_oneshot_allreduce_rmsnorm_bf16",
        "    if flashinfer_trtllm_fused_allreduce_norm is not None:",
        "    from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "        try_roce_oneshot_allreduce_rmsnorm_bf16,\n"
        "    )\n"
        "    roce_fused = try_roce_oneshot_allreduce_rmsnorm_bf16(\n"
        "        hidden_states,\n"
        "        residual,\n"
        "        norm.weight,\n"
        "        norm.variance_epsilon,\n"
        "        return_residual=return_residual,\n"
        "    )\n"
        "    if roce_fused is not None:\n"
        "        return roce_fused\n\n"
        "    if flashinfer_trtllm_fused_allreduce_norm is not None:",
    )

    p_fattn = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "attention.py"
    _patch_once(
        p_fattn,
        "sequence_parallel: bool = False",
        "    def forward(self, positions, hidden_states, llama_4_scaling=None):\n"
        "        q_c, kv = self.fused_qkv_a_proj(hidden_states)[0].split(\n"
        "            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1\n"
        "        )",
        "    def forward(\n"
        "        self,\n"
        "        positions,\n"
        "        hidden_states,\n"
        "        llama_4_scaling=None,\n"
        "        *,\n"
        "        sequence_parallel: bool = False,\n"
        "        sp_local_input: bool = False,\n"
        "        full_num_tokens: int = 0,\n"
        "    ):\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            can_prefill_w8a8,\n"
        "            quantize_per_token_fp8_bf16,\n"
        "            run_sparse_sp_full_heads_bf16,\n"
        "            run_swa_sp_full_heads_bf16,\n"
        "            sp_reducescatter_rmsnorm_bf16,\n"
        "            try_fused_gate_mul_w8a16_o_proj_bf16,\n"
        "            try_fused_gate_mul_w8a8_o_proj_bf16,\n"
        "            try_linear_prefill_w8a8_bf16,\n"
        "            try_linear_w8a16_ptpc_pair_bf16,\n"
        "        )\n"
        "        if sp_local_input:\n"
        "            if getattr(self, 'is_window_layer', False):\n"
        "                return run_swa_sp_full_heads_bf16(\n"
        "                    self, positions, hidden_states, full_num_tokens, llama_4_scaling\n"
        "                )\n"
        "            return run_sparse_sp_full_heads_bf16(\n"
        "                self, positions, hidden_states, full_num_tokens, llama_4_scaling\n"
        "            )\n"
        "        _x_pq = None\n"
        "        _qkv_out = None\n"
        "        _gate_score_pre = None\n"
        "        _rows_in = int(hidden_states.shape[0])\n"
        "        if can_prefill_w8a8(_rows_in):\n"
        "            _qg_w_col = getattr(self, '_hy41_qkv_gate_w_col', None)\n"
        "            _qg_ws_row = getattr(self, '_hy41_qkv_gate_ws_row', None)\n"
        "            if not self.use_hpc_gated_mla and _qg_w_col is not None and _qg_ws_row is not None:\n"
        "                _qg_out = try_linear_prefill_w8a8_bf16(\n"
        "                    hidden_states, _qg_w_col, _qg_ws_row\n"
        "                )\n"
        "                if _qg_out is not None:\n"
        "                    _qkv_n = self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim\n"
        "                    _qkv_out = _qg_out[..., :_qkv_n]\n"
        "                    _gate_score_pre = _qg_out[..., _qkv_n:]\n"
        "            if _qkv_out is None and getattr(self.fused_qkv_a_proj, '_hy41_w_col', None) is not None:\n"
        "                _x_pq = quantize_per_token_fp8_bf16(\n"
        "                    hidden_states.reshape(-1, hidden_states.shape[-1])\n"
        "                )\n"
        "                if _x_pq is not None:\n"
        "                    _qkv_out = try_linear_prefill_w8a8_bf16(\n"
        "                        hidden_states,\n"
        "                        self.fused_qkv_a_proj._hy41_w_col,\n"
        "                        self.fused_qkv_a_proj._hy41_ws_row,\n"
        "                        prequant=_x_pq,\n"
        "                    )\n"
        "        elif not self.use_hpc_gated_mla:\n"
        "            _pair_qg = try_linear_w8a16_ptpc_pair_bf16(\n"
        "                hidden_states, self.fused_qkv_a_proj, self.linear_gate\n"
        "            )\n"
        "            if _pair_qg is not None:\n"
        "                _qkv_out, _gate_score_pre = _pair_qg\n"
        "        if _qkv_out is None:\n"
        "            _qkv_out = self.fused_qkv_a_proj(hidden_states)[0]\n"
        "        q_c, kv = _qkv_out.split(\n"
        "            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1\n"
        "        )",
    )
    _patch_once(
        p_fattn,
        "try_fused_gate_mul_w8a8_o_proj_bf16(out, _gate_score, self.o_proj)",
        "        if self.use_hpc_gated_mla:\n"
        "            assert hidden_states.is_contiguous() and out.is_contiguous()\n"
        "            out = hpc_gated_mla_gemm(hidden_states, self.linear_gate.weight, out)\n"
        "        else:\n"
        "            out, _ = fused_sigmoid_gate_mul(out, self.linear_gate(hidden_states)[0])\n"
        "        out = self.o_proj(out)[0]\n"
        "        if self.post_proj_norm is None:\n"
        "            return out\n"
        "        return fused_allreduce_rms_norm(out, None, self.post_proj_norm)[0]",
        "        _o_done = None\n"
        "        if self.use_hpc_gated_mla:\n"
        "            _x_pq = None\n"
        "            assert hidden_states.is_contiguous() and out.is_contiguous()\n"
        "            out = hpc_gated_mla_gemm(hidden_states, self.linear_gate.weight, out)\n"
        "        else:\n"
        "            _gate_score = _gate_score_pre\n"
        "            _gate_score_pre = None\n"
        "            if (\n"
        "                _gate_score is None\n"
        "                and _x_pq is not None\n"
        "                and getattr(self.linear_gate, '_hy41_w_col', None) is not None\n"
        "            ):\n"
        "                _gate_score = try_linear_prefill_w8a8_bf16(\n"
        "                    hidden_states,\n"
        "                    self.linear_gate._hy41_w_col,\n"
        "                    self.linear_gate._hy41_ws_row,\n"
        "                    prequant=_x_pq,\n"
        "                )\n"
        "            _x_pq = None\n"
        "            if _gate_score is None:\n"
        "                _gate_score = self.linear_gate(hidden_states)[0]\n"
        "            if sequence_parallel or not self.o_proj.reduce_results:\n"
        "                _o_done = try_fused_gate_mul_w8a8_o_proj_bf16(out, _gate_score, self.o_proj)\n"
        "                if _o_done is None and not sequence_parallel:\n"
        "                    from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                        try_fused_gate_mul_w8a16_o_proj_bf16,\n"
        "                    )\n"
        "                    _o_done = try_fused_gate_mul_w8a16_o_proj_bf16(out, _gate_score, self.o_proj)\n"
        "            if _o_done is None:\n"
        "                out, _ = fused_sigmoid_gate_mul(out, _gate_score)\n"
        "            del _gate_score\n"
        "        if _o_done is not None:\n"
        "            out = _o_done\n"
        "        elif sequence_parallel and self.o_proj.reduce_results:\n"
        "            _b = self.o_proj.bias if not self.o_proj.skip_bias_add else None\n"
        "            out = self.o_proj.quant_method.apply(self.o_proj, out, _b)\n"
        "        else:\n"
        "            out = self.o_proj(out)[0]\n"
        "        if sequence_parallel:\n"
        "            return sp_reducescatter_rmsnorm_bf16(out, self.post_proj_norm)\n"
        "        if self.post_proj_norm is None:\n"
        "            return out\n"
        "        return fused_allreduce_rms_norm(\n"
        "            out, None, self.post_proj_norm, return_residual=False\n"
        "        )[0]",
    )

    p_fmoe = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "moe.py"
    _patch_once(
        p_fmoe,
        "sp_reducescatter_rmsnorm_bf16",
        "def _post_norm(norm: RMSNorm | None, x: torch.Tensor, reduce: bool) -> torch.Tensor:\n"
        "    if norm is None:\n"
        "        return x\n"
        "    return fused_allreduce_rms_norm(x, None, norm)[0] if reduce else norm(x)",
        "def _post_norm(\n"
        "    norm: RMSNorm | None,\n"
        "    x: torch.Tensor,\n"
        "    reduce: bool,\n"
        "    sequence_parallel: bool = False,\n"
        ") -> torch.Tensor:\n"
        "    if sequence_parallel:\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            sp_reducescatter_rmsnorm_bf16,\n"
        "        )\n"
        "        return sp_reducescatter_rmsnorm_bf16(\n"
        "            x, norm, launch_engram_prefetch=True\n"
        "        )\n"
        "    if norm is None:\n"
        "        return x\n"
        "    if reduce:\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            launch_armed_engram_lookup_prefetch,\n"
        "        )\n"
        "        launch_armed_engram_lookup_prefetch()\n"
        "        return fused_allreduce_rms_norm(x, None, norm, return_residual=False)[0]\n"
        "    return norm(x)",
    )
    _patch_once(
        p_fmoe,
        "sequence_parallel=sequence_parallel",
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        return _post_norm(self.post_fc2_norm, super().forward(x), self.defer_allreduce)",
        "    def forward(\n"
        "        self,\n"
        "        x: torch.Tensor,\n"
        "        *,\n"
        "        sequence_parallel: bool = False,\n"
        "        sp_local_input: bool = False,\n"
        "        full_num_tokens: int = 0,\n"
        "    ) -> torch.Tensor:\n"
        "        if sp_local_input:\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                run_dense_mlp_sp_bf16,\n"
        "            )\n"
        "            return run_dense_mlp_sp_bf16(self, x, full_num_tokens)\n"
        "        return _post_norm(\n"
        "            self.post_fc2_norm,\n"
        "            super().forward(x),\n"
        "            self.defer_allreduce,\n"
        "            sequence_parallel=sequence_parallel,\n"
        "        )",
    )
    _patch_once(
        p_fmoe,
        "run_moe_sp_local_latent_bf16(self, hidden_states, full_num_tokens)",
        "    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
        "        return _post_norm(\n"
        "            self.combine_output_norm,\n"
        "            super().forward(hidden_states),\n"
        "            self.defer_allreduce,\n"
        "        )",
        "    def forward(\n"
        "        self,\n"
        "        hidden_states: torch.Tensor,\n"
        "        *,\n"
        "        sequence_parallel: bool = False,\n"
        "        sp_local_input: bool = False,\n"
        "        full_num_tokens: int = 0,\n"
        "    ) -> torch.Tensor:\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            can_prefill_w8a8,\n"
        "            clear_fused_router_gate,\n"
        "            maybe_arm_fused_router_gate,\n"
        "            quantize_per_token_fp8_bf16,\n"
        "            run_moe_sp_local_latent_bf16,\n"
        "            try_linear_w8a16_ptpc_pair_bf16,\n"
        "        )\n"
        "        if sp_local_input:\n"
        "            return run_moe_sp_local_latent_bf16(self, hidden_states, full_num_tokens)\n"
        "        _down = getattr(self, 'routed_expert_down_proj', None)\n"
        "        _sh = getattr(self, 'shared_experts', None)\n"
        "        _gup = getattr(_sh, 'gate_up_proj', None) if _sh is not None else None\n"
        "        _x2d = hidden_states.view(-1, hidden_states.shape[-1])\n"
        "        _armed_pq = False\n"
        "        if (\n"
        "            _down is not None\n"
        "            and _gup is not None\n"
        "            and getattr(_down, '_hy41_w_col', None) is not None\n"
        "            and getattr(_gup, '_hy41_w_col', None) is not None\n"
        "            and can_prefill_w8a8(int(_x2d.shape[0]))\n"
        "        ):\n"
        "            _pq = quantize_per_token_fp8_bf16(_x2d)\n"
        "            if _pq is not None:\n"
        "                _entry = (_x2d.data_ptr(), _pq[0], _pq[1])\n"
        "                _down._hy41_prequant = _entry\n"
        "                _gup._hy41_prequant = _entry\n"
        "                _armed_pq = True\n"
        "        _armed_pair = False\n"
        "        if not _armed_pq and _down is not None and _gup is not None:\n"
        "            _dg_pair = try_linear_w8a16_ptpc_pair_bf16(_x2d, _down, _gup)\n"
        "            if _dg_pair is not None:\n"
        "                _x_ptr = _x2d.data_ptr()\n"
        "                _x_num = int(_x2d.numel())\n"
        "                _down._hy41_preout = (_x_ptr, _x_num, _dg_pair[0])\n"
        "                _gup._hy41_preout = (_x_ptr, _x_num, _dg_pair[1])\n"
        "                _armed_pair = True\n"
        "        _armed_router = maybe_arm_fused_router_gate(self, _x2d)\n"
        "        try:\n"
        "            _moe_out = super().forward(_x2d).view(hidden_states.shape)\n"
        "        finally:\n"
        "            if _armed_router:\n"
        "                clear_fused_router_gate(self)\n"
        "            if _armed_pq:\n"
        "                _down._hy41_prequant = None\n"
        "                _gup._hy41_prequant = None\n"
        "            if _armed_pair:\n"
        "                _down._hy41_preout = None\n"
        "                _gup._hy41_preout = None\n"
        "        return _post_norm(\n"
        "            self.combine_output_norm,\n"
        "            _moe_out,\n"
        "            self.defer_allreduce,\n"
        "            sequence_parallel=sequence_parallel,\n"
        "        )",
    )
    _patch_once(
        p_fmoe,
        "SPARK_HY41_LATENT_UP_COMMUTATIVE",
        "    def __init__(self, *args, **kwargs) -> None:\n"
        "        super().__init__(*args, **kwargs)\n"
        "        plain = self.bias is None and isinstance(\n"
        "            self.quant_method, UnquantizedLinearMethod\n"
        "        )\n"
        "        self.reduce_commutative = self.accumulates_residual = plain\n\n"
        "    def forward(\n"
        "        self, x: torch.Tensor, residual: torch.Tensor | None = None\n"
        "    ) -> tuple[torch.Tensor, None]:\n"
        "        if residual is None:\n"
        "            return super().forward(x)\n"
        "        assert self.accumulates_residual\n"
        "        return residual.addmm_(x, self.weight.t()), None",
        "    def __init__(self, *args, **kwargs) -> None:\n"
        "        super().__init__(*args, **kwargs)\n"
        "        import os as _hy41_os\n"
        "        _quant_comm = _hy41_os.environ.get('SPARK_HY41_LATENT_UP_COMMUTATIVE', '1') == '1'\n"
        "        plain = self.bias is None and (\n"
        "            _quant_comm or isinstance(self.quant_method, UnquantizedLinearMethod)\n"
        "        )\n"
        "        self.reduce_commutative = self.accumulates_residual = plain\n\n"
        "    def forward(\n"
        "        self, x: torch.Tensor, residual: torch.Tensor | None = None\n"
        "    ) -> tuple[torch.Tensor, None]:\n"
        "        if residual is None:\n"
        "            return super().forward(x)\n"
        "        assert self.accumulates_residual\n"
        "        if isinstance(self.quant_method, UnquantizedLinearMethod):\n"
        "            return residual.addmm_(x, self.weight.t()), None\n"
        "        if getattr(self, '_hy41_w_col', None) is not None:\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_linear_prefill_w8a8_bf16,\n"
        "            )\n"
        "            _w8a8_out = try_linear_prefill_w8a8_bf16(\n"
        "                x, self._hy41_w_col, self._hy41_ws_row, bias=None, residual=residual\n"
        "            )\n"
        "            if _w8a8_out is not None:\n"
        "                return _w8a8_out, None\n"
        "        if getattr(self, '_hy41_unified_ptpc', False):\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_linear_w8a16_ptpc_bf16,\n"
        "            )\n"
        "            _ptpc_out = try_linear_w8a16_ptpc_bf16(\n"
        "                x, self._hy41_w_row, self._hy41_ws_row, bias=None, residual=residual\n"
        "            )\n"
        "            if _ptpc_out is not None:\n"
        "                return _ptpc_out, None\n"
        "            _w_deq = (\n"
        "                self._hy41_w_row.to(torch.float32) * self._hy41_ws_row.view(-1, 1)\n"
        "            ).to(x.dtype)\n"
        "            return residual.addmm_(x.reshape(-1, x.shape[-1]), _w_deq.t()).view_as(residual), None\n"
        "        _k = getattr(self.quant_method, 'fp8_linear', None)\n"
        "        if (\n"
        "            getattr(_k, 'use_deep_gemm_e8m0', False)\n"
        "            and tuple(getattr(self, 'weight_block_size', ()) or ()) == (128, 128)\n"
        "            and x.ndim == 2\n"
        "            and x.is_contiguous()\n"
        "            and residual.ndim == 2\n"
        "            and residual.is_contiguous()\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_linear_w8a16_ue8m0_bf16,\n"
        "            )\n"
        "            _bs = getattr(self, 'weight_scale_inv', None)\n"
        "            if _bs is None:\n"
        "                _bs = getattr(self, 'weight_scale', None)\n"
        "            if _bs is not None:\n"
        "                _out = try_linear_w8a16_ue8m0_bf16(\n"
        "                    x, self.weight, _bs, bias=None, residual=residual\n"
        "                )\n"
        "                if _out is not None:\n"
        "                    return _out, None\n"
        "        out, _ = super().forward(x)\n"
        "        return residual.add_(out), None",
    )

    # 3. Single-warp SM121 512-expert Top-16 sigmoid + expert_bias router
    p_gtpk = (
        vllm_root
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "router"
        / "grouped_topk_router.py"
    )
    _patch_once(
        p_gtpk,
        "try_topk16_sigmoid_bias_512",
        "    kernel_padding = is_padding if current_platform.is_cuda() else None\n"
        '    if scoring_func == "sigmoid":',
        "    kernel_padding = is_padding if current_platform.is_cuda() else None\n"
        '    if scoring_func == "sigmoid" and num_expert_group <= 1 and topk_group <= 1:\n'
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            try_topk16_sigmoid_bias_512,\n"
        "        )\n"
        "        sm121_res = try_topk16_sigmoid_bias_512(\n"
        "            gating_output,\n"
        "            e_score_correction_bias,\n"
        "            topk,\n"
        "            renormalize,\n"
        "            routed_scaling_factor,\n"
        "            indices_dtype=torch.int32,\n"
        "            is_padding=kernel_padding,\n"
        "        )\n"
        "        if sm121_res is not None:\n"
        "            return sm121_res\n"
        '    if scoring_func == "sigmoid":',
    )

    p_ftpk = (
        vllm_root
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "router"
        / "fused_topk_bias_router.py"
    )
    _patch_once(
        p_ftpk,
        "try_topk16_sigmoid_bias_512",
        '    if scoring_func == "sigmoid" and can_use_muse_spark_routing(',
        '    if scoring_func == "sigmoid" and hash_indices_table is None and bias_vl is None:\n'
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            try_topk16_sigmoid_bias_512,\n"
        "        )\n"
        "        sm121_res = try_topk16_sigmoid_bias_512(\n"
        "            gating_output,\n"
        "            e_score_correction_bias,\n"
        "            topk,\n"
        "            renormalize,\n"
        "            routed_scaling_factor,\n"
        "            indices_dtype=output_indices_dtype,\n"
        "            is_padding=get_moe_padding_mask(gating_output.shape[0]),\n"
        "        )\n"
        "        if sm121_res is not None:\n"
        "            return sm121_res\n\n"
        '    if scoring_func == "sigmoid" and can_use_muse_spark_routing(',
    )

    # 4. 128-bit vectorized BF16 `x * sigmoid(gate)` for Gated MLA (42 layers)
    p_gmul = vllm_root / "kernels" / "triton" / "fused_sigmoid_gate_mul.py"
    _patch_once(
        p_gmul,
        "try_fused_sigmoid_gate_mul_bf16",
        "    quant = _QUANT[key]\n"
        '    assert (scale is not None) == (quant == "fp8")',
        "    quant = _QUANT[key]\n"
        '    assert (scale is not None) == (quant == "fp8")\n'
        '    if quant == "none" and scale is None:\n'
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            try_fused_sigmoid_gate_mul_bf16,\n"
        "        )\n"
        "        sm121_out = try_fused_sigmoid_gate_mul_bf16(x, gate)\n"
        "        if sm121_out is not None:\n"
        "            return sm121_out, None",
    )

    # 5. Zero-spill SM121 FlashEngram `lookup_norm` & `gated_update` (`L1, L11, L21, L31`)
    p_eops = vllm_root / "models" / "hy_v4_flash" / "common" / "engram_ops.py"
    _patch_once(
        p_eops,
        "try_engram_lookup_norm_bf16",
        "    if num_tokens == 0 or heads == 0:\n"
        "        return out.zero_()\n"
        "    _lookup_norm_kernel[(num_tokens,)](",
        "    if num_tokens == 0 or heads == 0:\n"
        "        return out.zero_()\n"
        "    from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "        try_engram_lookup_norm_bf16,\n"
        "    )\n"
        "    sm121_out = try_engram_lookup_norm_bf16(\n"
        "        table, scales, hashes, vocab_start, vocab_end, gamma, dtype, out=out\n"
        "    )\n"
        "    if sm121_out is not None:\n"
        "        return sm121_out\n"
        "    _lookup_norm_kernel[(num_tokens,)](",
    )
    _patch_once(
        p_eops,
        "try_engram_gated_update_bf16",
        "    assert proj.shape == (num_tokens, (hc_mult + 1) * dim)\n"
        "    out = torch.empty_like(hidden)",
        "    assert proj.shape == (num_tokens, (hc_mult + 1) * dim)\n"
        "    if num_tokens > 0:\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            try_engram_gated_update_bf16,\n"
        "        )\n"
        "        sm121_out = try_engram_gated_update_bf16(\n"
        "            hidden, proj, hashes, key_norm, query_norm, pre_gamma, hc_scales\n"
        "        )\n"
        "        if sm121_out is not None:\n"
        "            return sm121_out\n"
        "    out = torch.empty_like(hidden)",
    )

    # 6. Fast in-place SM121 clamped SwiGLU replacing Humming MoE `process_input_kernel`
    p_hmoe = (
        vllm_root
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "experts"
        / "fused_humming_moe.py"
    )
    _patch_once(
        p_hmoe,
        "try_clamped_swiglu_bf16_out",
        "        if not has_input_processing:\n"
        "            # may_process_input would return the inputs unchanged, without scales.\n"
        "            return inputs, None, None",
        "        if not has_input_processing:\n"
        "            # may_process_input would return the inputs unchanged, without scales.\n"
        "            return inputs, None, None\n"
        "        if (\n"
        "            not mode.should_quantize\n"
        "            and (hadamard_block_size is None or hadamard_block_size <= 1)\n"
        "            and scatter_idx is None\n"
        "            and num_valid_tokens is None\n"
        "            and activation == MoEActivation.SILU\n"
        "            and self.activation_config is not None\n"
        "            and self.activation_config.clamp_limit is not None\n"
        "            and quanted_input is not None\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_clamped_swiglu_bf16_out,\n"
        "            )\n"
        "            sm121_act = try_clamped_swiglu_bf16_out(\n"
        "                inputs, quanted_input, float(self.activation_config.clamp_limit)\n"
        "            )\n"
        "            if sm121_act is not None:\n"
        "                return sm121_act, None, None",
    )
    _patch_once(
        p_hmoe,
        "SPARK_HY41_HUMMING_NO_STREAM_K",
        "        self.compute_config_str = json.dumps(self.compute_config)\n"
        "        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)\n"
        "        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)",
        "        import copy as _hy41_copy\n"
        "        import os as _hy41_os\n"
        "        if _hy41_os.environ.get('SPARK_HY41_HUMMING_NO_STREAM_K', '1') == '1':\n"
        "            for _attr in ('w13_tuning_config', 'w2_tuning_config'):\n"
        "                _rows = _hy41_copy.deepcopy(getattr(self, _attr))\n"
        "                for _row in _rows:\n"
        "                    if isinstance(_row, (list, tuple)) and len(_row) >= 3 and isinstance(_row[2], dict):\n"
        "                        _row[2]['use_stream_k'] = False\n"
        "                setattr(self, _attr, _rows)\n"
        "        self.compute_config_str = json.dumps(self.compute_config)\n"
        "        self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)\n"
        "        self.w2_tuning_config_str = json.dumps(self.w2_tuning_config)",
    )
    _patch_once(
        p_hmoe,
        "_MOE_PREFILL_WIN_M",
        "    def _workspace_shapes(self, M: int, topk: int, activation: MoEActivation):\n"
        "        buffer_metas, required_buffers = self.get_buffer_metas(M, topk, activation)",
        "    def _workspace_shapes(self, M: int, topk: int, activation: MoEActivation):\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import _MOE_PREFILL_WIN_M\n"
        "        eff_m = (\n"
        "            min(M, _MOE_PREFILL_WIN_M)\n"
        "            if (_MOE_PREFILL_WIN_M > 0 and self._indexed_input and not self.is_batched())\n"
        "            else M\n"
        "        )\n"
        "        buffer_metas, required_buffers = self.get_buffer_metas(eff_m, topk, activation)\n"
        "        if eff_m != M:\n"
        "            buffer_metas['output'] = {\n"
        "                'shape': (M, self._hidden_dim),\n"
        "                'dtype': self._c_torch_dtype,\n"
        "            }",
    )
    _patch_once(
        p_hmoe,
        "for _s in range(0, num_tokens, _MOE_PREFILL_WIN_M):",
        "        hidden_states = hidden_states.view(-1, hidden_states.size(-1))\n"
        "        num_tokens, top_k = topk_ids.shape\n"
        "        buffers = self.prepare_buffers(",
        "        hidden_states = hidden_states.view(-1, hidden_states.size(-1))\n"
        "        num_tokens, top_k = topk_ids.shape\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import _MOE_PREFILL_WIN_M\n"
        "        if (\n"
        "            _MOE_PREFILL_WIN_M > 0\n"
        "            and num_tokens > _MOE_PREFILL_WIN_M\n"
        "            and lora_context is None\n"
        "            and expert_tokens_meta is None\n"
        "            and not self._uses_post_gemm2_hook(num_tokens)\n"
        "        ):\n"
        "            for _s in range(0, num_tokens, _MOE_PREFILL_WIN_M):\n"
        "                _e = min(_s + _MOE_PREFILL_WIN_M, num_tokens)\n"
        "                self.apply(\n"
        "                    output[_s:_e],\n"
        "                    hidden_states[_s:_e],\n"
        "                    w1,\n"
        "                    w2,\n"
        "                    topk_weights[_s:_e],\n"
        "                    topk_ids[_s:_e],\n"
        "                    activation,\n"
        "                    global_num_experts,\n"
        "                    expert_map,\n"
        "                    None if a1q_scale is None else a1q_scale[_s:_e],\n"
        "                    a2_scale,\n"
        "                    workspace13,\n"
        "                    workspace2,\n"
        "                    None,\n"
        "                    apply_router_weight_on_input,\n"
        "                )\n"
        "            return\n"
        "        buffers = self.prepare_buffers(",
    )

    # 6b. Zero-duplication Phase-Split Prefill (M >= 129) Packed-FP4 MoE & 2,048-row L2 windows
    p_hutils = (
        vllm_root
        / "model_executor"
        / "layers"
        / "quantization"
        / "utils"
        / "humming"
        / "moe.py"
    )
    _patch_once(
        p_hutils,
        "inspect_humming_sublayer_pre_transform",
        "        allow_fp8_sm100=False,\n"
        "    )\n"
        "    config = _prepare_and_transform_sublayer(",
        "        allow_fp8_sm100=False,\n"
        "    )\n"
        "    from vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4 import (\n"
        "        inspect_humming_sublayer_pre_transform,\n"
        "    )\n"
        "    inspect_humming_sublayer_pre_transform(\n"
        "        layer=layer,\n"
        "        sublayer_name=sublayer_name,\n"
        "        shape_n=shape_n,\n"
        "        shape_k=shape_k,\n"
        "        weight_schema=current_weight_schema,\n"
        "        input_schema=current_input_schema,\n"
        "        has_bias=has_bias,\n"
        "        param_dtype=param_dtype,\n"
        "        sublayer_tensors=_extract_sublayer_tensors(layer, sublayer_name),\n"
        "    )\n"
        "    config = _prepare_and_transform_sublayer(",
    )
    _patch_once(
        p_hutils,
        "finalize_humming_prefill_moe_setup",
        "    layer.humming_configs = humming_configs\n"
        "    return humming_configs",
        "    layer.humming_configs = humming_configs\n"
        "    from vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4 import (\n"
        "        finalize_humming_prefill_moe_setup,\n"
        "    )\n"
        "    finalize_humming_prefill_moe_setup(layer)\n"
        "    return humming_configs",
    )

    p_rexp = (
        vllm_root
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "routed_experts.py"
    )
    _patch_once(
        p_rexp,
        "run_routed_experts_windowed_range_hy41",
        "        # Modular kernels use pre-computed routing\n"
        "        return self.quant_method.apply(",
        "        if (\n"
        "            shared_experts is None\n"
        "            and not getattr(self, '_hy41_in_window_dispatch', False)\n"
        "            and x.is_cuda\n"
        "            and x.dtype == torch.bfloat16\n"
        "            and x.ndim == 2\n"
        "            and x.shape[1] == 1536\n"
        "            and topk_ids.ndim == 2\n"
        "            and topk_ids.shape[1] == 16\n"
        "            and not torch.cuda.is_current_stream_capturing()\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4 import (\n"
        "                moe_l2_window_m,\n"
        "                prefill_direct_moe_enabled,\n"
        "                prefill_fp4_moe_min_m,\n"
        "                run_routed_experts_windowed_range_hy41,\n"
        "            )\n"
        "            _rows_re = int(x.shape[0])\n"
        "            if (\n"
        "                (prefill_direct_moe_enabled() and _rows_re >= prefill_fp4_moe_min_m())\n"
        "                or _rows_re > moe_l2_window_m()\n"
        "            ):\n"
        "                _out_re = torch.empty_like(x)\n"
        "                self._hy41_in_window_dispatch = True\n"
        "                try:\n"
        "                    run_routed_experts_windowed_range_hy41(\n"
        "                        self, x, topk_weights, topk_ids, _out_re, 0, _rows_re\n"
        "                    )\n"
        "                finally:\n"
        "                    self._hy41_in_window_dispatch = False\n"
        "                return _out_re\n"
        "        # Modular kernels use pre-computed routing\n"
        "        return self.quant_method.apply(",
    )

    p_onfp8 = (
        vllm_root
        / "model_executor"
        / "layers"
        / "quantization"
        / "online"
        / "fp8.py"
    )
    _patch_once(
        p_onfp8,
        "layer._hy41_unified_ptpc = True",
        "        replace_parameter(layer, \"weight\", qweight.t())\n"
        "        # Transposed to (K, N); the param keeps its checkpoint dims.\n"
        "        layer.processed_weight_dims = (0, 1)\n"
        "        replace_parameter(layer, \"weight_scale\", weight_scale)\n\n"
        "        self.fp8_linear.process_weights_after_loading(layer)",
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            _ENABLE_PREFILL_DENSE_W8A8 as _hy41_w8a8_on,\n"
        "            can_unified_ptpc_fp8 as _hy41_can_uni_ptpc,\n"
        "        )\n"
        "        _can_w8a8_shape = (\n"
        "            not getattr(layer, '_hy41_skip_prefill_w8a8', False)\n"
        "            and qweight.ndim == 2\n"
        "            and (qweight.shape[0] & 15) == 0\n"
        "            and (qweight.shape[1] & 15) == 0\n"
        "        )\n"
        "        if (\n"
        "            getattr(self.fp8_linear, 'backend', None) == 'humming'\n"
        "            and qweight.ndim == 2\n"
        "            and _hy41_can_uni_ptpc(int(qweight.shape[0]), int(qweight.shape[1]))\n"
        "        ):\n"
        "            _w_nk = qweight.contiguous()\n"
        "            _ws_row = weight_scale.to(torch.float32).reshape(1, -1).clone()\n"
        "            replace_parameter(layer, \"weight\", _w_nk.t())\n"
        "            layer.processed_weight_dims = (0, 1)\n"
        "            replace_parameter(layer, \"weight_scale\", _ws_row.view(-1, 1))\n"
        "            layer._hy41_unified_ptpc = True\n"
        "            layer._hy41_w_row = layer.weight.data.t()\n"
        "            layer._hy41_ws_row = _ws_row\n"
        "            if _can_w8a8_shape:\n"
        "                layer._hy41_w_col = layer.weight.data\n"
        "        else:\n"
        "            _w_col_view = qweight.t()\n"
        "            if _hy41_w8a8_on and _can_w8a8_shape:\n"
        "                layer._hy41_w_col = qweight.clone().t()\n"
        "                layer._hy41_ws_row = (\n"
        "                    weight_scale.to(torch.float32).reshape(1, -1).clone()\n"
        "                )\n"
        "            replace_parameter(layer, \"weight\", _w_col_view)\n"
        "            # Transposed to (K, N); the param keeps its checkpoint dims.\n"
        "            layer.processed_weight_dims = (0, 1)\n"
        "            replace_parameter(layer, \"weight_scale\", weight_scale)\n"
        "            self.fp8_linear.process_weights_after_loading(layer)",
    )

    p_hlin = (
        vllm_root
        / "model_executor"
        / "kernels"
        / "linear"
        / "fp8"
        / "humming.py"
    )
    _patch_once(
        p_hlin,
        "try_linear_w8a16_ptpc_bf16",
        "    def apply_weights(\n"
        "        self,\n"
        "        layer: torch.nn.Module,\n"
        "        x: torch.Tensor,\n"
        "        bias: torch.Tensor | None = None,\n"
        "    ) -> torch.Tensor:\n"
        "        return self.humming(x, skip_bias_add=bias is None)",
        "    def apply_weights(\n"
        "        self,\n"
        "        layer: torch.nn.Module,\n"
        "        x: torch.Tensor,\n"
        "        bias: torch.Tensor | None = None,\n"
        "    ) -> torch.Tensor:\n"
        "        _preout = getattr(layer, '_hy41_preout', None)\n"
        "        if _preout is not None and bias is None:\n"
        "            _po_ptr, _po_num, _po_val = _preout\n"
        "            if x.data_ptr() == _po_ptr and x.numel() == _po_num:\n"
        "                return _po_val.view(*x.shape[:-1], _po_val.shape[-1])\n"
        "        _w_col = getattr(layer, '_hy41_w_col', None)\n"
        "        if _w_col is not None:\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_linear_prefill_w8a8_bf16,\n"
        "            )\n"
        "            _pq_entry = getattr(layer, '_hy41_prequant', None)\n"
        "            _pq = None\n"
        "            if _pq_entry is not None:\n"
        "                _pq_ptr, _pq_q, _pq_s = _pq_entry\n"
        "                if x.data_ptr() == _pq_ptr and x.numel() == _pq_q.numel():\n"
        "                    _pq = (_pq_q, _pq_s)\n"
        "            _w8a8_out = try_linear_prefill_w8a8_bf16(\n"
        "                x, _w_col, getattr(layer, '_hy41_ws_row', None), bias=bias, prequant=_pq\n"
        "            )\n"
        "            if _w8a8_out is not None:\n"
        "                return _w8a8_out\n"
        "        if getattr(layer, '_hy41_unified_ptpc', False):\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_linear_w8a16_ptpc_bf16,\n"
        "            )\n"
        "            _ptpc_out = try_linear_w8a16_ptpc_bf16(\n"
        "                x, layer._hy41_w_row, layer._hy41_ws_row, bias=bias\n"
        "            )\n"
        "            if _ptpc_out is not None:\n"
        "                return _ptpc_out\n"
        "            _w_deq = layer._hy41_w_row.to(x.dtype) * layer._hy41_ws_row.view(-1, 1).to(x.dtype)\n"
        "            return torch.nn.functional.linear(x, _w_deq, bias)\n"
        "        return self.humming(x, skip_bias_add=bias is None)",
    )

    # 7. Eliminate `CatArrayBatchedCopy` (`torch.cat((ql_nope, q_pe), dim=-1)`) in MLA MQA query prep
    p_mla = vllm_root / "model_executor" / "layers" / "attention" / "mla_attention.py"
    _patch_once(
        p_mla,
        "SPARK_HY41_INPLACE_MQA_Q_CAT",
        "            elif (\n"
        "                fp8_attention\n"
        "                and self.impl.supports_quant_query_input\n"
        "                and mqa_q_pe.shape[-1] > 0\n"
        "            ):\n"
        "                # Concatenate in place: the bmm writes the NoPE columns of\n"
        "                # the token-major (B, N, L + R) query and the RoPE part is\n"
        "                # copied beside it, so the FP8 query op quantizes one\n"
        "                # contiguous tensor instead of concatenating first (that\n"
        "                # concat is ~1 ms per layer of a 32k-token prefill).\n"
        "                R = mqa_q_pe.shape[-1]\n"
        "                mqa_q_cat = mqa_q_nope.new_empty((B, N, L + R))\n"
        "                torch.bmm(mqa_q_nope, W_UK_T, out=mqa_q_cat[..., :L].transpose(0, 1))\n"
        "                mqa_q_cat[..., L:].copy_(mqa_q_pe)\n"
        "                mqa_ql_nope, mqa_q_pe = mqa_q_cat, mqa_q_pe[..., :0]",
        "            elif mqa_q_pe.shape[-1] > 0 and (\n"
        "                (fp8_attention and self.impl.supports_quant_query_input)\n"
        "                or __import__('os').environ.get('SPARK_HY41_INPLACE_MQA_Q_CAT', '1') == '1'\n"
        "            ):\n"
        "                R = mqa_q_pe.shape[-1]\n"
        "                mqa_q_cat = mqa_q_nope.new_empty((B, N, L + R))\n"
        "                torch.bmm(mqa_q_nope, W_UK_T, out=mqa_q_cat[..., :L].transpose(0, 1))\n"
        "                mqa_q_cat[..., L:].copy_(mqa_q_pe)\n"
        "                mqa_ql_nope, mqa_q_pe = mqa_q_cat, mqa_q_pe[..., :0]",
    )
    _patch_once(
        p_mla,
        "mqa_q = mqa_ql_nope if mqa_q_pe.shape[-1] == 0 else (mqa_ql_nope, mqa_q_pe)",
        "            if fp8_attention and self.impl.supports_quant_query_input:\n"
        "                assert mqa_ql_nope.shape[0] == mqa_q_pe.shape[0]\n"
        "                assert mqa_ql_nope.shape[1] == mqa_q_pe.shape[1]\n"
        "                mqa_q = self._decode_concat_quant_fp8_op(\n"
        "                    mqa_ql_nope, mqa_q_pe, self._q_scale\n"
        "                )\n"
        "            else:\n"
        "                mqa_q = (mqa_ql_nope, mqa_q_pe)",
        "            if fp8_attention and self.impl.supports_quant_query_input:\n"
        "                assert mqa_ql_nope.shape[0] == mqa_q_pe.shape[0]\n"
        "                assert mqa_ql_nope.shape[1] == mqa_q_pe.shape[1]\n"
        "                mqa_q = self._decode_concat_quant_fp8_op(\n"
        "                    mqa_ql_nope, mqa_q_pe, self._q_scale\n"
        "                )\n"
        "            else:\n"
        "                mqa_q = mqa_ql_nope if mqa_q_pe.shape[-1] == 0 else (mqa_ql_nope, mqa_q_pe)",
    )
    _patch_once(
        p_mla,
        "output: torch.Tensor | None = None,",
        "    def forward(\n"
        "        self,\n"
        "        q: torch.Tensor,\n"
        "        kv_c_normed: torch.Tensor,\n"
        "        k_pe: torch.Tensor,\n"
        "        output_shape: torch.Size | None = None,\n"
        "        q_dcp_replicated: torch.Tensor | None = None,\n"
        "        mqa_q_prepared: torch.Tensor | None = None,\n"
        "    ) -> torch.Tensor:",
        "    def forward(\n"
        "        self,\n"
        "        q: torch.Tensor,\n"
        "        kv_c_normed: torch.Tensor,\n"
        "        k_pe: torch.Tensor,\n"
        "        output_shape: torch.Size | None = None,\n"
        "        q_dcp_replicated: torch.Tensor | None = None,\n"
        "        mqa_q_prepared: torch.Tensor | None = None,\n"
        "        output: torch.Tensor | None = None,\n"
        "    ) -> torch.Tensor:",
    )
    _patch_once(
        p_mla,
        "if output is None:  # direct_call",
        "            if self.hisparse_cache is not None:\n"
        "                self.hisparse_cache.finish_kv_update()\n"
        "            output = torch.empty(output_shape, dtype=q.dtype, device=q.device)",
        "            if self.hisparse_cache is not None:\n"
        "                self.hisparse_cache.finish_kv_update()\n"
        "            if output is None:  # direct_call\n"
        "                output = torch.empty(output_shape, dtype=q.dtype, device=q.device)",
    )
    _patch_once(
        p_mla,
        "if output is None:  # opaque_op",
        "            output = torch.empty(output_shape, dtype=q.dtype, device=q.device)\n"
        "            torch.ops.vllm.unified_mla_attention_with_output(",
        "            if output is None:  # opaque_op\n"
        "                output = torch.empty(output_shape, dtype=q.dtype, device=q.device)\n"
        "            torch.ops.vllm.unified_mla_attention_with_output(",
    )
    _patch_once(
        p_mla,
        "try_mla_uk_cat_w8a16_bf16",
        '        """Absorb the MQA query (and, with `gather_query`, DCP-gather it)."""\n'
        "        fp8_attention = is_quantized_kv_cache(self.kv_cache_dtype)",
        '        """Absorb the MQA query (and, with `gather_query`, DCP-gather it)."""\n'
        "        fp8_attention = is_quantized_kv_cache(self.kv_cache_dtype)\n"
        "        if (\n"
        "            getattr(self, '_hy41_w_uk_fp8', None) is not None\n"
        "            and not qrep_decode\n"
        "            and fused_q_heads is None\n"
        "            and self.q_pad_num_heads is None\n"
        "            and not (fp8_attention and self.impl.supports_quant_query_input)\n"
        "            and not hasattr(self.kv_b_proj, 'apply_mla_absorbed_kv_b_lora')\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_mla_uk_cat_w8a16_bf16,\n"
        "            )\n"
        "            _q_in = (\n"
        "                mqa_q\n"
        "                if (mqa_q.data_ptr() & 15) == 0\n"
        "                and mqa_q.stride(2) == 1\n"
        "                and (mqa_q.stride(0) & 7) == 0\n"
        "                and (mqa_q.stride(1) & 7) == 0\n"
        "                else mqa_q.contiguous()\n"
        "            )\n"
        "            _q_cat = try_mla_uk_cat_w8a16_bf16(\n"
        "                _q_in, self._hy41_w_uk_fp8, self._hy41_w_uk_scale\n"
        "            )\n"
        "            if _q_cat is not None:\n"
        "                if gather_query and self.impl.dcp_world_size > 1:\n"
        "                    assert self.dcp_manager is not None\n"
        "                    if self.use_pcp:\n"
        "                        if self.impl.dcp_world_size > self.impl.pcp_world_size:\n"
        "                            _q_cat = get_tp_group().all_gather(_q_cat, dim=1)\n"
        "                    else:\n"
        "                        assert self.dcp_manager.query_gather is not None\n"
        "                        _q_cat = self.dcp_manager.query_gather(_q_cat)\n"
        "                return _q_cat",
    )
    _patch_once(
        p_mla,
        "try_mla_uv_w8a16_bf16",
        "    def _v_up_proj(self, x: torch.Tensor, out: torch.Tensor):\n"
        "        # Convert from (B, N, L) to (N, B, L)",
        "    def _v_up_proj(self, x: torch.Tensor, out: torch.Tensor):\n"
        "        if (\n"
        "            getattr(self, '_hy41_w_uv_fp8', None) is not None\n"
        "            and not hasattr(self.kv_b_proj, 'apply_mla_absorbed_kv_b_lora')\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_mla_uv_w8a16_bf16,\n"
        "            )\n"
        "            _x3 = x.view(-1, self.num_heads, self.kv_lora_rank)\n"
        "            if (\n"
        "                (_x3.data_ptr() & 15) != 0\n"
        "                or _x3.stride(2) != 1\n"
        "                or (_x3.stride(0) & 7) != 0\n"
        "                or (_x3.stride(1) & 7) != 0\n"
        "            ):\n"
        "                _x3 = _x3.contiguous()\n"
        "            _o3 = out.view(-1, self.num_heads, self.v_head_dim)\n"
        "            if (\n"
        "                (_o3.data_ptr() & 15) == 0\n"
        "                and _o3.stride(2) == 1\n"
        "                and (_o3.stride(0) & 7) == 0\n"
        "                and (_o3.stride(1) & 7) == 0\n"
        "                and try_mla_uv_w8a16_bf16(\n"
        "                    _x3, self._hy41_w_uv_fp8, self._hy41_w_uv_scale, _o3\n"
        "                )\n"
        "            ):\n"
        "                return\n"
        "            _tmp = _x3.new_empty((_x3.shape[0], self.num_heads, self.v_head_dim))\n"
        "            if try_mla_uv_w8a16_bf16(\n"
        "                _x3, self._hy41_w_uv_fp8, self._hy41_w_uv_scale, _tmp\n"
        "            ):\n"
        "                _o3.copy_(_tmp)\n"
        "                return\n"
        "        # Convert from (B, N, L) to (N, B, L)",
    )
    _patch_once(
        p_mla,
        "try_swa_sink_mha_prefill_bf16",
        "        num_mqa_tokens = attn_metadata.num_decode_tokens\n"
        "        num_mha_tokens = q.size(0) - num_mqa_tokens\n"
        "        use_mha = True",
        "        if (\n"
        "            quant_key is None\n"
        "            and deferred_rope_kv_cache is None\n"
        "            and mqa_q_prepared is None\n"
        "            and q_dcp_replicated is None\n"
        "            and getattr(self, '_hy41_w_kv_mha_col', None) is not None\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_swa_sink_mha_prefill_bf16,\n"
        "            )\n"
        "            if try_swa_sink_mha_prefill_bf16(\n"
        "                self, q, k_c_normed, k_pe, kv_cache, attn_metadata, output\n"
        "            ):\n"
        "                return output_padded\n"
        "        num_mqa_tokens = attn_metadata.num_decode_tokens\n"
        "        num_mha_tokens = q.size(0) - num_mqa_tokens\n"
        "        use_mha = True",
    )
    _patch_once(
        p_mla,
        "self._hy41_w_uk_fp8 = (",
        "        if not should_load_quant_weights(quant_method):\n"
        "            set_default_quant_scales(self, register_buffer=False)",
        "        if not should_load_quant_weights(quant_method):\n"
        "            set_default_quant_scales(self, register_buffer=False)\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            _ENABLE_MLA_BMM_FP8 as _hy41_mla_fp8,\n"
        "            _ENABLE_SPARSE_MHA_PREFILL as _hy41_sparse_mha_on,\n"
        "            _ENABLE_SWA_MHA_PREFILL as _hy41_swa_mha_on,\n"
        "            has_sm121_op as _hy41_has_op,\n"
        "            in_dfly_quant_ctx as _hy41_in_dfly_q,\n"
        "        )\n"
        "        _can_free_kv_b = (\n"
        "            self.prefill_backend is None\n"
        "            and not hasattr(self.kv_b_proj, 'apply_mla_absorbed_kv_b_lora')\n"
        "            and not self.dcp_q_replicate\n"
        "            and self.dcp_manager is None\n"
        "            and self.q_pad_num_heads is None\n"
        "            and not self.is_aiter_triton_fp4_bmm_enabled\n"
        "            and not self.is_aiter_triton_fp8_bmm_enabled\n"
        "            and not self.is_amx_bmm_enabled\n"
        "        )\n"
        "        _want_mha_kv = (\n"
        "            (self.sliding_window == 512 and self.num_heads == 32)\n"
        "            or (_hy41_sparse_mha_on and self.sliding_window is None and self.num_heads == 16)\n"
        "        )\n"
        "        if (\n"
        "            _can_free_kv_b\n"
        "            and _hy41_swa_mha_on\n"
        "            and not _hy41_in_dfly_q()\n"
        "            and _want_mha_kv\n"
        "            and getattr(self, 'W_UK_T', None) is not None\n"
        "            and getattr(self, 'W_UV', None) is not None\n"
        "            and self.W_UK_T.dtype == torch.bfloat16\n"
        "            and self.W_UV.dtype == torch.bfloat16\n"
        "            and self.W_UK_T.shape == (self.num_heads, 192, 512)\n"
        "            and self.W_UV.shape == (self.num_heads, 512, 256)\n"
        "        ):\n"
        "            _h_mha = int(self.num_heads)\n"
        "            _f8_m = float(torch.finfo(torch.float8_e4m3fn).max)\n"
        "            _w_mha = torch.cat(\n"
        "                [self.W_UK_T.float(), self.W_UV.transpose(1, 2).float()], dim=1\n"
        "            ).reshape(_h_mha * 448, 512)\n"
        "            _mha_sc = (_w_mha.abs().amax(dim=-1) / _f8_m).clamp(min=1e-12)\n"
        "            _w_mha_q = (\n"
        "                (_w_mha / _mha_sc.unsqueeze(-1))\n"
        "                .clamp(-_f8_m, _f8_m)\n"
        "                .to(torch.float8_e4m3fn)\n"
        "                .contiguous()\n"
        "            )\n"
        "            self._hy41_w_kv_mha_col = _w_mha_q.t()\n"
        "            self._hy41_w_kv_mha_scale = _mha_sc.view(1, _h_mha * 448).contiguous()\n"
        "            del _w_mha, _mha_sc\n"
        "        if (\n"
        "            _can_free_kv_b\n"
        "            and _hy41_mla_fp8\n"
        "            and _hy41_has_op('mla_uk_cat_w8a16_bf16')\n"
        "            and _hy41_has_op('mla_uv_w8a16_bf16')\n"
        "            and getattr(self, 'W_UK_T', None) is not None\n"
        "            and getattr(self, 'W_UV', None) is not None\n"
        "            and self.W_UK_T.dtype == torch.bfloat16\n"
        "            and self.W_UV.dtype == torch.bfloat16\n"
        "            and self.W_UK_T.shape == (self.num_heads, 192, 512)\n"
        "            and self.W_UV.shape == (self.num_heads, 512, 256)\n"
        "            and not (\n"
        "                is_quantized_kv_cache(self.kv_cache_dtype)\n"
        "                and self.impl.supports_quant_query_input\n"
        "            )\n"
        "        ):\n"
        "            _f8_max = float(torch.finfo(torch.float8_e4m3fn).max)\n"
        "            _w_uk = self.W_UK_T.transpose(1, 2).float()\n"
        "            _uk_sc = (_w_uk.abs().amax(dim=-1) / _f8_max).clamp(min=1e-12).contiguous()\n"
        "            self._hy41_w_uk_fp8 = (\n"
        "                (_w_uk / _uk_sc.unsqueeze(-1))\n"
        "                .clamp(-_f8_max, _f8_max)\n"
        "                .to(torch.float8_e4m3fn)\n"
        "                .contiguous()\n"
        "            )\n"
        "            self._hy41_w_uk_scale = _uk_sc\n"
        "            del _w_uk\n"
        "            _w_uv = self.W_UV.transpose(1, 2).float()\n"
        "            _uv_sc = (_w_uv.abs().amax(dim=-1) / _f8_max).clamp(min=1e-12).contiguous()\n"
        "            self._hy41_w_uv_fp8 = (\n"
        "                (_w_uv / _uv_sc.unsqueeze(-1))\n"
        "                .clamp(-_f8_max, _f8_max)\n"
        "                .to(torch.float8_e4m3fn)\n"
        "                .contiguous()\n"
        "            )\n"
        "            self._hy41_w_uv_scale = _uv_sc\n"
        "            del _w_uv\n"
        "            replace_parameter(self, 'W_UK_T', self.W_UK_T.new_empty(0))\n"
        "            replace_parameter(self, 'W_UV', self.W_UV.new_empty(0))\n"
        "        if _can_free_kv_b and hasattr(self.kv_b_proj, 'weight'):\n"
        "            replace_parameter(\n"
        "                self.kv_b_proj, 'weight', self.kv_b_proj.weight.new_empty(0)\n"
        "            )",
    )

    p_hy4_attn = vllm_root / "models" / "hy_v4" / "nvidia" / "attention.py"
    _patch_once(
        p_hy4_attn,
        "will_run_swa_sink_mha_prefill",
        "        if self.indexer is not None and self.is_sparse and not self.skip_topk:\n"
        "            self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)",
        "        _skip_swa_idx = False\n"
        "        _cache_only_idx = False\n"
        "        if self.indexer is not None and self.is_sparse and not self.skip_topk:\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                will_run_swa_sink_mha_prefill,\n"
        "            )\n"
        "            if will_run_swa_sink_mha_prefill(self.mla_attn, int(q.shape[0])):\n"
        "                if getattr(self, 'is_window_layer', False):\n"
        "                    _skip_swa_idx = True\n"
        "                elif (\n"
        "                    self.topk_snapshot is None\n"
        "                    and self.indexer.__class__.__name__ == 'FlashCompressedIndexer'\n"
        "                ):\n"
        "                    _cache_only_idx = True\n"
        "        if (\n"
        "            not _skip_swa_idx\n"
        "            and self.indexer is not None\n"
        "            and self.is_sparse\n"
        "            and not self.skip_topk\n"
        "        ):\n"
        "            if _cache_only_idx:\n"
        "                self.indexer(\n"
        "                    hidden_states, q_c, positions, self.indexer_rope_emb, cache_only=True\n"
        "                )\n"
        "            else:\n"
        "                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)",
    )
    _patch_once(
        p_hy4_attn,
        "output=out,",
        "        out.copy_(\n"
        "            self.mla_attn(\n"
        "                q,\n"
        "                kv_c_normed,\n"
        "                k_pe,\n"
        "                output_shape=out.shape,\n"
        "            )\n"
        "        )",
        "        self.mla_attn(\n"
        "            q,\n"
        "            kv_c_normed,\n"
        "            k_pe,\n"
        "            output_shape=out.shape,\n"
        "            output=out,\n"
        "        )",
    )
    _patch_once(
        p_hy4_attn,
        "positions.ndim in (1, 2)",
        "            if (\n"
        "                positions.ndim == 2\n"
        "                and current_platform.is_cuda()",
        "            if (\n"
        "                positions.ndim in (1, 2)\n"
        "                and current_platform.is_cuda()",
    )

    # 11. Zero-spill SM121 `fused_mrope_norm_hy41_bf16`, `rope_into_hy41_bf16`, and `moe_mul_sum_top16_k1536_bf16`
    p_mrope = vllm_root / "models" / "hy_v4" / "common" / "mrope.py"
    _patch_once(
        p_mrope,
        "try_rope_into_hy41_bf16",
        "    num_tokens, num_heads, rot_dim = src.shape\n"
        "    assert src.stride(-1) == 1 and dst.stride(-1) == 1 and dst.shape == src.shape\n"
        "    block_heads = math.gcd(num_heads, 16)\n"
        "    if num_tokens:",
        "    num_tokens, num_heads, rot_dim = src.shape\n"
        "    assert src.stride(-1) == 1 and dst.stride(-1) == 1 and dst.shape == src.shape\n"
        "    if num_tokens and rot_dim == 64:\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            try_rope_into_hy41_bf16,\n"
        "        )\n"
        "        if try_rope_into_hy41_bf16(positions, src, cos_sin_cache, dst):\n"
        "            return\n"
        "    block_heads = math.gcd(num_heads, 16)\n"
        "    if num_tokens:",
    )
    _patch_once(
        p_mrope,
        "try_fused_mrope_norm_hy41_bf16",
        "    rope_pos, cache = token_rope(\n"
        "        rotary_emb, positions, rotary_emb._match_cos_sin_cache_dtype(kv_lora)\n"
        "    )\n"
        "    kv_c, k_pe = kv_lora.split([512, 64], dim=-1)",
        "    rope_pos, cache = token_rope(\n"
        "        rotary_emb, positions, rotary_emb._match_cos_sin_cache_dtype(kv_lora)\n"
        "    )\n"
        "    from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "        try_fused_mrope_norm_hy41_bf16,\n"
        "    )\n"
        "    _sm121_mrope = try_fused_mrope_norm_hy41_bf16(\n"
        "        rope_pos,\n"
        "        cache,\n"
        "        q_c,\n"
        "        kv_lora,\n"
        "        q_norm.weight,\n"
        "        q_norm.variance_epsilon,\n"
        "        kv_norm.weight,\n"
        "        kv_norm.variance_epsilon,\n"
        "    )\n"
        "    if _sm121_mrope is not None:\n"
        "        q_out, kv_out, k_pe_out = _sm121_mrope\n"
        "        return q_out, kv_out, k_pe_out, rope_pos, cache\n"
        "    kv_c, k_pe = kv_lora.split([512, 64], dim=-1)",
    )

    p_mmul = (
        vllm_root
        / "model_executor"
        / "layers"
        / "fused_moe"
        / "moe_fused_mul_sum.py"
    )
    _patch_once(
        p_mmul,
        "try_moe_mul_sum_top16_k1536_bf16",
        "    if not isinstance(inputs, FakeTensor):\n"
        "        BLOCK_K, num_warps, num_stages = _heuristic_config(",
        "    if (\n"
        "        not isinstance(inputs, FakeTensor)\n"
        "        and expert_map is None\n"
        "        and num_valid_tokens is None\n"
        "        and top_k == 16\n"
        "        and hidden_size == 1536\n"
        "    ):\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            try_moe_mul_sum_top16_k1536_bf16,\n"
        "        )\n"
        "        if try_moe_mul_sum_top16_k1536_bf16(\n"
        "            inputs, topk_weights, outputs, topk_ids\n"
        "        ):\n"
        "            return outputs\n"
        "    if not isinstance(inputs, FakeTensor):\n"
        "        BLOCK_K, num_warps, num_stages = _heuristic_config(",
    )

    # 10. Hybrid SM121 W8A16 decode fast-path (`M <= 64`) on DeepGemmFp8BlockLinearKernel
    p_dgemm = (
        vllm_root
        / "model_executor"
        / "kernels"
        / "linear"
        / "fp8"
        / "deep_gemm.py"
    )
    _patch_once(
        p_dgemm,
        "try_linear_w8a16_ue8m0_bf16",
        "    def apply_block_scaled_mm(",
        "    def apply_weights(\n"
        "        self,\n"
        "        layer: torch.nn.Module,\n"
        "        x: torch.Tensor,\n"
        "        bias: torch.Tensor | None = None,\n"
        "        **kwargs,\n"
        "    ) -> torch.Tensor:\n"
        "        if (\n"
        "            self.use_deep_gemm_e8m0\n"
        "            and isinstance(x, torch.Tensor)\n"
        "            and x.dtype == torch.bfloat16\n"
        "            and self.config.out_dtype == torch.bfloat16\n"
        "            and tuple(getattr(layer, 'weight_block_size', ()) or ()) == (128, 128)\n"
        "        ):\n"
        "            params = self._get_layer_params(layer)\n"
        "            x_2d = x.reshape(-1, x.shape[-1])\n"
        "            if x_2d.is_contiguous():\n"
        "                from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                    try_linear_w8a16_ue8m0_bf16,\n"
        "                )\n"
        "                sm121_out = try_linear_w8a16_ue8m0_bf16(\n"
        "                    x_2d,\n"
        "                    params.weight,\n"
        "                    params.block_scale,\n"
        "                    bias=bias,\n"
        "                    residual=kwargs.get('residual'),\n"
        "                )\n"
        "                if sm121_out is not None:\n"
        "                    return sm121_out.view(*x.shape[:-1], params.weight.shape[0])\n"
        "        return super().apply_weights(layer, x, bias=bias, **kwargs)\n\n"
        "    def apply_block_scaled_mm(",
    )

    # 8. Single-pass register-resident SM121 `ihc_boundary` (`H=3072, hc=4`) for M >= 9
    p_hc = vllm_root / "models" / "hy_v4" / "nvidia" / "hc.py"
    _patch_once(
        p_hc,
        "try_ihc_boundary_h3072_hc4_bf16",
        "from vllm import _custom_ops as ops\n",
        "from vllm import _custom_ops as ops\n"
        "from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "    try_ihc_boundary_h3072_hc4_bf16,\n"
        ")\n\n\n"
        "def _hy41_ihc_boundary(*args, **kwargs):\n"
        "    sm121_res = try_ihc_boundary_h3072_hc4_bf16(*args, **kwargs)\n"
        "    if sm121_res is not None:\n"
        "        return sm121_res\n"
        "    return ops.ihc_boundary(*args, **kwargs)\n",
    )
    _patch_once(
        p_hc,
        "_, hidden, _, _ = _hy41_ihc_boundary(",
        "        _, hidden, _, _ = ops.ihc_boundary(",
        "        _, hidden, _, _ = _hy41_ihc_boundary(",
    )
    _patch_once(
        p_hc,
        "residual, _, _, _ = _hy41_ihc_boundary(",
        "        residual, _, _, _ = ops.ihc_boundary(",
        "        residual, _, _, _ = _hy41_ihc_boundary(",
    )
    _patch_once(
        p_hc,
        "residual, hidden, post_gates, _ = _hy41_ihc_boundary(",
        "        residual, hidden, post_gates, _ = ops.ihc_boundary(",
        "        residual, hidden, post_gates, _ = _hy41_ihc_boundary(",
    )

    # 9. Optional on-load PTPC FP8 (`HummingFp8LinearKernel` W8A16) for FlashEngram [15360, 3840] proj
    p_eng = vllm_root / "models" / "hy_v4_flash" / "common" / "engram.py"
    _patch_once(
        p_eng,
        "def quantize_proj_onload_fp8(",
        "    def forward(self, hidden, hashes):",
        "    def quantize_proj_onload_fp8(self) -> int:\n"
        "        if getattr(self, '_fp8_proj_method', None) is not None:\n"
        "            return 0\n"
        "        w_flat = self.proj_weight.flatten(0, 1)\n"
        "        b_flat = self.proj_bias.flatten()\n"
        "        if (\n"
        "            w_flat.dtype != torch.bfloat16\n"
        "            or (w_flat.shape[0] % 16) != 0\n"
        "            or (w_flat.shape[1] % 16) != 0\n"
        "        ):\n"
        "            return 0\n"
        "        from vllm.model_executor.kernels.linear import init_fp8_linear_kernel\n"
        "        from vllm.model_executor.layers.quantization.online.fp8 import (\n"
        "            Fp8PtpcOnlineLinearMethod,\n"
        "        )\n"
        "        before_bytes = self.proj_weight.numel() * self.proj_weight.element_size()\n"
        "        holder = nn.Module()\n"
        "        holder.register_parameter(\n"
        "            'weight', nn.Parameter(w_flat.contiguous(), requires_grad=False)\n"
        "        )\n"
        "        holder.register_parameter(\n"
        "            'bias', nn.Parameter(b_flat.contiguous(), requires_grad=False)\n"
        "        )\n"
        "        holder.has_bias = True\n"
        "        holder.tp_size = 1\n"
        "        holder.params_dtype = w_flat.dtype\n"
        "        holder.output_partition_sizes = [int(w_flat.shape[0])]\n"
        "        holder.logical_widths = [int(w_flat.shape[0])]\n"
        "        holder.input_size_per_partition = int(w_flat.shape[1])\n"
        "        holder.output_size_per_partition = int(w_flat.shape[0])\n"
        "        holder.orig_dtype = w_flat.dtype\n"
        "        holder.weight_block_size = None\n"
        "        holder.quant_config = None\n"
        "        method = Fp8PtpcOnlineLinearMethod()\n"
        "        method.fp8_linear = init_fp8_linear_kernel(\n"
        "            activation_quant_key=method.activation_quant_key,\n"
        "            weight_quant_key=method.weight_quant_key,\n"
        "            weight_shape=holder.weight.shape,\n"
        "            input_dtype=method.input_dtype,\n"
        "            out_dtype=method.out_dtype,\n"
        "            module_name=method.__class__.__name__,\n"
        "        )\n"
        "        holder.quant_method = method\n"
        "        method.process_weights_after_loading(holder)\n"
        "        self._fp8_proj_holder = holder\n"
        "        self._fp8_proj_method = method\n"
        "        self.proj_weight = nn.Parameter(\n"
        "            self.proj_weight.new_empty(0), requires_grad=False\n"
        "        )\n"
        "        after_bytes = holder.weight.numel() * holder.weight.element_size()\n"
        "        return max(0, before_bytes - after_bytes)\n\n"
        "    def forward(self, hidden, hashes, *, sequence_parallel: bool = False, carry=None):\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            set_active_engram_layer as _hy41_set_eng,\n"
        "        )\n"
        "        _hy41_set_eng(\n"
        "            self,\n"
        "            hashes,\n"
        "            sequence_parallel=bool(\n"
        "                sequence_parallel and self.multi_head_embedding.tp_size == 2\n"
        "            ),\n"
        "        )",
    )
    _patch_once(
        p_eng,
        "_fp8_m = getattr(self, '_fp8_proj_method', None)",
        "        proj = F.linear(x, self.proj_weight.flatten(0, 1), self.proj_bias.flatten())\n"
        "        if local.tp_size > 1:\n"
        "            proj = tensor_model_parallel_all_reduce(proj)\n"
        "        return gated_update(\n"
        "            hidden,\n"
        "            proj,\n"
        "            hashes,\n"
        "            self.key_norm_weight,\n"
        "            self.query_norm_weight,\n"
        "            self.unified_pre_gamma,\n"
        "            self.hc_scale_weight,\n"
        "        )",
        "        _hy41_set_eng(None)\n"
        "        _sp_proj_done = False\n"
        "        if sequence_parallel and local.tp_size == 2:\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                run_engram_sp_all2all_proj_bf16,\n"
        "                sp_shard_rows,\n"
        "            )\n"
        "            _sp_proj = run_engram_sp_all2all_proj_bf16(self, x)\n"
        "            if _sp_proj is not None:\n"
        "                proj = _sp_proj\n"
        "                hashes = sp_shard_rows(hashes, pad_value=-1)\n"
        "                _sp_proj_done = True\n"
        "        if not _sp_proj_done:\n"
        "            _fp8_m = getattr(self, '_fp8_proj_method', None)\n"
        "            if _fp8_m is not None:\n"
        "                proj = _fp8_m.apply(\n"
        "                    self._fp8_proj_holder, x, self._fp8_proj_holder.bias\n"
        "                )\n"
        "            else:\n"
        "                proj = F.linear(x, self.proj_weight.flatten(0, 1), self.proj_bias.flatten())\n"
        "            if sequence_parallel and local.tp_size > 1:\n"
        "                from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                    sp_reducescatter_rmsnorm_bf16,\n"
        "                    sp_shard_rows,\n"
        "                )\n"
        "                proj = sp_reducescatter_rmsnorm_bf16(proj, None)\n"
        "                hashes = sp_shard_rows(hashes, pad_value=-1)\n"
        "            elif local.tp_size > 1:\n"
        "                proj = tensor_model_parallel_all_reduce(proj)\n"
        "        if carry is not None or hidden.ndim == 2:\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                try_engram_gated_update_carry_bf16,\n"
        "            )\n"
        "            _c_res = hidden if carry is None else carry.residual\n"
        "            _c_mlp = None if carry is None else carry.mlp_out\n"
        "            _c_pg = None if carry is None else carry.post_gates\n"
        "            _fused_eng = try_engram_gated_update_carry_bf16(\n"
        "                _c_res,\n"
        "                _c_mlp,\n"
        "                _c_pg,\n"
        "                proj,\n"
        "                hashes,\n"
        "                self.key_norm_weight,\n"
        "                self.query_norm_weight,\n"
        "                self.unified_pre_gamma,\n"
        "                self.hc_scale_weight,\n"
        "            )\n"
        "            if _fused_eng is not None:\n"
        "                return _fused_eng\n"
        "            if carry is not None:\n"
        "                hidden = (\n"
        "                    carry.residual.float()\n"
        "                    + carry.post_gates.float().unsqueeze(-1)\n"
        "                    * carry.mlp_out.float().unsqueeze(-2)\n"
        "                ).to(carry.residual.dtype)\n"
        "            elif hidden.ndim == 2:\n"
        "                hidden = hidden.unsqueeze(1).repeat(1, self.hc_mult, 1)\n"
        "        return gated_update(\n"
        "            hidden,\n"
        "            proj,\n"
        "            hashes,\n"
        "            self.key_norm_weight,\n"
        "            self.query_norm_weight,\n"
        "            self.unified_pre_gamma,\n"
        "            self.hc_scale_weight,\n"
        "        )",
    )

    p_fcm = vllm_root / "models" / "hy_v4_flash" / "common" / "model.py"
    _patch_once(
        p_fcm,
        "SPARK_HY41_ENGRAM_ONLOAD_FP8",
        "                self.model.verify_loaded_parts()",
        "                self.model.verify_loaded_parts()\n"
        "                import os as _hy41_os\n"
        "                if _hy41_os.environ.get('SPARK_HY41_ENGRAM_ONLOAD_FP8', '0') == '1':\n"
        "                    _freed = 0\n"
        "                    _cnt = 0\n"
        "                    for _lid in getattr(self.model, 'local_engram_layer_ids', ()):\n"
        "                        _el = getattr(self.model.layers[_lid - 1], 'engram_layer', None)\n"
        "                        if _el is not None and hasattr(_el, 'quantize_proj_onload_fp8'):\n"
        "                            _freed += _el.quantize_proj_onload_fp8()\n"
        "                            _cnt += 1\n"
        "                    if _cnt > 0:\n"
        "                        torch.cuda.empty_cache()",
    )

    # 12. Slice 1M-context IndexPool page table (`4,096` cols) to active `max_seq_len` pages outside FULL CUDA graphs
    p_cidx = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "compressed_indexer.py"
    _patch_once(
        p_cidx,
        "_km_pool_bt =",
        "        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache\n"
        "        (\n"
        "            raw,\n"
        "            group_positions,\n"
        "            group_owner,\n"
        "            groups,\n"
        "            group_live,\n"
        "            owner,\n"
        "            logical,\n"
        "            upper,\n"
        "            score_lengths,\n"
        "            token_table,\n"
        "            live,\n"
        "        ) = prepare_groups(\n"
        "            keys,\n"
        "            positions,\n"
        "            tail,\n"
        "            tm.block_table,\n"
        "            km.block_table,",
        "        cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache\n"
        "        _is_full_cg = (\n"
        "            get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL\n"
        "        )\n"
        "        _eff_max_seq = self.max_model_len if _is_full_cg else km.max_seq_len\n"
        "        _eff_width = max(\n"
        "            POOL_PAGE_SIZE,\n"
        "            cdiv(_eff_max_seq, self.ratio * POOL_PAGE_SIZE) * POOL_PAGE_SIZE,\n"
        "        )\n"
        "        _km_pool_bt = (\n"
        "            km.block_table\n"
        "            if _is_full_cg\n"
        "            else km.block_table[\n"
        "                :,\n"
        "                : min(\n"
        "                    int(km.block_table.shape[1]),\n"
        "                    max(16, cdiv(_eff_width // POOL_PAGE_SIZE, 16) * 16),\n"
        "                ),\n"
        "            ]\n"
        "        )\n"
        "        (\n"
        "            raw,\n"
        "            group_positions,\n"
        "            group_owner,\n"
        "            groups,\n"
        "            group_live,\n"
        "            owner,\n"
        "            logical,\n"
        "            upper,\n"
        "            score_lengths,\n"
        "            token_table,\n"
        "            live,\n"
        "        ) = prepare_groups(\n"
        "            keys,\n"
        "            positions,\n"
        "            tail,\n"
        "            tm.block_table,\n"
        "            _km_pool_bt,",
    )
    _patch_once(
        p_cidx,
        "cache_only: bool = False",
        "    def forward(self, hidden_states, q_c, positions, rope=None):",
        "    def forward(self, hidden_states, q_c, positions, rope=None, *, cache_only: bool = False):",
    )
    _patch_once(
        p_cidx,
        "if cache_only:\n            return output",
        "        write_tails(\n"
        "            keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens\n"
        "        )\n"
        "        quant_q, weights = quantize_query(",
        "        write_tails(\n"
        "            keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens\n"
        "        )\n"
        "        if cache_only:\n"
        "            return output\n"
        "        quant_q, weights = quantize_query(",
    )


def patch_ytree_and_copy_drafter(vllm_root: Path) -> None:
    # 1. In-graph 1-Split Y-Tree hooks via persistent YTREE_STEP_STATE (int32[8])
    p_swa = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "swa.py"
    _patch_once(
        p_swa,
        "YTreeState",
        "@triton.jit(do_not_specialize=[\"num_requests\", \"num_tokens\"])\n"
        "def _window_indices_kernel(\n"
        "    Out,\n"
        "    Starts,\n"
        "    SeqLens,\n"
        "    num_requests,\n"
        "    num_tokens,\n"
        "    OUT_ROW,\n"
        "    WINDOW: tl.constexpr,\n"
        "    WIDTH: tl.constexpr,\n"
        "    WIDTH_P2: tl.constexpr,\n"
        "):\n"
        "    row = tl.program_id(0)\n"
        "    lo = 0\n"
        "    hi = num_requests\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        right = tl.load(Starts + mid + 1) <= row\n"
        "        lo = tl.where(right, mid + 1, lo)\n"
        "        hi = tl.where(right, hi, mid)\n"
        "    request = tl.minimum(lo, num_requests - 1)\n"
        "    start = tl.load(Starts + request)\n"
        "    end = tl.load(Starts + request + 1)\n"
        "    position = tl.load(SeqLens + request) - (end - start) + row - start\n"
        "    live = (row < num_tokens) & (row < tl.load(Starts + num_requests))\n"
        "    position = tl.where(live, position, -1)\n"
        "    column = tl.arange(0, WIDTH_P2)\n"
        "    index = position - WINDOW + 1 + column\n"
        "    valid = (position >= 0) & (column < WINDOW) & (index >= 0)\n"
        "    tl.store(\n"
        "        Out + row.to(tl.int64) * OUT_ROW + column,\n"
        "        tl.where(valid, index, -1),\n"
        "        column < WIDTH,\n"
        "    )",
        "@triton.jit(do_not_specialize=[\"num_requests\", \"num_tokens\"])\n"
        "def _window_indices_kernel(\n"
        "    Out,\n"
        "    Starts,\n"
        "    SeqLens,\n"
        "    YTreeState,\n"
        "    num_requests,\n"
        "    num_tokens,\n"
        "    OUT_ROW,\n"
        "    WINDOW: tl.constexpr,\n"
        "    WIDTH: tl.constexpr,\n"
        "    WIDTH_P2: tl.constexpr,\n"
        "    HAS_YTREE: tl.constexpr,\n"
        "):\n"
        "    row = tl.program_id(0)\n"
        "    lo = 0\n"
        "    hi = num_requests\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        right = tl.load(Starts + mid + 1) <= row\n"
        "        lo = tl.where(right, mid + 1, lo)\n"
        "        hi = tl.where(right, hi, mid)\n"
        "    request = tl.minimum(lo, num_requests - 1)\n"
        "    start = tl.load(Starts + request)\n"
        "    end = tl.load(Starts + request + 1)\n"
        "    position = tl.load(SeqLens + request) - (end - start) + row - start\n"
        "    live = (row < num_tokens) & (row < tl.load(Starts + num_requests))\n"
        "    if HAS_YTREE:\n"
        "        in_yt = (request >= 0) & (request < 4)\n"
        "        yt_base = YTreeState + tl.where(in_yt, request, 0) * 8\n"
        "        yt_drop = tl.load(yt_base + 0, mask=in_yt, other=0)\n"
        "        yt_active = in_yt & (yt_drop > 0)\n"
        "        yt_q_start = tl.load(yt_base + 1, mask=yt_active, other=0)\n"
        "        yt_q_len = tl.load(yt_base + 2, mask=yt_active, other=0)\n"
        "        yt_prefix = tl.load(yt_base + 3, mask=yt_active, other=0)\n"
        "        yt_dpack = tl.load(yt_base + 4, mask=yt_active, other=0).to(tl.uint32)\n"
        "        yt_trunk = yt_q_len - yt_drop\n"
        "        u_loc = tl.minimum(tl.maximum(row - yt_q_start, 0), 7)\n"
        "        is_off = yt_active & live & (u_loc >= yt_trunk)\n"
        "        d_u = ((yt_dpack >> (4 * u_loc).to(tl.uint32)) & 0xF).to(tl.int32)\n"
        "        tree_pos = yt_prefix + d_u\n"
        "        position = tl.where(is_off, tree_pos, position)\n"
        "        yt_ppack = tl.load(yt_base + 5, mask=is_off, other=0).to(tl.uint32)\n"
        "        anc_u = tl.zeros((), dtype=tl.uint32)\n"
        "        _four_u = tl.full((), 4, dtype=tl.uint32)\n"
        "        _one_u = tl.full((), 1, dtype=tl.uint32)\n"
        "        _eight_u = tl.full((), 8, dtype=tl.uint32)\n"
        "        _zero_u = tl.zeros((), dtype=tl.uint32)\n"
        "        _mask_f = tl.full((), 0xF, dtype=tl.uint32)\n"
        "        _cur_u = u_loc.to(tl.uint32) & _mask_f\n"
        "        _cur_d = d_u.to(tl.uint32) & _mask_f\n"
        "        for _hop in tl.static_range(0, 7):\n"
        "            _hop_ok = is_off & (_cur_d > _zero_u) & (_cur_u < _eight_u)\n"
        "            anc_u = tl.where(_hop_ok, anc_u | (_cur_u << (_four_u * _cur_d)), anc_u)\n"
        "            _cur_u = tl.where(_hop_ok, (yt_ppack >> (_four_u * _cur_u)) & _mask_f, _cur_u)\n"
        "            _cur_d = tl.where(_hop_ok, _cur_d - _one_u, _cur_d)\n"
        "    position = tl.where(live, position, -1)\n"
        "    column = tl.arange(0, WIDTH_P2)\n"
        "    index = position - WINDOW + 1 + column\n"
        "    if HAS_YTREE:\n"
        "        in_step_anc = is_off & (index >= yt_prefix) & (index <= tree_pos)\n"
        "        rel_d = tl.minimum(tl.maximum(index - yt_prefix, 0), 7).to(tl.uint32)\n"
        "        anc_slot = ((anc_u >> (4 * rel_d)) & 0xF).to(tl.int32)\n"
        "        index = tl.where(in_step_anc, yt_prefix + anc_slot, index)\n"
        "    valid = (position >= 0) & (column < WINDOW) & (index >= 0)\n"
        "    tl.store(\n"
        "        Out + row.to(tl.int64) * OUT_ROW + column,\n"
        "        tl.where(valid, index, -1),\n"
        "        column < WIDTH,\n"
        "    )",
    )
    _patch_once(
        p_swa,
        "get_ytree_step_state(output.device)",
        "        num_requests = meta.query_start_loc.numel() - 1\n"
        "        _window_indices_kernel[(output.shape[0],)](\n"
        "            output,\n"
        "            meta.query_start_loc,\n"
        "            meta.seq_lens,\n"
        "            num_requests,\n"
        "            meta.num_actual_tokens,\n"
        "            output.stride(0),\n"
        "            self.window,\n"
        "            output.shape[1],\n"
        "            triton.next_power_of_2(output.shape[1]),\n"
        "        )",
        "        _hy41_yt = output.shape[0] <= 32\n"
        "        if _hy41_yt:\n"
        "            from vllm.models.hy_v4_flash.nvidia.ytree_hy41 import get_ytree_step_state\n"
        "            _yt_ptr = get_ytree_step_state(output.device)\n"
        "        else:\n"
        "            _yt_ptr = output\n"
        "        num_requests = meta.query_start_loc.numel() - 1\n"
        "        _window_indices_kernel[(output.shape[0],)](\n"
        "            output,\n"
        "            meta.query_start_loc,\n"
        "            meta.seq_lens,\n"
        "            _yt_ptr,\n"
        "            num_requests,\n"
        "            meta.num_actual_tokens,\n"
        "            output.stride(0),\n"
        "            self.window,\n"
        "            output.shape[1],\n"
        "            triton.next_power_of_2(output.shape[1]),\n"
        "            HAS_YTREE=_hy41_yt,\n"
        "        )",
    )

    p_iprep = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "indexpool_prepare.py"
    _patch_once(
        p_iprep,
        "YTreeState",
        "def _query_metadata(\n"
        "    Starts,\n"
        "    Lengths,\n"
        "    Table,\n"
        "    Owner,\n"
        "    Logical,\n"
        "    Upper,\n"
        "    ScoreLengths,\n"
        "    TokenTable,\n"
        "    Live,\n"
        "    BATCH,\n"
        "    TOKENS,\n"
        "    TABLE_ROW,\n"
        "    TABLE_COLS,\n"
        "    SEARCH_STEPS: tl.constexpr,\n"
        "    R: tl.constexpr,\n"
        "    BLOCK: tl.constexpr,\n"
        "    COLS: tl.constexpr,\n"
        "):\n"
        "    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        "    lo = tl.full((BLOCK,), 0, tl.int32)\n"
        "    hi = tl.full((BLOCK,), BATCH, tl.int32)\n"
        "    for _ in range(SEARCH_STEPS):\n"
        "        mid = (lo + hi) // 2\n"
        "        end = tl.load(Starts + mid + 1, mid < BATCH, 2147483647)\n"
        "        left = token < end\n"
        "        hi = tl.where(left, mid, hi)\n"
        "        lo = tl.where(left, lo, mid + 1)\n"
        "    request = tl.minimum(lo, BATCH - 1)\n"
        "    start = tl.load(Starts + request)\n"
        "    end = tl.load(Starts + request + 1)\n"
        "    length = tl.load(Lengths + request)\n"
        "    context = length - (end - start)\n"
        "    live = (lo < BATCH) & (end > start) & (context >= 0)\n"
        "    logical = tl.maximum(context, 0).to(tl.int64) + token - start\n"
        "    upper = tl.where(live, logical // R, 0)",
        "def _query_metadata(\n"
        "    Starts,\n"
        "    Lengths,\n"
        "    Table,\n"
        "    YTreeState,\n"
        "    Owner,\n"
        "    Logical,\n"
        "    Upper,\n"
        "    ScoreLengths,\n"
        "    TokenTable,\n"
        "    Live,\n"
        "    BATCH,\n"
        "    TOKENS,\n"
        "    TABLE_ROW,\n"
        "    TABLE_COLS,\n"
        "    SEARCH_STEPS: tl.constexpr,\n"
        "    R: tl.constexpr,\n"
        "    BLOCK: tl.constexpr,\n"
        "    COLS: tl.constexpr,\n"
        "    HAS_YTREE: tl.constexpr = True,\n"
        "):\n"
        "    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        "    lo = tl.full((BLOCK,), 0, tl.int32)\n"
        "    hi = tl.full((BLOCK,), BATCH, tl.int32)\n"
        "    for _ in range(SEARCH_STEPS):\n"
        "        mid = (lo + hi) // 2\n"
        "        end = tl.load(Starts + mid + 1, mid < BATCH, 2147483647)\n"
        "        left = token < end\n"
        "        hi = tl.where(left, mid, hi)\n"
        "        lo = tl.where(left, lo, mid + 1)\n"
        "    request = tl.minimum(lo, BATCH - 1)\n"
        "    start = tl.load(Starts + request)\n"
        "    end = tl.load(Starts + request + 1)\n"
        "    length = tl.load(Lengths + request)\n"
        "    context = length - (end - start)\n"
        "    live = (lo < BATCH) & (end > start) & (context >= 0)\n"
        "    logical = tl.maximum(context, 0).to(tl.int64) + token - start\n"
        "    if HAS_YTREE:\n"
        "        in_yt = (request >= 0) & (request < 4)\n"
        "        yt_base = YTreeState + tl.where(in_yt, request, 0) * 8\n"
        "        yt_drop = tl.load(yt_base + 0, mask=in_yt, other=0)\n"
        "        yt_active = in_yt & (yt_drop > 0)\n"
        "        yt_q_start = tl.load(yt_base + 1, mask=yt_active, other=0)\n"
        "        yt_q_len = tl.load(yt_base + 2, mask=yt_active, other=0)\n"
        "        yt_prefix = tl.load(yt_base + 3, mask=yt_active, other=0)\n"
        "        yt_dpack = tl.load(yt_base + 4, mask=yt_active, other=0).to(tl.uint32)\n"
        "        u_loc = tl.minimum(tl.maximum(token - yt_q_start, 0), 7).to(tl.uint32)\n"
        "        is_off = yt_active & live & (token >= yt_q_start + yt_q_len - yt_drop)\n"
        "        d_u = ((yt_dpack >> (4 * u_loc)) & 0xF).to(tl.int64)\n"
        "        logical = tl.where(is_off, yt_prefix.to(tl.int64) + d_u, logical)\n"
        "    upper = tl.where(live, logical // R, 0)",
    )
    _patch_once(
        p_iprep,
        "eff_length = tl.where(",
        "def _group_prefix(Starts, Lengths, Ends, BATCH, R: tl.constexpr, BLOCK: tl.constexpr):\n"
        "    request = tl.arange(0, BLOCK)\n"
        "    start = tl.load(Starts + request, request < BATCH, 0)\n"
        "    end = tl.load(Starts + request + 1, request < BATCH, 0)\n"
        "    length = tl.load(Lengths + request, request < BATCH, 0)\n"
        "    context = length - (end - start)\n"
        "    live = (request < BATCH) & (end > start) & (context >= 0)\n"
        "    count = tl.where(live, length // R - tl.maximum(context, 0) // R, 0)\n"
        "    tl.store(Ends + request, tl.cumsum(count), request < BATCH)",
        "def _group_prefix(Starts, Lengths, YTreeState, Ends, BATCH, R: tl.constexpr, BLOCK: tl.constexpr, HAS_YTREE: tl.constexpr = True):\n"
        "    request = tl.arange(0, BLOCK)\n"
        "    start = tl.load(Starts + request, request < BATCH, 0)\n"
        "    end = tl.load(Starts + request + 1, request < BATCH, 0)\n"
        "    length = tl.load(Lengths + request, request < BATCH, 0)\n"
        "    context = length - (end - start)\n"
        "    live = (request < BATCH) & (end > start) & (context >= 0)\n"
        "    if HAS_YTREE:\n"
        "        in_yt = (request >= 0) & (request < 4)\n"
        "        yt_base = YTreeState + tl.where(in_yt, request, 0) * 8\n"
        "        yt_drop = tl.load(yt_base + 0, mask=in_yt, other=0)\n"
        "        yt_active = in_yt & (yt_drop > 0)\n"
        "        eff_length = tl.where(yt_active, length - yt_drop, length)\n"
        "    else:\n"
        "        eff_length = length\n"
        "    count = tl.where(live, eff_length // R - tl.maximum(context, 0) // R, 0)\n"
        "    tl.store(Ends + request, tl.cumsum(count), request < BATCH)",
    )
    _patch_once(
        p_iprep,
        "starts, lengths, _yt_grp_ptr, prefix",
        "    if batch:\n"
        "        _group_prefix[(1,)](\n"
        "            starts, lengths, prefix, batch, ratio, triton.next_power_of_2(batch)\n"
        "        )",
        "    if batch:\n"
        "        _hy41_yt_g = tokens <= 32\n"
        "        if _hy41_yt_g:\n"
        "            from vllm.models.hy_v4_flash.nvidia.ytree_hy41 import get_ytree_step_state\n"
        "            _yt_grp_ptr = get_ytree_step_state(device)\n"
        "        else:\n"
        "            _yt_grp_ptr = starts\n"
        "        _group_prefix[(1,)](\n"
        "            starts, lengths, _yt_grp_ptr, prefix, batch, ratio, triton.next_power_of_2(batch), HAS_YTREE=_hy41_yt_g\n"
        "        )",
    )
    _patch_once(
        p_iprep,
        "pool_table,\n            _yt_qm_ptr,\n            owner,",
        "    if tokens:\n"
        "        assert pool_table.stride(1) == 1\n"
        "        _query_metadata[(triton.cdiv(tokens, 64),)](\n"
        "            starts,\n"
        "            lengths,\n"
        "            pool_table,\n"
        "            owner,\n"
        "            logical,\n"
        "            upper,\n"
        "            score_lengths,\n"
        "            token_table,\n"
        "            token_live,\n"
        "            batch,\n"
        "            tokens,\n"
        "            pool_table.stride(0),\n"
        "            pool_table.shape[1],\n"
        "            (batch + 1).bit_length(),\n"
        "            ratio,\n"
        "            64,\n"
        "            64,\n"
        "        )",
        "    if tokens:\n"
        "        _hy41_yt_q = tokens <= 32\n"
        "        if _hy41_yt_q:\n"
        "            from vllm.models.hy_v4_flash.nvidia.ytree_hy41 import get_ytree_step_state\n"
        "            _yt_qm_ptr = get_ytree_step_state(device)\n"
        "        else:\n"
        "            _yt_qm_ptr = starts\n"
        "        assert pool_table.stride(1) == 1\n"
        "        _query_metadata[(triton.cdiv(tokens, 64),)](\n"
        "            starts,\n"
        "            lengths,\n"
        "            pool_table,\n"
        "            _yt_qm_ptr,\n"
        "            owner,\n"
        "            logical,\n"
        "            upper,\n"
        "            score_lengths,\n"
        "            token_table,\n"
        "            token_live,\n"
        "            batch,\n"
        "            tokens,\n"
        "            pool_table.stride(0),\n"
        "            pool_table.shape[1],\n"
        "            (batch + 1).bit_length(),\n"
        "            ratio,\n"
        "            64,\n"
        "            64,\n"
        "            HAS_YTREE=_hy41_yt_q,\n"
        "        )",
    )

    p_iops = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "indexpool_ops.py"
    _patch_once(
        p_iops,
        "YTreeState",
        "def _expand_groups_kernel(\n"
        "    Indices,\n"
        "    Logical,\n"
        "    Active,\n"
        "    Out,\n"
        "    COUNT,\n"
        "    INDEX_ROW,\n"
        "    COUNT_P2: tl.constexpr,\n"
        "    RATIO: tl.constexpr,\n"
        "    OUT_WIDTH: tl.constexpr,\n"
        "    OUT_P2: tl.constexpr,\n"
        "    OUT_ROW,\n"
        "):\n"
        "    row = tl.program_id(0).to(tl.int64)\n"
        "    k = tl.arange(0, COUNT_P2)\n"
        "    selected = k < COUNT\n"
        "    index = tl.load(Indices + row * INDEX_ROW + k, selected, -1)\n"
        "    sentinel: tl.constexpr = 2147483647\n"
        "    group = tl.sort(tl.where(index >= 0, index, sentinel))\n\n"
        "    position = tl.load(Logical + row)\n"
        "    live = (position >= 0) & tl.load(Active + row).to(tl.int1)\n"
        "    upper = tl.where(live, position // RATIO, 0)\n"
        "    valid = live & (group != sentinel) & (group >= 0) & (group < upper)\n"
        "    member = tl.arange(0, RATIO)\n"
        "    out = Out + row * OUT_ROW\n"
        "    destination = tl.cumsum(valid.to(tl.int32), 0) - 1\n"
        "    tl.store(\n"
        "        out + destination[:, None] * RATIO + member[None, :],\n"
        "        group[:, None] * RATIO + member[None, :],\n"
        "        valid[:, None],\n"
        "    )\n"
        "    history = tl.sum(valid.to(tl.int32), 0) * RATIO\n"
        "    tail = upper * RATIO + member\n"
        "    tail_valid = live & (tail <= position)\n"
        "    tail_destination = history + tl.cumsum(tail_valid.to(tl.int32), 0) - 1\n"
        "    tl.store(out + tail_destination, tail.to(tl.int32), tail_valid)",
        "def _expand_groups_kernel(\n"
        "    Indices,\n"
        "    Logical,\n"
        "    Active,\n"
        "    YTreeState,\n"
        "    Out,\n"
        "    COUNT,\n"
        "    INDEX_ROW,\n"
        "    COUNT_P2: tl.constexpr,\n"
        "    RATIO: tl.constexpr,\n"
        "    OUT_WIDTH: tl.constexpr,\n"
        "    OUT_P2: tl.constexpr,\n"
        "    OUT_ROW,\n"
        "    HAS_YTREE: tl.constexpr = True,\n"
        "):\n"
        "    row = tl.program_id(0).to(tl.int64)\n"
        "    k = tl.arange(0, COUNT_P2)\n"
        "    selected = k < COUNT\n"
        "    index = tl.load(Indices + row * INDEX_ROW + k, selected, -1)\n"
        "    sentinel: tl.constexpr = 2147483647\n"
        "    group = tl.sort(tl.where(index >= 0, index, sentinel))\n\n"
        "    position = tl.load(Logical + row)\n"
        "    live = (position >= 0) & tl.load(Active + row).to(tl.int1)\n"
        "    upper = tl.where(live, position // RATIO, 0)\n"
        "    valid = live & (group != sentinel) & (group >= 0) & (group < upper)\n"
        "    member = tl.arange(0, RATIO)\n"
        "    out = Out + row * OUT_ROW\n"
        "    destination = tl.cumsum(valid.to(tl.int32), 0) - 1\n"
        "    tl.store(\n"
        "        out + destination[:, None] * RATIO + member[None, :],\n"
        "        group[:, None] * RATIO + member[None, :],\n"
        "        valid[:, None],\n"
        "    )\n"
        "    history = tl.sum(valid.to(tl.int32), 0) * RATIO\n"
        "    tail = upper * RATIO + member\n"
        "    tail_valid = live & (tail <= position)\n"
        "    if HAS_YTREE:\n"
        "        is_off = tl.full((), False, tl.int1)\n"
        "        yt_prefix = tl.zeros((), dtype=tl.int64)\n"
        "        yt_u_loc = tl.zeros((), dtype=tl.uint32)\n"
        "        yt_dpack = tl.zeros((), dtype=tl.uint32)\n"
        "        yt_ppack = tl.zeros((), dtype=tl.uint32)\n"
        "        for _yr in tl.static_range(0, 4):\n"
        "            _yb = YTreeState + _yr * 8\n"
        "            _yd = tl.load(_yb + 0).to(tl.int64)\n"
        "            _yqs = tl.load(_yb + 1).to(tl.int64)\n"
        "            _yql = tl.load(_yb + 2).to(tl.int64)\n"
        "            _ypf = tl.load(_yb + 3).to(tl.int64)\n"
        "            _ytr = _yql - _yd\n"
        "            _hit = (_yd > 0) & live & (row >= _yqs + _ytr) & (row < _yqs + _yql)\n"
        "            _dp = tl.load(_yb + 4, mask=_hit, other=0).to(tl.uint32)\n"
        "            _pp = tl.load(_yb + 5, mask=_hit, other=0).to(tl.uint32)\n"
        "            _ul = tl.minimum(tl.maximum(row - _yqs, 0), 7).to(tl.uint32)\n"
        "            is_off = is_off | _hit\n"
        "            yt_prefix = tl.where(_hit, _ypf, yt_prefix)\n"
        "            yt_u_loc = tl.where(_hit, _ul, yt_u_loc)\n"
        "            yt_dpack = tl.where(_hit, _dp, yt_dpack)\n"
        "            yt_ppack = tl.where(_hit, _pp, yt_ppack)\n"
        "        anc_u = tl.zeros((), dtype=tl.uint32)\n"
        "        _four_u = tl.full((), 4, dtype=tl.uint32)\n"
        "        _one_u = tl.full((), 1, dtype=tl.uint32)\n"
        "        _eight_u = tl.full((), 8, dtype=tl.uint32)\n"
        "        _zero_u = tl.zeros((), dtype=tl.uint32)\n"
        "        _mask_f = tl.full((), 0xF, dtype=tl.uint32)\n"
        "        _cur_u = yt_u_loc & _mask_f\n"
        "        _cur_d = (yt_dpack >> (_four_u * _cur_u)) & _mask_f\n"
        "        for _hop in tl.static_range(0, 7):\n"
        "            _hop_ok = is_off & (_cur_d > _zero_u) & (_cur_u < _eight_u)\n"
        "            anc_u = tl.where(_hop_ok, anc_u | (_cur_u << (_four_u * _cur_d)), anc_u)\n"
        "            _cur_u = tl.where(_hop_ok, (yt_ppack >> (_four_u * _cur_u)) & _mask_f, _cur_u)\n"
        "            _cur_d = tl.where(_hop_ok, _cur_d - _one_u, _cur_d)\n"
        "        in_tail_anc = is_off & tail_valid & (tail >= yt_prefix) & (tail <= position)\n"
        "        rel_d = tl.minimum(tl.maximum(tail - yt_prefix, 0), 7).to(tl.uint32)\n"
        "        anc_slot = ((anc_u >> (4 * rel_d)) & 0xF).to(tl.int64)\n"
        "        tail_store = tl.where(in_tail_anc, yt_prefix + anc_slot, tail)\n"
        "    else:\n"
        "        tail_store = tail\n"
        "    tail_destination = history + tl.cumsum(tail_valid.to(tl.int32), 0) - 1\n"
        "    tl.store(out + tail_destination, tail_store.to(tl.int32), tail_valid)",
    )
    _patch_once(
        p_iops,
        "_yt_exp_ptr",
        "    _expand_groups_kernel[(rows,)](\n"
        "        indices,\n"
        "        logical,\n"
        "        active,\n"
        "        out,",
        "    _hy41_yt_e = rows <= 32\n"
        "    if _hy41_yt_e:\n"
        "        from vllm.models.hy_v4_flash.nvidia.ytree_hy41 import get_ytree_step_state\n"
        "        _yt_exp_ptr = get_ytree_step_state(out.device)\n"
        "    else:\n"
        "        _yt_exp_ptr = out\n"
        "    _expand_groups_kernel[(rows,)](\n"
        "        indices,\n"
        "        logical,\n"
        "        active,\n"
        "        _yt_exp_ptr,\n"
        "        out,\n"
        "        HAS_YTREE=_hy41_yt_e,",
    )

    p_eops = vllm_root / "models" / "hy_v4_flash" / "common" / "engram_ops.py"
    _patch_once(
        p_eops,
        "ytree_state_ptr",
        "def _ngram_hash_kernel(\n"
        "    input_ids_ptr,\n"
        "    token_map_ptr,\n"
        "    lookback_ptr,\n"
        "    starts_ptr,\n"
        "    seq_lens_ptr,\n"
        "    multipliers_ptr,\n"
        "    primes_ptr,\n"
        "    offsets_ptr,\n"
        "    out_ptr,",
        "def _ngram_hash_kernel(\n"
        "    input_ids_ptr,\n"
        "    token_map_ptr,\n"
        "    lookback_ptr,\n"
        "    starts_ptr,\n"
        "    seq_lens_ptr,\n"
        "    ytree_state_ptr,\n"
        "    multipliers_ptr,\n"
        "    primes_ptr,\n"
        "    offsets_ptr,\n"
        "    out_ptr,",
    )
    _patch_once(
        p_eops,
        "HAS_YTREE: tl.constexpr = True",
        "    BLOCK_T: tl.constexpr,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "):",
        "    BLOCK_T: tl.constexpr,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    HAS_YTREE: tl.constexpr = True,\n"
        "):",
    )
    _patch_once(
        p_eops,
        "yt_base = ytree_state_ptr + tl.where(in_yt, request, 0) * 8",
        "    chunk_start = (tl.load(seq_lens_ptr + request) - (end - start)).to(tl.int64)\n"
        "    position = chunk_start + token - start\n\n"
        "    own = tl.load(input_ids_ptr + token, valid, other=-1).to(tl.int64)\n"
        "    skip = (\n"
        "        (own < 0)\n"
        "        | (own >= vocab)\n"
        "        | (token >= num_live)\n"
        "        | (token >= tl.load(starts_ptr + num_requests))\n"
        "        | (own == skip0)\n"
        "        | (own == skip1)\n"
        "        | (own == skip2)\n"
        "    )\n\n"
        "    head = tl.arange(0, BLOCK_H)\n"
        "    head_mask = head < HEADS\n"
        "    blocked = tl.full((BLOCK_T,), False, tl.int1)\n"
        "    rolling = tl.full((BLOCK_T,), 0, tl.int64)\n"
        "    for shift in tl.static_range(MAX_NGRAM):\n"
        "        history = position - shift\n"
        "        in_batch = history >= chunk_start\n"
        "        batch_id = tl.load(\n"
        "            input_ids_ptr + tl.maximum(token - shift, 0), valid & in_batch, other=0\n"
        "        ).to(tl.int64)",
        "    chunk_start = (tl.load(seq_lens_ptr + request) - (end - start)).to(tl.int64)\n"
        "    if HAS_YTREE:\n"
        "        in_yt = (request >= 0) & (request < 4)\n"
        "        yt_base = ytree_state_ptr + tl.where(in_yt, request, 0) * 8\n"
        "        yt_drop = tl.load(yt_base + 0, mask=in_yt, other=0)\n"
        "        yt_active = in_yt & (yt_drop > 0)\n"
        "        yt_q_start = tl.load(yt_base + 1, mask=yt_active, other=0)\n"
        "        yt_q_len = tl.load(yt_base + 2, mask=yt_active, other=0)\n"
        "        yt_dpack = tl.load(yt_base + 4, mask=yt_active, other=0).to(tl.uint32)\n"
        "        yt_trunk = yt_q_len - yt_drop\n"
        "        u_loc = tl.minimum(tl.maximum(token - yt_q_start, 0), 7)\n"
        "        is_off = yt_active & valid & (u_loc >= yt_trunk) & (token < yt_q_start + yt_q_len)\n"
        "        d_u = ((yt_dpack >> (4 * u_loc).to(tl.uint32)) & 0xF).to(tl.int64)\n"
        "        yt_ppack = tl.load(yt_base + 5, mask=is_off, other=0).to(tl.uint32)\n"
        "        anc_u = tl.full((BLOCK_T,), 0, tl.uint32)\n"
        "        _four_u = tl.full((), 4, dtype=tl.uint32)\n"
        "        _one_u = tl.full((), 1, dtype=tl.uint32)\n"
        "        _eight_u = tl.full((), 8, dtype=tl.uint32)\n"
        "        _zero_u = tl.zeros((), dtype=tl.uint32)\n"
        "        _mask_f = tl.full((), 0xF, dtype=tl.uint32)\n"
        "        _cur_u = u_loc.to(tl.uint32) & _mask_f\n"
        "        _cur_d = d_u.to(tl.uint32) & _mask_f\n"
        "        for _hop in tl.static_range(0, 7):\n"
        "            _hop_ok = is_off & (_cur_d > _zero_u) & (_cur_u < _eight_u)\n"
        "            anc_u = tl.where(_hop_ok, anc_u | (_cur_u << (_four_u * _cur_d)), anc_u)\n"
        "            _cur_u = tl.where(_hop_ok, (yt_ppack >> (_four_u * _cur_u)) & _mask_f, _cur_u)\n"
        "            _cur_d = tl.where(_hop_ok, _cur_d - _one_u, _cur_d)\n"
        "        position = tl.where(\n"
        "            is_off,\n"
        "            chunk_start + d_u,\n"
        "            chunk_start + token - start,\n"
        "        )\n"
        "    else:\n"
        "        position = chunk_start + token - start\n\n"
        "    own = tl.load(input_ids_ptr + token, valid, other=-1).to(tl.int64)\n"
        "    skip = (\n"
        "        (own < 0)\n"
        "        | (own >= vocab)\n"
        "        | (token >= num_live)\n"
        "        | (token >= tl.load(starts_ptr + num_requests))\n"
        "        | (own == skip0)\n"
        "        | (own == skip1)\n"
        "        | (own == skip2)\n"
        "    )\n\n"
        "    head = tl.arange(0, BLOCK_H)\n"
        "    head_mask = head < HEADS\n"
        "    blocked = tl.full((BLOCK_T,), False, tl.int1)\n"
        "    rolling = tl.full((BLOCK_T,), 0, tl.int64)\n"
        "    for shift in tl.static_range(MAX_NGRAM):\n"
        "        history = position - shift\n"
        "        in_batch = history >= chunk_start\n"
        "        if HAS_YTREE:\n"
        "            rel_d = tl.minimum(tl.maximum(history - chunk_start, 0), 7).to(tl.uint32)\n"
        "            anc_slot = ((anc_u >> (4 * rel_d)) & 0xF).to(tl.int32)\n"
        "            src_tok = tl.where(\n"
        "                is_off & in_batch,\n"
        "                yt_q_start + anc_slot,\n"
        "                token - shift,\n"
        "            )\n"
        "        else:\n"
        "            src_tok = token - shift\n"
        "        batch_id = tl.load(\n"
        "            input_ids_ptr + tl.maximum(src_tok, 0), valid & in_batch, other=0\n"
        "        ).to(tl.int64)",
    )
    _patch_once(
        p_eops,
        "_yt_eng_ptr",
        "    _ngram_hash_kernel[(triton.cdiv(num_tokens, block), layers)](\n"
        "        input_ids,\n"
        "        token_map,\n"
        "        lookback,\n"
        "        starts,\n"
        "        seq_lens,\n"
        "        multipliers,\n"
        "        primes,\n"
        "        offsets,\n"
        "        out,\n"
        "        num_tokens,\n"
        "        min(num_live, num_tokens),\n"
        "        starts.numel() - 1,\n"
        "        token_map.numel(),\n"
        "        pad_id,\n"
        "        skip0,\n"
        "        skip1,\n"
        "        skip2,\n"
        "        lookback.shape[1],\n"
        "        lookback.stride(0),\n"
        "        lookback.stride(1),\n"
        "        MAX_NGRAM=max_ngram,\n"
        "        HEADS=heads,\n"
        "        BLOCK_T=block,\n"
        "        BLOCK_H=triton.next_power_of_2(heads),\n"
        "        num_warps=4,\n"
        "    )",
        "    _hy41_yt_n = num_tokens <= 32\n"
        "    if _hy41_yt_n:\n"
        "        from vllm.models.hy_v4_flash.nvidia.ytree_hy41 import get_ytree_step_state\n"
        "        _yt_eng_ptr = get_ytree_step_state(input_ids.device)\n"
        "    else:\n"
        "        _yt_eng_ptr = input_ids\n"
        "    _ngram_hash_kernel[(triton.cdiv(num_tokens, block), layers)](\n"
        "        input_ids,\n"
        "        token_map,\n"
        "        lookback,\n"
        "        starts,\n"
        "        seq_lens,\n"
        "        _yt_eng_ptr,\n"
        "        multipliers,\n"
        "        primes,\n"
        "        offsets,\n"
        "        out,\n"
        "        num_tokens,\n"
        "        min(num_live, num_tokens),\n"
        "        starts.numel() - 1,\n"
        "        token_map.numel(),\n"
        "        pad_id,\n"
        "        skip0,\n"
        "        skip1,\n"
        "        skip2,\n"
        "        lookback.shape[1],\n"
        "        lookback.stride(0),\n"
        "        lookback.stride(1),\n"
        "        MAX_NGRAM=max_ngram,\n"
        "        HEADS=heads,\n"
        "        BLOCK_T=block,\n"
        "        BLOCK_H=triton.next_power_of_2(heads),\n"
        "        HAS_YTREE=_hy41_yt_n,\n"
        "        num_warps=4,\n"
        "    )",
    )

    # 2. VllmConfig + IndexPoolCache + Request + Outputs + AsyncOutput + Scheduler CopyDrafter hooks
    p_vcfg = vllm_root / "config" / "vllm.py"
    _patch_once(
        p_vcfg,
        "spark_hy41_copy_drafter_enabled",
        "    @property\n"
        "    def num_spec_tokens_for_verification(self) -> int:\n"
        '        """Draft positions reserved in the target model\'s state and CUDA graphs."""\n'
        "        speculative_config = self.speculative_config\n"
        "        if (\n"
        "            speculative_config is not None\n"
        "            and speculative_config.prefill_skip_draft_verification\n"
        "        ):\n"
        "            return 0\n"
        "        return self.num_speculative_tokens",
        "    @property\n"
        "    def num_spec_tokens_for_verification(self) -> int:\n"
        '        """Draft positions reserved in the target model\'s state and CUDA graphs."""\n'
        "        speculative_config = self.speculative_config\n"
        "        if (\n"
        "            speculative_config is not None\n"
        "            and speculative_config.prefill_skip_draft_verification\n"
        "        ):\n"
        "            return 0\n"
        "        if (\n"
        "            speculative_config is not None\n"
        "            and speculative_config.method == \"dfly\"\n"
        "            and speculative_config.enable_adaptive_verification\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.copy_hy41 import (\n"
        "                spark_hy41_copy_drafter_enabled,\n"
        "                spark_hy41_copy_max_drafts,\n"
        "            )\n"
        "            if spark_hy41_copy_drafter_enabled():\n"
        "                return max(self.num_speculative_tokens, spark_hy41_copy_max_drafts())\n"
        "        return self.num_speculative_tokens\n\n"
        "    @property\n"
        "    def max_decode_rows(self) -> int:\n"
        "        return max(\n"
        "            self.scheduler_config.max_num_seqs * (1 + self.num_speculative_tokens),\n"
        "            1 + self.num_spec_tokens_for_verification,\n"
        "        )",
    )
    _patch_once(
        p_vcfg,
        "max_tokens = min(max_tokens, self.max_decode_rows)",
        "        max_tokens = min(\n"
        "            max_requests * decode_query_len,\n"
        "            self.scheduler_config.max_num_batched_tokens,\n"
        "            self.compilation_config.max_decode_cudagraph_capture_tokens\n"
        "            or max_requests * decode_query_len,\n"
        "        )",
        "        max_tokens = min(\n"
        "            max_requests * decode_query_len,\n"
        "            self.scheduler_config.max_num_batched_tokens,\n"
        "            self.compilation_config.max_decode_cudagraph_capture_tokens\n"
        "            or max_requests * decode_query_len,\n"
        "        )\n"
        "        if (\n"
        "            self.speculative_config is not None\n"
        "            and self.speculative_config.method == \"dfly\"\n"
        "            and self.speculative_config.enable_adaptive_verification\n"
        "        ):\n"
        "            from vllm.models.hy_v4_flash.nvidia.copy_hy41 import (\n"
        "                spark_hy41_copy_drafter_enabled,\n"
        "            )\n"
        "            if spark_hy41_copy_drafter_enabled():\n"
        "                max_tokens = min(max_tokens, self.max_decode_rows)\n"
        "            if __import__(\"os\").environ.get(\"SPARK_HY41_FINE_DECODE_GRAPHS\", \"1\") == \"1\":\n"
        "                return validate_cudagraph_capture_grid(\n"
        "                    current_platform.get_varlen_decode_cudagraph_capture_grid(\n"
        "                        max_tokens, True\n"
        "                    ),\n"
        "                    max_tokens,\n"
        "                )",
    )
    _patch_once(
        p_vcfg,
        "_hy41_base_q_lens",
        "        else:\n"
        "            # The request counts each target query length rounds the shared sizes\n"
        "            # up to within the shared bound.\n"
        "            decode_sizes = sorted(\n"
        "                {\n"
        "                    min(cdiv(s, q), max_num_seqs)\n"
        "                    for s in shared_sizes\n"
        "                    for q in target_query_lens\n"
        "                    if cdiv(s, q) * q <= shared_max\n"
        "                }\n"
        "            )",
        "        else:\n"
        "            # The request counts each target query length rounds the shared sizes\n"
        "            # up to within the shared bound.\n"
        "            _hy41_base_q_lens = target_query_lens\n"
        "            if (\n"
        "                self.speculative_config is not None\n"
        "                and self.speculative_config.method == \"dfly\"\n"
        "                and self.speculative_config.enable_adaptive_verification\n"
        "                and self.num_spec_tokens_for_verification > self.num_speculative_tokens\n"
        "            ):\n"
        "                _hy41_base_q_lens = {1 + self.num_speculative_tokens: max_num_seqs}\n"
        "            decode_sizes = sorted(\n"
        "                {\n"
        "                    min(cdiv(s, q), max_num_seqs)\n"
        "                    for s in shared_sizes\n"
        "                    for q in _hy41_base_q_lens\n"
        "                    if cdiv(s, q) * q <= shared_max\n"
        "                }\n"
        "            )",
    )
    _patch_once(
        p_vcfg,
        "decode_max_tokens = min(decode_max_tokens, self.max_decode_rows)",
        "        decode_max_tokens = min(\n"
        "            max_num_tokens,\n"
        "            compilation_config.max_decode_cudagraph_capture_tokens or max_num_tokens,\n"
        "        )",
        "        decode_max_tokens = min(\n"
        "            max_num_tokens,\n"
        "            compilation_config.max_decode_cudagraph_capture_tokens or max_num_tokens,\n"
        "        )\n"
        "        if (\n"
        "            self.speculative_config is not None\n"
        "            and self.speculative_config.method == \"dfly\"\n"
        "            and self.speculative_config.enable_adaptive_verification\n"
        "            and self.num_spec_tokens_for_verification > self.num_speculative_tokens\n"
        "        ):\n"
        "            decode_max_tokens = min(decode_max_tokens, self.max_decode_rows)",
    )

    p_ipcache = vllm_root / "models" / "hy_v4_flash" / "common" / "indexpool_cache.py"
    _patch_once(
        p_ipcache,
        "vllm_config.num_spec_tokens_for_verification",
        "        ring = tail_ring_size(self.ratio, vllm_config.num_speculative_tokens)",
        "        ring = tail_ring_size(self.ratio, vllm_config.num_spec_tokens_for_verification)",
    )

    p_req = vllm_root / "v1" / "request.py"
    _patch_once(
        p_req,
        "self.copy_draft_alloc: int = 0",
        "        self.spec_token_ids: list[int] = []\n"
        "        self.num_computed_tokens = 0",
        "        self.spec_token_ids: list[int] = []\n"
        "        self.copy_draft_alloc: int = 0\n"
        "        self.num_computed_tokens = 0",
    )

    p_out = vllm_root / "v1" / "outputs.py"
    _patch_once(
        p_out,
        "copy_draft_alloc: list[int] | None = None",
        "    # Drafted tokens per request that went into the target forward pass, in\n"
        "    # req_ids order.\n"
        "    num_verified_tokens_per_req: list[int] | None = None",
        "    # Drafted tokens per request that went into the target forward pass, in\n"
        "    # req_ids order.\n"
        "    num_verified_tokens_per_req: list[int] | None = None\n"
        "    copy_draft_alloc: list[int] | None = None",
    )

    p_async = vllm_root / "v1" / "worker" / "gpu" / "async_utils.py"
    _patch_once(
        p_async,
        "self._copy_alloc_buf",
        "        self._has_fault: torch.Tensor | None = None\n"
        "        self._has_fault_gpu: torch.Tensor | None = None",
        "        self._copy_alloc_buf = None\n"
        "        self._copy_alloc_event: torch.cuda.Event | None = None\n"
        "        self._copy_alloc_num_reqs: int = 0\n"
        "        self._has_fault: torch.Tensor | None = None\n"
        "        self._has_fault_gpu: torch.Tensor | None = None",
    )
    _patch_once(
        p_async,
        "def attach_copy_draft_alloc(",
        "    def wait_for_stream(self, main_stream: torch.Stream) -> None:",
        "    def attach_copy_draft_alloc(\n"
        "        self,\n"
        "        buf,\n"
        "        copy_stream: torch.cuda.Stream,\n"
        "        main_stream: torch.cuda.Stream,\n"
        "        *,\n"
        "        num_reqs: int,\n"
        "        alloc_event: torch.cuda.Event,\n"
        "    ) -> None:\n"
        "        self._copy_alloc_buf = buf\n"
        "        self._copy_alloc_event = alloc_event\n"
        "        self._copy_alloc_num_reqs = int(num_reqs)\n"
        "        with stream(copy_stream, main_stream):\n"
        "            copy_stream.wait_stream(main_stream)\n"
        "            buf.copy_to_cpu()\n"
        "            alloc_event.record(copy_stream)\n\n"
        "    def wait_for_stream(self, main_stream: torch.Stream) -> None:",
    )
    _patch_once(
        p_async,
        "self.model_runner_output.copy_draft_alloc =",
        "        if self.num_drafted_tokens_per_req_np is not None:\n"
        "            assert self.num_verified_tokens_per_req_np is not None\n"
        "            num_drafted = self.num_drafted_tokens_per_req_np.tolist()\n"
        "            num_verified = self.num_verified_tokens_per_req_np.tolist()\n"
        "            self.model_runner_output.num_drafted_tokens_per_req = num_drafted\n"
        "            self.model_runner_output.num_verified_tokens_per_req = num_verified",
        "        if self.num_drafted_tokens_per_req_np is not None:\n"
        "            assert self.num_verified_tokens_per_req_np is not None\n"
        "            num_drafted = self.num_drafted_tokens_per_req_np.tolist()\n"
        "            num_verified = self.num_verified_tokens_per_req_np.tolist()\n"
        "            self.model_runner_output.num_drafted_tokens_per_req = num_drafted\n"
        "            self.model_runner_output.num_verified_tokens_per_req = num_verified\n"
        "        if self._copy_alloc_buf is not None and self._copy_alloc_event is not None:\n"
        "            self._copy_alloc_event.synchronize()\n"
        "            self.model_runner_output.copy_draft_alloc = (\n"
        "                self._copy_alloc_buf.np[: self._copy_alloc_num_reqs].tolist()\n"
        "            )",
    )

    p_sched = vllm_root / "v1" / "core" / "sched" / "scheduler.py"
    _patch_once(
        p_sched,
        "self.hy41_copy_drafts",
        "        speculative_config = vllm_config.speculative_config\n"
        "        self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens\n"
        "        self.num_lookahead_tokens = vllm_config.num_lookahead_tokens",
        "        speculative_config = vllm_config.speculative_config\n"
        "        self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens\n"
        "        self.num_lookahead_tokens = vllm_config.num_lookahead_tokens\n"
        "        self.max_decode_rows = vllm_config.max_decode_rows\n"
        "        self.num_spec_tokens_for_stats = max(\n"
        "            self.num_spec_tokens, vllm_config.num_spec_tokens_for_verification\n"
        "        )\n"
        "        self.hy41_copy_drafts = bool(\n"
        "            speculative_config is not None\n"
        "            and speculative_config.method == \"dfly\"\n"
        "            and speculative_config.enable_adaptive_verification\n"
        "            and vllm_config.num_spec_tokens_for_verification > self.num_spec_tokens\n"
        "        )",
    )
    _patch_once(
        p_sched,
        "def _widen_copy_placeholders(",
        "    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:",
        "    def _widen_copy_placeholders(self, request: Request, rows_left: int) -> int:\n"
        "        if (\n"
        "            rows_left <= 0\n"
        "            or request.copy_draft_alloc <= self.num_spec_tokens\n"
        "            or request.is_prefill_chunk\n"
        "            or request.use_structured_output\n"
        "        ):\n"
        "            return 0\n"
        "        placeholders = request.spec_token_ids\n"
        "        if (\n"
        "            len(placeholders) < self.num_spec_tokens\n"
        "            or placeholders[0] != -1\n"
        "            or placeholders[-1] != -1\n"
        "        ):\n"
        "            return 0\n"
        "        max_rem_model = (\n"
        "            self.max_model_len\n"
        "            - request.num_computed_tokens\n"
        "            - self.num_sampled_tokens_per_step\n"
        "        )\n"
        "        max_rem_out = (\n"
        "            request.max_tokens\n"
        "            - request.num_output_tokens\n"
        "            - max(1, request.num_output_placeholder_steps)\n"
        "        )\n"
        "        alloc = min(request.copy_draft_alloc, max(0, min(max_rem_model, max_rem_out)))\n"
        "        rows = max(0, min(alloc - len(placeholders), rows_left))\n"
        "        if rows > 0:\n"
        "            request.spec_token_ids = [-1] * (len(placeholders) + rows)\n"
        "        return rows\n\n"
        "    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:",
    )
    _patch_once(
        p_sched,
        "copy_rows_left =",
        "        # First, schedule the RUNNING requests.\n"
        "        req_index = 0\n"
        "        while req_index < len(self.running) and token_budget > 0:",
        "        copy_rows_left = (\n"
        "            max(0, self.max_decode_rows - len(self.running) * (1 + self.num_spec_tokens))\n"
        "            if self.hy41_copy_drafts and not any(r.is_prefill_chunk for r in self.running)\n"
        "            else 0\n"
        "        )\n"
        "        # First, schedule the RUNNING requests.\n"
        "        req_index = 0\n"
        "        while req_index < len(self.running) and token_budget > 0:",
    )
    _patch_once(
        p_sched,
        "copy_rows_left -= self._widen_copy_placeholders(request, copy_rows_left)",
        "            num_new_tokens = (\n"
        "                request.num_tokens_with_spec\n"
        "                + request.num_output_placeholders\n"
        "                - request.num_computed_tokens\n"
        "            )",
        "            if copy_rows_left > 0:\n"
        "                copy_rows_left -= self._widen_copy_placeholders(request, copy_rows_left)\n"
        "            num_new_tokens = (\n"
        "                request.num_tokens_with_spec\n"
        "                + request.num_output_placeholders\n"
        "                - request.num_computed_tokens\n"
        "            )",
    )
    _patch_once(
        p_sched,
        "request.copy_draft_alloc = 0  # preempt",
        "        request.num_computed_tokens = 0\n"
        "        if request.spec_token_ids:\n"
        "            request.spec_token_ids = []",
        "        request.num_computed_tokens = 0\n"
        "        request.copy_draft_alloc = 0  # preempt\n"
        "        if request.spec_token_ids:\n"
        "            request.spec_token_ids = []",
    )
    _patch_once(
        p_sched,
        "request.copy_draft_alloc = 0  # stopped",
        "        request.num_computed_tokens = safe_frontier\n"
        "        request.spec_token_ids = []",
        "        request.num_computed_tokens = safe_frontier\n"
        "        request.copy_draft_alloc = 0  # stopped\n"
        "        request.spec_token_ids = []",
    )
    _patch_once(
        p_sched,
        "model_runner_output.copy_draft_alloc is not None",
        "            req_index = req_indices[req_id]\n"
        "            generated_token_ids = (\n"
        "                sampled_token_ids[req_index] if sampled_token_ids else []\n"
        "            )",
        "            req_index = req_indices[req_id]\n"
        "            if (\n"
        "                not output_is_stale\n"
        "                and model_runner_output.copy_draft_alloc is not None\n"
        "                and req_index < len(model_runner_output.copy_draft_alloc)\n"
        "            ):\n"
        "                request.copy_draft_alloc = model_runner_output.copy_draft_alloc[req_index]\n"
        "            generated_token_ids = (\n"
        "                sampled_token_ids[req_index] if sampled_token_ids else []\n"
        "            )",
    )
    _patch_once(
        p_sched,
        "SpecDecodingStats.new(self.num_spec_tokens_for_stats)",
        "        if spec_decoding_stats is None:\n"
        "            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)",
        "        if spec_decoding_stats is None:\n"
        "            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens_for_stats)",
    )

    p_smetrics = vllm_root / "v1" / "metrics" / "spec_decode.py"
    _patch_once(
        p_smetrics,
        "min(num_draft_tokens, self.num_spec_tokens)",
        "        for i in range(num_verified_tokens):\n"
        "            self.num_verified_tokens_per_pos[i] += 1\n"
        "        assert num_accepted_tokens <= self.num_spec_tokens\n"
        "        for i in range(num_accepted_tokens):\n"
        "            self.num_accepted_tokens_per_pos[i] += 1\n"
        "        for i in range(num_draft_tokens):\n"
        "            self.num_draft_tokens_per_pos[i] += 1",
        "        for i in range(min(num_verified_tokens, self.num_spec_tokens)):\n"
        "            self.num_verified_tokens_per_pos[i] += 1\n"
        "        for i in range(min(num_accepted_tokens, self.num_spec_tokens)):\n"
        "            self.num_accepted_tokens_per_pos[i] += 1\n"
        "        for i in range(min(num_draft_tokens, self.num_spec_tokens)):\n"
        "            self.num_draft_tokens_per_pos[i] += 1",
    )
    _patch_once(
        p_smetrics,
        "spark_hy41_copy_max_drafts",
        "        if not is_diffusion:\n"
        "            assert speculative_config is not None\n"
        "            num_spec_tokens = speculative_config.num_speculative_tokens",
        "        if not is_diffusion:\n"
        "            assert speculative_config is not None\n"
        "            num_spec_tokens = speculative_config.num_speculative_tokens\n"
        "            if (\n"
        "                speculative_config.method == \"dfly\"\n"
        "                and speculative_config.enable_adaptive_verification\n"
        "            ):\n"
        "                from vllm.models.hy_v4_flash.nvidia.copy_hy41 import (\n"
        "                    spark_hy41_copy_drafter_enabled,\n"
        "                    spark_hy41_copy_max_drafts,\n"
        "                )\n"
        "                if spark_hy41_copy_drafter_enabled():\n"
        "                    num_spec_tokens = max(\n"
        "                        num_spec_tokens, spark_hy41_copy_max_drafts()\n"
        "                    )",
    )

    # 3. GPUModelRunner hooks for Hy41YTreeManager + TP-local greedy verify + Hy41CopyDrafter
    p_mr = vllm_root / "v1" / "worker" / "gpu" / "model_runner.py"
    _patch_once(
        p_mr,
        "compact_hy41_prefill_weights(self.model)",
        "            log_layer_backends(self.model, self.vllm_config.model_config)",
        "            log_layer_backends(self.model, self.vllm_config.model_config)\n"
        "            from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "                compact_hy41_prefill_weights,\n"
        "                maybe_quantize_indexer_onload_fp8,\n"
        "                maybe_quantize_target_lm_head_fp8,\n"
        "                prepare_hy41_sp_prefill_replicas,\n"
        "            )\n"
        "            maybe_quantize_target_lm_head_fp8(self.model)\n"
        "            maybe_quantize_indexer_onload_fp8(self.model, self.vllm_config)\n"
        "            prepare_hy41_sp_prefill_replicas(self.model)\n"
        "            compact_hy41_prefill_weights(self.model)\n"
        "            _spec_m = getattr(getattr(self, 'speculator', None), 'draft_model', None) or getattr(getattr(self, 'speculator', None), 'model', None)\n"
        "            if isinstance(_spec_m, torch.nn.Module):\n"
        "                compact_hy41_prefill_weights(_spec_m)",
    )
    _patch_once(
        p_mr,
        "compact_hy41_prefill_weights(self.speculator.model)",
        "                    self.speculator.free_unused_weights(self.model)",
        "                    self.speculator.free_unused_weights(self.model)\n"
        "                    if isinstance(getattr(self.speculator, 'model', None), torch.nn.Module):\n"
        "                        compact_hy41_prefill_weights(self.speculator.model)",
    )
    _patch_once(
        p_mr,
        "self.num_draft_steps = vllm_config.num_speculative_tokens",
        "        self.num_speculative_steps = vllm_config.num_speculative_tokens",
        "        self.num_draft_steps = vllm_config.num_speculative_tokens\n"
        "        self.num_speculative_steps = vllm_config.num_spec_tokens_for_verification\n"
        "        self.hy41_copy_drafter = None\n"
        "        self.hy41_ytree = None",
    )
    _patch_once(
        p_mr,
        "dummy_scheduler_output.num_spec_tokens_to_schedule = self.num_draft_steps",
        "        dummy_scheduler_output.num_spec_tokens_to_schedule = self.num_speculative_steps",
        "        dummy_scheduler_output.num_spec_tokens_to_schedule = self.num_draft_steps",
    )
    _patch_once(
        p_mr,
        "# Pre-warm HAS_YTREE=True (<=8) and HAS_YTREE=False (>8) Triton kernels before timing",
        "        with self.step_timing.collect() as timings:\n"
        "            for batch in self.adaptive_verification.batches_to_profile(\n"
        "                self.cudagraph_manager.captured_token_counts()\n"
        "            ):",
        "        # Pre-warm HAS_YTREE=True (<=8) and HAS_YTREE=False (>8) Triton kernels before timing\n"
        "        for _warm_n in (8, 32, 64):\n"
        "            if _warm_n <= self.max_num_tokens:\n"
        "                self._dummy_run(num_tokens=_warm_n, skip_eplb=True)\n"
        "        torch.accelerator.synchronize()\n"
        "        with self.step_timing.collect() as timings:\n"
        "            for batch in self.adaptive_verification.batches_to_profile(\n"
        "                self.cudagraph_manager.captured_token_counts()\n"
        "            ):",
    )
    _patch_once(
        p_mr,
        "self.hy41_ytree = Hy41YTreeManager(",
        "            self.structured_outputs_worker = StructuredOutputsWorker(\n"
        "                vocab_size=self.vocab_size, mask_stride=self.decode_query_len\n"
        "            )",
        "            self.structured_outputs_worker = StructuredOutputsWorker(\n"
        "                vocab_size=self.vocab_size, mask_stride=self.decode_query_len\n"
        "            )\n"
        "            if self.rejection_sampler is not None:\n"
        "                self.rejection_sampler.num_speculative_steps = self.num_speculative_steps\n"
        "            if (\n"
        "                self.speculator is not None\n"
        "                and self.speculative_config is not None\n"
        "                and self.speculative_config.method == \"dfly\"\n"
        "            ):\n"
        "                from vllm.models.hy_v4_flash.nvidia.copy_hy41 import (\n"
        "                    Hy41CopyDrafter,\n"
        "                    spark_hy41_copy_drafter_enabled,\n"
        "                )\n"
        "                from vllm.models.hy_v4_flash.nvidia.sm121_ops import has_sm121_op\n"
        "                from vllm.models.hy_v4_flash.nvidia.ytree_hy41 import Hy41YTreeManager\n"
        "                if (\n"
        "                    self.speculative_config.enable_adaptive_verification\n"
        "                    and self.num_speculative_steps > self.num_draft_steps\n"
        "                    and spark_hy41_copy_drafter_enabled()\n"
        "                    and has_sm121_op(\"copy_match_hy41\")\n"
        "                    and has_sm121_op(\"copy_alloc_hy41\")\n"
        "                    and has_sm121_op(\"copy_apply_hy41\")\n"
        "                ):\n"
        "                    self.hy41_copy_drafter = Hy41CopyDrafter(\n"
        "                        self.req_states,\n"
        "                        self.num_draft_steps,\n"
        "                        self.device,\n"
        "                    )\n"
        "                    logger.info(\n"
        "                        \"HY41 CopyDrafter hybrid enabled (min_match=%d, max_drafts=%d, initial=%d).\",\n"
        "                        self.hy41_copy_drafter.min_match,\n"
        "                        self.hy41_copy_drafter.lookahead,\n"
        "                        self.hy41_copy_drafter.initial,\n"
        "                    )\n"
        "                _lm = (\n"
        "                    self.model.get_language_model()\n"
        "                    if hasattr(self.model, \"get_language_model\")\n"
        "                    else self.model\n"
        "                )\n"
        "                _t_head = getattr(_lm, \"lm_head\", None)\n"
        "                _t_si = getattr(_t_head, \"shard_indices\", None)\n"
        "                _t_tp = int(getattr(_t_head, \"tp_size\", 1))\n"
        "                _can_t_local = (\n"
        "                    _t_si is not None\n"
        "                    and _t_si.num_added_elements == 0\n"
        "                    and _t_si.num_org_vocab_padding == 0\n"
        "                    and getattr(_lm.logits_processor, \"soft_cap\", None) is None\n"
        "                )\n"
        "                _v_start = int(_t_si.org_vocab_start_index) if _can_t_local else 0\n"
        "                _v_valid = int(_t_si.num_org_elements) if _can_t_local else 0\n"
        "                self.hy41_ytree = Hy41YTreeManager(\n"
        "                    max_num_reqs=self.max_num_reqs,\n"
        "                    max_num_tokens=self.max_num_tokens,\n"
        "                    num_draft_steps=self.num_draft_steps,\n"
        "                    max_verify_steps=self.num_speculative_steps,\n"
        "                    vocab_start=_v_start,\n"
        "                    valid_vocab=_v_valid,\n"
        "                    tp_size=_t_tp,\n"
        "                    device=self.device,\n"
        "                )\n"
        "                self.hy41_ytree.warmup_stochastic_kernels()\n"
        "                _qm = getattr(self.speculator, \"query_model\", None)\n"
        "                if _qm is not None:\n"
        "                    _nc_gpu = self.req_states.num_computed_tokens.gpu\n"
        "                    if _nc_gpu.dtype in (torch.int32, torch.int64):\n"
        "                        _qm._hy41_num_computed_gpu = _nc_gpu\n"
        "                logger.info(\n"
        "                    \"HY41 1-Split Dynamic Y-Tree & TP-local target greedy verify initialized \"\n"
        "                    \"(vocab shard [%d, %d), tp=%d, max_verify_steps=%d).\",\n"
        "                    _v_start,\n"
        "                    _v_start + _v_valid,\n"
        "                    _t_tp,\n"
        "                    self.num_speculative_steps,\n"
        "                )",
    )
    _patch_once(
        p_mr,
        "self.hy41_ytree.add_request(req_index, new_req_data.sampling_params)",
        "            if self.adaptive_verification is not None:\n"
        "                self.adaptive_verification.add_request(req_index)\n"
        "            if self.speculator is not None:\n"
        "                self.speculator.add_request(req_index, new_req_data)",
        "            if self.adaptive_verification is not None:\n"
        "                self.adaptive_verification.add_request(req_index)\n"
        "                _av_t_arr = getattr(self.adaptive_verification, '_hy41_req_temp_np', None)\n"
        "                if _av_t_arr is None:\n"
        "                    _av_t_arr = np.zeros(self.max_num_reqs, dtype=np.float32)\n"
        "                    self.adaptive_verification._hy41_req_temp_np = _av_t_arr\n"
        "                _sp_t = getattr(new_req_data.sampling_params, 'temperature', 0.0)\n"
        "                _av_t_arr[req_index] = float(_sp_t if _sp_t is not None else 0.0)\n"
        "            if self.speculator is not None:\n"
        "                self.speculator.add_request(req_index, new_req_data)\n"
        "                _spd_req = getattr(self.speculator, \"sparse_prob_draft\", None)\n"
        "                if _spd_req is not None:\n"
        "                    _spd_req.add_request(req_index)\n"
        "            if self.hy41_copy_drafter is not None:\n"
        "                self.hy41_copy_drafter.add_request(req_index)\n"
        "            if self.hy41_ytree is not None:\n"
        "                self.hy41_ytree.add_request(req_index, new_req_data.sampling_params)",
    )
    _patch_once(
        p_mr,
        "self.hy41_ytree.apply_staged_writes()",
        "        if scheduler_output.scheduled_new_reqs:\n"
        "            self.req_states.apply_staged_writes()\n"
        "            self.model_state.apply_staged_writes()\n"
        "            if self.sampler is not None:\n"
        "                self.sampler.apply_staged_writes()",
        "        if scheduler_output.scheduled_new_reqs:\n"
        "            self.req_states.apply_staged_writes()\n"
        "            self.model_state.apply_staged_writes()\n"
        "            if self.sampler is not None:\n"
        "                self.sampler.apply_staged_writes()\n"
        "            if self.hy41_copy_drafter is not None:\n"
        "                self.hy41_copy_drafter.apply_staged_writes()\n"
        "            if self.hy41_ytree is not None:\n"
        "                self.hy41_ytree.apply_staged_writes()\n"
        "            _spd_st = getattr(self.speculator, \"sparse_prob_draft\", None) if self.speculator is not None else None\n"
        "            if _spd_st is not None:\n"
        "                _spd_st.apply_staged_writes()",
    )
    _patch_once(
        p_mr,
        "self.hy41_ytree.prepare_batch(",
        "            attn_metadata = self.model_state.prepare_attn(\n"
        "                input_batch,\n"
        "                batch_desc.cg_mode,\n"
        "                block_tables,\n"
        "                slot_mappings,\n"
        "                attn_groups,\n"
        "                self.kv_cache_config,\n"
        "                # FULL replay reads capture-time metadata buffers. Re-stage them\n"
        "                # from the zeroed dummy block tables instead of retaining state\n"
        "                # indices from the previous real batch.\n"
        "                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,\n"
        "            )\n\n"
        "        input_ids = input_batch.input_ids",
        "            attn_metadata = self.model_state.prepare_attn(\n"
        "                input_batch,\n"
        "                batch_desc.cg_mode,\n"
        "                block_tables,\n"
        "                slot_mappings,\n"
        "                attn_groups,\n"
        "                self.kv_cache_config,\n"
        "                # FULL replay reads capture-time metadata buffers. Re-stage them\n"
        "                # from the zeroed dummy block tables instead of retaining state\n"
        "                # indices from the previous real batch.\n"
        "                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,\n"
        "            )\n\n"
        "        if self.hy41_ytree is not None:\n"
        "            _yt_can_verify = (\n"
        "                self.batch_sharder is None\n"
        "                and self.draft_early_exit is None\n"
        "                and self.vllm_config.watermark_config is None\n"
        "                and self.speculator is not None\n"
        "                and self.speculator.draft_logits is None\n"
        "                and not getattr(self.sampler, 'return_sampling_mask', False)\n"
        "                and not getattr(self.sampler, 'use_fp64_gumbel', False)\n"
        "                and len(getattr(self.sampler, 'logits_processors', ())) <= 3\n"
        "                and getattr(self.sampler, 'trace_replay_state', None) is None\n"
        "            )\n"
        "            self.hy41_ytree.prepare_batch(\n"
        "                input_batch,\n"
        "                self.req_states.prefill_len.gpu,\n"
        "                dummy_run=dummy_run or (not _yt_can_verify),\n"
        "            )\n"
        "        from vllm.models.hy_v4_flash.nvidia.sm121_ops import (\n"
        "            arm_sp_final_gather_plan,\n"
        "        )\n"
        "        arm_sp_final_gather_plan(\n"
        "            input_batch,\n"
        "            self.model_state,\n"
        "            prompt_logprob_worker=getattr(self, \"prompt_logprobs_worker\", None),\n"
        "            is_pooling_model=bool(getattr(self, \"is_pooling_model\", False)),\n"
        "            has_aux_output=getattr(self, \"aux_output_connector\", None) is not None,\n"
        "            has_pcp=getattr(self, \"pcp_manager\", None) is not None,\n"
        "            sampler=getattr(self, \"sampler\", None),\n"
        "            dummy_run=dummy_run,\n"
        "        )\n\n"
        "        input_ids = input_batch.input_ids",
    )
    _patch_once(
        p_mr,
        "verify_greedy_tp_local",
        "        else:\n"
        "            sample_hidden_states = self.model_state.select_sample_hidden_states(\n"
        "                hidden_states, input_batch\n"
        "            )\n"
        "            logits = self.model_state.compute_sample_logits(sample_hidden_states)",
        "        else:\n"
        "            sample_hidden_states = self.model_state.select_sample_hidden_states(\n"
        "                hidden_states, input_batch\n"
        "            )\n"
        "            if (\n"
        "                self.hy41_ytree is not None\n"
        "                and input_batch.num_reqs > 0\n"
        "                and input_batch.num_draft_tokens > 0\n"
        "                and self.rejection_sampler is not None\n"
        "                and self.speculator is not None\n"
        "                and self.speculator.draft_logits is None\n"
        "                and self.draft_early_exit is None\n"
        "                and hasattr(self.model, \"compute_logits_local_hy41\")\n"
        "            ):\n"
        "                from vllm.models.hy_v4_flash.nvidia.sm121_ops import has_sm121_op\n"
        "                assert self.sampler is not None\n"
        "                if (\n"
        "                    has_sm121_op(\"local_argmax_bf16\")\n"
        "                    and len(getattr(self.sampler, \"logits_processors\", ())) <= 3\n"
        "                    and self.hy41_ytree.can_tp_local_greedy(\n"
        "                    input_batch.idx_mapping_np,\n"
        "                    grammar_output=grammar_output,\n"
        "                    masked_token_ids=self.masked_token_ids,\n"
        "                    has_watermark=self.vllm_config.watermark_config is not None,\n"
        "                    compute_nans=bool(self.sampler.compute_nans),\n"
        "                    return_sampling_mask=bool(self.sampler.return_sampling_mask),\n"
        "                    has_trace_replay=self.sampler.trace_replay_state is not None,\n"
        "                )):\n"
        "                    local_logits = self.model.compute_logits_local_hy41(sample_hidden_states)\n"
        "                    if local_logits is not None:\n"
        "                        from vllm.v1.worker.gpu.input_batch import (\n"
        "                            get_num_sampled_and_rejected,\n"
        "                        )\n"
        "                        sampled, num_sampled = self.hy41_ytree.verify_greedy_tp_local(\n"
        "                            local_logits,\n"
        "                            input_batch,\n"
        "                            self.req_states.prefill_len.gpu,\n"
        "                        )\n"
        "                        num_sampled, num_rejected = get_num_sampled_and_rejected(\n"
        "                            num_sampled,\n"
        "                            input_batch.seq_lens,\n"
        "                            input_batch.cu_num_logits,\n"
        "                            input_batch.idx_mapping,\n"
        "                            self.req_states.prefill_len.gpu,\n"
        "                        )\n"
        "                        sampler_output = SamplerOutput(\n"
        "                            sampled_token_ids=sampled,\n"
        "                            logprobs_tensors=None,\n"
        "                            num_nans=None,\n"
        "                            num_sampled=num_sampled,\n"
        "                            num_rejected=num_rejected,\n"
        "                            sampling_mask_tensors=None,\n"
        "                        )\n"
        "                        return sampler_output, num_sampled, num_rejected\n"
        "                if (\n"
        "                    not getattr(self.sampler, \"use_fp64_gumbel\", False)\n"
        "                    and len(getattr(self.sampler, \"logits_processors\", ())) <= 3\n"
        "                    and self.hy41_ytree.can_tp_local_stochastic(\n"
        "                    input_batch.idx_mapping_np,\n"
        "                    grammar_output=grammar_output,\n"
        "                    masked_token_ids=self.masked_token_ids,\n"
        "                    has_watermark=self.vllm_config.watermark_config is not None,\n"
        "                    compute_nans=bool(self.sampler.compute_nans),\n"
        "                    return_sampling_mask=bool(self.sampler.return_sampling_mask),\n"
        "                    has_trace_replay=self.sampler.trace_replay_state is not None,\n"
        "                )):\n"
        "                    local_logits = self.model.compute_logits_local_hy41(sample_hidden_states)\n"
        "                    if local_logits is not None:\n"
        "                        from vllm.v1.worker.gpu.input_batch import (\n"
        "                            get_num_sampled_and_rejected,\n"
        "                        )\n"
        "                        sampled, num_sampled = self.hy41_ytree.verify_stochastic_tp_local(\n"
        "                            local_logits,\n"
        "                            input_batch,\n"
        "                            self.req_states.prefill_len.gpu,\n"
        "                            self.sampler.sampling_states.seeds.gpu,\n"
        "                            self.sampler.sampling_states.temperature.gpu,\n"
        "                        )\n"
        "                        num_sampled, num_rejected = get_num_sampled_and_rejected(\n"
        "                            num_sampled,\n"
        "                            input_batch.seq_lens,\n"
        "                            input_batch.cu_num_logits,\n"
        "                            input_batch.idx_mapping,\n"
        "                            self.req_states.prefill_len.gpu,\n"
        "                        )\n"
        "                        sampler_output = SamplerOutput(\n"
        "                            sampled_token_ids=sampled,\n"
        "                            logprobs_tensors=None,\n"
        "                            num_nans=None,\n"
        "                            num_sampled=num_sampled,\n"
        "                            num_rejected=num_rejected,\n"
        "                            sampling_mask_tensors=None,\n"
        "                        )\n"
        "                        return sampler_output, num_sampled, num_rejected\n"
        "            logits = self.model_state.compute_sample_logits(sample_hidden_states)",
    )
    _patch_once(
        p_mr,
        "verify_stochastic_ytree",
        "        else:\n"
        "            # Rejection sampling for spec decoding.\n"
        "            assert self.rejection_sampler is not None\n"
        "            assert self.speculator is not None\n"
        "            sampler_output = self.rejection_sampler(",
        "        elif (\n"
        "            self.hy41_ytree is not None\n"
        "            and self.hy41_ytree.active_step\n"
        "            and 1 <= input_batch.num_reqs <= self.hy41_ytree.max_ytree_reqs\n"
        "            and self.speculator is not None\n"
        "            and self.speculator.draft_logits is None\n"
        "            and self.draft_early_exit is None\n"
        "            and self.vllm_config.watermark_config is None\n"
        "        ):\n"
        "            assert self.rejection_sampler is not None\n"
        "            assert self.sampler is not None\n"
        "            from vllm.config.model import PROCESSED_LOGPROBS_MODES\n"
        "            from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected\n"
        "            from vllm.v1.worker.gpu.metrics.logits import get_num_nans\n"
        "            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (\n"
        "                gather_draft_sampled,\n"
        "            )\n"
        "            num_nans = get_num_nans(logits) if self.sampler.compute_nans else None\n"
        "            draft_sampled, pos = gather_draft_sampled(\n"
        "                input_batch.input_ids,\n"
        "                input_batch.positions,\n"
        "                input_batch.logits_indices,\n"
        "                input_batch.expanded_idx_mapping,\n"
        "                input_batch.expanded_local_pos,\n"
        "                self.req_states.prefill_len.gpu,\n"
        "                None,\n"
        "            )\n"
        "            processed_logits = self.sampler.apply_sampling_params(\n"
        "                logits,\n"
        "                input_batch.expanded_idx_mapping,\n"
        "                input_batch.idx_mapping,\n"
        "                input_batch.idx_mapping_np,\n"
        "                pos,\n"
        "                draft_sampled,\n"
        "                input_batch.expanded_local_pos,\n"
        "                input_batch.seq_lens_cpu_upper_bound.numpy(),\n"
        "            )\n"
        "            already_scaled = bool(\n"
        "                np.any(self.sampler.needs_logits_processing[input_batch.idx_mapping_np])\n"
        "            )\n"
        "            sampled, num_sampled = self.hy41_ytree.verify_stochastic_ytree(\n"
        "                processed_logits,\n"
        "                input_batch,\n"
        "                self.sampler.sampling_states.seeds.gpu,\n"
        "                self.sampler.sampling_states.temperature.gpu,\n"
        "                apply_temperature=not already_scaled,\n"
        "                prefill_len_gpu=self.req_states.prefill_len.gpu,\n"
        "            )\n"
        "            logprobs_dims = self.sampler.get_logprobs_dims(input_batch.idx_mapping_np)\n"
        "            logprobs_tensors = self.rejection_sampler._get_logprobs_tensors(\n"
        "                sampled,\n"
        "                num_sampled,\n"
        "                processed_logits\n"
        "                if self.sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES\n"
        "                else logits,\n"
        "                input_batch.cu_num_logits,\n"
        "                input_batch.cu_num_logits_np,\n"
        "                input_batch.expanded_idx_mapping,\n"
        "                logprobs_dims,\n"
        "            )\n"
        "            num_sampled, num_rejected = get_num_sampled_and_rejected(\n"
        "                num_sampled,\n"
        "                input_batch.seq_lens,\n"
        "                input_batch.cu_num_logits,\n"
        "                input_batch.idx_mapping,\n"
        "                self.req_states.prefill_len.gpu,\n"
        "            )\n"
        "            sampler_output = SamplerOutput(\n"
        "                sampled_token_ids=sampled,\n"
        "                logprobs_tensors=logprobs_tensors,\n"
        "                num_nans=num_nans,\n"
        "                num_sampled=num_sampled,\n"
        "                num_rejected=num_rejected,\n"
        "                sampling_mask_tensors=None,\n"
        "            )\n"
        "        else:\n"
        "            # Rejection sampling for spec decoding.\n"
        "            assert self.rejection_sampler is not None\n"
        "            assert self.speculator is not None\n"
        "            sampler_output = self.rejection_sampler(",
    )
    _patch_once(
        p_mr,
        "self.hy41_ytree.compact_post_verify(",
        "        sampler_output, num_sampled, num_rejected = self.sample(\n"
        "            hidden_states, input_batch, grammar_output\n"
        "        )",
        "        sampler_output, num_sampled, num_rejected = self.sample(\n"
        "            hidden_states, input_batch, grammar_output\n"
        "        )\n"
        "        if self.hy41_ytree is not None:\n"
        "            self.hy41_ytree.compact_post_verify(\n"
        "                self.model,\n"
        "                self.speculator,\n"
        "                input_batch,\n"
        "                attn_metadata,\n"
        "                slot_mappings_by_layer,\n"
        "                draft_hidden_states,\n"
        "            )",
    )
    _patch_once(
        p_mr,
        "self.hy41_copy_drafter.prepare_alloc(",
        "        self.postprocess_sampled(\n"
        "            input_batch.idx_mapping,\n"
        "            sampler_output.sampled_token_ids,\n"
        "            num_sampled,\n"
        "            num_rejected,\n"
        "            input_batch.query_start_loc,\n"
        "        )\n\n"
        "        if self.speculator is not None:\n"
        "            assert self.sampler is not None\n"
        "            if isinstance(self.speculator, DraftModelSpeculator):\n"
        "                self.speculator.prepare_propose(\n"
        "                    input_batch, num_sampled, num_rejected, self.sampler\n"
        "                )\n"
        "            spec_hidden_states = get_drafter_hidden_states(\n"
        "                self.model, draft_hidden_states\n"
        "            )\n"
        "            with self.draft_context():\n"
        "                draft_tokens = self.speculator.propose(\n"
        "                    input_batch,\n"
        "                    attn_metadata,\n"
        "                    slot_mappings_by_layer,\n"
        "                    spec_hidden_states,\n"
        "                    aux_hidden_states,\n"
        "                    num_sampled,\n"
        "                    num_rejected,\n"
        "                    self.req_states.last_sampled_tokens,\n"
        "                    self.req_states.next_prefill_tokens,\n"
        "                    self.sampler.sampling_states.draft_temperature.gpu,\n"
        "                    self.sampler.sampling_states.seeds.gpu,\n"
        "                    num_speculative_tokens=num_spec_tokens,\n"
        "                    dp_sync_state=dp_sync_state,\n"
        "                    mm_inputs=mm_inputs,\n"
        "                )\n"
        "            if self.pcp_manager is not None:\n"
        "                self.pcp_manager.sync_drafts(\n"
        "                    draft_tokens, input_batch.idx_mapping, self.speculator.draft_logits\n"
        "                )\n"
        "            if num_spec_tokens < self.num_speculative_steps:\n"
        "                draft_tokens[:, num_spec_tokens:] = -1\n"
        "            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n"
        "            if self.draft_early_exit is not None:\n"
        "                self.draft_early_exit.record_num_drafted(\n"
        "                    input_batch.idx_mapping, num_spec_tokens\n"
        "                )\n"
        "            if self.adaptive_verification is not None:\n"
        "                self.adaptive_verification.record_confidences(\n"
        "                    self.speculator.draft_token_confidence_probs, input_batch\n"
        "                )",
        "        self.postprocess_sampled(\n"
        "            input_batch.idx_mapping,\n"
        "            sampler_output.sampled_token_ids,\n"
        "            num_sampled,\n"
        "            num_rejected,\n"
        "            input_batch.query_start_loc,\n"
        "        )\n"
        "        if self.hy41_copy_drafter is not None and num_spec_tokens > 0:\n"
        "            self.hy41_copy_drafter.prepare_alloc(\n"
        "                input_batch.idx_mapping,\n"
        "                num_sampled,\n"
        "                num_verified_tokens_per_req,\n"
        "                scheduled_drafts_np=input_batch.num_draft_tokens_per_req,\n"
        "                allow_skip_dfly=not input_batch.has_prefill,\n"
        "            )\n"
        "            self.hy41_copy_drafter.attach_async_output(\n"
        "                async_output,\n"
        "                input_batch.num_reqs,\n"
        "                self.output_copy_stream,\n"
        "                self.main_stream,\n"
        "            )\n\n"
        "        if self.speculator is not None:\n"
        "            assert self.sampler is not None\n"
        "            if num_spec_tokens <= 0:\n"
        "                self.req_states.draft_tokens[input_batch.idx_mapping] = -1\n"
        "                from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (\n"
        "                    get_active_sparse_prob_draft_state as _hy41_get_spd,\n"
        "                )\n"
        "                _spd_cur = _hy41_get_spd()\n"
        "                if _spd_cur is not None:\n"
        "                    _spd_cur.clear_batch_slots(\n"
        "                        input_batch.idx_mapping, input_batch.idx_mapping_np\n"
        "                    )\n"
        "                if self.hy41_ytree is not None:\n"
        "                    self.hy41_ytree.clear_batch_trees(\n"
        "                        input_batch.idx_mapping, input_batch.idx_mapping_np\n"
        "                    )\n"
        "            else:\n"
        "                skip_dfly = (\n"
        "                    self.hy41_copy_drafter is not None\n"
        "                    and self.hy41_copy_drafter.should_skip_dfly()\n"
        "                )\n"
        "                dfly_drafts = None\n"
        "                dfly_confs = None\n"
        "                if not skip_dfly:\n"
        "                    if isinstance(self.speculator, DraftModelSpeculator):\n"
        "                        self.speculator.prepare_propose(\n"
        "                            input_batch, num_sampled, num_rejected, self.sampler\n"
        "                        )\n"
        "                    spec_hidden_states = get_drafter_hidden_states(\n"
        "                        self.model, draft_hidden_states\n"
        "                    )\n"
        "                    with self.draft_context():\n"
        "                        dfly_drafts = self.speculator.propose(\n"
        "                            input_batch,\n"
        "                            attn_metadata,\n"
        "                            slot_mappings_by_layer,\n"
        "                            spec_hidden_states,\n"
        "                            aux_hidden_states,\n"
        "                            num_sampled,\n"
        "                            num_rejected,\n"
        "                            self.req_states.last_sampled_tokens,\n"
        "                            self.req_states.next_prefill_tokens,\n"
        "                            self.sampler.sampling_states.draft_temperature.gpu,\n"
        "                            self.sampler.sampling_states.seeds.gpu,\n"
        "                            num_speculative_tokens=num_spec_tokens,\n"
        "                            dp_sync_state=dp_sync_state,\n"
        "                            mm_inputs=mm_inputs,\n"
        "                        )\n"
        "                    if self.pcp_manager is not None:\n"
        "                        self.pcp_manager.sync_drafts(\n"
        "                            dfly_drafts,\n"
        "                            input_batch.idx_mapping,\n"
        "                            self.speculator.draft_logits,\n"
        "                        )\n"
        "                    dfly_confs = self.speculator.draft_token_confidence_probs\n"
        "                if self.hy41_copy_drafter is not None:\n"
        "                    draft_tokens, _, conf_to_record = self.hy41_copy_drafter.propose(\n"
        "                        input_batch.idx_mapping,\n"
        "                        dfly_drafts,\n"
        "                        dfly_confs,\n"
        "                        force_copy=skip_dfly,\n"
        "                    )\n"
        "                else:\n"
        "                    assert dfly_drafts is not None\n"
        "                    draft_tokens = dfly_drafts\n"
        "                    conf_to_record = dfly_confs\n"
        "                    if num_spec_tokens < self.num_speculative_steps:\n"
        "                        draft_tokens[:, num_spec_tokens:] = -1\n"
        "                if self.hy41_ytree is not None:\n"
        "                    _qm_prop = getattr(self.speculator, \"query_model\", None)\n"
        "                    if (\n"
        "                        not skip_dfly\n"
        "                        and bool(getattr(_qm_prop, \"use_tp_local_argmax\", False))\n"
        "                        and getattr(self.speculator, \"draft_top2_ids\", None) is not None\n"
        "                    ):\n"
        "                        conf_to_record = self.hy41_ytree.propose_from_dfly(\n"
        "                            draft_tokens[:, : self.num_draft_steps],\n"
        "                            self.speculator.draft_top2_ids,\n"
        "                            self.speculator.draft_top2_margin,\n"
        "                            conf_to_record,\n"
        "                            bool(getattr(self.speculator, \"use_confidence_head\", False)),\n"
        "                            input_batch.idx_mapping,\n"
        "                            self.req_states.num_computed_tokens.gpu,\n"
        "                            self.sampler.sampling_states.temperature.gpu,\n"
        "                            top3_ids=getattr(self.speculator, \"draft_top3_ids\", None),\n"
        "                            top3_margins=getattr(self.speculator, \"draft_top3_margin\", None),\n"
        "                            alt1_ids=getattr(self.speculator, \"draft_alt1_ids\", None),\n"
        "                            alt1_margins=getattr(self.speculator, \"draft_alt1_margin\", None),\n"
        "                            alt1_top2_ids=getattr(self.speculator, \"draft_alt1_top2_ids\", None),\n"
        "                            idx_mapping_np=input_batch.idx_mapping_np,\n"
        "                            has_structured_output_reqs=input_batch.has_structured_output_reqs,\n"
        "                            copy_override_active=skip_dfly,\n"
        "                            copy_int_state=(\n"
        "                                self.hy41_copy_drafter.int_state\n"
        "                                if self.hy41_copy_drafter is not None\n"
        "                                else None\n"
        "                            ),\n"
        "                            return_av_conf=True,\n"
        "                        )\n"
        "                    else:\n"
        "                        self.hy41_ytree.clear_batch_trees(\n"
        "                            input_batch.idx_mapping, input_batch.idx_mapping_np\n"
        "                        )\n"
        "                self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n"
        "                if self.draft_early_exit is not None:\n"
        "                    self.draft_early_exit.record_num_drafted(\n"
        "                        input_batch.idx_mapping, num_spec_tokens\n"
        "                    )\n"
        "                if self.adaptive_verification is not None and conf_to_record is not None:\n"
        "                    self.adaptive_verification.record_confidences(\n"
        "                        conf_to_record, input_batch\n"
        "                    )",
    )

    # 12) v1/attention/backend.py: widen max_decode_query_len(vllm_config) to
    #     max(num_speculative_tokens, num_spec_tokens_for_verification) so both
    #     FlashSM120SparseBackend varlen CUDA graph validation and the attention
    #     metadata builder's decode/prefill split cover CopyDrafter bursts (32).
    attn_backend_py = vllm_root / "v1" / "attention" / "backend.py"
    _patch_once(
        attn_backend_py,
        "_hy41_spec_verify = getattr(vllm_config",
        "    return (\n"
        "        1\n"
        "        + speculative_config.num_speculative_tokens\n"
        "        + speculative_config.max_num_new_slots_for_drafting\n"
        "    )",
        "    _hy41_spec_verify = getattr(vllm_config, \"num_spec_tokens_for_verification\", None)\n"
        "    _hy41_spec_toks = max(\n"
        "        speculative_config.num_speculative_tokens,\n"
        "        int(_hy41_spec_verify) if _hy41_spec_verify is not None else 0,\n"
        "    )\n"
        "    return (\n"
        "        1\n"
        "        + _hy41_spec_toks\n"
        "        + speculative_config.max_num_new_slots_for_drafting\n"
        "    )",
    )

    # 13) v1/worker/gpu/spec_decode/rejection_sampler.py: wire exact 0-KLD Sparse
    #     Top-8 verification fallback (for top_p < 1.0 / logprobs requests where
    #     TP-local 64 B/row stochastic verification yields to full-vocab logits).
    p_rs = vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "rejection_sampler.py"
    _patch_once(
        p_rs,
        "rejection_sample_sparse_hy41",
        "        processed_logits = self.sampler.apply_sampling_params(\n"
        "            logits,\n"
        "            expanded_idx_mapping,\n"
        "            idx_mapping,\n"
        "            idx_mapping_np,\n"
        "            pos,\n"
        "            draft_sampled,\n"
        "            expanded_local_pos,\n"
        "            seq_lens_upper_bound_np,\n"
        "        )\n"
        "        temperature = self.sampler.sampling_states.temperature.gpu\n"
        "        restore_logits: Callable[[], None] | None = None\n"
        "        watermarking_kwargs: dict[str, Any] = {}\n"
        "        if draft_logits is not None:\n"
        "            watermarking_kwargs = self._watermarking_kwargs(\n"
        "                draft_sampled, expanded_idx_mapping, expanded_local_pos\n"
        "            )\n"
        "        elif self.watermark_key is not None:\n"
        "            assert isinstance(self.sampler, GPUWatermarkSampler)\n"
        "            temperature, restore_logits = self.sampler.set_watermarked_sample_as_argmax(\n"
        "                processed_logits,\n"
        "                expanded_idx_mapping,\n"
        "                idx_mapping_np,\n"
        "                pos,\n"
        "                draft_sampled,\n"
        "                expanded_local_pos,\n"
        "            )\n"
        "        try:\n"
        "            sampled, num_sampled = rejection_sample(\n"
        "                processed_logits,\n"
        "                draft_logits,\n"
        "                draft_sampled,\n"
        "                cu_num_logits,\n"
        "                pos,\n"
        "                idx_mapping,\n"
        "                expanded_idx_mapping,\n"
        "                expanded_local_pos,\n"
        "                temperature,\n"
        "                self.sampler.sampling_states.seeds.gpu,\n"
        "                self.num_speculative_steps,\n"
        "                self.synthetic_conditional_rates,\n"
        "                draft_temperature=self.sampler.sampling_states.draft_temperature.gpu,\n"
        "                use_fp64=self.sampler.use_fp64_gumbel,\n"
        "                use_block_verification=self.use_block_verification,\n"
        "                fly_window_size=self.fly_window_size,\n"
        "                fly_entropy_threshold=self.fly_entropy_threshold,\n"
        "                fly_entropy_top_k=self.fly_entropy_top_k,\n"
        "                skip_masked_vocab_blocks=bool(\n"
        "                    np.any(self.sampler.may_mask_logits[idx_mapping_np])\n"
        "                ),\n"
        "                **watermarking_kwargs,\n"
        "            )",
        "        from vllm.models.hy_v4_flash.nvidia.sparse_prob_draft import (\n"
        "            get_active_sparse_prob_draft_state as _hy41_get_spd,\n"
        "            rejection_sample_sparse_hy41,\n"
        "        )\n"
        "        _hy41_spd = _hy41_get_spd()\n"
        "        _hy41_may_mask = bool(np.any(self.sampler.may_mask_logits[idx_mapping_np]))\n"
        "        _hy41_can_sparse = (\n"
        "            _hy41_spd is not None\n"
        "            and _hy41_spd.enabled\n"
        "            and draft_logits is None\n"
        "            and self.watermark_key is None\n"
        "            and self.synthetic_conditional_rates is None\n"
        "            and not self.use_block_verification\n"
        "            and self.fly_window_size == 0\n"
        "        )\n"
        "        _hy41_only_temp = (\n"
        "            _hy41_can_sparse\n"
        "            and not _hy41_may_mask\n"
        "            and self.sampler.logprobs_mode not in PROCESSED_LOGPROBS_MODES\n"
        "            and not self.sampler.return_sampling_mask\n"
        "        )\n"
        "        if _hy41_only_temp:\n"
        "            processed_logits = logits\n"
        "        else:\n"
        "            processed_logits = self.sampler.apply_sampling_params(\n"
        "                logits,\n"
        "                expanded_idx_mapping,\n"
        "                idx_mapping,\n"
        "                idx_mapping_np,\n"
        "                pos,\n"
        "                draft_sampled,\n"
        "                expanded_local_pos,\n"
        "                seq_lens_upper_bound_np,\n"
        "            )\n"
        "        temperature = self.sampler.sampling_states.temperature.gpu\n"
        "        restore_logits: Callable[[], None] | None = None\n"
        "        watermarking_kwargs: dict[str, Any] = {}\n"
        "        if draft_logits is not None:\n"
        "            watermarking_kwargs = self._watermarking_kwargs(\n"
        "                draft_sampled, expanded_idx_mapping, expanded_local_pos\n"
        "            )\n"
        "        elif self.watermark_key is not None:\n"
        "            assert isinstance(self.sampler, GPUWatermarkSampler)\n"
        "            temperature, restore_logits = self.sampler.set_watermarked_sample_as_argmax(\n"
        "                processed_logits,\n"
        "                expanded_idx_mapping,\n"
        "                idx_mapping_np,\n"
        "                pos,\n"
        "                draft_sampled,\n"
        "                expanded_local_pos,\n"
        "            )\n"
        "        try:\n"
        "            if _hy41_can_sparse:\n"
        "                _hy41_already_scaled = (not _hy41_only_temp) and bool(\n"
        "                    np.any(self.sampler.needs_logits_processing[idx_mapping_np])\n"
        "                )\n"
        "                sampled, num_sampled = rejection_sample_sparse_hy41(\n"
        "                    processed_logits,\n"
        "                    draft_sampled,\n"
        "                    cu_num_logits,\n"
        "                    pos,\n"
        "                    idx_mapping,\n"
        "                    expanded_idx_mapping,\n"
        "                    expanded_local_pos,\n"
        "                    temperature,\n"
        "                    self.sampler.sampling_states.seeds.gpu,\n"
        "                    self.num_speculative_steps,\n"
        "                    _hy41_spd,\n"
        "                    use_fp64=self.sampler.use_fp64_gumbel,\n"
        "                    skip_masked_vocab_blocks=_hy41_may_mask,\n"
        "                    apply_temperature=not _hy41_already_scaled,\n"
        "                )\n"
        "            else:\n"
        "                sampled, num_sampled = rejection_sample(\n"
        "                    processed_logits,\n"
        "                    draft_logits,\n"
        "                    draft_sampled,\n"
        "                    cu_num_logits,\n"
        "                    pos,\n"
        "                    idx_mapping,\n"
        "                    expanded_idx_mapping,\n"
        "                    expanded_local_pos,\n"
        "                    temperature,\n"
        "                    self.sampler.sampling_states.seeds.gpu,\n"
        "                    self.num_speculative_steps,\n"
        "                    self.synthetic_conditional_rates,\n"
        "                    draft_temperature=self.sampler.sampling_states.draft_temperature.gpu,\n"
        "                    use_fp64=self.sampler.use_fp64_gumbel,\n"
        "                    use_block_verification=self.use_block_verification,\n"
        "                    fly_window_size=self.fly_window_size,\n"
        "                    fly_entropy_threshold=self.fly_entropy_threshold,\n"
        "                    fly_entropy_top_k=self.fly_entropy_top_k,\n"
        "                    skip_masked_vocab_blocks=_hy41_may_mask,\n"
        "                    **watermarking_kwargs,\n"
        "                )",
    )


def patch_wave9_kv_pool_and_uma(vllm_root: Path) -> None:
    # 1. v1/core/kv_cache_planning.py: prevent 30-layer SlidingWindowManager bucket
    #    from inflating FullAttention (12 Sparse MLA + 12 IndexPool) block stride
    #    from 2,116,608 B -> 2,519,040 B (+19.0% ~ +20.0% free KV token capacity, 0-ULP).
    p_kvp = vllm_root / "v1" / "core" / "kv_cache_planning.py"
    _patch_once(
        p_kvp,
        "SPARK_HY41_PACK_SWA_STATE_BUCKETS",
        "    repeats_per_group = (\n"
        "        _approximate_gcd(\n"
        "            [\n"
        "                repeats_in(page_size_layers)\n"
        "                for _, page_size_layers, balanced in bucketed\n"
        "                if balanced\n"
        "            ],\n"
        "            lower_bound=min_repeats_per_group,\n"
        "        )\n"
        "        if min_repeats_per_group\n"
        "        else None\n"
        "    )\n\n"
        "    def num_groups_for(page_size_layers: dict[int, list[str]], balanced: bool) -> int:\n"
        "        if balanced and repeats_per_group is not None:\n"
        "            return cdiv(repeats_in(page_size_layers), repeats_per_group)\n"
        "        return 1\n\n"
        "    def widest_group_bytes(page_size_layers: dict[int, list[str]], n: int) -> int:\n"
        '        """Page bytes of the largest of the n groups a bucket splits into."""\n'
        "        return sum(\n"
        "            cdiv(len(names), n) * page for page, names in page_size_layers.items()\n"
        "        )\n\n"
        "    # Bytes a block must hold however the state buckets end up split: mamba,\n"
        "    # circular-buffer and unsplit sliding-window buckets can go down to one\n"
        "    # state per group, every other bucket's split is fixed by the repeat pattern.\n"
        "    def is_state_bucket(spec: KVCacheGroup) -> bool:\n"
        "        if issubclass(spec.manager_cls, (MambaManager, CircularBufferManager)):\n"
        "            return True\n"
        "        return repeats_per_group is None and issubclass(\n"
        "            spec.manager_cls, SlidingWindowManager\n"
        "        )\n\n"
        "    anchor_bytes = max(\n"
        "        (\n"
        "            widest_group_bytes(\n"
        "                page_size_layers,\n"
        "                len(spec.kv_cache_specs)\n"
        "                if is_state_bucket(spec)\n"
        "                else num_groups_for(page_size_layers, balanced),\n"
        "            )\n"
        "            for spec, page_size_layers, balanced in bucketed\n"
        "        ),\n"
        "        default=0,\n"
        "    )\n\n"
        "    groups = []\n"
        "    for spec, page_size_layers, balanced in bucketed:\n"
        "        num_groups = num_groups_for(page_size_layers, balanced)\n"
        "        # Cap a state group at the states a block already fits rather than let\n"
        "        # it widen the block.\n"
        "        if anchor_bytes and is_state_bucket(spec):",
        "    import os as _hy41_kvp_os\n"
        "    _hy41_pack_swa = (\n"
        "        _hy41_kvp_os.environ.get('SPARK_HY41_PACK_SWA_STATE_BUCKETS', '1') == '1'\n"
        "    )\n\n"
        "    def is_state_bucket(\n"
        "        spec: KVCacheGroup,\n"
        "        page_size_layers: dict[int, list[str]] | None = None,\n"
        "    ) -> bool:\n"
        "        if issubclass(spec.manager_cls, (MambaManager, CircularBufferManager)):\n"
        "            return True\n"
        "        if _hy41_pack_swa and issubclass(spec.manager_cls, SlidingWindowManager):\n"
        "            return page_size_layers is None or len(page_size_layers) == 1\n"
        "        return min_repeats_per_group == 0 and issubclass(\n"
        "            spec.manager_cls, SlidingWindowManager\n"
        "        )\n\n"
        "    _gcd_candidates = [\n"
        "        repeats_in(page_size_layers)\n"
        "        for spec, page_size_layers, balanced in bucketed\n"
        "        if balanced\n"
        "        and not (_hy41_pack_swa and is_state_bucket(spec, page_size_layers))\n"
        "    ]\n"
        "    repeats_per_group = (\n"
        "        _approximate_gcd(\n"
        "            _gcd_candidates or [min_repeats_per_group],\n"
        "            lower_bound=min_repeats_per_group,\n"
        "        )\n"
        "        if min_repeats_per_group\n"
        "        else None\n"
        "    )\n\n"
        "    def num_groups_for(\n"
        "        page_size_layers: dict[int, list[str]],\n"
        "        balanced: bool,\n"
        "        spec: KVCacheGroup | None = None,\n"
        "    ) -> int:\n"
        "        if (\n"
        "            _hy41_pack_swa\n"
        "            and spec is not None\n"
        "            and is_state_bucket(spec, page_size_layers)\n"
        "        ):\n"
        "            return 1\n"
        "        if balanced and repeats_per_group is not None:\n"
        "            return cdiv(repeats_in(page_size_layers), repeats_per_group)\n"
        "        return 1\n\n"
        "    def widest_group_bytes(page_size_layers: dict[int, list[str]], n: int) -> int:\n"
        '        """Page bytes of the largest of the n groups a bucket splits into."""\n'
        "        return sum(\n"
        "            cdiv(len(names), n) * page for page, names in page_size_layers.items()\n"
        "        )\n\n"
        "    anchor_bytes = max(\n"
        "        (\n"
        "            widest_group_bytes(\n"
        "                page_size_layers,\n"
        "                len(spec.kv_cache_specs)\n"
        "                if is_state_bucket(spec, page_size_layers)\n"
        "                else num_groups_for(page_size_layers, balanced, spec),\n"
        "            )\n"
        "            for spec, page_size_layers, balanced in bucketed\n"
        "        ),\n"
        "        default=0,\n"
        "    )\n\n"
        "    groups = []\n"
        "    for spec, page_size_layers, balanced in bucketed:\n"
        "        num_groups = num_groups_for(page_size_layers, balanced, spec)\n"
        "        # Cap a state group at the states a block already fits rather than let\n"
        "        # it widen the block.\n"
        "        if anchor_bytes and is_state_bucket(spec, page_size_layers):",
    )

    # 2. DFly2.1 compact topk_indices + request-compact topk_snapshot + zero-hole embed_tokens
    #    (saves 690.6 + 640.0 = 1,330.6 MiB/rank persistent GPU RAM + 354 MiB/rank mid-heap hole
    #     + eliminates 692 MB/chunk snapshot memcpy on 16K~128K prefill).
    p_dfly = vllm_root / "models" / "hy_v4" / "nvidia" / "dfly.py"
    _patch_once(
        p_dfly,
        "SPARK_HY41_COMPACT_DFLY_BUFFERS",
        "        config.dfly_external_topk = True\n"
        "        self.embed_tokens: VocabParallelEmbedding | None = VocabParallelEmbedding(\n"
        '            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"\n'
        "        )\n"
        "        max_rows = vllm_config.scheduler_config.max_num_batched_tokens\n"
        "        self.register_buffer(\n"
        '            "topk_indices",\n'
        "            torch.full(\n"
        "                (config.num_hidden_layers, max_rows, config.index_topk),\n"
        "                -1,\n"
        "                dtype=torch.int32,\n"
        "            ),\n"
        "            persistent=False,\n"
        "        )",
        "        import os as _hy41_dfly_os\n"
        "        from ..dfly_config import _dfly_tensor_shape as _hy41_dfly_tshape\n"
        "        _hy41_compact_dfly = (\n"
        "            _hy41_dfly_os.environ.get('SPARK_HY41_COMPACT_DFLY_BUFFERS', '1') == '1'\n"
        "        )\n"
        "        config.dfly_external_topk = True\n"
        "        _has_own_dfly_emb = dummy or (\n"
        "            _hy41_dfly_tshape(vllm_config.model_config.model, 'embed_tokens.weight')\n"
        "            is not None\n"
        "        )\n"
        "        self.embed_tokens: VocabParallelEmbedding | None = (\n"
        "            VocabParallelEmbedding(\n"
        '                config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"\n'
        "            )\n"
        "            if (not _hy41_compact_dfly or _has_own_dfly_emb)\n"
        "            else None\n"
        "        )\n"
        "        max_rows = vllm_config.scheduler_config.max_num_batched_tokens\n"
        "        if _hy41_compact_dfly:\n"
        "            _mseqs = int(getattr(vllm_config.scheduler_config, 'max_num_seqs', 8) or 8)\n"
        "            _mcg = int(\n"
        "                getattr(vllm_config.compilation_config, 'max_cudagraph_capture_size', 64)\n"
        "                or 64\n"
        "            )\n"
        "            max_rows = min(max_rows, max(256, _mseqs * self.query_width * 2, _mcg))\n"
        "        self.register_buffer(\n"
        '            "topk_indices",\n'
        "            torch.full(\n"
        "                (config.num_hidden_layers, max_rows, config.index_topk),\n"
        "                -1,\n"
        "                dtype=torch.int32,\n"
        "            ),\n"
        "            persistent=False,\n"
        "        )",
    )

    p_reuse = vllm_root / "models" / "hy_v4" / "common" / "dfly_target_reuse.py"
    _patch_once(
        p_reuse,
        "self.snapshot_compact_cap",
        "        index_layer_ids = list(self.index_layers)\n"
        "        first = next(iter(self.index_layers.values())).topk_indices_buffer\n"
        "        assert first is not None\n"
        "        self.snapshots = torch.full(\n"
        "            (len(index_layer_ids), *first.shape),\n"
        "            -1,\n"
        "            dtype=first.dtype,\n"
        "            device=first.device,\n"
        "        )",
        "        import os as _hy41_tr_os\n"
        "        index_layer_ids = list(self.index_layers)\n"
        "        first = next(iter(self.index_layers.values())).topk_indices_buffer\n"
        "        assert first is not None\n"
        "        _full_rows, _snap_w = int(first.shape[0]), int(first.shape[1])\n"
        "        if _hy41_tr_os.environ.get('SPARK_HY41_COMPACT_DFLY_BUFFERS', '1') == '1':\n"
        "            _mseqs = int(getattr(vllm_config.scheduler_config, 'max_num_seqs', 8) or 8)\n"
        "            _snap_rows = min(_full_rows, max(512, _mseqs * 32))\n"
        "        else:\n"
        "            _snap_rows = _full_rows\n"
        "        self.snapshot_compact_cap: int = (\n"
        "            _snap_rows if _snap_rows < _full_rows else 0\n"
        "        )\n"
        "        self.snapshots = torch.full(\n"
        "            (len(index_layer_ids), _snap_rows, _snap_w),\n"
        "            -1,\n"
        "            dtype=first.dtype,\n"
        "            device=first.device,\n"
        "        )",
    )

    p_dinp = vllm_root / "models" / "hy_v4" / "common" / "dfly_inputs.py"
    _patch_once(
        p_dinp,
        "SNAPSHOT_CAP: tl.constexpr",
        "    MROPE_DIMS: tl.constexpr,\n"
        "    HAS_MROPE_DELTA: tl.constexpr,\n"
        "    HIDDEN_BLOCK: tl.constexpr,\n"
        "):",
        "    MROPE_DIMS: tl.constexpr,\n"
        "    HAS_MROPE_DELTA: tl.constexpr,\n"
        "    HIDDEN_BLOCK: tl.constexpr,\n"
        "    SNAPSHOT_CAP: tl.constexpr = 0,\n"
        "    SNAPSHOT_TAIL_K: tl.constexpr = 32,\n"
        "):",
    )
    _patch_once(
        p_dinp,
        "snap_source_row = source_row",
        "    tl.store(active_ptr + req_idx, active)\n"
        "    tl.store(source_rows_ptr + req_idx, source_row)",
        "    snap_source_row = source_row\n"
        "    if SNAPSHOT_CAP > 0:\n"
        "        total_target_tokens = tl.load(\n"
        "            target_query_start_loc_ptr + num_reqs, mask=num_reqs > 0, other=0\n"
        "        )\n"
        "        use_compact = is_real & (total_target_tokens > SNAPSHOT_CAP)\n"
        "        rej_clamped = tl.minimum(\n"
        "            tl.maximum(num_rejected, 0), SNAPSHOT_TAIL_K - 1\n"
        "        )\n"
        "        compact_row = (req_idx * SNAPSHOT_TAIL_K + rej_clamped).to(tl.int64)\n"
        "        snap_source_row = tl.where(use_compact, compact_row, source_row)\n"
        "    tl.store(active_ptr + req_idx, active)\n"
        "    tl.store(source_rows_ptr + req_idx, snap_source_row)",
    )
    _patch_once(
        p_dinp,
        "snapshot_cap: int = 0,",
        "    query_width: int,\n"
        "    num_reqs: int,\n"
        "    padded_batch: int,\n"
        ") -> None:",
        "    query_width: int,\n"
        "    num_reqs: int,\n"
        "    padded_batch: int,\n"
        "    snapshot_cap: int = 0,\n"
        ") -> None:",
    )
    _patch_once(
        p_dinp,
        "SNAPSHOT_CAP=snapshot_cap,",
        "        HAS_MROPE_DELTA=mrope_delta is not None,\n"
        "        HIDDEN_BLOCK=1024,\n"
        "    )",
        "        HAS_MROPE_DELTA=mrope_delta is not None,\n"
        "        HIDDEN_BLOCK=1024,\n"
        "        SNAPSHOT_CAP=snapshot_cap,\n"
        "        SNAPSHOT_TAIL_K=32,\n"
        "    )",
    )

    p_dspec = vllm_root / "models" / "hy_v4" / "common" / "dfly_speculator.py"
    _patch_once(
        p_dspec,
        "snapshot_cap=int(getattr(self.reuse, 'snapshot_compact_cap', 0))",
        "            query_width=self.num_query_per_req,\n"
        "            num_reqs=num_reqs,\n"
        "            padded_batch=padded_batch,\n"
        "        )",
        "            query_width=self.num_query_per_req,\n"
        "            num_reqs=num_reqs,\n"
        "            padded_batch=padded_batch,\n"
        "            snapshot_cap=int(getattr(self.reuse, 'snapshot_compact_cap', 0)),\n"
        "        )",
    )

    p_hy4_attn = vllm_root / "models" / "hy_v4" / "nvidia" / "attention.py"
    _patch_once(
        p_hy4_attn,
        "_hy41_snap_offs",
        "            if self.topk_snapshot is not None:\n"
        "                assert self.topk_indices_buffer is not None\n"
        "                num_rows = hidden_states.shape[0]\n"
        "                self.topk_snapshot[:num_rows].copy_(self.topk_indices_buffer[:num_rows])",
        "            if self.topk_snapshot is not None:\n"
        "                assert self.topk_indices_buffer is not None\n"
        "                num_rows = hidden_states.shape[0]\n"
        "                _snap_cap = int(self.topk_snapshot.shape[0])\n"
        "                if num_rows <= _snap_cap:\n"
        "                    self.topk_snapshot[:num_rows].copy_(\n"
        "                        self.topk_indices_buffer[:num_rows]\n"
        "                    )\n"
        "                else:\n"
        "                    from vllm.forward_context import (\n"
        "                        get_forward_context as _hy41_snap_gfc,\n"
        "                    )\n"
        "                    _smd = _hy41_snap_gfc().attn_metadata\n"
        "                    if _smd is None:\n"
        "                        self.topk_snapshot.fill_(-1)\n"
        "                    else:\n"
        "                        _skm = None\n"
        "                        if isinstance(_smd, dict):\n"
        "                            _skc = getattr(self.indexer, 'k_cache', None)\n"
        "                            _skp = getattr(_skc, 'prefix', None)\n"
        "                            _skm = (\n"
        "                                _smd.get(_skp)\n"
        "                                if _skp is not None\n"
        "                                else _smd.get(self.mla_attn.layer_name)\n"
        "                            )\n"
        "                        _sact = (\n"
        "                            int(getattr(_skm, 'num_actual_tokens', num_rows))\n"
        "                            if _skm is not None\n"
        "                            else num_rows\n"
        "                        )\n"
        "                        if _sact <= _snap_cap:\n"
        "                            self.topk_snapshot[:_sact].copy_(\n"
        "                                self.topk_indices_buffer[:_sact]\n"
        "                            )\n"
        "                        elif (\n"
        "                            _skm is not None\n"
        "                            and getattr(_skm, 'query_start_loc', None) is not None\n"
        "                        ):\n"
        "                            _qsl = _skm.query_start_loc\n"
        "                            _offs = getattr(self, '_hy41_snap_offs', None)\n"
        "                            if (\n"
        "                                _offs is None\n"
        "                                or _offs.device != _qsl.device\n"
        "                                or _offs.dtype != _qsl.dtype\n"
        "                            ):\n"
        "                                _offs = torch.arange(\n"
        "                                    32, device=_qsl.device, dtype=_qsl.dtype\n"
        "                                )\n"
        "                                self._hy41_snap_offs = _offs\n"
        "                            _qs = _qsl[:-1].unsqueeze(1)\n"
        "                            _qe = _qsl[1:].unsqueeze(1)\n"
        "                            _rids = (\n"
        "                                (_qe - 1 - _offs.unsqueeze(0))\n"
        "                                .clamp(min=_qs)\n"
        "                                .clamp(min=0, max=max(_sact - 1, 0))\n"
        "                                .reshape(-1)\n"
        "                            )\n"
        "                            if _rids.numel() <= _snap_cap:\n"
        "                                torch.index_select(\n"
        "                                    self.topk_indices_buffer,\n"
        "                                    0,\n"
        "                                    _rids,\n"
        "                                    out=self.topk_snapshot[: _rids.numel()],\n"
        "                                )",
    )

    # 3. Incremental per-shard safetensors OS page-cache eviction (POSIX_FADV_DONTNEED)
    #    + automatic post-load release_checkpoint_page_cache() & host heap trim on GB10 UMA.
    p_wutils = vllm_root / "model_executor" / "model_loader" / "weight_utils.py"
    _patch_once(
        p_wutils,
        "SPARK_HY41_RELEASE_SHARD_PAGECACHE",
        "        else:\n"
        '            with safe_open(st_file, framework="pt") as f:\n'
        "                for name in f.keys():  # noqa: SIM118\n"
        "                    if should_skip_weight(name, local_expert_ids):\n"
        "                        continue\n"
        "                    param = f.get_tensor(name)\n"
        "                    yield name, param",
        "        else:\n"
        "            try:\n"
        '                with safe_open(st_file, framework="pt") as f:\n'
        "                    for name in f.keys():  # noqa: SIM118\n"
        "                        if should_skip_weight(name, local_expert_ids):\n"
        "                            continue\n"
        "                        param = f.get_tensor(name)\n"
        "                        yield name, param\n"
        "            finally:\n"
        "                if (\n"
        "                    hasattr(os, 'posix_fadvise')\n"
        "                    and os.environ.get('SPARK_HY41_RELEASE_SHARD_PAGECACHE', '1')\n"
        "                    == '1'\n"
        "                ):\n"
        "                    _release_page_cache([st_file])",
    )

    p_wk = vllm_root / "v1" / "worker" / "gpu_worker.py"
    _patch_once(
        p_wk,
        "SPARK_HY41_RELEASE_SHARD_PAGECACHE",
        "        if (\n"
        "            self.vllm_config.load_config.release_weight_page_cache\n"
        "            and not load_dummy_weights\n"
        "        ):\n"
        "            # After the drafter too, which may read the same checkpoint files,\n"
        "            # and after every rank, so that a rank still loading keeps the\n"
        "            # pages it prefetched.\n"
        "            get_world_group().barrier()\n"
        "            release_checkpoint_page_cache()",
        "        if (\n"
        "            (\n"
        "                self.vllm_config.load_config.release_weight_page_cache\n"
        "                or os.environ.get('SPARK_HY41_RELEASE_SHARD_PAGECACHE', '1') == '1'\n"
        "            )\n"
        "            and not load_dummy_weights\n"
        "        ):\n"
        "            get_world_group().barrier()\n"
        "            release_checkpoint_page_cache()\n"
        "            from vllm.utils.mem_utils import trim_host_heap as _hy41_thh\n"
        "            gc.collect()\n"
        "            torch.accelerator.empty_cache()\n"
        "            _hy41_thh()",
    )

    # 4. Right-size multimodal EncoderCache (decouple from MAX_NUM_BATCHED_TOKENS=16896
    #    so LIMIT_MM_IMAGES=16 reserves 4,096 tokens = ~24 MiB instead of 102 MiB from KV).
    p_ecm = vllm_root / "v1" / "core" / "encoder_cache_manager.py"
    _patch_once(
        p_ecm,
        "SPARK_HY41_MM_ENCODER_CACHE_TOKENS",
        "    encoder_compute_budget = max(\n"
        "        scheduler_config.max_num_encoder_input_tokens, max_tokens_per_mm_item\n"
        "    )\n"
        "    # None when a config was built without `__post_init__` resolution.\n"
        "    requested_cache_size = (\n"
        "        scheduler_config.encoder_cache_size or scheduler_config.max_num_batched_tokens\n"
        "    )",
        "    import os as _hy41_ec_os\n"
        "    _hy41_ec_cap = int(\n"
        "        _hy41_ec_os.environ.get('SPARK_HY41_MM_ENCODER_CACHE_TOKENS', '4096') or '0'\n"
        "    )\n"
        "    encoder_compute_budget = max(\n"
        "        scheduler_config.max_num_encoder_input_tokens, max_tokens_per_mm_item\n"
        "    )\n"
        "    if (\n"
        "        _hy41_ec_cap > 0\n"
        "        and scheduler_config.max_num_encoder_input_tokens\n"
        "        == scheduler_config.max_num_batched_tokens\n"
        "    ):\n"
        "        encoder_compute_budget = min(\n"
        "            encoder_compute_budget, max(_hy41_ec_cap, max_tokens_per_mm_item)\n"
        "        )\n"
        "    # None when a config was built without `__post_init__` resolution.\n"
        "    requested_cache_size = (\n"
        "        scheduler_config.encoder_cache_size\n"
        "        or (\n"
        "            min(scheduler_config.max_num_batched_tokens, _hy41_ec_cap)\n"
        "            if _hy41_ec_cap > 0\n"
        "            else scheduler_config.max_num_batched_tokens\n"
        "        )\n"
        "    )",
    )


def patch_wave9c_startup_accel(vllm_root: Path) -> None:
    # 1. Rolling 1-shard-ahead multi-threaded `os.preadv` safetensors prefetcher
    #    (4 threads @ 5.21 GB/s vs 1.04 GB/s QD=1 mmap faults across 251,904 MoE keys;
    #     bounded <=2 shards in page cache, skips >4 GiB FlashEngram shards).
    p_wutils = vllm_root / "model_executor" / "model_loader" / "weight_utils.py"
    _patch_once(
        p_wutils,
        "iter_safetensors_shards_rolling_hy41",
        "    leftover_state_dict: dict[str, torch.Tensor] = {}\n"
        "    for st_file in tqdm(",
        "    if safetensors_load_strategy not in (\"eager\", \"torchao\"):\n"
        "        from vllm.models.hy_v4_flash.nvidia.startup_accel import (\n"
        "            iter_safetensors_shards_rolling_hy41,\n"
        "        )\n"
        "        _hy41_rolling_it = iter_safetensors_shards_rolling_hy41(\n"
        "            sorted_files=sorted_files,\n"
        "            loading_desc=loading_desc,\n"
        "            enable_bar=enable_tqdm(use_tqdm_on_load),\n"
        "            bar_format=_BAR_FORMAT,\n"
        "            local_expert_ids=local_expert_ids,\n"
        "            should_skip_weight_fn=should_skip_weight,\n"
        "            release_page_cache_fn=_release_page_cache,\n"
        "        )\n"
        "        if _hy41_rolling_it is not None:\n"
        "            yield from _hy41_rolling_it\n"
        "            return\n"
        "    leftover_state_dict: dict[str, torch.Tensor] = {}\n"
        "    for st_file in tqdm(",
    )

    # 2. AdaptiveVerification fast M<=2048 tail schedule + curve capture for disk cache
    p_av = vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "adaptive_verification.py"
    _patch_once(
        p_av,
        "build_av_profile_batches_hy41",
        "        max_num_tokens = self.req_states.max_num_batched_tokens\n"
        "        size = self._cudagraph_limit = capture_sizes[-1] if capture_sizes else 0",
        "        from vllm.models.hy_v4_flash.nvidia.startup_accel import (\n"
        "            build_av_profile_batches_hy41,\n"
        "        )\n"
        "        _hy41_fast_batches = build_av_profile_batches_hy41(self, capture_sizes)\n"
        "        if _hy41_fast_batches is not None:\n"
        "            yield from _hy41_fast_batches\n"
        "            return\n"
        "        max_num_tokens = self.req_states.max_num_batched_tokens\n"
        "        size = self._cudagraph_limit = capture_sizes[-1] if capture_sizes else 0",
    )
    _patch_once(
        p_av,
        "_hy41_last_verify_curve",
        '        logger.info(\n'
        '            "HY41 AdaptiveVerification profiled curves: draft=%s verify=%s",',
        "        self._hy41_last_draft_curve = list(draft_curve)\n"
        "        self._hy41_last_verify_curve = list(verify_curve)\n"
        '        logger.info(\n'
        '            "HY41 AdaptiveVerification profiled curves: draft=%s verify=%s",',
    )

    # 3. Persistent AdaptiveVerification cost-curve cache + live M=64 drift guard
    p_mr = vllm_root / "v1" / "worker" / "gpu" / "model_runner.py"
    _patch_once(
        p_mr,
        "run_profile_adaptive_verification_hy41",
        "        # Pre-warm HAS_YTREE=True (<=8) and HAS_YTREE=False (>8) Triton kernels before timing",
        "        from vllm.models.hy_v4_flash.nvidia.startup_accel import (\n"
        "            run_profile_adaptive_verification_hy41,\n"
        "        )\n"
        "        if run_profile_adaptive_verification_hy41(self):\n"
        "            return\n"
        "        # Pre-warm HAS_YTREE=True (<=8) and HAS_YTREE=False (>8) Triton kernels before timing",
    )

    # 4. Skip redundant pre-KV 16,896-tok profile_run when kv_cache_memory_bytes is explicit
    p_wk = vllm_root / "v1" / "worker" / "gpu_worker.py"
    _patch_once(
        p_wk,
        "maybe_skip_fixed_kv_profile_run_hy41",
        "                self.model_runner.profile_run(\n"
        "                    randomize_inputs=self.randomize_dummy_inputs\n"
        "                )\n"
        "                self._reserve_dbo_workspaces()",
        "                from vllm.models.hy_v4_flash.nvidia.startup_accel import (\n"
        "                    maybe_skip_fixed_kv_profile_run_hy41,\n"
        "                )\n"
        "                if not maybe_skip_fixed_kv_profile_run_hy41(self):\n"
        "                    self.model_runner.profile_run(\n"
        "                        randomize_inputs=self.randomize_dummy_inputs\n"
        "                    )\n"
        "                self._reserve_dbo_workspaces()",
    )


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <path/to/vllm>")
    vllm_root = Path(sys.argv[1])
    patch_envs(vllm_root)
    patch_kv_cache_utils(vllm_root)
    patch_entrypoints(vllm_root)
    patch_cuda_communicator(vllm_root)
    patch_uma_and_cpu_affinity(vllm_root)
    patch_prompt_logprob(vllm_root)
    patch_dfly(vllm_root)
    patch_adaptive_verification(vllm_root)
    patch_moe_and_nvfp4(vllm_root)
    patch_hy41_models(vllm_root)
    patch_sm121_layer_kernels(vllm_root)
    patch_ytree_and_copy_drafter(vllm_root)
    patch_wave9_kv_pool_and_uma(vllm_root)
    patch_wave9c_startup_accel(vllm_root)
    print("All spark-hy41 hooks applied successfully.")


if __name__ == "__main__":
    main()
