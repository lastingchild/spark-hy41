#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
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
    p_dcfg = vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "dfly" / "config.py"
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
        "import os\nfrom vllm.logger import init_logger as _hy41_init_logger\n\n"
        "_dfly_logger = _hy41_init_logger(__name__)\n\n\n"
        "def _quantize_dfly_linears_onload(model: nn.Module) -> None:\n"
        "    \"\"\"Convert BF16 DFly2.1 dense FFN/MLA/fusion/correction linears to PTPC FP8 in memory.\n\n"
        "    Leaves checkpoint files untouched on disk, skips kv_b_proj (whose W_UK_T/W_UV\n"
        "    views were already extracted by MLA), skips indexer/confidence_head, and keeps\n"
        "    target verification 0-ULP lossless.\n"
        "    \"\"\"\n"
        "    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel\n"
        "    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod\n"
        "    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod\n\n"
        "    converted = 0\n"
        "    saved_bytes = 0\n"
        "    for name, mod in model.named_modules():\n"
        "        if not isinstance(mod, LinearBase):\n"
        "            continue\n"
        "        if not isinstance(getattr(mod, 'quant_method', None), UnquantizedLinearMethod):\n"
        "            continue\n"
        "        if '.indexer.' in name or name.endswith('kv_b_proj') or 'confidence_head' in name:\n"
        "            continue\n"
        "        w = getattr(mod, 'weight', None)\n"
        "        if w is None or w.dtype != torch.bfloat16 or w.ndim != 2:\n"
        "            continue\n"
        "        if (w.shape[0] % 16 != 0) or (w.shape[1] % 16 != 0):\n"
        "            continue\n"
        "        before_bytes = w.numel() * w.element_size()\n"
        "        method = Fp8PtpcOnlineLinearMethod()\n"
        "        mod.logical_widths = list(getattr(mod, 'output_sizes', [mod.output_size_per_partition]))\n"
        "        mod.orig_dtype = w.dtype\n"
        "        mod.weight_block_size = None\n"
        "        method.fp8_linear = init_fp8_linear_kernel(\n"
        "            activation_quant_key=method.activation_quant_key,\n"
        "            weight_quant_key=method.weight_quant_key,\n"
        "            weight_shape=w.shape,\n"
        "            input_dtype=method.input_dtype,\n"
        "            out_dtype=method.out_dtype,\n"
        "            module_name=method.__class__.__name__,\n"
        "        )\n"
        "        method.process_weights_after_loading(mod)\n"
        "        mod.quant_method = method\n"
        "        after_bytes = mod.weight.numel() * mod.weight.element_size()\n"
        "        saved_bytes += max(0, before_bytes - after_bytes)\n"
        "        converted += 1\n"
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
        "        if self.model.quant_config is None and os.environ.get('SPARK_HY41_DFLY_ONLOAD_FP8', '0') == '1':\n"
        "            with set_current_vllm_config(self.model._vllm_config):\n"
        "                _quantize_dfly_linears_onload(self.model)\n"
        "        return loaded",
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
        "                hidden, _ = layer(positions, hidden, None)",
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
        "        cap_vecs: list[torch.Tensor] | None = [] if cap_slot >= 0 else None\n"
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
        "                carry = layer.forward_ihc_fused(\n"
        "                    positions, hidden, carry, glp=self.glp, steer_rows=steer_rows\n"
        "                )\n"
        "                if cap_vecs is not None and carry is not None:\n"
        "                    cap_vecs.append(_capture_ihc_fold_mean(carry, num_toks - 1))\n"
        "                if self.glp is not None and carry is not None:\n"
        "                    self.glp.steer_ihc(\n"
        "                        index,\n"
        "                        carry.mlp_out,\n"
        "                        carry.residual,\n"
        "                        carry.post_gates,\n"
        "                        steer_rows,\n"
        "                    )\n"
        "            else:\n"
        "                hidden, _ = layer._forward_ihc(\n"
        "                    positions, hidden, glp=self.glp, steer_rows=steer_rows\n"
        "                )\n"
        "                if cap_vecs is not None:\n"
        "                    cap_vecs.append(\n"
        "                        layer.hc_attn_layer.prepare_input(hidden)[num_toks - 1]\n"
        "                        .float()\n"
        "                        .mean(dim=0)\n"
        "                    )\n"
        "        if cap_vecs is not None and self.glp_capture is not None:\n"
        "            self.glp_capture.commit_slot(cap_slot, num_toks, cap_vecs)",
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
        "glp.steer_ihc(self.layer_idx, hidden_states, residual, post_gates, steer_rows)",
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
        "        if glp is not None:\n"
        "            glp.steer_attn(self.layer_idx, hidden_states, steer_rows)\n"
        "        hidden_states = self.hc_attn_layer.post(hidden_states, residual, post_gates)\n\n"
        "        hidden_states = self.hc_mlp_layer.prepare_input(hidden_states)\n"
        "        hidden_states, post_gates, residual = self.hc_mlp_layer.pre(hidden_states)\n"
        "        hidden_states = self.post_attention_layernorm(hidden_states)\n"
        "        if use_ihc_sequence_parallel:\n"
        "            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]\n"
        "        hidden_states = self.mlp(hidden_states)\n"
        "        hidden_states = self._deferred_reduce(hidden_states, use_ihc_sequence_parallel)\n"
        "        if glp is not None:\n"
        "            glp.steer_ihc(self.layer_idx, hidden_states, residual, post_gates, steer_rows)\n"
        "        hidden_states = self.hc_mlp_layer.post(hidden_states, residual, post_gates)",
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
        "return_residual=False",
        "        return fused_allreduce_rms_norm(out, None, self.post_proj_norm)[0]",
        "        return fused_allreduce_rms_norm(\n"
        "            out, None, self.post_proj_norm, return_residual=False\n"
        "        )[0]",
    )

    p_fmoe = vllm_root / "models" / "hy_v4_flash" / "nvidia" / "moe.py"
    _patch_once(
        p_fmoe,
        "return_residual=False",
        "    return fused_allreduce_rms_norm(x, None, norm)[0] if reduce else norm(x)",
        "    return (\n"
        "        fused_allreduce_rms_norm(x, None, norm, return_residual=False)[0]\n"
        "        if reduce\n"
        "        else norm(x)\n"
        "    )",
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
    patch_moe_and_nvfp4(vllm_root)
    patch_hy41_models(vllm_root)
    patch_sm121_layer_kernels(vllm_root)
    print("All spark-hy41 hooks applied successfully.")


if __name__ == "__main__":
    main()
