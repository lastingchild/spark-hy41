# syntax=docker/dockerfile:1.7

# Standalone Tencent Hy4.1-flash runtime for NVIDIA DGX Spark (GB10, SM121 / ARM64).
# Modeled after spark-ernie55 on top of the public ARM64 vllm/vllm-openai:hy41-flash
# base image (which ships upstream hy_v4_flash, DFly2.1, FlashSM120Sparse/SWA,
# IndexPool, FlashEngram, nvidia-cutlass-dsl 4.8.0, and Anthropic /v1/messages):
#   - CUDA 13.5.37 SBSA toolchain + cuBLAS 13.10.0.20 (hash-verified debs; preserves cutlass-dsl 4.8.0)
#   - Patched TileLang 0.1.16 (SM120/SM121 MXFP8/MXFP4 + zero-spill GLP v4 kernels) + TileKernels 2.0.0
#   - dgx-spark-networking (sparknet) v0.9.4 one-shot + Zero-SM DirectMesh RoCEv2 collectives
#   - Patched FlashInfer SM120 sparse MLA decode (num_splits_eff grid + FMA-pinned softmax) built for 12.1a
#   - AOT SM121 zero-spill Hy4.1-flash native CUDA ops (hy41_sm121_ops.so; STACK=0, LOCAL=0 gate)
#   - Surgical vLLM overlay & hooks: GLP v1-v4 dual-serving, SparkNet TP2, GB10 CPU 19/18/9 isolation,
#     UMA heap trim, DFly2.1 NVFP4 compatibility + on-load PTPC FP8, and W4A16/W4A4 + BF16 router modes.

ARG BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1

ARG TILELANG_UPSTREAM=https://github.com/tile-ai/tilelang.git
ARG TILELANG_REV=640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1
ARG TILELANG_VERSION=0.1.16+snapshot.1e7d47837dc5bf181377bfacafa17f873293ffd0
ARG TILE_KERNELS_UPSTREAM=https://github.com/deepseek-ai/TileKernels.git
ARG TILE_KERNELS_REV=66258df6175d2f630ffecb04c5ab66bff8a2ae6a
ARG TILE_KERNELS_VERSION=2.0.0
ARG SPARKNET_UPSTREAM=https://github.com/christopherowen/dgx-spark-networking.git
ARG SPARKNET_REV=6838c9b796f3ad38044fdf71eb7baf6b8021b04f
ARG SPARKNET_VERSION=0.9.4

# -----------------------------------------------------------------------------
# Stage 1: Upgrade CUDA toolchain to 13.5.37 SBSA (hash-verified debs)
# -----------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS cuda-13-5

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

COPY requirements/cuda-13-5-sbsa.txt /tmp/cuda-13-5-sbsa.txt

RUN <<'EOF'
set -eux
mkdir -p /tmp/cuda-debs
python3 - <<'PY'
import concurrent.futures
import hashlib
import pathlib
import urllib.request

BASE_URL = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/"
out_dir = pathlib.Path("/tmp/cuda-debs")
entries = []
for raw in pathlib.Path("/tmp/cuda-13-5-sbsa.txt").read_text().splitlines():
    line = raw.split("#", 1)[0].strip()
    if not line:
        continue
    _pkg, fname, size_s, hash_s = line.split()
    assert hash_s.startswith("sha256:")
    entries.append((fname, int(size_s), hash_s.split(":", 1)[1]))

def fetch(item):
    fname, expected_size, expected_sha = item
    dst = out_dir / fname
    url = BASE_URL + fname
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, dst)
            data = dst.read_bytes()
            if len(data) != expected_size:
                raise ValueError(f"{fname}: size {len(data)} != {expected_size}")
            got = hashlib.sha256(data).hexdigest()
            if got != expected_sha:
                raise ValueError(f"{fname}: sha256 {got} != {expected_sha}")
            return fname
        except Exception:
            if attempt == 3:
                raise

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    for done in pool.map(fetch, entries):
        print(f"verified {done}", flush=True)
PY
DEBIAN_FRONTEND=noninteractive dpkg -i /tmp/cuda-debs/*.deb
test -z "$(dpkg --audit)"
rm -rf /tmp/cuda-debs /tmp/cuda-13-5-sbsa.txt
cat <<'WIRE' > /usr/local/sbin/spark-wire-cuda-13-5
#!/bin/sh
set -eux
ln -sfn /usr/local/cuda-13.5 /usr/local/cuda
ln -sfn /usr/local/cuda-13.5 /usr/local/cuda-13
ln -sfn /usr/local/cuda-13.5 /etc/alternatives/cuda
ln -sfn /usr/local/cuda-13.5 /etc/alternatives/cuda-13
sed -i "s|^TOP[[:space:]]*=.*|TOP = /usr/local/cuda-13.5|" /usr/local/cuda-13.5/bin/nvcc.profile
cu13_dir=/usr/local/lib/python3.12/dist-packages/nvidia/cu13
cuda_lib=/usr/local/cuda-13.5/targets/sbsa-linux/lib
if [ -d "${cu13_dir}" ]; then
  rm -rf "${cu13_dir}/bin" "${cu13_dir}/nvvm"
  ln -s /usr/local/cuda-13.5/bin "${cu13_dir}/bin"
  ln -s /usr/local/cuda-13.5/nvvm "${cu13_dir}/nvvm"
  for lib in libcublas.so.13 libcublasLt.so.13 libnvblas.so.13 libcudart.so.13 libcudart_static.a libcudadevrt.a libnvJitLink.so.13 libnvrtc.so.13 libnvrtc-builtins.so.13.5 libnvptxcompiler_static.a libcurand.so.10; do
    if [ -e "${cuda_lib}/${lib}" ]; then
      ln -sfn "${cuda_lib}/${lib}" "${cu13_dir}/lib/${lib}"
    fi
  done
  rm -f "${cu13_dir}/lib/libnvrtc-builtins.so.13.0" "${cu13_dir}/lib/libnvrtc-builtins.so.13.2"
  ln -sfn /usr/local/cuda-13.5/nvvm/lib64/libnvvm.so.4.0.0 "${cu13_dir}/lib/libnvvm.so.4"
fi
ldconfig
WIRE
chmod 0755 /usr/local/sbin/spark-wire-cuda-13-5
/usr/local/sbin/spark-wire-cuda-13-5
EOF

# -----------------------------------------------------------------------------
# Stage 2a: Build patched TileLang 0.1.16 and TileKernels 2.0.0 wheels
# -----------------------------------------------------------------------------
FROM cuda-13-5 AS tilelang-builder

USER root

ARG TILELANG_UPSTREAM
ARG TILELANG_REV
ARG TILE_KERNELS_UPSTREAM
ARG TILE_KERNELS_REV
ARG TILE_KERNELS_VERSION
ARG TILELANG_COMPILE_JOBS=8

COPY patches/tilelang/ /tmp/patches/tilelang/
COPY patches/tile_kernels/ /tmp/patches/tile_kernels/

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/tilelang /workspace/tile_kernels; \
    git -C /workspace/tilelang init; \
    git -C /workspace/tilelang remote add origin "${TILELANG_UPSTREAM}"; \
    git -C /workspace/tilelang fetch --depth 1 origin "${TILELANG_REV}"; \
    git -C /workspace/tilelang checkout FETCH_HEAD; \
    git -C /workspace/tilelang submodule update --init --recursive --depth 1 \
      || git -C /workspace/tilelang submodule update --init --recursive; \
    for p in /tmp/patches/tilelang/*.patch; do git -C /workspace/tilelang apply "$p"; done; \
    git -C /workspace/tile_kernels init; \
    git -C /workspace/tile_kernels remote add origin "${TILE_KERNELS_UPSTREAM}"; \
    git -C /workspace/tile_kernels fetch --depth 1 origin "${TILE_KERNELS_REV}"; \
    git -C /workspace/tile_kernels checkout FETCH_HEAD; \
    for p in /tmp/patches/tile_kernels/*.patch; do git -C /workspace/tile_kernels apply "$p"; done

RUN set -eux; \
    z3=$(python3 -c 'import importlib.metadata as m; print(m.version("z3-solver"))' 2>/dev/null || true); \
    if [ -n "$z3" ]; then \
      printf 'z3-solver==%s\n' "$z3" > /tmp/tilelang-build-constraints.txt; \
      export PIP_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
      export PIP_BUILD_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    fi; \
    CMAKE_BUILD_PARALLEL_LEVEL=${TILELANG_COMPILE_JOBS} \
    CMAKE_ARGS="-DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
    NO_VERSION_LABEL=1 \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tilelang; \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS=${TILE_KERNELS_VERSION} \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tile_kernels; \
    ls /opt/tilelang/tilelang-*.whl /opt/tilelang/tile_kernels-*.whl

# -----------------------------------------------------------------------------
# Stage 2b: Build patched sparknet (dgx-spark-networking v0.9.4, ABI v10 + DirectMesh)
# -----------------------------------------------------------------------------
FROM cuda-13-5 AS sparknet-builder

USER root

ARG SPARKNET_UPSTREAM
ARG SPARKNET_REV

COPY patches/sparknet-v0.9.4-multicta.patch /tmp/sparknet-v0.9.4-multicta.patch

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p /workspace/sparknet; \
    git -C /workspace/sparknet init; \
    git -C /workspace/sparknet remote add origin "${SPARKNET_UPSTREAM}"; \
    git -C /workspace/sparknet fetch --depth 1 origin "${SPARKNET_REV}"; \
    git -C /workspace/sparknet checkout FETCH_HEAD; \
    git -C /workspace/sparknet apply --check /tmp/sparknet-v0.9.4-multicta.patch; \
    git -C /workspace/sparknet apply /tmp/sparknet-v0.9.4-multicta.patch; \
    python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet /workspace/sparknet; \
    ls /opt/sparknet/dgx_spark_networking-*.whl

# -----------------------------------------------------------------------------
# Stage 3: Final Hy4.1-flash Runtime (DGX Spark GB10 SM121)
# -----------------------------------------------------------------------------
FROM cuda-13-5 AS runtime

ARG TILELANG_VERSION
ARG TILE_KERNELS_VERSION
ARG SPARKNET_VERSION

ENV VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    VLLM_NATIVE_CACHE_DIR=/opt/spark-hy41/native \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce

LABEL org.opencontainers.image.source="https://github.com/lastingchild/spark-hy41" \
      local.hy41.cuda.version="13.5.37" \
      local.hy41.tilelang.version="${TILELANG_VERSION}" \
      local.hy41.tile_kernels.version="${TILE_KERNELS_VERSION}" \
      local.hy41.sparknet.version="${SPARKNET_VERSION}"

USER root

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git liburing-dev liburing2 ninja-build pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install patched TileLang, TileKernels, and sparknet wheels
# Note: preserves base image's nvidia-cutlass-dsl==4.8.0 required by flashinfer==0.7.7.
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/tilelang-wheels/tilelang-*.whl /tmp/tilelang-wheels/tile_kernels-*.whl

RUN --mount=type=bind,from=sparknet-builder,source=/opt/sparknet,target=/tmp/sparknet-wheels \
    set -eux; \
    rm -rf /opt/sparknet/roce/*; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/sparknet-wheels/dgx_spark_networking-*.whl

# Patch FlashInfer SM120 sparse MLA decode launchers (num_splits_eff grid launch + FMA-pinned softmax)
# when not already upstreamed in flashinfer 0.7.7, and rebuild sparse_mla_sm120.so offline for 12.1a.
COPY patches/flashinfer/ /tmp/patches/flashinfer/
RUN <<'EOF'
set -eux
fi_dir=/usr/local/lib/python3.12/dist-packages/flashinfer
for p in /tmp/patches/flashinfer/*.patch; do
  if (cd "$fi_dir" && git apply --check "$p" 2>/dev/null); then
    (cd "$fi_dir" && git apply "$p")
    echo "Applied FlashInfer patch: $(basename "$p")"
  elif (cd "$fi_dir" && git apply -R --check "$p" 2>/dev/null); then
    echo "FlashInfer patch already upstreamed: $(basename "$p")"
  else
    echo "FlashInfer 0.7.7 layout diverged from $(basename "$p"); keeping stock source and rebuilding for 12.1a"
  fi
done
mkdir -p /tmp/fi-build /opt/spark-hy41/flashinfer
CUDA_VISIBLE_DEVICES="" \
FLASHINFER_WORKSPACE_BASE=/tmp/fi-build \
FLASHINFER_CUDA_ARCH_LIST="12.1a" \
TORCH_CUDA_ARCH_LIST="12.1a" \
LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
python3 - <<'PY'
import shutil
from flashinfer.jit.mla import gen_sparse_mla_sm120_module

spec = gen_sparse_mla_sm120_module()
spec.build(verbose=False)
assert spec.jit_library_path.is_file(), f"missing {spec.jit_library_path}"
if spec.aot_path is not None and spec.aot_path.parent.is_dir():
    shutil.copy2(spec.jit_library_path, spec.aot_path)
    print("Installed SM121-rebuilt FlashInfer sparse MLA:", spec.aot_path)
else:
    shutil.copy2(spec.jit_library_path, "/opt/spark-hy41/flashinfer/sparse_mla_sm120.so")
    print("Built SM121 FlashInfer sparse MLA:", spec.jit_library_path)
PY
rm -rf /tmp/fi-build /tmp/patches/flashinfer
EOF

# Compile AOT SM121 zero-spill native CUDA ops (`hy41_sm121_ops.so`; enforces STACK=0, LOCAL=0)
COPY csrc/ /opt/spark-hy41/csrc/
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    python3 /opt/spark-hy41/csrc/build_ops.py \
      /opt/spark-hy41/csrc/hy41_sm121_ops.cu \
      /opt/spark-hy41/native/hy41_sm121_ops.so

# Apply thin Hy4.1-flash GLP v1-v4 + SparkNet + SM121 tuning overlay into installed vllm
COPY overlay/vllm/ /tmp/spark-hy41-overlay/vllm/
COPY patches/apply_hy41_hooks.py /tmp/apply_hy41_hooks.py
RUN set -eux; \
    vllm_pkg=$(python3 -c 'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent)'); \
    cp -a /tmp/spark-hy41-overlay/vllm/. "$vllm_pkg"/; \
    python3 /tmp/apply_hy41_hooks.py "$vllm_pkg"; \
    rm -rf /tmp/spark-hy41-overlay /tmp/apply_hy41_hooks.py

# Prebuild sparknet RoCE proxy and verify CUDA 13.5.37, SM121 ops, SparkNet ABI 10, and GLP/ModelState contracts
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    TILELANG_VERSION=${TILELANG_VERSION} \
    TILE_KERNELS_VERSION=${TILE_KERNELS_VERSION} \
    SPARKNET_VERSION=${SPARKNET_VERSION} \
    python3 - <<'PY'
import ctypes
import importlib.metadata as metadata
import os
import subprocess
from pathlib import Path

assert metadata.version("tilelang") == os.environ["TILELANG_VERSION"]
assert metadata.version("tile_kernels") == os.environ["TILE_KERNELS_VERSION"]
assert metadata.version("dgx-spark-networking") == os.environ["SPARKNET_VERSION"]
print("nvidia-cutlass-dsl:", metadata.version("nvidia-cutlass-dsl"))

for tool in ("nvcc", "ptxas"):
    out = subprocess.check_output([f"/usr/local/cuda/bin/{tool}", "--version"], text=True)
    assert "release 13.5, V13.5.37" in out, out
cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so.13")
rt_ver = ctypes.c_int()
assert cudart.cudaRuntimeGetVersion(ctypes.byref(rt_ver)) == 0 and rt_ver.value == 13050

from sparknet.oneshot._proxy import load as load_sparknet
from sparknet.integration.vllm import SparknetOneShotAllReduce
abi = load_sparknet().roce_abi_version()
print("sparknet v0.9.4 RoCE proxy ABI:", abi, "adapter:", SparknetOneShotAllReduce.backend_name)
assert abi == 10, f"expected sparknet ABI 10, got {abi}"

import torch
sm121_so = Path("/opt/spark-hy41/native/hy41_sm121_ops.so")
assert sm121_so.is_file(), f"missing {sm121_so}"
torch.ops.load_library(str(sm121_so))
for op_name in (
    "ihc_fold_mean_f32",
    "clamped_swiglu_bf16",
    "clamped_swiglu_bf16_out",
    "roce_stage_v4",
    "roce_add_sys_bf16_v4",
    "sink_mla_extend_bf16",
    "roce_oneshot_allreduce_rmsnorm_bf16",
    "roce_split_allreduce_rmsnorm_bf16",
    "topk16_sigmoid_bias_512",
    "fused_sigmoid_gate_mul_bf16",
    "engram_lookup_norm_bf16",
    "engram_gated_update_bf16",
    "engram_gated_update_carry_bf16",
    "ihc_boundary_h3072_hc4_bf16",
    "dfly_local_add_top2_bf16",
    "dfly_combine_top2_pack",
    "dfly_local_add_top8_bf16",
    "dfly_combine_top8_sample_pack",
    "mla_uk_cat_w8a16_bf16",
    "mla_uv_w8a16_bf16",
    "linear_w8a16_ue8m0_bf16",
    "linear_w8a16_ptpc_bf16",
    "linear_w8a16_ptpc_f32",
    "linear_w8a16_ptpc_gated_bf16",
    "linear_w8a16_ptpc_pair_bf16",
    "dequant_fp8_rowscale_bf16",
    "local_argmax_bf16",
    "copy_match_hy41",
    "copy_alloc_hy41",
    "copy_apply_hy41",
    "fused_mrope_norm_hy41_bf16",
    "rope_into_hy41_bf16",
    "moe_mul_sum_top16_k1536_bf16",
    "per_token_fp8_quant_bf16",
    "fused_sigmoid_gate_mul_fp8_quant_bf16",
    "unpack_swa_prefix_fp8_ds_mla_bf16",
    "swa_sink_mha_prefill_bf16",
    "swa_sink_mha_prefill_bf16_offset",
    "pack_moe_sp_latent_route_hy41",
    "unpack_moe_sp_latent_route_hy41",
    "roce_split_allgather_bf16",
    "roce_split_ag_begin_bf16",
    "roce_split_ag_finish_bf16",
    "roce_split_reducescatter_rmsnorm_bf16",
    "roce_split_rs_begin_bf16",
    "roce_split_rs_finish_plain_bf16",
    "build_moe_window_tiles_hy41",
    "nvfp4_quant_bf16_hy41",
    "clamped_swiglu_nvfp4_quant_bf16_hy41",
    "unswizzle_humming_active_experts_fp4_hy41",
    "moe_l2_combine_cast_zero_f32_bf16_hy41",
    "moe_prefill_w4a4_hy41",
    "moe_prefill_w4a8_hy41",
    "sink_mla_extend_logical_bf16",
    "ihc_boundary_h3072_hc4_fp8_bf16",
    "clamped_swiglu_fp8_quant_bf16",
    "add_rmsnorm_h3072_bf16",
    "unpack_quant_swa_prefix_fp8_ds_mla_hy41",
    "unpack_moe_sp_route_hy41",
    "fused_mrope_norm_kv_fp8_ds_mla_hy41",
    "scatter_fp8_ds_mla_2half_slots_hy41",
    "per_token_fp8_quant_cat2_bf16_hy41",
    "linear_w8a16_bf16round_res_hy41",
    "moe_prefill_w4a4_fp8buf_hy41",
    "moe_prefill_w4a8_fp8buf_hy41",
    "linear_w8a8_ptpc_res_bf16_hy41",
    "mla_uk_cat_w8a8_bf16_hy41",
    "mla_uv_w8a8_bf16_hy41",
    "mla_uv_w8a8_smem_bm32_bn256_hy41",
    "mla_uk_w8a8_smem_bm32_bn256_hy41",
    "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41",
    "roce_add_sys_fp8_quant_bf16_hy41",
    "roce_split_rs_finish_fp8_quant_hy41",
    "roce_oneshot_allreduce_rmsnorm_ihc_boundary_h3072_hc4_bf16",
    "router_gemm_topk16_512_bf16",
    "dfly_lc_dual_rmsnorm_cat_bf16",
    "dfly_conf_survival_gate_f32",
    "dfly_out_proj_add_top2_ptpc_bf16",
    "dfly_out_proj_add_top8_ptpc_bf16",
    "dfly_combine_top8_bush_step0_pack",
    "dfly_extract_alt1_top2_pack",
    "dfly_update_step1_phase_gate",
    "dfly_combine_top8_prob_bush_pack",
    "set_stream_l2_persisting_hy41",
):
    assert hasattr(torch.ops.hy41_sm121, op_name), f"missing op {op_name}"

import vllm.weightless
import vllm.utils.cpu_affinity as hy_aff
import vllm.models.hy_v4_flash.glp as hy_glp
import vllm.models.hy_v4_flash.tilelang_glp as hy_tl_glp
import vllm.models.hy_v4_flash.nvidia.l2_discard as hy_l2
import vllm.models.hy_v4_flash.nvidia.sm121_ops as hy_sm121
import vllm.models.hy_v4_flash.nvidia.prefill_moe_fp4 as hy_pf_moe
import vllm.models.hy_v4_flash.nvidia.sparkspec_core as hy_sparkspec
import vllm.models.hy_v4_flash.nvidia.ytree_hy41 as hy_ytree
import vllm.models.hy_v4_flash.nvidia.copy_hy41 as hy_copy
import vllm.models.hy_v4_flash.nvidia.sparse_prob_draft as hy_sp_draft
import vllm.models.hy_v4_flash.nvidia.startup_accel as hy_startup
import vllm.models.hy_v4_flash.nvidia.dfly_aci as hy_dfly_aci
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.models.hy_v4_flash.nvidia.model_state import HYV4FlashModelState
assert issubclass(HYV4FlashModelState, DeepseekV41ModelState)
assert hy_tl_glp._pick_threads(3072, 8) == 384
print("spark-hy41 standalone build checks passed")
PY

ARG VLLM_REV=wave0-tuned
LABEL local.hy41.revision="${VLLM_REV}"
