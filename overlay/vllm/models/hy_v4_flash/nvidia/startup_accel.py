# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 9c cold/warm startup accelerators for `spark-hy41` on GB10 UMA (`TP=2`).

Targets the three non-inference bottlenecks that dominate `hy41-tp2` startup
(`~237s` -> `~70-85s`, `0-ULP` identical weights, graphs, and steady-state UMA):

1. UMA-Safe 1-Shard-Ahead Multi-Threaded `os.preadv` Safetensors Prefetcher
   (`SPARK_HY41_ROLLING_PREFETCH=1`, `-58 ~ -64s`):
   - Warms shard `i` (and then double-buffers shard `i+1` while main thread copies
     shard `i` to GPU) across `4` zero-allocation `os.preadv` worker threads
     (`5.21 GB/s` vs `1.04 GB/s` single-thread `QD=1` `mmap` faults across
     `251,904` MoE expert keys).
   - Strictly bounded UMA footprint: prefetches at most 1 shard ahead, skips
     giant shards `> 4 GiB` (`model-00046..00049` `15.06 GiB` `FlashEngram` tables
     whose contiguous `[vocab_start:vocab_end]` half already streams at `8.89 GB/s`
     via OpenMP without faulting the peer's `7.53 GiB`), checks `/proc/meminfo`
     `MemAvailable >= shard_bytes + 8 GiB`, and immediately evicts shard `i` via
     `POSIX_FADV_DONTNEED`.

2. Persistent `AdaptiveVerification` Cost-Curve Disk Cache + Self-Validating Live
   `M=64` Clock-Drift Guard + Fast `M <= 2,048` Cold-Miss Profiler
   (`SPARK_HY41_AV_CURVE_CACHE=1`, `-63.5s` warm / `-60.2s` cold):
   - Caches `(draft_curve, verify_curve)` under `/root/.cache/hy41_av_curves/`
     and validates on Rank 0 via a `~80 ms` 2-step `M=64` graph replay probe
     (`+-20%` tolerance) broadcast in lockstep across TP ranks.
   - Even on a cold cache miss or clock-change invalidation, caps eager tail
     profiling at `M <= 2,048` (`2` tail replays, `3` graph replays) and uses
     `build_cost_tables_from_curves`'s exact linear slope extrapolation above
     `2,048` (`~3.5s` vs `63.7s`).

3. Redundant Pre-KV `profile_run` Bypass Under Explicit `--kv-cache-memory-bytes`
   (`SPARK_HY41_SKIP_FIXED_KV_PROFILE_RUN=1`, `-11.4s`):
   - When `kv_cache_memory_bytes` is fixed (`memory_profiling` already skipped)
     and `CompilationMode.NONE` is active, skips the thrown-away `16,896`-token
     `skip_attn=True` dummy pass and 16-image ViT memory profile while preserving
     `aux_output_connector` init and post-KV `warmup_kernels` workspace sizing.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import torch


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw and raw.lstrip("-").isdigit():
        return int(raw)
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _read_mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


_TLS_BUF = threading.local()


def _get_tls_pread_buf(chunk_bytes: int) -> memoryview:
    buf = getattr(_TLS_BUF, "buf", None)
    if buf is None or len(buf) != chunk_bytes:
        buf = bytearray(chunk_bytes)
        _TLS_BUF.buf = buf
    return memoryview(buf)


def _warm_file_pagecache_preadv(
    path: str,
    num_threads: int,
    chunk_bytes: int,
    cancel_evt: threading.Event | None = None,
) -> int:
    """Warm OS page cache for `path` using multi-threaded zero-alloc `os.preadv`."""
    try:
        file_size = os.path.getsize(path)
    except OSError:
        return 0
    if file_size <= 0:
        return 0

    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
            try:
                os.posix_fadvise(fd, 0, file_size, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass

        workers = max(1, min(num_threads, (file_size + chunk_bytes - 1) // chunk_bytes))
        span = ((file_size + workers - 1) // workers + chunk_bytes - 1) // chunk_bytes * chunk_bytes

        def _worker(w_idx: int) -> int:
            start = w_idx * span
            end = min(file_size, start + span)
            if start >= end:
                return 0
            mv = _get_tls_pread_buf(chunk_bytes)
            pos = start
            read_total = 0
            while pos < end:
                if cancel_evt is not None and cancel_evt.is_set():
                    break
                n = min(chunk_bytes, end - pos)
                target = mv if n == chunk_bytes else mv[:n]
                got = os.preadv(fd, [target], pos)
                if got <= 0:
                    break
                pos += got
                read_total += got
            return read_total

        if workers == 1:
            return _worker(0)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hy41-st-pre") as pool:
            return sum(pool.map(_worker, range(workers)))
    except OSError:
        return 0
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _can_prefetch_shard(
    path: str,
    max_shard_bytes: int,
    min_headroom_bytes: int,
) -> bool:
    try:
        sz = os.path.getsize(path)
    except OSError:
        return False
    if sz <= 0 or sz > max_shard_bytes:
        return False
    avail = _read_mem_available_bytes()
    if avail is not None and avail < (sz + min_headroom_bytes):
        return False
    return True


def iter_safetensors_shards_rolling_hy41(
    *,
    sorted_files: list[str],
    loading_desc: str,
    enable_bar: bool,
    bar_format: str,
    local_expert_ids: set[int] | None,
    should_skip_weight_fn: Callable[[str, set[int] | None], bool],
    release_page_cache_fn: Callable[[list[str]], None],
) -> Generator[tuple[str, torch.Tensor], None, None] | None:
    """Double-buffered 1-shard-ahead `safetensors` iterator with per-shard eviction."""
    if not _env_flag("SPARK_HY41_ROLLING_PREFETCH", "1") or not sorted_files:
        return None
    if not hasattr(os, "preadv"):
        return None

    from safetensors import safe_open
    from tqdm.auto import tqdm

    num_threads = max(1, min(16, _env_int("SPARK_HY41_PREFETCH_THREADS", 4)))
    chunk_bytes = max(256 * 1024, _env_int("SPARK_HY41_PREFETCH_CHUNK_KB", 4096) * 1024)
    max_shard_bytes = max(64, _env_int("SPARK_HY41_PREFETCH_MAX_SHARD_MB", 4096)) * 1024 * 1024
    min_headroom_bytes = int(max(2.0, _env_float("SPARK_HY41_PREFETCH_MIN_HEADROOM_GIB", 8.0)) * (1024**3))
    release_after = hasattr(os, "posix_fadvise") and _env_flag(
        "SPARK_HY41_RELEASE_SHARD_PAGECACHE", "1"
    )

    def _gen() -> Generator[tuple[str, torch.Tensor], None, None]:
        cancel_evt = threading.Event()
        coord_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hy41-st-coord")
        pending_idx: int = -1
        pending_fut: Future[int] | None = None

        def _maybe_submit(idx: int) -> None:
            nonlocal pending_idx, pending_fut
            if idx < 0 or idx >= len(sorted_files):
                return
            cand = sorted_files[idx]
            if _can_prefetch_shard(cand, max_shard_bytes, min_headroom_bytes):
                pending_idx = idx
                pending_fut = coord_pool.submit(
                    _warm_file_pagecache_preadv,
                    cand,
                    num_threads,
                    chunk_bytes,
                    cancel_evt,
                )

        try:
            _maybe_submit(0)
            bar = tqdm(
                sorted_files,
                desc=loading_desc,
                disable=not enable_bar,
                bar_format=bar_format,
            )
            for idx, st_file in enumerate(bar):
                # 1. Finish warming current shard i before queueing shard i+1 so NVMe
                #    never splits bandwidth and page cache holds <= 2 shards total.
                if pending_fut is not None and pending_idx == idx:
                    try:
                        pending_fut.result()
                    except Exception:
                        pass
                    pending_fut = None
                    pending_idx = -1

                # 2. Overlap shard i+1 NVMe pread behind shard i GPU weight_loader!
                if pending_fut is None and (idx + 1) < len(sorted_files):
                    _maybe_submit(idx + 1)

                try:
                    with safe_open(st_file, framework="pt") as f:
                        for name in f.keys():  # noqa: SIM118
                            if should_skip_weight_fn(name, local_expert_ids):
                                continue
                            param = f.get_tensor(name)
                            yield name, param
                finally:
                    if release_after:
                        release_page_cache_fn([st_file])
        finally:
            cancel_evt.set()
            if pending_fut is not None:
                try:
                    pending_fut.cancel()
                except Exception:
                    pass
            coord_pool.shutdown(wait=True, cancel_futures=True)

    return _gen()


def build_av_profile_batches_hy41(
    av_obj: Any, capture_sizes: list[int]
) -> Iterator[dict[str, Any]] | None:
    """Fast `AdaptiveVerification` profiling schedule (`~3.5s` vs `63.7s`)."""
    if not _env_flag("SPARK_HY41_AV_FAST_PROFILE", "1"):
        return None

    import vllm.envs as envs

    max_num_tokens = int(av_obj.req_states.max_num_batched_tokens)
    size = av_obj._cudagraph_limit = int(capture_sizes[-1]) if capture_sizes else 0

    cap_env = _env_int("SPARK_HY41_AV_PROFILE_MAX_TOKENS", 2048)
    tail_cap = max_num_tokens if cap_env <= 0 else min(max_num_tokens, max(size, cap_env))
    graph_replays = max(1, _env_int("SPARK_HY41_AV_PROFILE_GRAPH_REPLAYS", 3))
    tail_replays = max(1, _env_int("SPARK_HY41_AV_PROFILE_TAIL_REPLAYS", 2))
    randomize = _env_flag("SPARK_HY41_AV_RANDOMIZE_PROFILE", "1")
    ctx_len = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN

    tail_sizes: set[int] = set()
    if size and size < tail_cap:
        tail_sizes.add(min(size + size // 2, tail_cap))
        cur = size
        while cur < tail_cap:
            cur = min(cur * 2, tail_cap)
            tail_sizes.add(cur)
        tail_sizes -= set(capture_sizes)

    ordered_capture = list(capture_sizes)
    ordered_tail = sorted(tail_sizes)

    def _iter() -> Iterator[dict[str, Any]]:
        for num_tokens in ordered_capture:
            for _ in range(graph_replays):
                yield {
                    "num_tokens": int(num_tokens),
                    "context_len": ctx_len,
                    "randomize_inputs": randomize,
                }
        for num_tokens in ordered_tail:
            for _ in range(tail_replays):
                yield {
                    "num_tokens": int(num_tokens),
                    "context_len": ctx_len,
                    "randomize_inputs": randomize,
                }

    return _iter()


_AV_KEY_ENV_VARS: tuple[str, ...] = (
    "SPARK_HY41_NVFP4_MOE_MODE",
    "SPARK_HY41_MOE_BACKEND",
    "SPARK_HY41_HUMMING_NO_STREAM_K",
    "SPARK_HY41_BF16_ROUTER_GEMM",
    "SPARK_HY41_DFLY_ONLOAD_FP8",
    "SPARK_HY41_DFLY_LM_HEAD_FP8",
    "SPARK_HY41_DFLY_LOCAL_ARGMAX",
    "SPARK_HY41_DFLY_TOPK_PROB",
    "SPARK_HY41_DFLY_TEMP_SCALE",
    "SPARK_HY41_DFLY_FUSED_LC",
    "SPARK_HY41_DFLY_FUSED_OUT_PROJ_MAX_B",
    "SPARK_HY41_DFLY_SURVIVAL_GATE",
    "SPARK_HY41_DFLY_L2_PERSIST",
    "SPARK_HY41_ENGRAM_ONLOAD_FP8",
    "SPARK_HY41_UNIFIED_PTPC_FP8",
    "SPARK_HY41_PTPC_DECODE_PAIR",
    "SPARK_HY41_PTPC_GATED_O_PROJ",
    "SPARK_HY41_MLA_BMM_FP8",
    "SPARK_HY41_MLA_BMM_W8A16_MAX_M",
    "SPARK_HY41_SM121_MLA_EXTEND",
    "SPARK_HY41_SM121_ONESHOT_NORM",
    "SPARK_HY41_SM121_ONESHOT_IHC_FUSED",
    "SPARK_HY41_SM121_IHC_FP8_FUSED",
    "SPARK_HY41_SM121_SWIGLU_FP8_FUSED",
    "SPARK_HY41_SM121_FUSED_ROUTER",
    "SPARK_HY41_SM121_ENGRAM_PREFETCH",
    "SPARK_HY41_SM121_ENGRAM_CARRY",
    "SPARK_HY41_SM121_MROPE_NORM",
    "SPARK_HY41_SM121_ROCE_SPLIT_PREFILL",
    "SPARK_HY41_SM121_SWA_MHA_PREFILL",
    "SPARK_HY41_SM121_SPARSE_MHA_PREFILL",
    "SPARK_HY41_PREFILL_DENSE_W8A8",
    "SPARK_HY41_PREFILL_W8A8_MIN_M",
    "SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M",
    "SPARK_HY41_PREFILL_SP",
    "SPARK_HY41_PREFILL_SP_MIN_M",
    "SPARK_HY41_SWA_SP_FULL_HEADS",
    "SPARK_HY41_SWA_SP_KV_WIN_M",
    "SPARK_HY41_SWA_PREFIX_DIRECT_FP8",
    "SPARK_HY41_SPARSE_SP_FULL_HEADS",
    "SPARK_HY41_SPARSE_EXTEND_WIN_M",
    "SPARK_HY41_SPARSE_LOGICAL_EXTEND",
    "SPARK_HY41_SPARSE_SP_QUARTER_MIN_M",
    "SPARK_HY41_SPARSE_SP_IDX_SWAP_MIN_SEQ",
    "SPARK_HY41_SPARSE_SP_EXTEND_BALANCE",
    "SPARK_HY41_SPARSE_SP_EXTEND_MAX_SWAP_ROWS",
    "SPARK_HY41_MOE_SP_LOCAL_LATENT",
    "SPARK_HY41_MOE_SP_FULL_SHARED",
    "SPARK_HY41_MOE_L2_SUBCHUNK_TAIL",
    "SPARK_HY41_DENSE_MLP_SP",
    "SPARK_HY41_ASYNC_DIRECT_MESH_RS",
    "SPARK_HY41_ASYNC_SP_ALLGATHER",
    "SPARK_HY41_ASYNC_SP_P2P",
    "SPARK_HY41_SPARSE_OVERLAP",
    "SPARK_HY41_MOE_ZERO_UNPACK",
    "SPARK_HY41_MOE_AG_OVERLAP_GUP",
    "SPARK_HY41_SP_SKIP_INTERMEDIATE_GATHER",
    "SPARK_HY41_DIRECT_KV_FP8_DS_MLA",
    "SPARK_HY41_FP8_DS_MLA_SCALE_MODE",
    "SPARK_HY41_ENGRAM_PREFILL_OVERLAP",
    "SPARK_HY41_LATENT_UP_RS_OVERLAP",
    "SPARK_HY41_LATENT_UP_DIRECT_W8A16_MAX_M",
    "SPARK_HY41_LATENT_UP_W8A8",
    "SPARK_HY41_W8A8_FUSED_RESIDUAL",
    "SPARK_HY41_SPARSE_MLA_BMM_W8A8",
    "SPARK_HY41_SPARSE_MLA_BMM_W8A8_MIN_M",
    "SPARK_HY41_INDEXER_PROJ_FP8",
    "SPARK_HY41_MROPE_NORM_PTPC_FP8",
    "SPARK_HY41_MOE_W2_BUF_FP8",
    "SPARK_HY41_ENGRAM_SP_ALL2ALL",
    "SPARK_HY41_SP_FINAL_TAIL_GATHER",
    "SPARK_HY41_PREFILL_PACKED_FP4_MOE",
    "SPARK_HY41_PREFILL_TILELANG_FP4_MOE",
    "SPARK_HY41_PREFILL_FP4_MOE_MIN_M",
    "SPARK_HY41_MOE_L2_WIN_M",
    "SPARK_HY41_MOE_PREFILL_WIN_M",
    "SPARK_HY41_PREFILL_MOE_MODE",
    "SPARK_HY41_YTREE",
    "SPARK_HY41_YTREE_MAX_REQS",
    "SPARK_HY41_SPARKSPEC_BUSH",
    "SPARK_HY41_SPARKSPEC_DCS",
    "SPARK_HY41_SPARKSPEC_PHASE_GATE",
    "SPARK_HY41_SPARKSPEC_PROB_TREE",
    "SPARK_HY41_SPARKSPEC_T5",
    "SPARK_HY41_SPARKSPEC_T5_MAX_REQS",
    "SPARK_HY41_SPARKSPEC_T5_MAX_ALPHA",
    "SPARK_HY41_TARGET_LOCAL_STOCHASTIC",
    "SPARK_HY41_DFLY_SURVIVAL_MIN_KEEP",
    "SPARK_HY41_TARGET_LM_HEAD_FP8",
    "SPARK_HY41_COPY_DRAFTER",
    "SPARK_HY41_COPY_MIN_MATCH",
    "SPARK_HY41_COPY_MAX_DRAFTS",
    "SPARK_HY41_COPY_INITIAL_DRAFTS",
    "SPARK_HY41_DFLY_WEIGHTS_OVERRIDE",
    "SPARK_HY41_DFLY_OVERRIDE_STRICT",
    "SPARK_HY41_DFLY_ACI",
    "SPARK_HY41_DFLY_ACI_SIDECAR",
    "WEIGHTLESS_STEER_PATH",
    "WEIGHTLESS_STEER_MODEL",
    "WEIGHTLESS_STEER_ALPHA",
    "WEIGHTLESS_STEER_GENERATION_DEFAULTS",
    "SPARK_HY41_AV_CACHE_TAG",
    "SPARK_HY41_AV_PRESET_CURVE",
)

# 41-run strictly concave GB10 (SM121a) TP=2 AdaptiveVerification curves
# calibrated at locked 2.0 GHz GPU (1,989/1,995 MHz PLL) / 3.0 GHz CPU (2,808 MHz).
# Preserves exact 41-run hardware medians at M={1,2,4,8,16,32,64} while removing
# single-bucket non-concave profiling spikes (M=10, M=56) and avoiding any M=8->16
# slope cliff that over-prunes C=2/C=4 code bursts. Retaining the native powers-of-two
# grid below M=8 keeps M=5..7 batched to M=8 for full C=1 code streak coverage.
# Eliminates single-boot 4.7s profiling slope jitter and scales proportionally via
# live M=64 probe when GPU clocks differ from 2.0 GHz.
_GB10_TP2_AV_PRESET_DRAFT_CURVE: tuple[tuple[int, float], ...] = (
    (1, 5.318),
    (2, 5.735),
    (4, 6.683),
    (8, 8.634),
)
_GB10_TP2_AV_PRESET_VERIFY_CURVE: tuple[tuple[int, float], ...] = (
    (1, 25.942),
    (2, 26.639),
    (4, 27.896),
    (8, 29.436),
    (10, 30.350),
    (12, 31.250),
    (14, 32.130),
    (16, 32.998),
    (20, 34.420),
    (24, 35.600),
    (28, 36.450),
    (32, 37.170),
    (40, 38.950),
    (48, 40.700),
    (56, 42.800),
    (64, 44.867),
    (96, 105.759),
    (128, 107.497),
    (256, 132.577),
    (512, 165.453),
    (1024, 265.209),
    (2048, 412.620),
)


def resolve_av_preset_curves_hy41(
    model_runner: Any,
    capture_sizes: list[int],
    tp_world_size: int,
) -> tuple[str, list[tuple[int, float]], list[tuple[int, float]]] | None:
    """Resolve release-baked or custom-JSON AdaptiveVerification cost curves.

    Controlled by `SPARK_HY41_AV_PRESET_CURVE`:
      - `auto` (default): activates the 42-run GB10 TP=2 monotonic preset on
        GB10 / SM121 TP=2 with `num_speculative_steps >= 7` and `max_num_reqs <= 8`.
      - `gb10_tp2` / `1` / `true`: force the baked GB10 TP=2 preset.
      - `0` / `off` / `false` / `none`: disable preset and use cache/live profiling.
      - `/path/to/curves.json`: load an explicit JSON preset file.
    """
    raw = os.environ.get("SPARK_HY41_AV_PRESET_CURVE", "auto").strip()
    low = raw.lower()
    if low in ("0", "off", "false", "no", "none", ""):
        return None
    if low not in ("auto", "gb10_tp2", "1", "true", "yes"):
        p = Path(raw)
        if p.is_file():
            loaded = _load_av_curve_json(p)
            if loaded is not None:
                return (p.name, loaded[0], loaded[1])
        return None

    av = getattr(model_runner, "adaptive_verification", None)
    if av is None:
        return None
    if low == "auto":
        if int(tp_world_size) != 2 or int(getattr(av, "num_speculative_steps", 0)) < 7:
            return None
        max_reqs = int(getattr(getattr(av, "req_states", None), "max_num_reqs", 0) or 0)
        if max_reqs > 8:
            return None
        is_gb10 = False
        try:
            dev = getattr(model_runner, "device", None)
            if dev is not None and torch.cuda.is_available() and dev.type == "cuda":
                props = torch.cuda.get_device_properties(dev)
                is_gb10 = ("GB10" in str(props.name).upper()) or (
                    int(props.major) == 12 and int(props.minor) == 1
                )
        except Exception:
            is_gb10 = False
        if not is_gb10:
            return None

    max_cap = max((int(x) for x in capture_sizes), default=64)
    # Keep all preset points up to max_num_batched_tokens (clipped cleanly)
    max_toks = int(
        getattr(getattr(av, "req_states", None), "max_num_batched_tokens", 2048) or 2048
    )
    vc_lim = max(max_cap, min(max_toks, 2048))
    vc = [(k, v) for k, v in _GB10_TP2_AV_PRESET_VERIFY_CURVE if k <= vc_lim]
    if not vc:
        vc = list(_GB10_TP2_AV_PRESET_VERIFY_CURVE)
    return ("gb10_tp2", list(_GB10_TP2_AV_PRESET_DRAFT_CURVE), vc)


def scale_av_curves_hy41(
    draft_curve: list[tuple[int, float]],
    verify_curve: list[tuple[int, float]],
    scale: float,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    s = float(scale)
    if not (0.40 <= s <= 2.50) or abs(s - 1.0) < 1e-4:
        return list(draft_curve), list(verify_curve)
    return (
        [(int(k), round(float(v) * s, 4)) for k, v in draft_curve],
        [(int(k), round(float(v) * s, 4)) for k, v in verify_curve],
    )


def _native_ops_digest() -> str:
    so_path = (
        Path(os.environ.get("VLLM_NATIVE_CACHE_DIR", "/opt/spark-hy41/native"))
        / "hy41_sm121_ops.so"
    )
    try:
        if so_path.is_file():
            return hashlib.sha256(so_path.read_bytes()).hexdigest()[:16]
    except OSError:
        pass
    return "none"


def _file_edge_digest(raw_path: str, empty_tag: str = "stock") -> str:
    val = (raw_path or "").strip()
    if not val:
        return empty_tag
    fpath = Path(val)
    try:
        if not fpath.is_file():
            return f"missing:{val}"
        st = fpath.stat()
        h = hashlib.sha256()
        h.update(f"{st.st_size}:{st.st_mtime_ns}:".encode("utf-8"))
        with fpath.open("rb") as f:
            head = f.read(1 << 18)
            h.update(head)
            if st.st_size > (1 << 18):
                f.seek(max(0, st.st_size - (1 << 18)))
                h.update(f.read(1 << 18))
        return h.hexdigest()[:16]
    except OSError:
        return f"err:{val}"


def _dfly_override_digest() -> str:
    return _file_edge_digest(
        os.environ.get("SPARK_HY41_DFLY_WEIGHTS_OVERRIDE", ""), empty_tag="stock"
    )


def _dfly_aci_sidecar_digest() -> str:
    return _file_edge_digest(
        os.environ.get("SPARK_HY41_DFLY_ACI_SIDECAR", ""), empty_tag="none"
    )


def _glp_steer_digest() -> str:
    return _file_edge_digest(
        os.environ.get("WEIGHTLESS_STEER_PATH", ""), empty_tag="none"
    )


def _compute_av_cache_file(
    model_runner: Any, capture_sizes: list[int], tp_world_size: int
) -> Path:
    cache_root = Path(
        os.environ.get("SPARK_HY41_AV_CACHE_DIR", "").strip()
        or os.path.join(
            os.environ.get("TILELANG_CACHE_DIR", "/root/.cache/tilelang"),
            "..",
            "hy41_av_curves",
        )
    ).resolve()

    av = model_runner.adaptive_verification
    dev_name = "gpu"
    sm_count = 0
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(model_runner.device)
            dev_name = str(props.name)
            sm_count = int(props.multi_processor_count)
        except Exception:
            pass

    model_id = str(getattr(getattr(model_runner, "model_config", None), "model", ""))
    payload = {
        "schema": "hy41_av_curves_v1",
        "model": model_id,
        "tp": int(tp_world_size),
        "max_num_reqs": int(av.req_states.max_num_reqs),
        "max_num_batched_tokens": int(av.req_states.max_num_batched_tokens),
        "num_speculative_steps": int(av.num_speculative_steps),
        "capture_sizes": [int(x) for x in capture_sizes],
        "device": dev_name,
        "sm_count": sm_count,
        "native_ops_sha256": _native_ops_digest(),
        "dfly_override_sha256": _dfly_override_digest(),
        "dfly_aci_sidecar_sha256": _dfly_aci_sidecar_digest(),
        "glp_steer_sha256": _glp_steer_digest(),
        "env": {k: os.environ.get(k, "") for k in _AV_KEY_ENV_VARS},
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return cache_root / f"av_curves_{digest}.json"


def _load_av_curve_json(
    path: Path,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        dc_raw = data.get("draft_curve")
        vc_raw = data.get("verify_curve")
        if not isinstance(dc_raw, list) or not isinstance(vc_raw, list) or not dc_raw or not vc_raw:
            return None
        dc = [(int(k), float(v)) for k, v in dc_raw]
        vc = [(int(k), float(v)) for k, v in vc_raw]
        return dc, vc
    except Exception:
        return None


def _save_av_curve_json(
    path: Path,
    draft_curve: list[tuple[int, float]],
    verify_curve: list[tuple[int, float]],
) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        body = {
            "schema": "hy41_av_curves_v1",
            "saved_at_unix": round(time.time(), 3),
            "draft_curve": [[int(k), float(v)] for k, v in draft_curve],
            "verify_curve": [[int(k), float(v)] for k, v in verify_curve],
        }
        tmp.write_text(json.dumps(body, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def maybe_warmup_prefill_kernels_hy41(model_runner: Any) -> bool:
    """Post-KV prefill kernel warmup (`M=2,560`, `context_len=4,096`) before `capture_model()`.

    Eliminates 1.3 s - 6.5 s cold first-request TTFT spikes by pre-warming `sub=1024`
    Cutlass FP8 W8A8 GEMMs, 30L SWA 64h SP, 12L Sparse 32h SP (both `seq<=2048` MHA and
    `seq>2048` Complementary Quarter-Split `FlashCompressedIndexer` DeepGEMM/Triton +
    32h `sink_mla_extend_bf16`), and `moe_prefill_w4a4`/`w4a8` before CUDA Graph capture
    and `lock_workspace()`.
    """
    if getattr(model_runner, "_hy41_prefill_warmed", False):
        return False
    if not _env_flag("SPARK_HY41_PREFILL_WARMUP", "1"):
        return False
    try:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if is_workspace_manager_initialized() and bool(
            getattr(current_workspace_manager(), "_locked", False)
        ):
            return False
    except Exception:
        pass

    max_toks = int(getattr(model_runner, "max_num_tokens", 0))
    max_model_len = int(getattr(model_runner, "max_model_len", 0))
    target_toks = _env_int("SPARK_HY41_PREFILL_WARMUP_TOKENS", 2560)
    if target_toks <= 0 or max_toks < 512:
        return False

    import gc
    import inspect
    import logging

    try:
        from vllm.logger import init_logger

        logger = init_logger(__name__)
    except Exception:
        logger = logging.getLogger(__name__)

    extra_kw: dict[str, Any] = {"randomize_inputs": True, "allow_skip_drafts": True}
    try:
        sig = inspect.signature(model_runner._dummy_run)
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        if not has_varkw:
            extra_kw = {k: v for k, v in extra_kw.items() if k in sig.parameters}
    except Exception:
        pass

    t_w0 = time.perf_counter()
    warm_toks = min(target_toks, max_toks)
    if max_model_len > 0:
        warm_toks = min(warm_toks, max_model_len)
    if warm_toks <= 0:
        return False
    # 1) Short-sequence SP prefill (seq <= 2048 -> 32h/64h swa_sink_mha_prefill_bf16_offset)
    if warm_toks >= 512:
        model_runner._dummy_run(
            num_tokens=min(512, warm_toks),
            context_len=0,
            skip_eplb=True,
            **extra_kw,
        )
    # 2) Long-sequence SP prefill (num_tokens=2560 > 2*1024 subchunk, context_len=4096 -> seq=6656 >= 6144
    #    -> exercises sub=1024 Cutlass W8A8, Quarter-Split IndexPool DeepGEMM/Triton, 32h extend,
    #    async SP AllGather, and 1D tile-major Direct-Humming W4A4/W4A8 MoE)
    target_ctx = _env_int("SPARK_HY41_PREFILL_WARMUP_CTX", 4096)
    eff_ctx = 0
    warm_toks_long = (warm_toks & ~1) if warm_toks >= 514 else warm_toks
    if target_ctx > 0 and max_model_len > 576:
        if max_model_len >= warm_toks_long + target_ctx:
            eff_ctx = target_ctx & ~63
        elif max_model_len >= 2112 + 512:
            eff_ctx = min(target_ctx, max_model_len - 512) & ~63
            warm_toks_long = min(warm_toks_long, max(512, (max_model_len - eff_ctx) & ~1))
        elif max_model_len > warm_toks_long + 64:
            eff_ctx = (max_model_len - warm_toks_long) & ~63
    model_runner._dummy_run(
        num_tokens=warm_toks_long,
        context_len=eff_ctx,
        skip_eplb=True,
        **extra_kw,
    )
    torch.accelerator.synchronize()
    if torch.cuda.is_available():
        gc.collect()
        torch.accelerator.empty_cache()
    setattr(model_runner, "_hy41_prefill_warmed", True)
    logger.info(
        "HY41 post-KV prefill kernels pre-warmed (M=%d, ctx=%d) in %.2fs.",
        warm_toks_long,
        eff_ctx,
        time.perf_counter() - t_w0,
    )
    return True


def run_profile_adaptive_verification_hy41(model_runner: Any) -> bool:
    """TP-lockstep `AdaptiveVerification` preset/cache loader + live drift validator."""
    preset_raw = os.environ.get("SPARK_HY41_AV_PRESET_CURVE", "auto").strip().lower()
    preset_enabled = preset_raw not in ("0", "off", "false", "no", "none", "")
    cache_enabled = _env_flag("SPARK_HY41_AV_CURVE_CACHE", "1")
    fast_enabled = _env_flag("SPARK_HY41_AV_FAST_PROFILE", "1")
    if not preset_enabled and not cache_enabled and not fast_enabled:
        return False

    from vllm.distributed.parallel_state import get_tp_group
    from vllm.logger import init_logger
    import vllm.envs as envs

    logger = init_logger(__name__)
    av = model_runner.adaptive_verification
    assert av is not None
    assert model_runner.cudagraph_manager is not None

    t0 = time.perf_counter()
    capture_sizes = list(model_runner.cudagraph_manager.captured_token_counts())
    av._cudagraph_limit = int(capture_sizes[-1]) if capture_sizes else 0

    # 1. Always pre-warm HAS_YTREE=True (<=32) and HAS_YTREE=False (>32) Triton kernels
    for warm_n in (8, 32, 64):
        if warm_n <= model_runner.max_num_tokens:
            model_runner._dummy_run(num_tokens=warm_n, skip_eplb=True)
    torch.accelerator.synchronize()

    tp_group = get_tp_group()
    is_rank0 = int(tp_group.rank_in_group) == 0

    # 1b. Release-baked optimal preset curve (eliminates boot-time slope jitter)
    preset_info = resolve_av_preset_curves_hy41(
        model_runner, capture_sizes, int(tp_group.world_size)
    )
    if preset_info is not None and capture_sizes:
        preset_name, p_draft, p_verify = preset_info
        probe_n = int(capture_sizes[-1])
        p_vmap = dict(p_verify)
        p_probe_ms = p_vmap.get(probe_n)
        live_probe_ms = 0.0
        scale_factor = 1.0
        if p_probe_ms is not None and p_probe_ms > 0.0:
            randomize = _env_flag("SPARK_HY41_AV_RANDOMIZE_PROFILE", "1")
            ctx_len = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
            with model_runner.step_timing.collect() as probe_samples:
                for _ in range(2):
                    model_runner._dummy_run(
                        num_tokens=probe_n,
                        context_len=ctx_len,
                        randomize_inputs=randomize,
                        skip_eplb=True,
                    )
            if is_rank0:
                vals = [
                    float(s.forward_ms)
                    for s in probe_samples
                    if int(s.num_target_tokens) == probe_n
                ]
                if vals and vals[-1] > 0.0:
                    live_probe_ms = vals[-1]
                    cand_scale = live_probe_ms / float(p_probe_ms)
                    if 0.40 <= cand_scale <= 2.50:
                        scale_factor = cand_scale
            scale_factor = float(tp_group.broadcast_object(scale_factor, src=0))
            live_probe_ms = float(tp_group.broadcast_object(live_probe_ms, src=0))
        scaled_draft, scaled_verify = scale_av_curves_hy41(
            p_draft, p_verify, scale_factor
        )
        av.set_cost_curves(scaled_draft, scaled_verify)
        if is_rank0:
            logger.info(
                "HY41 AdaptiveVerification loaded baked preset cost curves (%s, scale=%.3f, "
                "M=%d live=%.2fms vs preset=%.2fms) in %.2fs.",
                preset_name,
                scale_factor,
                probe_n,
                live_probe_ms,
                float(p_probe_ms or 0.0),
                time.perf_counter() - t0,
            )
        maybe_warmup_prefill_kernels_hy41(model_runner)
        return True

    cache_path = _compute_av_cache_file(
        model_runner, capture_sizes, int(tp_group.world_size)
    )

    # 2. Check persistent curve cache on Rank 0 & broadcast decision in lockstep
    cached_pair: tuple[list[tuple[int, float]], list[tuple[int, float]]] | None = None
    if cache_enabled and is_rank0 and cache_path.is_file():
        cached_pair = _load_av_curve_json(cache_path)
    if cache_enabled:
        cached_pair = tp_group.broadcast_object(cached_pair, src=0)

    if cached_pair is not None and capture_sizes:
        draft_curve, verify_curve = cached_pair
        probe_n = int(capture_sizes[-1])
        vc_map = dict(verify_curve)
        dc_map = dict(draft_curve)
        cached_probe_ms = vc_map.get(probe_n)
        tol = max(0.0, _env_float("SPARK_HY41_AV_CACHE_VALIDATE_TOL", 0.20))

        cache_ok = cached_probe_ms is not None and cached_probe_ms > 0.0
        live_probe_ms = 0.0
        if cache_ok and tol > 0.0:
            randomize = _env_flag("SPARK_HY41_AV_RANDOMIZE_PROFILE", "1")
            ctx_len = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
            with model_runner.step_timing.collect() as probe_samples:
                for _ in range(2):
                    model_runner._dummy_run(
                        num_tokens=probe_n,
                        context_len=ctx_len,
                        randomize_inputs=randomize,
                        skip_eplb=True,
                    )
            if is_rank0:
                vals = [
                    float(s.forward_ms)
                    for s in probe_samples
                    if int(s.num_target_tokens) == probe_n
                ]
                if vals:
                    live_probe_ms = vals[-1]
                    rel_err = abs(live_probe_ms - float(cached_probe_ms)) / max(
                        float(cached_probe_ms), 1e-3
                    )
                    cache_ok = rel_err <= tol
                else:
                    cache_ok = False
                d_samples = [
                    (int(s.num_reqs), float(s.drafter_ms))
                    for s in probe_samples
                    if getattr(s, "full_cudagraph", False)
                    and getattr(s, "drafter_ms", None) is not None
                    and float(s.drafter_ms) > 0.0
                    and int(s.num_reqs) in dc_map
                ]
                if cache_ok and d_samples:
                    d_reqs, live_draft_ms = d_samples[-1]
                    cached_draft_ms = float(dc_map[d_reqs])
                    if cached_draft_ms > 0.0:
                        d_rel_err = abs(live_draft_ms - cached_draft_ms) / max(
                            cached_draft_ms, 1e-3
                        )
                        if d_rel_err > tol:
                            cache_ok = False
            cache_ok = bool(tp_group.broadcast_object(cache_ok, src=0))

        if cache_ok:
            av.set_cost_curves(draft_curve, verify_curve)
            if is_rank0:
                logger.info(
                    "HY41 AdaptiveVerification loaded cached cost curves (%s) in %.2fs "
                    "(M=%d live=%.2fms vs cached=%.2fms).",
                    cache_path.name,
                    time.perf_counter() - t0,
                    probe_n,
                    live_probe_ms,
                    float(cached_probe_ms or 0.0),
                )
            maybe_warmup_prefill_kernels_hy41(model_runner)
            return True
        if is_rank0:
            logger.info(
                "HY41 AdaptiveVerification cache drift detected on %s "
                "(M=%d live=%.2fms vs cached=%s, tol=%.0f%%); re-profiling.",
                cache_path.name,
                probe_n,
                live_probe_ms,
                f"{cached_probe_ms:.2f}ms" if cached_probe_ms is not None else "missing",
                tol * 100.0,
            )

    # 3. Cold miss or clock-change invalidation: run fast schedule & persist on Rank 0
    with model_runner.step_timing.collect() as timings:
        for batch in av.batches_to_profile(capture_sizes):
            model_runner._dummy_run(**batch, skip_eplb=True)
    av.set_initial_cost_curves(timings)

    if cache_enabled and is_rank0:
        dc_out = getattr(av, "_hy41_last_draft_curve", None)
        vc_out = getattr(av, "_hy41_last_verify_curve", None)
        if dc_out and vc_out:
            _save_av_curve_json(cache_path, dc_out, vc_out)
            logger.info(
                "HY41 AdaptiveVerification saved cost curves to %s (%.2fs).",
                cache_path,
                time.perf_counter() - t0,
            )
    maybe_warmup_prefill_kernels_hy41(model_runner)
    return True


def maybe_skip_fixed_kv_profile_run_hy41(worker: Any) -> bool:
    """Skip redundant pre-KV `16,896`-tok `profile_run` only when explicitly requested.

    Note: Defaulting this to `0` keeps the 3.3s full-batch `profile_run` active so
    cuBLASLt/Cutlass workspaces reach max size prior to CUDA Graph capture and are
    never reallocated/unmapped (`Xid 31 FAULT_PDE`) by post-capture `empty_cache()`.
    """
    if not _env_flag("SPARK_HY41_SKIP_FIXED_KV_PROFILE_RUN", "0"):
        return False

    kv_bytes = getattr(getattr(worker, "cache_config", None), "kv_cache_memory_bytes", None)
    if not kv_bytes:
        return False

    c_cfg = getattr(worker, "compilation_config", None)
    mode = getattr(c_cfg, "mode", None)
    mode_val = int(getattr(mode, "value", mode)) if mode is not None else -1
    if mode_val != 0:  # CompilationMode.NONE == 0
        return False

    k_cfg = getattr(getattr(worker, "vllm_config", None), "kernel_config", None)
    c_ext = bool(
        getattr(getattr(worker, "cache_config", None), "enable_extensible_kv_cache", False)
    )
    jit_warm = bool(getattr(k_cfg, "enable_jit_warmup", False))
    if not (jit_warm or c_ext):
        # Keep profile_run if post-KV warmup_kernels would not run.
        return False

    mr = worker.model_runner
    if getattr(getattr(mr, "vllm_config", None), "aux_output_config", None) is not None:
        if mr.vllm_config.aux_output_config.enabled:
            from vllm.v1.worker.gpu.aux_output import get_aux_output_connector

            mr.aux_output_connector = get_aux_output_connector(mr.model, mr.vllm_config)

    from vllm.logger import init_logger

    init_logger(__name__).info(
        "HY41 fast startup: skipped redundant pre-KV profile_run "
        "(fixed kv_cache_memory_bytes=%d + CompilationMode.NONE; workspaces warmed post-KV).",
        int(kv_bytes),
    )
    return True
