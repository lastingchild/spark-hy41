#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Regression & parity tests for Wave 9c cold/warm startup accelerators."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "overlay"))

from vllm.models.hy_v4_flash.nvidia.startup_accel import (  # noqa: E402
    _GB10_TP2_AV_PRESET_DRAFT_CURVE,
    _GB10_TP2_AV_PRESET_VERIFY_CURVE,
    _compute_av_cache_file,
    _load_av_curve_json,
    _save_av_curve_json,
    build_av_profile_batches_hy41,
    iter_safetensors_shards_rolling_hy41,
    maybe_skip_fixed_kv_profile_run_hy41,
    resolve_av_preset_curves_hy41,
    scale_av_curves_hy41,
)


def test_rolling_safetensors_prefetch_parity() -> None:
    with tempfile.TemporaryDirectory() as td:
        shards: list[str] = []
        expected: dict[str, torch.Tensor] = {}
        for s_idx in range(4):
            sd: dict[str, torch.Tensor] = {}
            for k_idx in range(12):
                key = f"layers.{s_idx}.experts.{k_idx}.weight"
                t = torch.randint(0, 127, (64, 128), dtype=torch.uint8)
                sd[key] = t
                expected[key] = t.clone()
            p = os.path.join(td, f"model-{s_idx + 1:05d}-of-00004.safetensors")
            save_file(sd, p)
            shards.append(p)

        evicted: list[str] = []
        os.environ["SPARK_HY41_ROLLING_PREFETCH"] = "1"
        os.environ["SPARK_HY41_PREFETCH_THREADS"] = "4"
        os.environ["SPARK_HY41_PREFETCH_CHUNK_KB"] = "64"
        os.environ["SPARK_HY41_PREFETCH_MAX_SHARD_MB"] = "4096"
        os.environ["SPARK_HY41_PREFETCH_MIN_HEADROOM_GIB"] = "1.0"

        it = iter_safetensors_shards_rolling_hy41(
            sorted_files=shards,
            loading_desc="Testing rolling prefetch",
            enable_bar=False,
            bar_format="",
            local_expert_ids=None,
            should_skip_weight_fn=lambda name, _ids: name.endswith(".experts.11.weight"),
            release_page_cache_fn=lambda files: evicted.extend(files),
        )
        assert it is not None
        got = {k: v.clone() for k, v in it}
        assert len(got) == 4 * 11, f"expected 44 tensors, got {len(got)}"
        for k, v in got.items():
            assert torch.equal(v, expected[k]), f"mismatch on {k}"
        assert evicted == shards, f"expected per-shard eviction order {shards}, got {evicted}"


def test_av_fast_profile_schedule_and_cache_io() -> None:
    @dataclass
    class _DummyReqStates:
        max_num_reqs: int = 8
        max_num_batched_tokens: int = 16896

    av_dummy = SimpleNamespace(
        req_states=_DummyReqStates(),
        num_speculative_steps=7,
        _cudagraph_limit=0,
    )
    capture_sizes = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64]
    os.environ["SPARK_HY41_AV_FAST_PROFILE"] = "1"
    os.environ["SPARK_HY41_AV_PROFILE_MAX_TOKENS"] = "2048"
    os.environ["SPARK_HY41_AV_PROFILE_GRAPH_REPLAYS"] = "3"
    os.environ["SPARK_HY41_AV_PROFILE_TAIL_REPLAYS"] = "2"

    # Patch minimal vllm.envs stub if running outside container
    if "vllm.envs" not in sys.modules:
        import types

        vllm_pkg = sys.modules.setdefault("vllm", types.ModuleType("vllm"))
        envs_mod = types.ModuleType("vllm.envs")
        envs_mod.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN = 256
        vllm_pkg.envs = envs_mod
        sys.modules["vllm.envs"] = envs_mod

    batches = list(build_av_profile_batches_hy41(av_dummy, capture_sizes) or [])
    sizes_seen = sorted({b["num_tokens"] for b in batches})
    assert av_dummy._cudagraph_limit == 64
    assert sizes_seen[-1] == 2048, f"expected cap at 2048, got {sizes_seen}"
    assert 4096 not in sizes_seen and 16896 not in sizes_seen
    # 20 capture sizes * 3 + 6 tail sizes (96,128,256,512,1024,2048) * 2 = 72 runs (vs 150 incl. 16.9K)
    assert len(batches) == 20 * 3 + 6 * 2, f"unexpected batch count {len(batches)}"

    with tempfile.TemporaryDirectory() as td:
        os.environ["SPARK_HY41_AV_CACHE_DIR"] = td
        mr = SimpleNamespace(
            adaptive_verification=av_dummy,
            device=torch.device("cpu"),
            model_config=SimpleNamespace(model="/models/hy41"),
        )
        cpath = _compute_av_cache_file(mr, capture_sizes, tp_world_size=2)
        dc = [(1, 5.48), (2, 5.92), (4, 6.92), (8, 8.96)]
        vc = [(1, 25.19), (64, 42.05), (1024, 243.55), (2048, 452.31)]
        _save_av_curve_json(cpath, dc, vc)
        loaded = _load_av_curve_json(cpath)
        assert loaded == (dc, vc)


def test_skip_fixed_kv_profile_run_guard() -> None:
    os.environ["SPARK_HY41_SKIP_FIXED_KV_PROFILE_RUN"] = "1"
    worker_skip = SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_memory_bytes=19856883712, enable_extensible_kv_cache=False),
        compilation_config=SimpleNamespace(mode=0),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
            aux_output_config=SimpleNamespace(enabled=False),
        ),
        model_runner=SimpleNamespace(
            vllm_config=SimpleNamespace(aux_output_config=SimpleNamespace(enabled=False))
        ),
    )
    # Stub vllm.logger if running outside container
    if "vllm.logger" not in sys.modules:
        import logging
        import types

        log_mod = types.ModuleType("vllm.logger")
        log_mod.init_logger = logging.getLogger
        sys.modules["vllm.logger"] = log_mod

    assert maybe_skip_fixed_kv_profile_run_hy41(worker_skip) is True

    # Must NOT skip when torch.compile mode != NONE (0) or kv_cache_memory_bytes is None
    worker_compile = SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_memory_bytes=19856883712, enable_extensible_kv_cache=False),
        compilation_config=SimpleNamespace(mode=3),
        vllm_config=SimpleNamespace(kernel_config=SimpleNamespace(enable_jit_warmup=True)),
        model_runner=SimpleNamespace(vllm_config=None),
    )
    assert maybe_skip_fixed_kv_profile_run_hy41(worker_compile) is False

    worker_dynamic_kv = SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None, enable_extensible_kv_cache=False),
        compilation_config=SimpleNamespace(mode=0),
        vllm_config=SimpleNamespace(kernel_config=SimpleNamespace(enable_jit_warmup=True)),
        model_runner=SimpleNamespace(vllm_config=None),
    )
    assert maybe_skip_fixed_kv_profile_run_hy41(worker_dynamic_kv) is False


def test_av_preset_curve_loader() -> None:
    # Baked GB10 TP=2 preset curves must be strictly increasing across all capture sizes
    for curve in (_GB10_TP2_AV_PRESET_DRAFT_CURVE, _GB10_TP2_AV_PRESET_VERIFY_CURVE):
        keys = [k for k, _ in curve]
        vals = [v for _, v in curve]
        assert keys == sorted(keys) and len(keys) == len(set(keys))
        assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)), f"Non-monotonic preset: {curve}"

    @dataclass
    class _ReqStates:
        max_num_reqs: int = 8
        max_num_batched_tokens: int = 16896

    av_dummy = SimpleNamespace(req_states=_ReqStates(), num_speculative_steps=31)
    mr = SimpleNamespace(adaptive_verification=av_dummy, device=torch.device("cpu"))
    capture_sizes = [1, 2, 4, 8, 16, 32, 64]

    prev = os.environ.get("SPARK_HY41_AV_PRESET_CURVE")
    try:
        os.environ["SPARK_HY41_AV_PRESET_CURVE"] = "off"
        assert resolve_av_preset_curves_hy41(mr, capture_sizes, 2) is None

        os.environ["SPARK_HY41_AV_PRESET_CURVE"] = "gb10_tp2"
        got = resolve_av_preset_curves_hy41(mr, capture_sizes, 2)
        assert got is not None and got[0] == "gb10_tp2"
        assert got[1] == list(_GB10_TP2_AV_PRESET_DRAFT_CURVE)
        assert got[2] == list(_GB10_TP2_AV_PRESET_VERIFY_CURVE)

        # Proportional clock scaling (e.g. unlocked 2.4 GHz => scale ~ 0.82)
        sd, sv = scale_av_curves_hy41(got[1], got[2], 0.82)
        assert abs(sd[0][1] - round(_GB10_TP2_AV_PRESET_DRAFT_CURVE[0][1] * 0.82, 4)) < 1e-6
        assert abs(sv[0][1] - round(_GB10_TP2_AV_PRESET_VERIFY_CURVE[0][1] * 0.82, 4)) < 1e-6
        # Verify no artificial M=8->16 slope cliff relative to M=1..4
        vmap = dict(_GB10_TP2_AV_PRESET_VERIFY_CURVE)
        slope_1_4 = (vmap[4] - vmap[1]) / 3.0
        slope_8_16 = (vmap[16] - vmap[8]) / 8.0
        assert slope_8_16 <= slope_1_4, f"M=8->16 slope cliff detected: {slope_8_16:.3f} > {slope_1_4:.3f}"
        # Out-of-bounds scale must be ignored safely
        sd_oob, sv_oob = scale_av_curves_hy41(got[1], got[2], 5.0)
        assert sd_oob == got[1] and sv_oob == got[2]

        # Custom JSON preset path
        with tempfile.TemporaryDirectory() as td:
            custom = Path(td) / "custom_av.json"
            _save_av_curve_json(custom, [(1, 5.0), (8, 8.0)], [(1, 25.0), (64, 44.0)])
            os.environ["SPARK_HY41_AV_PRESET_CURVE"] = str(custom)
            loaded = resolve_av_preset_curves_hy41(mr, capture_sizes, 2)
            assert loaded is not None and loaded[0] == "custom_av.json"
            assert loaded[1] == [(1, 5.0), (8, 8.0)] and loaded[2] == [(1, 25.0), (64, 44.0)]
    finally:
        if prev is None:
            os.environ.pop("SPARK_HY41_AV_PRESET_CURVE", None)
        else:
            os.environ["SPARK_HY41_AV_PRESET_CURVE"] = prev


def main() -> None:
    test_rolling_safetensors_prefetch_parity()
    test_av_fast_profile_schedule_and_cache_io()
    test_skip_fixed_kv_profile_run_guard()
    test_av_preset_curve_loader()
    print("All Wave 9c startup acceleration tests PASSED.")


if __name__ == "__main__":
    main()
