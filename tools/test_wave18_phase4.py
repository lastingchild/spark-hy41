#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 18 Phase 4 standalone verification suite (CPU + C++20 host simulator).

Covers the Wave 18.4 Zero-Quant-Launch prefill rearchitecture atop wave18.3:
  1. C++20 host simulator (`tools/sim_wave18_phase4.cpp`): 32-bank swizzle bijection,
     mla_uv/mla_uk M in {1, 17, 32, 33, 384} cosine >= 0.9995 vs FP32 reference,
     NaN/Inf/zero propagation, and 192-thread RS+FP8 fusion bit identity.
  2. Wiring: new TORCH_LIBRARY defs/impls, Dockerfile Stage-3 gate, tp2.sh /
     .env.local.example / startup_accel.py flags & profile defaults, README /
     kernel-map / session doc, wave17 forbidden files untouched, 100% English,
     and 0-conflict `git merge-tree` against origin/wave17.
  3. P1 in-CTA SMEM SMEM kernel dispatch from `try_mla_uk_cat_w8a8_bf16` /
     `try_mla_uv_w8a8_bf16` with 0 B scratch allocation and clean fallback.
  4. P2 `_fused_mrope_norm_kv_ptpc_hy41` argument contract (split kv_c/k_pe
     slices, optional outputs, rotary_dim=64, pow2_scale) and opt-in gating.
  5. P2 256-MiB slab co-location (`sp_qkv_gate_tk`, `sp_qb_idxq`): exact 256 B
     aligned offsets, TP shard binding, short-seq `_hy41_sp_qb_w_col` view, and
     indexer on-load conversion exception rollback.
  6. P3 fused Dual-Transport RS finish -> PTPC FP8: DirectMesh/OneShot entrypoint
     dispatch, eff_routed_scale forwarding, lock/stream handling, and fallback.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"
if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import test_wave18_phase3 as p3  # noqa: E402


def test_1_cpp20_simulator() -> None:
    src = REPO_ROOT / "tools" / "sim_wave18_phase4.cpp"
    assert src.is_file(), "missing tools/sim_wave18_phase4.cpp"
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "sim_w18_4"
        subprocess.check_call(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(src),
                "-o",
                str(exe),
            ]
        )
        out = subprocess.check_output([str(exe)], text=True)
    assert "Wave 18 Phase 4 C++20 host simulator PASSED" in out
    assert "0 conflicts" in out
    assert "192-thread RS + FP8 fusion reduction bit identity" in out
    print("[PASS] Test 1: Wave 18.4 C++20 host simulator")


def test_2_wiring_invariants() -> None:
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")
    df_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    tp2_text = (REPO_ROOT / "scripts" / "tp2.sh").read_text(encoding="utf-8")
    env_text = (REPO_ROOT / ".env.local.example").read_text(encoding="utf-8")
    sa_text = (
        REPO_ROOT
        / "overlay/vllm/models/hy_v4_flash/nvidia/startup_accel.py"
    ).read_text(encoding="utf-8")
    sm_text = (
        REPO_ROOT
        / "overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py"
    ).read_text(encoding="utf-8")
    hooks_text = (REPO_ROOT / "patches" / "apply_hy41_hooks.py").read_text(
        encoding="utf-8"
    )
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    kmap_text = (REPO_ROOT / "docs" / "kernel-map.md").read_text(encoding="utf-8")
    session_doc = (
        REPO_ROOT
        / "docs/sessions/2026-12-27-wave18-phase4-zero-quant-sm121.md"
    )
    assert session_doc.is_file(), "missing Wave 18.4 session log"

    new_ops = (
        "mla_uv_w8a8_smem_bm32_bn256_hy41",
        "mla_uk_w8a8_smem_bm32_bn256_hy41",
        "fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41",
        "roce_add_sys_fp8_quant_bf16_hy41",
        "roce_split_rs_finish_fp8_quant_hy41",
    )
    for op in new_ops:
        assert f'm.def("{op}(' in cu_text, f"Missing TORCH_LIBRARY def for {op}"
        assert f'm.impl("{op}", &{op});' in cu_text, f"Missing TORCH_LIBRARY_IMPL for {op}"
        assert f'"{op}",' in df_text, f"Missing Dockerfile Stage-3 gate for {op}"

    # Static SMEM budgets documented by static_assert.
    assert "42112" in cu_text and "31872" in cu_text
    assert "#pragma unroll 1" in cu_text
    assert "roce_ld_global_cv_pack" in cu_text

    flags = (
        "SPARK_HY41_MROPE_NORM_PTPC_FP8",
        "SPARK_HY41_SPARSE_EXTEND_WIN_M",
        "SPARK_HY41_LATENT_UP_W8A8",
        "SPARK_HY41_W8A8_FUSED_RESIDUAL",
        "SPARK_HY41_SPARSE_MLA_BMM_W8A8",
        "SPARK_HY41_INDEXER_PROJ_FP8",
    )
    for flg in flags:
        assert flg in tp2_text, f"Missing {flg} in scripts/tp2.sh"
        assert flg in env_text, f"Missing {flg} in .env.local.example"
        assert flg in sm_text, f"Missing {flg} in sm121_ops.py"
        assert f'"{flg}",' in sa_text, f"Missing {flg} in startup_accel.py"
        assert f'-e "{flg}=${{{flg}}}"' in tp2_text, f"Missing -e {flg} in tp2.sh"

    # Wave 19 silicon-tuned defaults (MROPE_NORM_PTPC_FP8=1 default; P1/P2b/P3 opt-in 0, WIN_M=8448).
    assert 'SPARK_HY41_SPARSE_EXTEND_WIN_M="${SPARK_HY41_SPARSE_EXTEND_WIN_M:-$_DEF_SPARSE_EXTEND_WIN_M}"' in tp2_text
    assert '_DEF_SPARSE_EXTEND_WIN_M="8448"' in tp2_text
    assert 'SPARK_HY41_SPARSE_MLA_BMM_W8A8="${SPARK_HY41_SPARSE_MLA_BMM_W8A8:-$_DEF_SPARSE_MLA_BMM_W8A8}"' in tp2_text
    assert '_DEF_SPARSE_MLA_BMM_W8A8="0"' in tp2_text
    assert 'SPARK_HY41_INDEXER_PROJ_FP8="${SPARK_HY41_INDEXER_PROJ_FP8:-$_DEF_INDEXER_PROJ_FP8}"' in tp2_text
    assert '_DEF_INDEXER_PROJ_FP8="0"' in tp2_text
    assert 'SPARK_HY41_LATENT_UP_W8A8="${SPARK_HY41_LATENT_UP_W8A8:-$_DEF_LATENT_UP_W8A8}"' in tp2_text
    assert '_DEF_LATENT_UP_W8A8="0"' in tp2_text
    assert 'SPARK_HY41_MROPE_NORM_PTPC_FP8="${SPARK_HY41_MROPE_NORM_PTPC_FP8:-1}"' in tp2_text
    assert '_parse_int("SPARK_HY41_SPARSE_EXTEND_WIN_M", 8448)' in sm_text
    assert '"SPARK_HY41_MROPE_NORM_PTPC_FP8", "1"' in sm_text
    assert 'SPARK_HY41_MROPE_NORM_PTPC_FP8=1' in env_text
    assert 'SPARK_HY41_SPARSE_EXTEND_WIN_M=8448' in env_text
    assert "maybe_quantize_target_lm_head_fp8(self.model)" in hooks_text
    assert "maybe_quantize_indexer_onload_fp8(self.model, self.vllm_config)" in hooks_text
    assert "prepare_hy41_sp_prefill_replicas(self.model)" in hooks_text
    assert "compact_hy41_prefill_weights(self.model)" in hooks_text

    # Python integration anchors.
    assert "mla_uk_w8a8_smem_bm32_bn256_hy41" in sm_text
    assert "mla_uv_w8a8_smem_bm32_bn256_hy41" in sm_text
    assert "sp_qkv_gate_tk" in sm_text and "sp_qb_idxq" in sm_text
    assert "sp_reducescatter_plain_finish_fp8_bf16" in sm_text
    assert "_hy41_sp_qb_idxq_w_col" in sm_text and "_hy41_sp_qkv_gate_tk_w_col" in sm_text
    assert "latent_pq" in sm_text

    assert "Wave 18 Phase 4" in readme_text
    assert "Zero-Quant-Launch" in kmap_text

    # Verify Wave 18.4's own pre-merge commit never modified wave17-owned files (skip on Wave 19+ merged branch).
    branch_name = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(REPO_ROOT),
        text=True,
    ).strip()
    if branch_name.startswith("wave18"):
        diff_names = subprocess.check_output(
            ["git", "diff", "--name-only", "wave18.3"],
            cwd=str(REPO_ROOT),
            text=True,
        ).splitlines()
        forbidden = {
            "overlay/vllm/models/hy_v4_flash/nvidia/ytree_hy41.py",
            "overlay/vllm/models/hy_v4_flash/nvidia/sparkspec_core.py",
            "overlay/vllm/models/hy_v4_flash/nvidia/sparse_prob_draft.py",
            "overlay/vllm/models/hy_v4_flash/nvidia/model_state.py",
        }
        assert not (set(diff_names) & forbidden), f"Touched forbidden files: {set(diff_names) & forbidden}"

    # 100% English scan.
    hangul_re = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")
    allowlist = {
        "docs/hy41_own_answers_corpus.json",
        "docs/openrouter_t0_rollouts.json",
        "tools/build_dfly21_prompts_8k.py",
        "tools/openrouter_reference.py",
        "tools/quality_gate.py",
        "tools/rollout_dfly21_corpus.py",
        "tools/test_dfly21_cpt.py",
    }
    files_out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=str(REPO_ROOT),
        text=True,
    ).splitlines()
    for rel in files_out:
        fp = REPO_ROOT / rel
        if (
            not fp.is_file()
            or fp.suffix in (".png", ".jpg", ".so", ".whl", ".bin", ".safetensors")
            or rel in allowlist
        ):
            continue
        try:
            txt = fp.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        m = hangul_re.search(txt)
        assert m is None, f"Hangul character found in {rel}: {m.group(0)!r}"

    # Merge-tree gate vs origin/wave17.
    refs = subprocess.run(
        ["git", "rev-parse", "--verify", "origin/wave17"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if refs.returncode == 0:
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tmp_idx = tf.name
        os.unlink(tmp_idx)
        try:
            env = {
                "GIT_AUTHOR_NAME": "spark-hy41-ci",
                "GIT_AUTHOR_EMAIL": "ci@spark-hy41.local",
                "GIT_COMMITTER_NAME": "spark-hy41-ci",
                "GIT_COMMITTER_EMAIL": "ci@spark-hy41.local",
                **os.environ,
                "GIT_INDEX_FILE": tmp_idx,
            }
            subprocess.check_call(["git", "read-tree", "HEAD"], cwd=str(REPO_ROOT), env=env)
            subprocess.check_call(["git", "add", "-A"], cwd=str(REPO_ROOT), env=env)
            tree = subprocess.check_output(
                ["git", "write-tree"], cwd=str(REPO_ROOT), env=env, text=True
            ).strip()
            c_sha = subprocess.check_output(
                ["git", "commit-tree", tree, "-p", "HEAD", "-m", "verify-merge-tree-p4"],
                cwd=str(REPO_ROOT),
                env=env,
                text=True,
            ).strip()
            mt = subprocess.run(
                ["git", "merge-tree", "--write-tree", c_sha, "origin/wave17"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            assert mt.returncode == 0, f"Merge conflict with origin/wave17:\n{mt.stdout}\n{mt.stderr}"
        finally:
            if os.path.exists(tmp_idx):
                os.unlink(tmp_idx)
    print("[PASS] Test 2: Wave 18.4 wiring, defaults, docs, English & merge-tree invariants")


def test_3_p1_smem_dispatch() -> None:
    with p3._mock_vllm_env():
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        torch.manual_seed(18403)
        calls: list[tuple[Any, ...]] = []
        fake_ns = types.SimpleNamespace()

        def _mock_uk(q: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, out: torch.Tensor) -> None:
            calls.append(("uk", tuple(q.shape), tuple(w.shape), tuple(ws.shape)))
            out.fill_(0)

        def _mock_uv(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, out: torch.Tensor) -> None:
            calls.append(("uv", tuple(x.shape), tuple(w.shape), tuple(ws.shape)))
            out.fill_(0)

        fake_ns.mla_uk_w8a8_smem_bm32_bn256_hy41 = _mock_uk
        fake_ns.mla_uv_w8a8_smem_bm32_bn256_hy41 = _mock_uv
        scr_cache: dict[int, torch.Tensor] = {}

        q_in = torch.randn((131, 2, 256)).to(torch.bfloat16)
        w_uk = torch.randn((2, 512, 192)).clamp(-448, 448).to(torch.float8_e4m3fn)
        ws_uk = torch.full((2, 512), 0.02, dtype=torch.float32)
        x_in = torch.randn((131, 2, 512)).to(torch.bfloat16)
        w_uv = torch.randn((2, 256, 512)).clamp(-448, 448).to(torch.float8_e4m3fn)
        ws_uv = torch.full((2, 256), 0.02, dtype=torch.float32)
        out_uv = torch.empty((131, 2, 256), dtype=torch.bfloat16)

        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (torch.cuda, "is_current_stream_capturing", lambda: False),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_MLA_BMM_FP8", True),
                (sm121_ops, "_ENABLE_SPARSE_MLA_BMM_W8A8", True),
                (sm121_ops, "_MLA_W8A8_SCRATCH_CACHE", scr_cache),
            ]
        ):
            out_uk = sm121_ops.try_mla_uk_cat_w8a8_bf16(q_in, w_uk, ws_uk)
            assert out_uk is not None and tuple(out_uk.shape) == (131, 2, 576)
            assert sm121_ops.try_mla_uv_w8a8_bf16(x_in, w_uv, ws_uv, out_uv) is True
            assert [c[0] for c in calls] == ["uk", "uv"]
            assert len(scr_cache) == 0, "P1 in-CTA SMEM kernels must allocate 0 B scratch"

        # Clean fallback when the new SMEM op is not live (old path returns None).
        fake_ns_old = types.SimpleNamespace()
        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns_old),
                (torch.cuda, "is_current_stream_capturing", lambda: False),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_MLA_BMM_FP8", True),
                (sm121_ops, "_ENABLE_SPARSE_MLA_BMM_W8A8", True),
                (sm121_ops, "_MLA_W8A8_SCRATCH_CACHE", {}),
            ]
        ):
            assert sm121_ops.try_mla_uk_cat_w8a8_bf16(q_in, w_uk, ws_uk) is None
            assert sm121_ops.try_mla_uv_w8a8_bf16(x_in, w_uv, ws_uv, out_uv) is False

        # O1/O2/WIN_M uniform W8A8 gate present in run_sparse source.
        sm_src = (
            REPO_ROOT / "overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py"
        ).read_text(encoding="utf-8")
        assert "min_rows=1" in sm_src
    print("[PASS] Test 3: P1 in-CTA SMEM W8A8 dispatch (0 B scratch, fallback)")


def test_4_mrope_ptpc_contract() -> None:
    with p3._mock_vllm_env():
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        torch.manual_seed(18404)
        rows = 4
        q_c = torch.randn((rows, 1024)).to(torch.bfloat16)
        kv_lora = torch.randn((rows, 576)).to(torch.bfloat16)
        q_nw = torch.ones((1024,), dtype=torch.bfloat16)
        kv_nw = torch.ones((512,), dtype=torch.bfloat16)
        rope_pos = torch.arange(rows, dtype=torch.int64)
        cos_sin = torch.ones((16, 64), dtype=torch.float32)
        qc_fp8 = torch.empty((rows, 1024), dtype=torch.float8_e4m3fn)
        qc_scale = torch.empty((rows, 1), dtype=torch.float32)
        kv_ptpc_fp8 = torch.empty((rows, 512), dtype=torch.uint8)
        kv_ptpc_scale = torch.empty((rows,), dtype=torch.float32)
        kv_cache = torch.empty((rows, 656), dtype=torch.uint8)
        calls: list[tuple[Any, ...]] = []
        fake_ns = types.SimpleNamespace()

        def _mock_ptpc(*args: Any) -> None:
            calls.append(args)
            assert tuple(args[0].shape) == (rows, 1024)
            assert tuple(args[2].shape) == (rows, 512)
            assert tuple(args[4].shape) == (rows, 64)
            assert args[2].stride(1) == 1 and args[4].stride(1) == 1
            assert int(args[2].data_ptr()) + 1024 == int(args[4].data_ptr())
            assert args[7] is None and args[10] is None
            assert args[11] is kv_ptpc_fp8 and args[12] is kv_ptpc_scale
            assert args[13] is kv_cache
            assert args[14] == 1e-6 and args[15] == 1e-6
            assert args[16] == 64 and args[17] is True

        fake_ns.fused_mrope_norm_kv_fp8_ds_mla_ptpc_hy41 = _mock_ptpc
        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_MROPE_NORM_PTPC_FP8", True),
            ]
        ):
            ok = sm121_ops._fused_mrope_norm_kv_ptpc_hy41(
                q_c,
                kv_lora,
                q_nw,
                kv_nw,
                rope_pos,
                cos_sin,
                1e-6,
                1e-6,
                True,
                q_bf16_out=None,
                qc_fp8_out=qc_fp8,
                qc_scale_out=qc_scale,
                kv_bf16_out=None,
                kv_ptpc_fp8_out=kv_ptpc_fp8,
                kv_ptpc_scale_out=kv_ptpc_scale,
                kv_cache_fp8_out=kv_cache,
            )
            assert ok is True and len(calls) == 1

        # Disabled flag -> False without op call.
        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_MROPE_NORM_PTPC_FP8", False),
            ]
        ):
            assert (
                sm121_ops._fused_mrope_norm_kv_ptpc_hy41(
                    q_c,
                    kv_lora,
                    q_nw,
                    kv_nw,
                    rope_pos,
                    cos_sin,
                    1e-6,
                    1e-6,
                    True,
                    q_bf16_out=None,
                    qc_fp8_out=qc_fp8,
                    qc_scale_out=qc_scale,
                    kv_bf16_out=None,
                    kv_ptpc_fp8_out=kv_ptpc_fp8,
                    kv_ptpc_scale_out=kv_ptpc_scale,
                    kv_cache_fp8_out=kv_cache,
                )
                is False
            )
        # Mismatched optional pair -> False.
        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_MROPE_NORM_PTPC_FP8", True),
            ]
        ):
            assert (
                sm121_ops._fused_mrope_norm_kv_ptpc_hy41(
                    q_c,
                    kv_lora,
                    q_nw,
                    kv_nw,
                    rope_pos,
                    cos_sin,
                    1e-6,
                    1e-6,
                    True,
                    q_bf16_out=None,
                    qc_fp8_out=qc_fp8,
                    qc_scale_out=qc_scale,
                    kv_bf16_out=None,
                    kv_ptpc_fp8_out=kv_ptpc_fp8,
                    kv_ptpc_scale_out=None,
                    kv_cache_fp8_out=kv_cache,
                )
                is False
            )
            # Wave 19 C1 regression guard: Rank 0 allocates (m_half, 512) without halo prefix
            # and must pass full kv_ptpc_buf (NOT kv_ptpc_buf[halo_rows:]); verify source & guard.
            sm_src = (
                REPO_ROOT / "overlay" / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "sm121_ops.py"
            ).read_text(encoding="utf-8")
            assert "kv_ptpc_dst = kv_ptpc_buf" in sm_src and "kv_ptpc_dst = kv_ptpc_buf[halo_rows:]" in sm_src
            assert "kv_ptpc_fp8_out=kv_ptpc_dst" in sm_src
            assert (
                sm121_ops._fused_mrope_norm_kv_ptpc_hy41(
                    q_c,
                    kv_lora,
                    q_nw,
                    kv_nw,
                    rope_pos,
                    cos_sin,
                    1e-6,
                    1e-6,
                    True,
                    q_bf16_out=None,
                    qc_fp8_out=qc_fp8,
                    qc_scale_out=qc_scale,
                    kv_bf16_out=None,
                    kv_ptpc_fp8_out=kv_ptpc_fp8[2:],
                    kv_ptpc_scale_out=kv_ptpc_scale[2:],
                    kv_cache_fp8_out=kv_cache,
                )
                is False
            )
    print("[PASS] Test 4: P2 fused_mrope_norm PTPC FP8 contract (+ C1 Rank-0 halo regression guard)")


def test_5_slab_colocation_and_rollback() -> None:
    with p3._mock_vllm_env() as env_state:
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        torch.manual_seed(18405)

        def _make_unified(n: int, k: int) -> torch.nn.Module:
            m = torch.nn.Module()
            rows = torch.randn((n, k)).clamp(-448, 448).to(torch.float8_e4m3fn)
            ws = (torch.rand((1, n)) * 0.02 + 0.003).to(torch.float32)
            m._hy41_unified_ptpc = True
            m._hy41_w_row = rows
            m._hy41_ws_row = ws
            m._hy41_w_col = rows.t()
            m.weight = torch.nn.Parameter(rows.t().contiguous(), requires_grad=False)
            m.bias = None
            return m

        class FlashCompressedIndexer(torch.nn.Module):
            pass

        class AttnLayer(torch.nn.Module):
            pass

        k_dim = 1024
        n_qkv = 1600
        n_gate = 8192
        n_tk = 128
        n_qb = 8192
        n_q = 2048

        qkv_m = _make_unified(n_qkv, k_dim)
        gate_m = _make_unified(n_gate // 2, k_dim)  # local TP shard
        tk_m = _make_unified(n_tk, k_dim)
        qb_m = _make_unified(n_qb // 2, k_dim)  # local TP shard
        qp_m = _make_unified(n_q, k_dim)
        indexer = FlashCompressedIndexer()
        indexer.token_key_projection = tk_m
        indexer.query_projection = qp_m

        gate_full = torch.randn((n_gate, k_dim)).clamp(-448, 448).to(torch.float8_e4m3fn)
        gate_ws_full = (torch.rand((1, n_gate)) * 0.02 + 0.003).to(torch.float32)
        qb_full = torch.randn((n_qb, k_dim)).clamp(-448, 448).to(torch.float8_e4m3fn)
        qb_ws_full = (torch.rand((1, n_qb)) * 0.02 + 0.003).to(torch.float32)

        owner = AttnLayer()
        owner.fused_qkv_a_proj = qkv_m
        owner.linear_gate = gate_m
        owner.q_b_proj = qb_m
        owner.indexer = indexer
        owner._hy41_sp_gate_w_row = gate_full
        owner._hy41_sp_gate_ws_row = gate_ws_full
        owner._hy41_sp_qb_w_row = qb_full
        owner._hy41_sp_qb_w_col = qb_full.t()
        owner._hy41_sp_qb_ws_row = qb_ws_full

        model = torch.nn.Module()
        model.layer = owner
        env_state["rank"] = 1

        snaps = {
            "qkv": qkv_m._hy41_w_row.clone(),
            "gate": gate_m._hy41_w_row.clone(),
            "tk": tk_m._hy41_w_row.clone(),
            "qb": qb_m._hy41_w_row.clone(),
            "qp": qp_m._hy41_w_row.clone(),
            "gate_full": gate_full.clone(),
            "qb_full": qb_full.clone(),
        }

        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.cuda, "empty_cache", lambda: None),
                (torch.cuda, "memory_reserved", lambda _dev=None: 0),
                (sm121_ops, "_ENABLE_ROUTER_TOPK", False),
            ]
        ):
            sm121_ops.compact_hy41_prefill_weights(model)

        # qkv + gate + tk slab layout (K=1024, rows 1600 + 8192 + 128 = 9920).
        tot_rows = n_qkv + n_gate + n_tk
        assert tuple(owner._hy41_sp_qkv_gate_tk_w_col.shape) == (k_dim, tot_rows)
        assert tuple(owner._hy41_sp_qkv_gate_w_col.shape) == (k_dim, n_qkv + n_gate)
        assert tuple(owner._hy41_sp_qkv_gate_tk_ws_row.shape) == (1, tot_rows)
        assert torch.equal(
            owner._hy41_sp_qkv_gate_tk_ws_row,
            torch.cat(
                [
                    qkv_m._hy41_ws_row.reshape(1, n_qkv),
                    gate_ws_full.reshape(1, n_gate),
                    tk_m._hy41_ws_row.reshape(1, n_tk),
                ],
                dim=1,
            ),
        )
        assert torch.equal(qkv_m._hy41_w_row.view(torch.uint8), snaps["qkv"].view(torch.uint8))
        assert torch.equal(tk_m._hy41_w_row.view(torch.uint8), snaps["tk"].view(torch.uint8))
        assert torch.equal(
            owner._hy41_sp_gate_w_row.view(torch.uint8), snaps["gate_full"].view(torch.uint8)
        )
        # Rank-1 TP shard binding for gate (offset n1 + 4096 rows).
        assert torch.equal(
            gate_m._hy41_w_row.view(torch.uint8),
            snaps["gate_full"][4096:8192].view(torch.uint8),
        )
        off_tk = int(tk_m._hy41_w_row.data_ptr()) - int(qkv_m._hy41_w_row.data_ptr())
        assert off_tk == (n_qkv + n_gate) * k_dim
        assert (off_tk & 255) == 0
        assert (int(tk_m._hy41_w_row.data_ptr()) & 15) == 0
        assert getattr(tk_m, "_hy41_slab_packed", False) is True

        # qb + indexer.query_projection slab layout (rows 8192 + 2048 = 10240).
        tot_q = n_qb + n_q
        assert tuple(owner._hy41_sp_qb_idxq_w_col.shape) == (k_dim, tot_q)
        assert tuple(owner._hy41_sp_qb_w_col.shape) == (k_dim, n_qb)
        assert int(owner._hy41_sp_qb_w_col.shape[1]) == 8192
        assert tuple(owner._hy41_sp_qb_idxq_ws_row.shape) == (1, tot_q)
        assert torch.equal(
            owner._hy41_sp_qb_idxq_ws_row,
            torch.cat(
                [
                    qb_ws_full.reshape(1, n_qb),
                    qp_m._hy41_ws_row.reshape(1, n_q),
                ],
                dim=1,
            ),
        )
        assert torch.equal(qp_m._hy41_w_row.view(torch.uint8), snaps["qp"].view(torch.uint8))
        assert torch.equal(
            qb_m._hy41_w_row.view(torch.uint8),
            snaps["qb_full"][4096:8192].view(torch.uint8),
        )
        off_qp = int(qp_m._hy41_w_row.data_ptr()) - int(qb_m._hy41_w_row.data_ptr())
        assert off_qp == n_qb * k_dim - 4096 * k_dim
        assert (n_qb * k_dim & 255) == 0 and (n_q * k_dim & 255) == 0
        assert getattr(qp_m, "_hy41_slab_packed", False) is True
        assert int(qp_m._hy41_w_col.data_ptr()) == int(qp_m._hy41_w_row.data_ptr())

        # Indexer on-load conversion exception rollback.
        class LinearBase(torch.nn.Module):
            pass

        class UnquantizedLinearMethod:
            pass

        class FailingMethod:
            activation_quant_key = "a"
            weight_quant_key = "w"
            input_dtype = torch.bfloat16
            out_dtype = torch.bfloat16
            fp8_linear = None

            def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
                layer._hy41_unified_ptpc = True
                layer._hy41_w_row = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
                layer._hy41_ws_row = torch.zeros((4,), dtype=torch.float32)
                layer.weight = torch.nn.Parameter(
                    torch.zeros((4, 4), dtype=torch.float8_e4m3fn), requires_grad=False
                )
                raise RuntimeError("simulated OOM during indexer on-load FP8")

        lin_kern_mod = types.ModuleType("vllm.model_executor.kernels.linear")
        lin_kern_mod.init_fp8_linear_kernel = lambda **_kw: types.SimpleNamespace(backend="humming")
        sys.modules["vllm.model_executor.kernels.linear"] = lin_kern_mod
        lin_lay_mod = types.ModuleType("vllm.model_executor.layers.linear")
        lin_lay_mod.LinearBase = LinearBase
        lin_lay_mod.UnquantizedLinearMethod = UnquantizedLinearMethod
        sys.modules["vllm.model_executor.layers.linear"] = lin_lay_mod
        on_fp8_mod = types.ModuleType("vllm.model_executor.layers.quantization.online.fp8")
        on_fp8_mod.Fp8PtpcOnlineLinearMethod = FailingMethod
        sys.modules["vllm.model_executor.layers.quantization.online.fp8"] = on_fp8_mod

        def _mk_linear() -> LinearBase:
            m = LinearBase()
            m.weight = torch.nn.Parameter(
                torch.randn((64, 64)).to(torch.bfloat16), requires_grad=False
            )
            m.bias = None
            m.quant_method = UnquantizedLinearMethod()
            return m

        bad_idx = FlashCompressedIndexer()
        bad_idx.query_projection = _mk_linear()
        bad_qp = bad_idx.query_projection
        bad_weight_snap = bad_qp.weight.detach().clone()
        bad_qm = bad_qp.quant_method
        bad_model = torch.nn.Module()
        bad_model.idx = bad_idx

        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (sm121_ops, "_ENABLE_INDEXER_PROJ_FP8", True),
                (sm121_ops, "_ENABLE_UNIFIED_PTPC_FP8", True),
            ]
        ):
            raised = False
            try:
                sm121_ops.maybe_quantize_indexer_onload_fp8(bad_model)
            except RuntimeError:
                raised = True
            assert raised, "Expected simulated OOM to propagate"
            assert getattr(bad_qp, "quant_method") is bad_qm
            assert not getattr(bad_qp, "_hy41_unified_ptpc", False)
            assert not hasattr(bad_qp, "_hy41_w_row")
            assert torch.equal(bad_qp.weight.detach(), bad_weight_snap)
    print("[PASS] Test 5: P2 256-MiB slab co-location (tk/idxq) & indexer rollback")


def test_6_p3_fused_rs_finish_fp8() -> None:
    with p3._mock_vllm_env():
        import vllm.models.hy_v4_flash.nvidia.sm121_ops as sm121_ops

        torch.manual_seed(18406)
        calls: list[tuple[Any, ...]] = []
        fake_ns = types.SimpleNamespace()

        def _mock_direct(
            local: torch.Tensor,
            peer: torch.Tensor,
            out_fp8: torch.Tensor,
            scale_out: torch.Tensor,
            eff: float,
        ) -> None:
            calls.append(("direct", tuple(local.shape), eff))

        def _mock_oneshot(*args: Any) -> None:
            calls.append(("oneshot", tuple(args[0].shape), args[-1]))

        fake_ns.roce_add_sys_fp8_quant_bf16_hy41 = _mock_direct
        fake_ns.roce_split_rs_finish_fp8_quant_hy41 = _mock_oneshot

        own = torch.randn((4, 1536)).to(torch.bfloat16)
        peer = torch.randn((4, 1536)).to(torch.bfloat16)
        waited: list[Any] = []
        state_dm = ("direct_mesh", lambda st: waited.append(st), peer, own, 0)

        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (torch.cuda, "current_stream", lambda _dev: None),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_LATENT_UP_W8A8", True),
                (sm121_ops, "_ENABLE_W8A8_FUSED_RESIDUAL", True),
            ]
        ):
            res = sm121_ops.sp_reducescatter_plain_finish_fp8_bf16(
                state_dm, eff_routed_scale=3.998
            )
            assert res is not None
            lat_q, lat_s = res
            assert tuple(lat_q.shape) == (4, 1536)
            assert lat_q.dtype == torch.float8_e4m3fn
            assert tuple(lat_s.shape) == (4, 1) and lat_s.dtype == torch.float32
            assert len(waited) == 1
            assert calls[-1] == ("direct", (4, 1536), 3.998)

            # Unknown mode -> None (caller falls back cleanly).
            assert (
                sm121_ops.sp_reducescatter_plain_finish_fp8_bf16(("rs", own))
                is None
            )

            # OneShot state tuple (10 fields).
            released = [False]
            marked = [False]

            class _Lock:
                def release(self) -> None:
                    released[0] = True

            rt = types.SimpleNamespace(
                rank=0,
                world_size=2,
                _layout=types.SimpleNamespace(slots=2, flag_stride=16),
                _mark_stream=lambda _b: marked.__setitem__(0, True),
                _lock=_Lock(),
            )
            launch = types.SimpleNamespace(
                counters=torch.zeros((16,), dtype=torch.int32),
                region=torch.zeros((64,), dtype=torch.uint8),
                recv_off=0,
                flag_off=0,
                ctrl_off=0,
                slot_bytes=1 << 20,
                tail_index=1,
                rung_index=2,
                arrival_index=3,
                grid_x=64,
            )
            x_even = torch.randn((8, 1536)).to(torch.bfloat16)
            state_os = (
                "oneshot",
                rt,
                launch,
                x_even,
                own,
                2,
                2,
                0,
                False,
                None,
            )
            res2 = sm121_ops.sp_reducescatter_plain_finish_fp8_bf16(
                state_os, eff_routed_scale=1.0
            )
            assert res2 is not None
            assert released[0] is True and marked[0] is True
            assert calls[-1] == ("oneshot", (8, 1536), 1.0)

        # Disabled flag -> None without touching state.
        with p3._patch_attrs(
            [
                (torch.Tensor, "is_cuda", property(lambda self: True)),
                (torch.ops, "hy41_sm121", fake_ns),
                (sm121_ops, "has_sm121_op", lambda _n: True),
                (sm121_ops, "_ENABLE_LATENT_UP_W8A8", False),
                (sm121_ops, "_ENABLE_W8A8_FUSED_RESIDUAL", True),
            ]
        ):
            assert sm121_ops.sp_reducescatter_plain_finish_fp8_bf16(state_dm) is None
    print("[PASS] Test 6: P3 fused Dual-Transport RS finish -> PTPC FP8")


if __name__ == "__main__":
    test_1_cpp20_simulator()
    test_2_wiring_invariants()
    test_3_p1_smem_dispatch()
    test_4_mrope_ptpc_contract()
    test_5_slab_colocation_and_rollback()
    test_6_p3_fused_rs_finish_fp8()
    print("All Wave 18 Phase 4 verification tests PASSED.")
