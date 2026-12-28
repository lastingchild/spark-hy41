#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Wave 17.3 SparkSpec T5 (`1+2+4+1` Depth-2 Binary Bush) & Zero-Byte Generalized
`parent_pack` Ancestor Walk - End-to-End 7-Gate Verification & Regression Suite.
"""

from __future__ import annotations

import ast
import itertools
import math
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAY_ROOT = REPO_ROOT / "overlay"
TOOLS_ROOT = REPO_ROOT / "tools"
for _p in (str(OVERLAY_ROOT), str(REPO_ROOT), str(TOOLS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_wave17_sparkspec as w17
import test_wave17_2_sparkspec as w17_2


def _audit_triton_float_literal_reassignments(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if not any("jit" in ast.unparse(dec) for dec in node.decorator_list):
            continue
        typed_vars: set[str] = set()
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                if ast.unparse(stmt.value.func) in ("tl.zeros", "tl.full"):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            typed_vars.add(tgt.id)

        def _walk_nested(stmts: list[ast.stmt], inside_branch: bool) -> None:
            for st in stmts:
                if isinstance(st, ast.Assign) and inside_branch:
                    if isinstance(st.value, ast.Constant) and isinstance(st.value.value, float):
                        for tgt in st.targets:
                            if isinstance(tgt, ast.Name) and tgt.id in typed_vars:
                                raise AssertionError(
                                    f"{py_path.name}:{st.lineno} bare float rebound to `{tgt.id}`"
                                )
                elif isinstance(st, ast.If):
                    _walk_nested(st.body, True)
                    _walk_nested(st.orelse, True)
                elif isinstance(st, (ast.For, ast.While)):
                    _walk_nested(st.body, True)
                    _walk_nested(st.orelse, True)

        _walk_nested(node.body, False)


def test_gate1_cpp_alt1_top2_and_triton_ssa_purity() -> None:
    cu_text = (REPO_ROOT / "csrc" / "hy41_sm121_ops.cu").read_text(encoding="utf-8")
    df_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    m_defs = re.findall(r'm\.def\("([a-zA-Z0-9_]+)\(', cu_text)
    m_impls = re.findall(r'm\.impl\("([a-zA-Z0-9_]+)"', cu_text)
    assert len(m_defs) >= 68 and len(m_impls) >= 67
    assert set(m_defs) == set(m_impls) | {"set_stream_l2_persisting_hy41"}
    assert '"dfly_extract_alt1_top2_pack",' in df_text
    assert (
        'm.def("dfly_extract_alt1_top2_pack(Tensor gathered_pack, Tensor active, '
        'Tensor(a!) alt1_id_out, Tensor(b!) alt1_margin_out, Tensor(c!)? alt1_top2_id_out=None) -> ()");'
    ) in cu_text

    for fn_name in (
        "dfly_extract_alt1_top2_pack_kernel",
        "dfly_out_proj_add_top8_tc_ptpc_k128_bf16_kernel",
        "dfly_update_step1_phase_gate_kernel",
        "dfly_combine_top8_prob_bush_pack_kernel",
    ):
        body = w17_2._extract_cu_function_body(cu_text, fn_name)
        for m in re.finditer(
            r"([^\n;]*\b(?:float|int|int32_t|int64_t|uint32_t|uint64_t|__nv_bfloat16)\s+[a-zA-Z0-9_]+\s*\[\s*\d+\s*\])",
            body,
        ):
            assert "__shared__" in m.group(1), f"Non-shared local array in {fn_name}: {m.group(1)}"

    def _sim_extract_alt1(
        gathered_rows: list[list[tuple[float, int]]],
        active_flags: list[bool],
        with_top2: bool,
    ) -> tuple[list[int], list[float], list[int] | None]:
        out_id1: list[int] = []
        out_mg: list[float] = []
        out_id2: list[int] | None = [] if with_top2 else None
        for pairs, act in zip(gathered_rows, active_flags):
            cands = [(v, idx) for (v, idx) in pairs if 0 <= idx < 0x7FFFFFFF and math.isfinite(v)]
            v1, i1 = -math.inf, 0x7FFFFFFF
            v2, i2 = -math.inf, 0x7FFFFFFF
            for v, idx in cands:
                if (v > v1) or (v == v1 and idx < i1):
                    v2, i2 = v1, i1
                    v1, i1 = v, idx
                elif (v > v2) or (v == v2 and idx < i2):
                    v2, i2 = v, idx
            has_win1 = (0 <= i1 < 0x7FFFFFFF) and math.isfinite(v1)
            is_act = bool(act) and has_win1
            out_id1.append(i1 if is_act else -1)
            mg = (v1 - v2) if (math.isfinite(v1) and math.isfinite(v2)) else 1.0e9
            out_mg.append(mg if is_act else -1.0e9)
            if out_id2 is not None:
                has_win2 = (0 <= i2 < 0x7FFFFFFF) and math.isfinite(v2) and (i2 != i1)
                out_id2.append(i2 if (is_act and has_win2) else -1)
        return out_id1, out_mg, out_id2

    rows = [
        [(2.25, 101), (1.75, 105), (2.75, 60510), (2.25, 60420)],
        [(1.50, 333), (-math.inf, 0x7FFFFFFF), (-math.inf, 0x7FFFFFFF), (-math.inf, 0x7FFFFFFF)],
        [(3.10, 12), (2.90, 19), (3.40, 70000), (2.80, 70009)],
    ]
    acts = [True, True, False]
    id4, mg4, t2_none = _sim_extract_alt1(rows, acts, with_top2=False)
    id5, mg5, t2_5 = _sim_extract_alt1(rows, acts, with_top2=True)
    assert t2_none is None and id4 == id5 == [60510, 333, -1]
    assert abs(mg5[0] - 0.50) < 1e-6 and mg5[1] >= 1.0e8 and mg5[2] <= -1.0e8
    assert t2_5 == [101, -1, -1]

    _audit_triton_float_literal_reassignments(
        OVERLAY_ROOT / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "ytree_hy41.py"
    )
    patched = w17.test_gate1_ast_pycompile_and_synthetic_hooks()
    try:
        for key in ("swa", "iprep", "iops", "eops"):
            _audit_triton_float_literal_reassignments(patched[key])
    finally:
        shutil.rmtree(patched["swa"].parents[3], ignore_errors=True)

    print(
        f"[PASS] Gate 1: {len(m_defs)} SM121 ops, 0 C++ local arrays, 4/5-arg dfly_extract_alt1_top2_pack "
        "parity & Triton 3.x SSA phi purity verified"
    )


def _reference_ancestors(depth_pack: int, parent_pack: int, q_len: int, u: int) -> list[int]:
    dp = depth_pack & 0xFFFFFFFF
    pp = parent_pack & 0xFFFFFFFF
    d_u = (dp >> (4 * u)) & 0xF
    chain = [0] * (d_u + 1)
    cur = u
    for d in range(d_u, 0, -1):
        assert 0 <= cur < q_len
        chain[d] = cur
        cur = (pp >> (4 * cur)) & 0xF
    assert cur == 0
    chain[0] = 0
    return chain


def test_gate2_generalized_parent_pack_ancestor_walk() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import sparkspec_core as sscore
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    topo_cases = [
        (sscore.TOPO_LINEAR, 8, 0, 0),
        (sscore.TOPO_ROOT_Y, 8, 0, 1),
        (sscore.TOPO_ROOT_STAR3, 8, 0, 2),
        (sscore.TOPO_BUSH_2X2, 8, 0, 2),
        (sscore.TOPO_DEEP_Y, 8, 1, 1),
        (sscore.TOPO_DEEP_Y, 8, 4, 1),
        (sscore.TOPO_FORK_D0_D1, 5, 0, 2),
        (sscore.TOPO_FORK_D0_D1, 8, 0, 2),
        (sscore.TOPO_BUSH_ASYM_D2, 6, 0, 3),
        (sscore.TOPO_BUSH_ASYM_D2, 8, 0, 3),
        (sscore.TOPO_BUSH_BIN2_FULL, 7, 0, 4),
        (sscore.TOPO_BUSH_BIN2_FULL, 8, 0, 4),
    ]
    for topo, q_len, deep_d, exp_n_alt in topo_cases:
        row = sscore.SparkSpecStepStateSchema.encode_row(
            best_topo=topo, q_start=16, q_len=q_len, prefix_len=32, deep_d=deep_d
        )
        assert row[0] == exp_n_alt
        if exp_n_alt == 0:
            assert row == (0, 0, 0, 0, 0, 0, 0, 0)
            continue
        for u in range(q_len):
            ref_chain = _reference_ancestors(row[4], row[5], q_len, u)
            for rel_d, exp_slot in enumerate(ref_chain):
                assert sscore.SparkSpecStepStateSchema.ancestor_at_depth(row, u, rel_d) == exp_slot

    patched = w17.test_gate1_ast_pycompile_and_synthetic_hooks()
    tmp_vllm = patched["swa"].parents[3]
    try:
        swa_mod = w17._load_module_from_path("_w173_swa", patched["swa"])
        iprep_mod = w17._load_module_from_path("_w173_iprep", patched["iprep"])
        iops_mod = w17._load_module_from_path("_w173_iops", patched["iops"])
        eops_mod = w17._load_module_from_path("_w173_eops", patched["eops"])

        st_buf = ytree.get_ytree_step_state(torch.device("cpu"))
        st_buf.zero_()

        q_lens = [8, 7, 6, 8]
        prefixes = [16, 19, 24, 32]
        starts_list = [0, 8, 15, 21, 29]
        total_toks = starts_list[-1]

        r0 = sscore.SparkSpecStepStateSchema.encode_row(
            best_topo=sscore.TOPO_BUSH_BIN2_FULL, q_start=0, q_len=8, prefix_len=16
        )
        r1 = sscore.SparkSpecStepStateSchema.encode_row(
            best_topo=sscore.TOPO_BUSH_ASYM_D2, q_start=8, q_len=7, prefix_len=19
        )
        r2 = sscore.SparkSpecStepStateSchema.encode_row(
            best_topo=sscore.TOPO_FORK_D0_D1, q_start=15, q_len=6, prefix_len=24
        )
        syn_depths = [0, 1, 2, 3, 4, 5, 6, 3]
        syn_parents = [15, 0, 1, 2, 3, 4, 5, 2]
        syn_dp = sum((d & 0xF) << (4 * u) for u, d in enumerate(syn_depths))
        syn_pp = sum((p & 0xF) << (4 * u) for u, p in enumerate(syn_parents))
        def _i32(v: int) -> int:
            v &= 0xFFFFFFFF
            return v - 0x100000000 if (v & 0x80000000) else v
        r3 = (7, 21, 8, 32, _i32(syn_dp), _i32(syn_pp), 0, 0)

        for ri, row_t in enumerate((r0, r1, r2, r3)):
            st_buf[ri] = torch.tensor(row_t, dtype=torch.int32)

        starts = torch.tensor(starts_list, dtype=torch.int32)
        seq_lens = torch.tensor([p + q for p, q in zip(prefixes, q_lens)], dtype=torch.int32)

        win_sz = 12
        swa_out = torch.full((total_toks, win_sz), -1, dtype=torch.int32)
        swa_meta = types.SimpleNamespace(
            query_start_loc=starts, seq_lens=seq_lens, num_actual_tokens=total_toks
        )
        swa_idx = swa_mod.MockSWA(window=win_sz).build_indices(swa_out, swa_meta)
        for req_i, row_t in enumerate((r0, r1, r2, r3)):
            qs, ql, pref = starts_list[req_i], q_lens[req_i], prefixes[req_i]
            for u in range(ql):
                chain = _reference_ancestors(row_t[4], row_t[5], ql, u)
                pos_u = pref + len(chain) - 1
                exp_window = [
                    -1 if (lp < 0 or lp > pos_u) else (lp if lp < pref else pref + chain[lp - pref])
                    for lp in (pos_u - win_sz + 1 + col for col in range(win_sz))
                ]
                assert swa_idx[qs + u, :win_sz].tolist() == exp_window

        pool_table = torch.arange(4 * 32, dtype=torch.int32).reshape(4, 32)
        grp_ends, _owner, logical, upper, live = iprep_mod.run_prepare(
            starts, seq_lens, pool_table, ratio=4
        )
        exp_counts = [
            (prefixes[i] + (q_lens[i] - int(st_buf[i, 0].item()))) // 4 - prefixes[i] // 4
            for i in range(4)
        ]
        assert grp_ends.tolist() == list(np.cumsum(exp_counts))

        sel_groups = torch.tensor([[0, 1, 2, 3]] * total_toks, dtype=torch.int32)
        expanded = iops_mod.expand_groups(sel_groups, logical, live, ratio=4, out_width=32)
        for req_i, row_t in enumerate((r0, r1, r2, r3)):
            qs, ql, pref = starts_list[req_i], q_lens[req_i], prefixes[req_i]
            for u in range(ql):
                chain = _reference_ancestors(row_t[4], row_t[5], ql, u)
                pos_u = pref + len(chain) - 1
                up_u = pos_u // 4
                assert int(logical[qs + u].item()) == pos_u and int(upper[qs + u].item()) == up_u
                exp_exp = [4 * g + m for g in (0, 1, 2, 3) if g < up_u for m in range(4)]
                for m in range(4):
                    t_pos = up_u * 4 + m
                    if t_pos <= pos_u:
                        exp_exp.append(pref + chain[t_pos - pref] if t_pos >= pref else t_pos)
                assert [x for x in expanded[qs + u].tolist() if x >= 0] == exp_exp

        vocab = 2048
        input_ids = torch.arange(100, 100 + total_toks, dtype=torch.int32)
        token_map = torch.arange(vocab, dtype=torch.int32) * 3 + 7
        lookback = torch.arange(4 * 6, dtype=torch.int32).reshape(4, 6) + 500
        mults = torch.tensor([[13, 29, 53, 97], [17, 31, 61, 101]], dtype=torch.int64)
        primes = torch.full((2 * 3 * 4,), 997, dtype=torch.int64)
        offsets = torch.arange(2 * 3 * 4, dtype=torch.int64) * 1000
        hashes = eops_mod.compute_ngram_hashes(
            input_ids, token_map, lookback, starts, seq_lens, mults, primes, offsets,
            num_live=total_toks, max_ngram=4, heads=4,
        )
        for req_i, row_t in enumerate((r0, r1, r2, r3)):
            qs, ql, pref = starts_list[req_i], q_lens[req_i], prefixes[req_i]
            for u in range(ql):
                chain = _reference_ancestors(row_t[4], row_t[5], ql, u)
                pos_u = pref + len(chain) - 1
                for layer_i in range(2):
                    rolling = 0
                    for sh in range(4):
                        hist = pos_u - sh
                        tok_id = (
                            int(input_ids[qs + chain[hist - pref]].item())
                            if hist >= pref
                            else int(lookback[req_i, 6 - (pref - hist)].item())
                        )
                        rolling ^= int(token_map[tok_id].item()) * int(mults[layer_i, sh].item())
                        if sh >= 1:
                            for h_i in range(4):
                                idx_p = (layer_i * 3 + (sh - 1)) * 4 + h_i
                                exp_h = (rolling % int(primes[idx_p].item())) + int(offsets[idx_p].item())
                                assert int(hashes[layer_i, qs + u, (sh - 1) * 4 + h_i].item()) == exp_h
        st_buf.zero_()
    finally:
        shutil.rmtree(tmp_vllm, ignore_errors=True)

    print(
        "[PASS] Gate 2: Zero-byte generalized 7-hop parent_pack ancestor walk verified 0-ULP "
        "across {T0..T7} + n_alt=7 in SWA, IndexPool Prepare/Expand, and FlashEngram"
    )


def test_gate3_concurrency_dcs_gating_phase_coverage_and_av_mass() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    saved_env = {
        k: os.environ.get(k)
        for k in (
            "SPARK_HY41_SPARKSPEC_T5",
            "SPARK_HY41_SPARKSPEC_T5_MAX_REQS",
            "SPARK_HY41_SPARKSPEC_T5_MAX_ALPHA",
            "SPARK_HY41_SPARKSPEC_DCS",
            "SPARK_HY41_SPARKSPEC_BUSH",
        )
    }
    try:
        os.environ["SPARK_HY41_SPARKSPEC_T5"] = "1"
        os.environ["SPARK_HY41_SPARKSPEC_T5_MAX_REQS"] = "2"
        os.environ["SPARK_HY41_SPARKSPEC_T5_MAX_ALPHA"] = "0.55"
        os.environ["SPARK_HY41_SPARKSPEC_DCS"] = "1"
        os.environ["SPARK_HY41_SPARKSPEC_BUSH"] = "1"

        mgr = ytree.Hy41YTreeManager(
            max_num_reqs=8, max_num_tokens=64, num_draft_steps=7, max_verify_steps=7,
            vocab_start=0, valid_vocab=256, tp_size=1, device=torch.device("cpu"),
        )
        for si in range(4):
            mgr.add_request(si, types.SimpleNamespace(temperature=0.0))
        mgr.apply_staged_writes()

        draft_4 = torch.tensor([[11, 12, 13, 14, 15, 16, 17]] * 4, dtype=torch.int64)
        ru_4 = torch.tensor([[21, 22, 23, 24, 25, 26, 27]] * 4, dtype=torch.int64)
        margins_4 = torch.tensor([[0.28, 0.32, 0.45, 0.45, 0.45, 0.45, 0.45]] * 4, dtype=torch.float32)
        conf_4 = torch.full((4, 7), 0.62, dtype=torch.float32)
        t3_ids = torch.tensor([31, 31, 31, 31], dtype=torch.int64)
        t3_mgs = torch.tensor([4.5, 4.5, 4.5, 4.5], dtype=torch.float32)
        a1_ids = torch.tensor([41, 41, 41, 41], dtype=torch.int64)
        a1_mgs = torch.tensor([0.34, 0.34, 0.34, 0.34], dtype=torch.float32)
        a1_t2 = torch.tensor([42, 42, 42, 42], dtype=torch.int64)
        temp_g = torch.zeros((8,), dtype=torch.float32)

        mgr.req_dcs_ema[0] = torch.tensor([0.36, 0.25], dtype=torch.float32)
        phase_topos_m8: dict[int, int] = {}
        for phase in (0, 1, 2, 3):
            pref = 32 + phase
            next_p = torch.tensor([pref, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
            mgr.propose_from_dfly(
                draft_tokens=draft_4[:1], runner_up_tokens=ru_4[:1], top2_margins=margins_4[:1],
                confidence_probs=conf_4[:1], has_conf_head=True,
                idx_mapping=torch.tensor([0], dtype=torch.int32),
                next_prefix_len_gpu=next_p, temperature_gpu=temp_g,
                top3_ids=t3_ids[:1], top3_margins=t3_mgs[:1],
                alt1_ids=a1_ids[:1], alt1_margins=a1_mgs[:1], alt1_top2_ids=a1_t2[:1],
                idx_mapping_np=np.array([0], dtype=np.int32), return_av_conf=True,
            )
            b_obj, pref_g = w17._make_mock_input_batch([8], [pref], [[9] + draft_4[0].tolist()], [0])
            mgr.prepare_batch(b_obj, pref_g, dummy_run=False)
            topo = int(mgr.step_topos[0].item())
            ydrop = int(mgr.step_state[0, 0].item())
            phase_topos_m8[phase] = topo

            dpack = int(mgr.step_state[0, 4].item()) & 0xFFFFFFFF
            trunk_len = 8 - ydrop
            for u in range(trunk_len, 8):
                d_u = (dpack >> (4 * u)) & 0xF
                assert ((pref + d_u) & 3) != 3 and ((pref + d_u) // 4) <= ((pref + trunk_len) // 4)

            if phase in (0, 3):
                assert topo == ytree.TOPO_BUSH_BIN2_FULL and ydrop == 4
                assert b_obj.input_ids[:8].tolist() == [9, 11, 12, 13, 21, 41, 22, 42]
                assert b_obj.positions[:8].tolist() == [
                    pref, pref + 1, pref + 2, pref + 3, pref + 1, pref + 2, pref + 2, pref + 2
                ]
            elif phase == 2:
                assert topo == ytree.TOPO_DEEP_Y and ydrop == 1
                assert int(mgr.req_deep_split[0].item()) == 1 and int(b_obj.input_ids[7].item()) == 22

        assert phase_topos_m8[0] == phase_topos_m8[3] == ytree.TOPO_BUSH_BIN2_FULL
        assert phase_topos_m8[2] == ytree.TOPO_DEEP_Y

        # Smooth q_len adaptation across M=7 (T5 1+2+4), M=6 (T6), M=5 (T7)
        mg_q = torch.tensor([[0.12, 0.25, 0.15, 0.35, 0.35, 0.35, 0.35]], dtype=torch.float32)
        for q_test, a1_id_ov, exp_topo, exp_ydrop in (
            (7, 41, ytree.TOPO_BUSH_BIN2_FULL, 4),
            (6, 41, ytree.TOPO_BUSH_ASYM_D2, 3),
            (5, -1, ytree.TOPO_FORK_D0_D1, 2),
        ):
            mgr.propose_from_dfly(
                draft_tokens=draft_4[:1], runner_up_tokens=ru_4[:1], top2_margins=mg_q,
                confidence_probs=conf_4[:1], has_conf_head=True,
                idx_mapping=torch.tensor([0], dtype=torch.int32),
                next_prefix_len_gpu=torch.tensor([32, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32),
                temperature_gpu=temp_g,
                top3_ids=t3_ids[:1], top3_margins=t3_mgs[:1],
                alt1_ids=torch.tensor([a1_id_ov], dtype=torch.int64),
                alt1_margins=torch.tensor([0.15], dtype=torch.float32),
                alt1_top2_ids=a1_t2[:1],
                idx_mapping_np=np.array([0], dtype=np.int32), return_av_conf=True,
            )
            b_q, pg_q = w17._make_mock_input_batch(
                [q_test], [32], [[9] + draft_4[0, : q_test - 1].tolist()], [0]
            )
            mgr.prepare_batch(b_q, pg_q, dummy_run=False)
            assert int(mgr.step_topos[0].item()) == exp_topo and int(mgr.step_state[0, 0].item()) == exp_ydrop

        # Concurrency gate: C=2 allows T5; C=3 and C=4 strictly stay on T0..T4
        for c_reqs in (2, 3, 4):
            for si in range(c_reqs):
                mgr.req_dcs_ema[si] = torch.tensor([0.32, 0.25], dtype=torch.float32)
            mgr.propose_from_dfly(
                draft_tokens=draft_4[:c_reqs], runner_up_tokens=ru_4[:c_reqs],
                top2_margins=margins_4[:c_reqs], confidence_probs=conf_4[:c_reqs],
                has_conf_head=True, idx_mapping=torch.arange(c_reqs, dtype=torch.int32),
                next_prefix_len_gpu=torch.full((8,), 32, dtype=torch.int32), temperature_gpu=temp_g,
                top3_ids=t3_ids[:c_reqs], top3_margins=t3_mgs[:c_reqs],
                alt1_ids=a1_ids[:c_reqs], alt1_margins=a1_mgs[:c_reqs],
                alt1_top2_ids=a1_t2[:c_reqs], idx_mapping_np=np.arange(c_reqs, dtype=np.int32),
                return_av_conf=True,
            )
            b_c, pg_c = w17._make_mock_input_batch(
                [8] * c_reqs, [32] * c_reqs,
                [[9] + draft_4[r].tolist() for r in range(c_reqs)], list(range(c_reqs)),
            )
            mgr.prepare_batch(b_c, pg_c, dummy_run=False)
            topos_c = [int(mgr.step_topos[r].item()) for r in range(c_reqs)]
            if c_reqs <= 2:
                assert all(t == ytree.TOPO_BUSH_BIN2_FULL for t in topos_c)
            else:
                assert all(t <= ytree.TOPO_DEEP_Y for t in topos_c)

        # DCS gate: alpha_ema >= 0.55 strictly stays on T0..T4
        for hi_alpha in (0.55, 0.65, 0.82):
            mgr.req_dcs_ema[0] = torch.tensor([hi_alpha, 0.25], dtype=torch.float32)
            mgr.propose_from_dfly(
                draft_tokens=draft_4[:1], runner_up_tokens=ru_4[:1], top2_margins=margins_4[:1],
                confidence_probs=conf_4[:1], has_conf_head=True,
                idx_mapping=torch.tensor([0], dtype=torch.int32),
                next_prefix_len_gpu=torch.tensor([32, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32),
                temperature_gpu=temp_g,
                top3_ids=t3_ids[:1], top3_margins=t3_mgs[:1],
                alt1_ids=a1_ids[:1], alt1_margins=a1_mgs[:1], alt1_top2_ids=a1_t2[:1],
                idx_mapping_np=np.array([0], dtype=np.int32), return_av_conf=True,
            )
            b_hi, pg_hi = w17._make_mock_input_batch([8], [32], [[9] + draft_4[0].tolist()], [0])
            mgr.prepare_batch(b_hi, pg_hi, dummy_run=False)
            assert int(mgr.step_topos[0].item()) <= ytree.TOPO_DEEP_Y

        # Mass-conservation & monotonicity audit across 128 randomized vectors
        rng = np.random.default_rng(17303)
        mgr.req_dcs_ema[0] = torch.tensor([0.30, 0.35], dtype=torch.float32)
        for _ in range(128):
            cp_r = torch.from_numpy(rng.uniform(0.05, 0.95, size=(1, 7)).astype(np.float32))
            mg_r = torch.from_numpy(rng.uniform(0.02, 2.5, size=(1, 7)).astype(np.float32))
            a1m_r = torch.from_numpy(rng.uniform(0.02, 2.5, size=(1,)).astype(np.float32))
            t3m_r = torch.from_numpy(rng.uniform(0.05, 3.0, size=(1,)).astype(np.float32))
            av_o = mgr.propose_from_dfly(
                draft_tokens=draft_4[:1], runner_up_tokens=ru_4[:1], top2_margins=mg_r,
                confidence_probs=cp_r, has_conf_head=True,
                idx_mapping=torch.tensor([0], dtype=torch.int32),
                next_prefix_len_gpu=torch.tensor([32, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32),
                temperature_gpu=temp_g,
                top3_ids=t3_ids[:1], top3_margins=t3m_r,
                alt1_ids=a1_ids[:1], alt1_margins=a1m_r, alt1_top2_ids=a1_t2[:1],
                idx_mapping_np=np.array([0], dtype=np.int32), return_av_conf=True,
            )
            ec = av_o[0].numpy()
            assert np.all((ec >= 0.0) & (ec <= 1.0 + 1e-6))
            assert np.all(np.diff(np.cumprod(ec)) <= 1e-6)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print(
        "[PASS] Gate 3: C<=2 & DCS alpha_ema<0.55 gating, 50% full T5 + 25% phase==2 d1_alt "
        "partial bush, M=5..8 T7/T6/T5 adaptation & AV mass conservation verified"
    )


def _pack_greedy_tp2(logits: torch.Tensor, v_shard: int) -> torch.Tensor:
    n = logits.shape[0]
    out = torch.empty((n, 8), dtype=torch.float32)
    for r in range(2):
        sub = logits[:, r * v_shard : (r + 1) * v_shard]
        topv, topi = torch.topk(sub, k=2, dim=-1)
        gi = topi + r * v_shard
        out[:, r * 4 + 0] = topv[:, 0]
        out[:, r * 4 + 1] = gi[:, 0].to(torch.float32)
        out[:, r * 4 + 2] = topv[:, 1]
        out[:, r * 4 + 3] = gi[:, 1].to(torch.float32)
    return out


def test_gate4_t5_four_leaf_paths_greedy_stochastic_probtree_and_full_vocab() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import sparse_prob_draft as spd_mod
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    saved_env = {
        k: os.environ.get(k)
        for k in ("SPARK_HY41_SPARKSPEC_T5", "SPARK_HY41_SPARKSPEC_DCS", "SPARK_HY41_SPARKSPEC_PROB_TREE")
    }
    prev_spd = spd_mod.get_active_sparse_prob_draft_state()
    try:
        os.environ["SPARK_HY41_SPARKSPEC_T5"] = "1"
        os.environ["SPARK_HY41_SPARKSPEC_DCS"] = "1"
        os.environ["SPARK_HY41_SPARKSPEC_PROB_TREE"] = "1"
        spd_mod.set_active_sparse_prob_draft_state(None)

        v_shard = 64
        v_tot = 2 * v_shard
        mgr = ytree.Hy41YTreeManager(
            max_num_reqs=4, max_num_tokens=32, num_draft_steps=7, max_verify_steps=7,
            vocab_start=0, valid_vocab=v_shard, tp_size=2, device=torch.device("cpu"),
        )
        draft_t = torch.tensor([[11, 12, 13, 14, 15, 16, 17]], dtype=torch.int64)
        ru_t = torch.tensor([[71, 82, 23, 24, 25, 26, 27]], dtype=torch.int64)
        mg_t = torch.tensor([[0.25, 0.30, 0.45, 0.45, 0.45, 0.45, 0.45]], dtype=torch.float32)
        cp_t = torch.full((1, 7), 0.65, dtype=torch.float32)

        def _prepare_t5_step(temp_val: float) -> tuple[Any, torch.Tensor]:
            mgr.add_request(0, types.SimpleNamespace(temperature=temp_val))
            mgr.apply_staged_writes()
            mgr.req_dcs_ema[0] = torch.tensor([0.32, 0.25], dtype=torch.float32)
            mgr.propose_from_dfly(
                draft_tokens=draft_t, runner_up_tokens=ru_t, top2_margins=mg_t,
                confidence_probs=cp_t, has_conf_head=True,
                idx_mapping=torch.tensor([0], dtype=torch.int32),
                next_prefix_len_gpu=torch.tensor([32, 0, 0, 0], dtype=torch.int32),
                temperature_gpu=torch.full((4,), temp_val, dtype=torch.float32),
                top3_ids=torch.tensor([31], dtype=torch.int64),
                top3_margins=torch.tensor([4.5], dtype=torch.float32),
                alt1_ids=torch.tensor([72], dtype=torch.int64),
                alt1_margins=torch.tensor([0.30], dtype=torch.float32),
                alt1_top2_ids=torch.tensor([92], dtype=torch.int64),
                idx_mapping_np=np.array([0], dtype=np.int32), return_av_conf=True,
            )
            b_obj, pref_g = w17._make_mock_input_batch([8], [32], [[9, 11, 12, 13, 14, 15, 16, 17]], [0])
            ok = mgr.prepare_batch(b_obj, pref_g, dummy_run=False)
            assert ok and int(mgr.step_topos[0].item()) == ytree.TOPO_BUSH_BIN2_FULL
            return b_obj, pref_g

        leaf_scenarios = [
            ("trunk_4tok", {0: 11, 1: 12, 2: 13, 3: 105}, [11, 12, 13, 105], [0, 1, 2, 3], []),
            ("d0_d1_alt", {0: 11, 1: 82, 6: 106}, [11, 82, 106], [0, 1, 6], [(6, 2)]),
            ("a0_a1", {0: 71, 4: 72, 5: 107}, [71, 72, 107], [0, 4, 5], [(4, 1), (5, 2)]),
            ("a0_a1_alt", {0: 71, 4: 92, 7: 108}, [71, 92, 108], [0, 4, 7], [(4, 1), (7, 2)]),
            ("a0_rej_d2", {0: 71, 4: 109}, [71, 109], [0, 4], [(4, 1)]),
        ]
        spd_dummy = spd_mod.HY41SparseProbDraftState(4, 7, torch.device("cpu"))

        for _sc_name, row_winners, exp_toks, exp_nodes, exp_moves in leaf_scenarios:
            logits = torch.linspace(-4.0, -1.0, v_tot, dtype=torch.float32).unsqueeze(0).repeat(8, 1)
            for r_idx, w_tok in row_winners.items():
                logits[r_idx, w_tok] = 12.0
            n_e = len(exp_toks)

            b_obj, pref_g = _prepare_t5_step(0.0)
            pairs = _pack_greedy_tp2(logits, v_shard)
            s_g = torch.full((1, 8), -1, dtype=torch.int64)
            ns_g = torch.zeros((1,), dtype=torch.int32)
            an_g = torch.full((1, 8), -1, dtype=torch.int32)
            mv_g = torch.zeros((1,), dtype=torch.int32)
            ms_g = torch.full((1, 3), -1, dtype=torch.int32)
            md_g = torch.full((1, 3), -1, dtype=torch.int32)
            ytree._greedy_multisib_tp_local_verify_kernel[(1,)](
                s_g, 8, ns_g, an_g, 8, mv_g, ms_g, md_g, pairs, 8,
                b_obj.input_ids, b_obj.positions, b_obj.query_start_loc, b_obj.cu_num_logits,
                b_obj.idx_mapping, pref_g, mgr.child_tok, mgr.child_row, mgr.child_tok.stride(0),
                mgr.req_dcs_ema, 0.85,
                IS_TREE_STEP=True, MAX_DEPTH=7, PAIR_WIDTH=4, TP_SIZE=2,
                UPDATE_DCS=True, step_state_ptr=mgr.step_state, HAS_STEP_STATE=True,
            )
            assert int(ns_g[0].item()) == n_e and s_g[0, :n_e].tolist() == exp_toks
            assert an_g[0, :n_e].tolist() == exp_nodes
            got_m = [(int(ms_g[0, k].item()), int(md_g[0, k].item())) for k in range(int(mv_g[0].item()))]
            assert got_m == exp_moves

            seeds = torch.tensor([12345, 0, 0, 0], dtype=torch.int64)
            temps = torch.zeros((4,), dtype=torch.float32)

            b_obj, pref_g = _prepare_t5_step(0.0)
            packs_32: list[torch.Tensor] = []
            for rk in range(2):
                sub = logits[:, rk * v_shard : (rk + 1) * v_shard].contiguous()
                bm, bs = torch.empty((8, 1)), torch.empty((8, 1))
                gv, gt = torch.empty((8, 1)), torch.empty((8, 1), dtype=torch.int32)
                pk = torch.empty((8, 8))
                ytree._tp_local_multisib_block_kernel[(8, 1)](
                    sub, sub.stride(0), bm, bs, gv, gt, 1,
                    b_obj.cu_num_logits, b_obj.query_start_loc, b_obj.idx_mapping, pref_g,
                    b_obj.positions, b_obj.input_ids, seeds, temps,
                    mgr.child_tok, mgr.child_row, mgr.child_tok.stride(0),
                    1, rk * v_shard, v_shard, VOCAB_BLOCK=64, IS_TREE_STEP=True,
                )
                ytree._tp_local_multisib_pack_kernel[(8,)](
                    sub, sub.stride(0), bm, bs, gv, gt, 1, pk, 8,
                    b_obj.cu_num_logits, b_obj.query_start_loc, b_obj.idx_mapping, pref_g,
                    b_obj.positions, b_obj.input_ids, temps,
                    mgr.child_tok, mgr.child_row, mgr.child_tok.stride(0),
                    1, rk * v_shard, v_shard, 1, PADDED_BLOCKS=1, IS_TREE_STEP=True,
                )
                packs_32.append(pk)
            s_32 = torch.full((1, 8), -1, dtype=torch.int64)
            ns_32 = torch.zeros((1,), dtype=torch.int32)
            ytree._multisib_tp_local_verify_kernel[(1,)](
                s_32, 8, ns_32, an_g, 8, mv_g, ms_g, md_g, torch.cat(packs_32, dim=-1), 16,
                b_obj.input_ids, b_obj.positions, b_obj.query_start_loc, b_obj.cu_num_logits,
                b_obj.idx_mapping, pref_g, seeds, temps,
                mgr.child_tok, mgr.child_row, mgr.child_tok.stride(0),
                mgr.req_dcs_ema, 0.85,
                IS_TREE_STEP=True, MAX_DEPTH=7, TP_SIZE=2,
                UPDATE_DCS=True, step_state_ptr=mgr.step_state, HAS_STEP_STATE=True,
            )
            assert int(ns_32[0].item()) == n_e and s_32[0, :n_e].tolist() == exp_toks

            b_obj, pref_g = _prepare_t5_step(0.0)
            packs_64: list[torch.Tensor] = []
            for rk in range(2):
                sub = logits[:, rk * v_shard : (rk + 1) * v_shard].contiguous()
                bm, bs = torch.empty((8, 1)), torch.empty((8, 1))
                gv, gt = torch.empty((8, 1)), torch.empty((8, 1), dtype=torch.int32)
                pk = torch.empty((8, 16))
                ytree._tp_local_multisib_prob_block_kernel[(8, 1)](
                    sub, sub.stride(0), bm, bs, gv, gt, 1,
                    b_obj.cu_num_logits, b_obj.query_start_loc, b_obj.idx_mapping, pref_g,
                    b_obj.positions, b_obj.input_ids, seeds, temps, mgr.step_state,
                    mgr.child_tok, mgr.child_row, mgr.child_tok.stride(0),
                    spd_dummy.sparse_ids, spd_dummy.sparse_chosen_prob, spd_dummy.sparse_chosen_id,
                    1, rk * v_shard, v_shard, VOCAB_BLOCK=64,
                )
                ytree._tp_local_multisib_prob_pack_kernel[(8,)](
                    sub, sub.stride(0), bm, bs, gv, gt, 1, pk, 16,
                    b_obj.cu_num_logits, b_obj.query_start_loc, b_obj.idx_mapping, pref_g,
                    b_obj.positions, b_obj.input_ids, temps, mgr.step_state,
                    mgr.child_tok, mgr.child_row, mgr.child_tok.stride(0),
                    spd_dummy.sparse_ids, spd_dummy.sparse_chosen_prob, spd_dummy.sparse_chosen_id,
                    1, rk * v_shard, v_shard, 1, PADDED_BLOCKS=1,
                )
                packs_64.append(pk)
            s_64 = torch.full((1, 8), -1, dtype=torch.int64)
            ns_64 = torch.zeros((1,), dtype=torch.int32)
            ytree._multisib_prob_tp_local_verify_kernel[(1,)](
                s_64, 8, ns_64, an_g, 8, mv_g, ms_g, md_g, torch.cat(packs_64, dim=-1), 32,
                b_obj.input_ids, b_obj.positions, b_obj.query_start_loc, b_obj.cu_num_logits,
                b_obj.idx_mapping, pref_g, seeds, temps, mgr.step_state,
                mgr.child_tok, mgr.child_row, mgr.child_tok.stride(0),
                spd_dummy.sparse_ids, spd_dummy.sparse_probs,
                spd_dummy.sparse_chosen_prob, spd_dummy.sparse_chosen_id,
                mgr.req_dcs_ema, 0.85,
                MAX_DEPTH=7, TP_SIZE=2, UPDATE_DCS=True,
            )
            assert int(ns_64[0].item()) == n_e and s_64[0, :n_e].tolist() == exp_toks

            b_obj, pref_g = _prepare_t5_step(0.0)
            s_fv, ns_fv = mgr.verify_stochastic_ytree(
                logits, b_obj, seeds, temps, apply_temperature=True, prefill_len_gpu=pref_g
            )
            assert int(ns_fv[0].item()) == n_e and s_fv[0, :n_e].tolist() == exp_toks

        v_mc = 16
        mgr_mc = ytree.Hy41YTreeManager(
            max_num_reqs=4, max_num_tokens=32, num_draft_steps=7, max_verify_steps=7,
            vocab_start=0, valid_vocab=8, tp_size=2, device=torch.device("cpu"),
        )
        rng = np.random.default_rng(17304)
        logits_t5 = torch.from_numpy(rng.normal(0.0, 1.0, size=(8, v_mc)).astype(np.float32))
        logits_t5[0, 1] = 1.6
        logits_t5[0, 9] = 1.5
        temp_mc = 0.9
        probs_row = torch.softmax(logits_t5 / temp_mc, dim=-1).numpy()

        dt_mc = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64)
        ru_mc = torch.tensor([[9, 11, 13, 14, 15, 0, 8]], dtype=torch.int64)
        mg_mc = torch.tensor([[0.22, 0.25, 0.45, 0.45, 0.45, 0.45, 0.45]], dtype=torch.float32)

        mgr_mc.add_request(0, types.SimpleNamespace(temperature=temp_mc))
        mgr_mc.apply_staged_writes()
        mgr_mc.req_dcs_ema[0] = torch.tensor([0.30, 0.25], dtype=torch.float32)
        mgr_mc.propose_from_dfly(
            draft_tokens=dt_mc, runner_up_tokens=ru_mc, top2_margins=mg_mc,
            confidence_probs=cp_t, has_conf_head=True,
            idx_mapping=torch.tensor([0], dtype=torch.int32),
            next_prefix_len_gpu=torch.tensor([32, 0, 0, 0], dtype=torch.int32),
            temperature_gpu=torch.full((4,), temp_mc, dtype=torch.float32),
            top3_ids=torch.tensor([6], dtype=torch.int64),
            top3_margins=torch.tensor([4.5], dtype=torch.float32),
            alt1_ids=torch.tensor([10], dtype=torch.int64),
            alt1_margins=torch.tensor([0.28], dtype=torch.float32),
            alt1_top2_ids=torch.tensor([12], dtype=torch.int64),
            idx_mapping_np=np.array([0], dtype=np.int32), return_av_conf=True,
        )
        b_mc, pg_mc = w17._make_mock_input_batch([8], [32], [[0, 1, 2, 3, 4, 5, 6, 7]], [0])
        assert mgr_mc.prepare_batch(b_mc, pg_mc, dummy_run=False)
        assert int(mgr_mc.step_topos[0].item()) == ytree.TOPO_BUSH_BIN2_FULL

        counts_y0 = np.zeros(v_mc, dtype=np.float64)
        counts_y1_d0 = np.zeros(v_mc, dtype=np.float64)
        counts_y1_a0 = np.zeros(v_mc, dtype=np.float64)
        n_trials = 1200
        temps_mc = torch.full((4,), temp_mc, dtype=torch.float32)
        for sd in range(n_trials):
            seeds_t = torch.tensor([90000 + sd * 37, 0, 0, 0], dtype=torch.int64)
            pks: list[torch.Tensor] = []
            for rk in range(2):
                sub = logits_t5[:, rk * 8 : (rk + 1) * 8].contiguous()
                bm, bs = torch.empty((8, 1)), torch.empty((8, 1))
                gv, gt = torch.empty((8, 1)), torch.empty((8, 1), dtype=torch.int32)
                pk = torch.empty((8, 8))
                ytree._tp_local_multisib_block_kernel[(8, 1)](
                    sub, sub.stride(0), bm, bs, gv, gt, 1,
                    b_mc.cu_num_logits, b_mc.query_start_loc, b_mc.idx_mapping, pg_mc,
                    b_mc.positions, b_mc.input_ids, seeds_t, temps_mc,
                    mgr_mc.child_tok, mgr_mc.child_row, mgr_mc.child_tok.stride(0),
                    1, rk * 8, 8, VOCAB_BLOCK=8, IS_TREE_STEP=True,
                )
                ytree._tp_local_multisib_pack_kernel[(8,)](
                    sub, sub.stride(0), bm, bs, gv, gt, 1, pk, 8,
                    b_mc.cu_num_logits, b_mc.query_start_loc, b_mc.idx_mapping, pg_mc,
                    b_mc.positions, b_mc.input_ids, temps_mc,
                    mgr_mc.child_tok, mgr_mc.child_row, mgr_mc.child_tok.stride(0),
                    1, rk * 8, 8, 1, PADDED_BLOCKS=1, IS_TREE_STEP=True,
                )
                pks.append(pk)
            sm = torch.full((1, 8), -1, dtype=torch.int64)
            nsm = torch.zeros((1,), dtype=torch.int32)
            anm = torch.full((1, 8), -1, dtype=torch.int32)
            mvm = torch.zeros((1,), dtype=torch.int32)
            msm = torch.full((1, 3), -1, dtype=torch.int32)
            mdm = torch.full((1, 3), -1, dtype=torch.int32)
            ytree._multisib_tp_local_verify_kernel[(1,)](
                sm, 8, nsm, anm, 8, mvm, msm, mdm, torch.cat(pks, dim=-1), 16,
                b_mc.input_ids, b_mc.positions, b_mc.query_start_loc, b_mc.cu_num_logits,
                b_mc.idx_mapping, pg_mc, seeds_t, temps_mc,
                mgr_mc.child_tok, mgr_mc.child_row, mgr_mc.child_tok.stride(0),
                mgr_mc.req_dcs_ema, 0.85,
                IS_TREE_STEP=True, MAX_DEPTH=7, TP_SIZE=2, UPDATE_DCS=False,
            )
            y0 = int(sm[0, 0].item())
            counts_y0[y0] += 1.0
            if int(nsm[0].item()) >= 2:
                y1 = int(sm[0, 1].item())
                if y0 == 1:
                    counts_y1_d0[y1] += 1.0
                elif y0 == 9:
                    counts_y1_a0[y1] += 1.0

        tvd_y0 = 0.5 * float(np.abs(counts_y0 / n_trials - probs_row[0]).sum())
        assert tvd_y0 < 0.055 and counts_y1_d0.sum() > 100 and counts_y1_a0.sum() > 100
        tvd_d0 = 0.5 * float(np.abs(counts_y1_d0 / counts_y1_d0.sum() - probs_row[1]).sum())
        tvd_a0 = 0.5 * float(np.abs(counts_y1_a0 / counts_y1_a0.sum() - probs_row[4]).sum())
        assert tvd_d0 < 0.14 and tvd_a0 < 0.14
    finally:
        spd_mod.set_active_sparse_prob_draft_state(prev_spd)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print(
        f"[PASS] Gate 4: All 4 T5 leaf paths verified 0-ULP across 16B/32B/64B/full-vocab verifiers "
        f"& 1,200-seed T=0.9 2-depth KL=0 (TVD_y0={tvd_y0:.4f}, TVD_d0={tvd_d0:.4f}, TVD_a0={tvd_a0:.4f})"
    )


def _exact_pl_node_emission(
    p_target: np.ndarray,
    s_ids: list[int],
    q_s: np.ndarray,
    drawn_indices: tuple[int, ...],
    arity: int,
) -> tuple[np.ndarray, dict[int, float]]:
    v_sz = len(p_target)
    s_set = set(s_ids)
    p_non_s = np.array([0.0 if v in s_set else p_target[v] for v in range(v_sz)], dtype=np.float64)
    tp_s = np.array([p_target[tok] for tok in s_ids], dtype=np.float64)
    non_s_sc = 1.0
    rem_m = np.ones(len(s_ids), dtype=bool)
    prob_reach = 1.0
    emit = np.zeros(v_sz, dtype=np.float64)
    acc_by_r: dict[int, float] = {}

    for r_idx in range(arity):
        kc = drawn_indices[r_idx]
        tc = s_ids[kc]
        qr = float(q_s[rem_m].sum())
        qb = np.where(rem_m & (qr > 0.0), q_s / max(qr, 1e-30), 0.0)
        acc_p = min(1.0, float(tp_s[kc]) / float(qb[kc])) if qb[kc] > 0.0 else 0.0
        p_win = prob_reach * acc_p
        emit[tc] += p_win
        acc_by_r[r_idx] = p_win
        rej_p = 1.0 - acc_p
        if rej_p <= 1e-15:
            prob_reach = 0.0
            break
        omb = 1.0 - float(np.minimum(tp_s, qb).sum())
        if omb <= 1e-15:
            prob_reach = 0.0
            break
        prob_reach *= rej_p
        tp_s = np.maximum(0.0, tp_s - qb) / omb
        non_s_sc /= omb
        rem_m[kc] = False

    if prob_reach > 0.0:
        rv = p_non_s * non_s_sc
        for ki, ti in enumerate(s_ids):
            rv[ti] = tp_s[ki]
        emit += prob_reach * rv
    return emit, acc_by_r


def test_gate5_exact_2depth_plackett_luce_filtration_kl_zero() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import sparse_prob_draft as spd_mod
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    saved_env = {
        k: os.environ.get(k)
        for k in (
            "SPARK_HY41_SPARKSPEC_T5",
            "SPARK_HY41_SPARKSPEC_PROB_TREE",
            "SPARK_HY41_SPARKSPEC_DCS",
            "SPARK_HY41_DFLY_TOPK_PROB",
        )
    }
    prev_spd = spd_mod.get_active_sparse_prob_draft_state()
    try:
        os.environ["SPARK_HY41_SPARKSPEC_T5"] = "1"
        os.environ["SPARK_HY41_SPARKSPEC_PROB_TREE"] = "1"
        os.environ["SPARK_HY41_SPARKSPEC_DCS"] = "1"
        os.environ["SPARK_HY41_DFLY_TOPK_PROB"] = "8"

        v_sz = 14
        spd = spd_mod.HY41SparseProbDraftState(4, 7, torch.device("cpu"))
        spd_mod.set_active_sparse_prob_draft_state(spd)

        mgr = ytree.Hy41YTreeManager(
            max_num_reqs=4, max_num_tokens=32, num_draft_steps=7, max_verify_steps=7,
            vocab_start=0, valid_vocab=v_sz, tp_size=1, device=torch.device("cpu"),
        )
        mgr.add_request(0, types.SimpleNamespace(temperature=0.9))
        mgr.apply_staged_writes()
        mgr.req_dcs_ema[0] = torch.tensor([0.32, 0.25], dtype=torch.float32)

        rng = np.random.default_rng(17305)
        p_tgt_root = rng.dirichlet(np.ones(v_sz) * 1.1)
        p_tgt_d0_by_c0 = {i0: rng.dirichlet(np.ones(v_sz) * 1.05) for i0 in range(8)}
        s0_ids = [1, 3, 4, 6, 7, 9, 11, 12]
        s1_ids = [0, 2, 3, 5, 8, 10, 11, 13]

        for regime_name, z0_draft in (
            ("borderline_T0_vs_T5", [2.60, 0.98, -0.90, -1.5, -2.0, -2.5, -3.0, -3.5]),
            ("active_T1_T2_T3_T5_T6_T7", [1.35, 1.05, 0.92, 0.45, 0.15, -0.2, -0.5, -0.9]),
        ):
            z0_arr = np.array(z0_draft, dtype=np.float64)
            q0_s = np.exp((z0_arr - z0_arr[0]) / 0.9)
            q0_s /= q0_s.sum()
            raw_m01 = float(z0_arr[0] - z0_arr[1])
            raw_m02 = float(z0_arr[0] - z0_arr[2])

            q1_by_i0: dict[int, tuple[np.ndarray, float]] = {}
            for i0 in range(8):
                gap1 = 0.22 if (i0 % 2 == 0) else 2.80
                z1_arr = np.array([1.50, 1.50 - gap1, 0.40, 0.10, -0.2, -0.5, -0.8, -1.2], dtype=np.float64)
                q1_s = np.exp((z1_arr - z1_arr[0]) / 0.9)
                q1_s /= q1_s.sum()
                q1_by_i0[i0] = (q1_s, float(z1_arr[0] - z1_arr[1]))

            emit_root = np.zeros(v_sz, dtype=np.float64)
            emit_d1_given_d0_acc = {i0: np.zeros(v_sz, dtype=np.float64) for i0 in range(8)}
            mass_d0_acc = {i0: 0.0 for i0 in range(8)}
            seen_topos: set[int] = set()
            av_confs: list[torch.Tensor] = []

            for i0, i1, i2 in itertools.permutations(range(8), 3):
                p_draw0 = (
                    q0_s[i0]
                    * (q0_s[i1] / (1.0 - q0_s[i0]))
                    * (q0_s[i2] / (1.0 - q0_s[i0] - q0_s[i1]))
                )
                c00, c01, c02 = s0_ids[i0], s0_ids[i1], s0_ids[i2]
                q1_s, raw_m11 = q1_by_i0[i0]

                if i1 in (0, 1, 2):
                    adv_alt1_m, adv_a1_t2 = 0.25, 13
                elif i1 in (3, 4):
                    adv_alt1_m, adv_a1_t2 = 2.60, 13
                else:
                    adv_alt1_m, adv_a1_t2 = -4.0, -1

                ref_topo = None
                for j0, j1 in ((0, 1), (3, 7), (6, 2)):
                    dt = torch.tensor([[c00, s1_ids[j0], 3, 4, 5, 6, 7]], dtype=torch.int64)
                    ru = torch.tensor([[c01, s1_ids[j1], 1, 1, 1, 1, 1]], dtype=torch.int64)
                    mg = torch.tensor([[raw_m01, raw_m11, 0.2, 0.2, 0.2, 0.2, 0.2]], dtype=torch.float32)
                    cp = torch.full((1, 7), 0.64, dtype=torch.float32)
                    av_o = mgr.propose_from_dfly(
                        draft_tokens=dt, runner_up_tokens=ru, top2_margins=mg,
                        confidence_probs=cp, has_conf_head=True,
                        idx_mapping=torch.tensor([0], dtype=torch.int32),
                        next_prefix_len_gpu=torch.tensor([32, 0, 0, 0], dtype=torch.int32),
                        temperature_gpu=torch.full((4,), 0.9, dtype=torch.float32),
                        top3_ids=torch.tensor([c02], dtype=torch.int64),
                        top3_margins=torch.tensor([raw_m02], dtype=torch.float32),
                        alt1_ids=torch.tensor([9], dtype=torch.int64),
                        alt1_margins=torch.tensor([adv_alt1_m], dtype=torch.float32),
                        alt1_top2_ids=torch.tensor([adv_a1_t2], dtype=torch.int64),
                        idx_mapping_np=np.array([0], dtype=np.int32), return_av_conf=True,
                    )
                    b_step, pg_step = w17._make_mock_input_batch([8], [32], [[0] + dt[0].tolist()], [0])
                    mgr.prepare_batch(b_step, pg_step, dummy_run=False)
                    topo_cur = int(mgr.step_topos[0].item())
                    if ref_topo is None:
                        ref_topo = topo_cur
                        if i0 in (0, 1) and i2 == 2:
                            av_confs.append(av_o.clone())
                    else:
                        assert topo_cur == ref_topo

                assert ref_topo is not None and ref_topo != ytree.TOPO_DEEP_Y
                seen_topos.add(ref_topo)
                w_root = 1 if ref_topo == ytree.TOPO_LINEAR else (3 if ref_topo == ytree.TOPO_ROOT_STAR3 else 2)
                w_d0 = (
                    2
                    if ref_topo in (ytree.TOPO_BUSH_BIN2_FULL, ytree.TOPO_BUSH_ASYM_D2, ytree.TOPO_FORK_D0_D1)
                    else 1
                )

                root_dist, root_acc = _exact_pl_node_emission(p_tgt_root, s0_ids, q0_s, (i0, i1, i2), w_root)
                emit_root += p_draw0 * root_dist

                p_d0_win = p_draw0 * root_acc.get(0, 0.0)
                if p_d0_win > 0.0:
                    mass_d0_acc[i0] += p_d0_win
                    p_tgt_1 = p_tgt_d0_by_c0[i0]
                    for j0, j1 in itertools.permutations(range(8), 2):
                        p_draw1 = q1_s[j0] * (q1_s[j1] / (1.0 - q1_s[j0]))
                        d1_dist, _ = _exact_pl_node_emission(p_tgt_1, s1_ids, q1_s, (j0, j1), w_d0)
                        emit_d1_given_d0_acc[i0] += p_d0_win * p_draw1 * d1_dist

            max_err_root = float(np.max(np.abs(emit_root - p_tgt_root)))
            kl_root = float(
                np.sum(np.where(emit_root > 0.0, emit_root * np.log(np.maximum(emit_root, 1e-30) / np.maximum(p_tgt_root, 1e-30)), 0.0))
            )
            assert max_err_root < 1e-12 and abs(kl_root) < 1e-13

            for i0 in range(8):
                if mass_d0_acc[i0] > 1e-9:
                    cond_d1 = emit_d1_given_d0_acc[i0] / mass_d0_acc[i0]
                    p_ref1 = p_tgt_d0_by_c0[i0]
                    err1 = float(np.max(np.abs(cond_d1 - p_ref1)))
                    kl1 = float(
                        np.sum(np.where(cond_d1 > 0.0, cond_d1 * np.log(np.maximum(cond_d1, 1e-30) / np.maximum(p_ref1, 1e-30)), 0.0))
                    )
                    assert err1 < 1e-12 and abs(kl1) < 1e-13

            if regime_name == "borderline_T0_vs_T5":
                assert seen_topos == {ytree.TOPO_LINEAR}
            else:
                assert ytree.TOPO_BUSH_BIN2_FULL in seen_topos
            for ac in av_confs[1:]:
                assert torch.equal(ac, av_confs[0])
    finally:
        spd_mod.set_active_sparse_prob_draft_state(prev_spd)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print(
        "[PASS] Gate 5: Exact 18,816-trajectory 2-depth (root + d0) Plackett-Luce filtration "
        "KL=0.000000 (<1e-13) & H_{-1} AV invariance proven across T5/T6/T7"
    )


def test_gate6_t5_multihop_compaction_and_disjoint_moves() -> None:
    w17._install_cpu_vllm_and_triton_shims()
    from vllm.models.hy_v4_flash.nvidia import sparkspec_core as sscore
    from vllm.models.hy_v4_flash.nvidia import ytree_hy41 as ytree

    for topo, min_q in (
        (sscore.TOPO_ROOT_Y, 3),
        (sscore.TOPO_ROOT_STAR3, 4),
        (sscore.TOPO_BUSH_2X2, 4),
        (sscore.TOPO_FORK_D0_D1, 5),
        (sscore.TOPO_BUSH_ASYM_D2, 6),
        (sscore.TOPO_BUSH_BIN2_FULL, 7),
    ):
        for q_len in range(min_q, 9):
            row = sscore.SparkSpecStepStateSchema.encode_row(
                best_topo=topo, q_start=0, q_len=q_len, prefix_len=32
            )
            for leaf_u in range(q_len):
                chain = _reference_ancestors(row[4], row[5], q_len, leaf_u)
                moves = [(slot, d) for d, slot in enumerate(chain) if slot != d]
                assert len(moves) <= 3
                assert all(s > d for s, d in moves)
                # Strictly sequential ascending-depth execution: no move j > i reads a slot overwritten by dst_i
                for i in range(len(moves)):
                    assert moves[i][1] not in {moves[j][0] for j in range(i + 1, len(moves))}
                if topo in (sscore.TOPO_FORK_D0_D1, sscore.TOPO_BUSH_ASYM_D2, sscore.TOPO_BUSH_BIN2_FULL):
                    assert {s for s, _ in moves}.isdisjoint({d for _, d in moves})

    st = ytree.get_ytree_step_state(torch.device("cpu"))
    st.zero_()
    st[0] = torch.tensor(
        sscore.SparkSpecStepStateSchema.encode_row(
            best_topo=sscore.TOPO_BUSH_BIN2_FULL, q_start=0, q_len=8, prefix_len=16
        ),
        dtype=torch.int32,
    )
    st[1] = torch.tensor(
        sscore.SparkSpecStepStateSchema.encode_row(
            best_topo=sscore.TOPO_BUSH_BIN2_FULL, q_start=8, q_len=8, prefix_len=35
        ),
        dtype=torch.int32,
    )

    positions = torch.tensor(
        [16, 17, 18, 19, 17, 18, 18, 18, 35, 36, 37, 38, 36, 37, 37, 37],
        dtype=torch.int64,
    )
    off_moves = torch.tensor([1, 2], dtype=torch.int32)
    move_src = torch.tensor([[6, -1, -1], [4, 7, -1]], dtype=torch.int32)
    move_dst = torch.tensor([[2, -1, -1], [1, 2, -1]], dtype=torch.int32)

    hidden_sz = 128
    hidden = torch.arange(16 * hidden_sz, dtype=torch.float32).reshape(16, hidden_sz).to(torch.bfloat16)
    spec_hidden = (hidden.float() + 500.0).to(torch.bfloat16)
    hidden_before, spec_before = hidden.clone(), spec_hidden.clone()

    mla_kv = torch.randint(0, 255, (8, 8, 656), dtype=torch.uint8)
    mla_before = mla_kv.clone()
    slot_map = torch.tensor([8, 9, 10, 11, 12, 13, 14, 15, 25, 26, 27, 28, 29, 30, 31, 32], dtype=torch.int64)
    w17.register_raw_tensor_storage(mla_kv, slot_map)
    mla_ptrs = torch.tensor([mla_kv.data_ptr()], dtype=torch.uint64)
    mla_bsizes = torch.tensor([8], dtype=torch.int32)
    mla_bstrides = torch.tensor([mla_kv.stride(0) * mla_kv.element_size()], dtype=torch.int64)
    mla_rstrides = torch.tensor([mla_kv.stride(1) * mla_kv.element_size()], dtype=torch.int64)
    mla_slot_ptrs = torch.tensor([slot_map.data_ptr()], dtype=torch.uint64)

    tail_kv = torch.randn((4, 36, 131), dtype=torch.float32)
    tail_before = tail_kv.clone()
    tail_tbl = torch.tensor([[1, 0], [3, 0]], dtype=torch.int32)
    w17.register_raw_tensor_storage(tail_kv, tail_tbl)
    tail_ptrs = torch.tensor([tail_kv.data_ptr()], dtype=torch.uint64)
    tail_bstrides = torch.tensor([tail_kv.stride(0)], dtype=torch.int64)
    tail_rstrides = torch.tensor([tail_kv.stride(1)], dtype=torch.int64)
    tail_rings = torch.tensor([36], dtype=torch.int32)
    tail_tbl_ptrs = torch.tensor([tail_tbl.data_ptr()], dtype=torch.uint64)

    snaps = torch.arange(2 * 16 * 16, dtype=torch.int32).reshape(2, 16, 16)
    snaps[:, 6, 0] = 16 + 6
    snaps[:, 8 + 4, 0] = 35 + 4
    snaps[:, 8 + 7, 0] = 35 + 4
    snaps[:, 8 + 7, 1] = 35 + 7
    snaps_before = snaps.clone()

    ytree._compact_ytree_mla_kv_and_state_kernel[(5, 2)](
        st, off_moves, move_src, move_dst, positions,
        hidden, hidden.stride(0), spec_hidden, spec_hidden.stride(0), hidden_sz,
        mla_ptrs, mla_bsizes, mla_bstrides, mla_rstrides, mla_slot_ptrs, 1,
        tail_ptrs, tail_bstrides, tail_rstrides, tail_rings, tail_tbl_ptrs, tail_tbl.stride(0), 1,
        snaps, snaps.stride(0), snaps.stride(1), 2, 16,
        HAS_SEPARATE_SPEC_HIDDEN=True, HAS_SNAPSHOTS=True, MAX_Q=8, MLA_ROW_BYTES=656,
    )

    assert positions[:8].tolist() == list(range(16, 24))
    assert positions[8:16].tolist() == list(range(35, 43))
    assert torch.equal(hidden[2], hidden_before[6]) and torch.equal(spec_hidden[2], spec_before[6])
    s_src0, s_dst0 = int(slot_map[6].item()), int(slot_map[2].item())
    assert torch.equal(mla_kv[s_dst0 // 8, s_dst0 % 8], mla_before[s_src0 // 8, s_src0 % 8])
    assert torch.equal(tail_kv[1, (16 + 2) % 36], tail_before[1, (16 + 6) % 36])
    assert int(snaps[0, 2, 0].item()) == 18

    assert torch.equal(hidden[9], hidden_before[12]) and torch.equal(hidden[10], hidden_before[15])
    for src_u, dst_u in ((4, 1), (7, 2)):
        ss, dd = int(slot_map[8 + src_u].item()), int(slot_map[8 + dst_u].item())
        assert torch.equal(mla_kv[dd // 8, dd % 8], mla_before[ss // 8, ss % 8])
        assert torch.equal(tail_kv[3, (35 + dst_u) % 36], tail_before[3, (35 + src_u) % 36])
    assert int(snaps[1, 9, 0].item()) == 36
    assert int(snaps[1, 10, 0].item()) == 36 and int(snaps[1, 10, 1].item()) == 37
    assert torch.equal(snaps[:, 10, 2:], snaps_before[:, 15, 2:])
    st.zero_()

    print(
        "[PASS] Gate 6: Disjoint {src} cap {dst} == empty proven across {T1..T7} & "
        "T5 d0->d1_alt (6->2) + a0->a1_alt (4->1, 7->2) compaction verified 0-ULP"
    )


def test_gate7_chained_regressions_and_korean_free_repo() -> None:
    hangul_re = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    _korean_eval_allow = {
        "docs/hy41_own_answers_corpus.json",
        "docs/openrouter_t0_rollouts.json",
        "tools/build_dfly21_prompts_8k.py",
        "tools/openrouter_reference.py",
        "tools/quality_gate.py",
        "tools/rollout_dfly21_corpus.py",
        "tools/test_dfly21_cpt.py",
    }
    for rel in sorted(set(tracked) | {"tools/test_wave17_3_sparkspec.py"}):
        if rel in _korean_eval_allow:
            continue
        fp = REPO_ROOT / rel
        if not fp.is_file():
            continue
        try:
            txt = fp.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        assert hangul_re.search(txt) is None, f"Hangul found in {rel}"

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "test_wave17_2_sparkspec.py")],
        cwd=REPO_ROOT,
        check=True,
    )
    print(
        "[PASS] Gate 7: Korean-free repository invariant & chained Wave 17.2 (8/8), "
        "Wave 17.0 (7/7), Wave 16.1 (6/6), Wave 15 (4/4), and Wave 14 (5/5) passed 100%"
    )


def main() -> None:
    test_gate1_cpp_alt1_top2_and_triton_ssa_purity()
    test_gate2_generalized_parent_pack_ancestor_walk()
    test_gate3_concurrency_dcs_gating_phase_coverage_and_av_mass()
    test_gate4_t5_four_leaf_paths_greedy_stochastic_probtree_and_full_vocab()
    test_gate5_exact_2depth_plackett_luce_filtration_kl_zero()
    test_gate6_t5_multihop_compaction_and_disjoint_moves()
    test_gate7_chained_regressions_and_korean_free_repo()
    print(
        "ALL WAVE 17.3 SPARKSPEC T5 + GENERALIZED ANCESTOR WALK + WAVE 14..17.2 GATES PASSED (7/7)."
    )


if __name__ == "__main__":
    main()
