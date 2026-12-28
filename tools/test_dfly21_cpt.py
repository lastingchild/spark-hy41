#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Comprehensive unit & multi-process TP=2 integration test suite for Wave 13 DFly2.1 CPT."""

from __future__ import annotations

import os
from pathlib import Path
import random
import socket
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(REPO_ROOT / "overlay") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "overlay"))

import build_dfly21_prompts_8k as prompts8k_mod  # noqa: E402
import rollout_dfly21_corpus as rollout_mod  # noqa: E402
import train_dfly21_cpt as cpt  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _mini_config() -> cpt.DFly21Config:
    return cpt.DFly21Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        logit_correction_intermediate_size=64,
        logit_correction_rank=16,
        logit_correction_num_slots=7,
        block_size=8,
        target_index_topk=16,
        target_kv_layers=(0, 1),
        mask_token_id=5,
        mrope_section=(3, 3, 2),
    )


def _tp2_worker_entry(
    rank: int,
    world_size: int,
    port: int,
    init_state_path: str,
    batch_path: str,
    out_sidecar_path: str,
    metrics_out_path: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = _mini_config()
        payload = torch.load(init_state_path, map_location="cpu", weights_only=True)
        batch = torch.load(batch_path, map_location="cpu", weights_only=True)

        model = cpt.TrainableDFly21Model(
            cfg,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=dist.group.WORLD,
            dtype=torch.float32,
            gradient_checkpointing=False,
        )
        emb_w = payload["embed_weight"]
        lm_w = payload["lm_head_weight"]
        model.bind_frozen_target_heads(
            embed_weight=emb_w,
            lm_head_local_weight=lm_w[model.vocab_start : model.vocab_end].contiguous(),
        )
        cpt.apply_consolidated_dict_to_trainable_dfly(model, payload["dfly_state"])
        model.configure_stage(2)

        opt = cpt.HeadwiseMuonAdamW(
            model,
            lr=2.0e-3,
            min_lr=2.0e-3,
            total_steps=4,
            warmup_ratio=0.0,
            optimizer_type="muon",
            muon_ns_steps=5,
        )
        loss_fn = cpt.DFly21AcceptanceLoss(
            temperature=0.9,
            topk=32,
            topk_tail_bucket=True,
            lk_eta=3.0,
            dpace_alpha=0.5,
            e2e_tv_weight=0.5,
            conf_loss_weight=0.1,
            vocab_chunk=32,
            tp_size=world_size,
            tp_group=dist.group.WORLD,
        )

        opt.zero_grad()
        m = cpt.train_step_on_sequence_features(
            model,
            loss_fn,
            batch,
            anchor_chunk=4,
            grad_accum_scale=1.0,
            global_step=0,
        )
        ost = opt.step()
        m["grad_norm"] = ost["grad_norm"]
        cpt.export_dfly21_sidecar_safetensors(model, Path(out_sidecar_path))
        if rank == 0:
            torch.save(m, metrics_out_path)
    finally:
        dist.destroy_process_group()


def _tp2_serving_greedy_worker(
    rank: int,
    world_size: int,
    port: int,
    init_state_path: str,
    batch_path: str,
    out_sidecar_path: str,
    metrics_out_path: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = _mini_config()
        payload = torch.load(init_state_path, map_location="cpu", weights_only=True)
        batch = torch.load(batch_path, map_location="cpu", weights_only=True)

        model = cpt.TrainableDFly21Model(
            cfg,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=dist.group.WORLD,
            dtype=torch.float32,
            gradient_checkpointing=False,
            own_frozen_embeddings=False,
        )
        ext_emb = nn.Embedding.from_pretrained(payload["embed_weight"], freeze=False)
        lm_w = payload["lm_head_weight"]
        model.bind_frozen_target_heads(
            embed_fn=ext_emb,
            lm_head_local_weight=lm_w[model.vocab_start : model.vocab_end].contiguous(),
        )
        cpt.apply_consolidated_dict_to_trainable_dfly(model, payload["dfly_state"])
        model.configure_stage(2)

        opt = cpt.HeadwiseMuonAdamW(
            model,
            lr=1.5e-3,
            min_lr=1.5e-3,
            total_steps=4,
            warmup_ratio=0.0,
            optimizer_type="adamw",
            gate12_lr_mult=0.02,
            norm_1d_lr_mult=0.25,
            conf_lr_mult=4.0,
        )
        loss_fn = cpt.DFly21AcceptanceLoss(
            objective="serving-greedy",
            temperature=0.9,
            kl_temperature=0.7,
            reverse_kl_weight=0.35,
            topk=24,
            dpace_alpha=0.35,
            conf_loss_weight=0.15,
            tp_size=world_size,
            tp_group=dist.group.WORLD,
        )

        opt.zero_grad()
        m = cpt.train_step_on_sequence_features(
            model,
            loss_fn,
            batch,
            anchor_chunk=4,
            grad_accum_scale=1.0,
            global_step=0,
        )
        ost = opt.step()
        m["grad_norm"] = ost["grad_norm"]
        cpt.export_dfly21_sidecar_safetensors(model, Path(out_sidecar_path))
        if rank == 0:
            torch.save(m, metrics_out_path)
    finally:
        dist.destroy_process_group()


class TestDFly21CPTPipeline(unittest.TestCase):
    def test_01_canonical_91_tensor_schema_and_param_count(self) -> None:
        shapes = cpt.CANONICAL_DFLY21_SHAPES
        self.assertEqual(len(shapes), 91)
        total_params = sum(
            int(torch.Size(s).numel()) for s in shapes.values()
        )
        # 0.85B DFly2.1 parameters (~852M -> 1.704 GB BF16)
        self.assertGreater(total_params, 840_000_000)
        self.assertLess(total_params, 870_000_000)
        self.assertEqual(shapes["model.dfly_layers.0.self_attn.q_b_proj.weight"], (8192, 1024))
        self.assertEqual(shapes["model.dfly_layers.0.self_attn.kv_b_proj.weight"], (14336, 512))
        self.assertEqual(shapes["model.dfly_layers.logit_correction.out_proj.weight"], (120832, 128))
        self.assertEqual(shapes["model.dfly_layers.confidence_head.proj.weight"], (1, 3200))
        self.assertEqual(shapes["model.dfly_layers.mtp_fusion.gate2"], (3072,))

    def test_02_headwise_muon_isolation_and_param_routing(self) -> None:
        torch.manual_seed(7)
        cfg = _mini_config()
        model = cpt.TrainableDFly21Model(cfg, dtype=torch.float32, gradient_checkpointing=False)
        model.configure_stage(2)
        opt = cpt.HeadwiseMuonAdamW(
            model,
            lr=1.0e-2,
            min_lr=1.0e-2,
            total_steps=2,
            warmup_ratio=0.0,
            optimizer_type="muon",
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
        )

        muon_names = {opt.param_names[i] for i in opt.muon_indices}
        adamw_names = {opt.param_names[i] for i in opt.adamw_indices}
        self.assertIn("layers.0.self_attn.q_b_proj.weight", muon_names)
        self.assertIn("layers.0.self_attn.kv_b_proj.weight", muon_names)
        self.assertIn("mtp_fusion.eh_proj.weight", muon_names)
        self.assertIn("logit_correction.out_proj.weight", adamw_names)
        self.assertIn("confidence_head.proj.weight", adamw_names)
        self.assertIn("mtp_fusion.gate", adamw_names)
        self.assertIn("logit_correction.slot_scale", adamw_names)

        # Perturb ONLY head 0 of q_b_proj and ONLY W_UK of head 0 in kv_b_proj
        qb = model.layers[0].self_attn.q_b_proj.weight
        kvb = model.layers[0].self_attn.kv_b_proj.weight
        qb_before = qb.detach().clone()
        kvb_before = kvb.detach().clone()

        opt.zero_grad()
        for p in model.parameters():
            p.grad = torch.zeros_like(p)

        qk_d = cfg.qk_head_dim  # 32
        nope_d = cfg.qk_nope_head_dim  # 16
        v_d = cfg.v_head_dim  # 16
        qb.grad[:qk_d, :] = torch.randn((qk_d, cfg.q_lora_rank))
        kvb.grad[:nope_d, :] = torch.randn((nope_d, cfg.kv_lora_rank))
        opt.step()

        qb_delta = (qb.detach() - qb_before).view(cfg.num_attention_heads, qk_d, cfg.q_lora_rank)
        self.assertGreater(float(qb_delta[0].abs().max().item()), 1e-4)
        self.assertEqual(float(qb_delta[1:].abs().max().item()), 0.0)

        kvb_delta = (kvb.detach() - kvb_before).view(
            cfg.num_attention_heads, nope_d + v_d, cfg.kv_lora_rank
        )
        # Head 0 W_UK changed; Head 0 W_UV and Heads 1..3 completely untouched!
        self.assertGreater(float(kvb_delta[0, :nope_d].abs().max().item()), 1e-4)
        self.assertEqual(float(kvb_delta[0, nope_d:].abs().max().item()), 0.0)
        self.assertEqual(float(kvb_delta[1:].abs().max().item()), 0.0)

    def test_03_acceptance_loss_exact_identities_and_tail_conservation(self) -> None:
        torch.manual_seed(11)
        loss_fn = cpt.DFly21AcceptanceLoss(
            temperature=0.9,
            topk=16,
            topk_tail_bucket=True,
            lk_eta=3.0,
            dpace_alpha=0.5,
            e2e_tv_weight=0.5,
            conf_loss_weight=0.1,
            vocab_chunk=32,
        )
        teacher = torch.randn((3, 7, 64), dtype=torch.float32)
        student_exact = teacher.clone().requires_grad_(True)
        conf_logits = torch.full((3, 7), 12.0, dtype=torch.float32, requires_grad=True)

        loss0, m0 = loss_fn(student_exact, teacher, conf_logits=conf_logits)
        self.assertAlmostEqual(m0["mean_tv_full"], 0.0, places=6)
        self.assertAlmostEqual(m0["mean_tv_topk"], 0.0, places=6)
        self.assertAlmostEqual(m0["lk_dpace_loss"], 0.0, places=5)
        self.assertAlmostEqual(m0["e2e_tv_loss"], 0.0, places=6)
        self.assertAlmostEqual(m0["expected_draft_accept"], 7.0, places=5)
        self.assertAlmostEqual(m0["expected_tok_per_step"], 8.0, places=5)
        loss0.backward()
        self.assertTrue(torch.isfinite(student_exact.grad).all())

        # Verify tail-mass bucket catches probability leaked outside teacher's Top-16
        topk_idx = teacher.topk(16, dim=-1).indices
        in_topk_mask = torch.zeros_like(teacher, dtype=torch.bool).scatter_(-1, topk_idx, True)
        student_leaked = teacher.clone()
        student_leaked[~in_topk_mask] += 3.5
        student_leaked.requires_grad_(True)
        loss_leak, m_leak = loss_fn(student_leaked, teacher)
        self.assertGreater(m_leak["mean_tv_topk"], 0.15)
        self.assertGreater(m_leak["lk_dpace_loss"], 0.15)
        loss_leak.backward()
        # Tail tokens receive positive repulsive gradient pushing leaked mass back down!
        tail_grad_mean = float(student_leaked.grad[~in_topk_mask].mean().item())
        self.assertGreater(tail_grad_mean, 0.0)

        # Verify reach_worth D-PACE closed-form formula on constant survival s=0.4, rho=0.5 -> s_tilde=0.7
        surv = torch.full((1, 4), 0.4)
        w = cpt.compute_dpace_reach_worth_weights(surv, dpace_alpha=0.5)[0].tolist()
        s_t = 0.7
        expected_w = [
            s_t + s_t**2 + s_t**3 + s_t**4,
            s_t**2 + s_t**3 + s_t**4,
            s_t**3 + s_t**4,
            s_t**4,
        ]
        for got, exp in zip(w, expected_w):
            self.assertAlmostEqual(got, exp, places=6)

    def test_04_tp1_vs_tp2_exact_loss_grad_and_sidecar_equivalence(self) -> None:
        from safetensors.torch import load_file

        torch.manual_seed(23)
        cfg = _mini_config()
        m_tp1 = cpt.TrainableDFly21Model(cfg, dtype=torch.float32, gradient_checkpointing=False)
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.08
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.08
        m_tp1.bind_frozen_target_heads(embed_weight=emb_w, lm_head_local_weight=lm_w)
        m_tp1.configure_stage(2)
        init_dfly_state = cpt.gather_consolidated_dfly21_state_dict(
            m_tp1, out_dtype=torch.float32
        )

        seq_len = 48
        toks = torch.randint(8, cfg.vocab_size, (seq_len,), dtype=torch.long)
        t_pre = torch.randn((seq_len, cfg.hidden_size), dtype=torch.float32) * 0.2
        t_post = torch.randn((seq_len, cfg.hidden_size), dtype=torch.float32) * 0.2
        p_kv = [
            torch.randn((seq_len, cfg.kv_lora_rank + cfg.qk_rope_head_dim), dtype=torch.float32) * 0.2
            for _ in range(cfg.num_hidden_layers)
        ]
        p_idx = [
            torch.arange(cfg.target_index_topk, dtype=torch.int32).unsqueeze(0).expand(seq_len, -1).clone()
            for _ in range(cfg.num_hidden_layers)
        ]
        batch = cpt.build_anchor_batch_tensors(
            token_ids=toks,
            anchors=[18, 24, 30, 36],
            target_prenorm=t_pre,
            target_postnorm=t_post,
            paired_ckv_kpe=p_kv,
            paired_topk_idx=p_idx,
            num_slots=cfg.logit_correction_num_slots,
        )

        # Run TP=1 step
        opt1 = cpt.HeadwiseMuonAdamW(
            m_tp1,
            lr=2.0e-3,
            min_lr=2.0e-3,
            total_steps=4,
            warmup_ratio=0.0,
            optimizer_type="muon",
            muon_ns_steps=5,
        )
        loss1 = cpt.DFly21AcceptanceLoss(
            temperature=0.9,
            topk=32,
            topk_tail_bucket=True,
            lk_eta=3.0,
            dpace_alpha=0.5,
            e2e_tv_weight=0.5,
            conf_loss_weight=0.1,
            vocab_chunk=32,
            tp_size=1,
        )
        opt1.zero_grad()
        metrics1 = cpt.train_step_on_sequence_features(
            m_tp1, loss1, batch, anchor_chunk=4, grad_accum_scale=1.0, global_step=0
        )
        ost1 = opt1.step()
        metrics1["grad_norm"] = ost1["grad_norm"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tp1_sidecar = tmp_dir / "tp1.safetensors"
            tp2_sidecar = tmp_dir / "tp2.safetensors"
            init_path = tmp_dir / "init.pt"
            batch_path = tmp_dir / "batch.pt"
            m2_path = tmp_dir / "metrics2.pt"

            cpt.export_dfly21_sidecar_safetensors(m_tp1, tp1_sidecar)
            torch.save(
                {"embed_weight": emb_w, "lm_head_weight": lm_w, "dfly_state": init_dfly_state},
                init_path,
            )
            torch.save(batch, batch_path)

            port = _find_free_port()
            mp.spawn(
                _tp2_worker_entry,
                args=(
                    2,
                    port,
                    str(init_path),
                    str(batch_path),
                    str(tp2_sidecar),
                    str(m2_path),
                ),
                nprocs=2,
                join=True,
            )

            metrics2 = torch.load(m2_path, map_location="cpu", weights_only=True)
            for key in ("loss", "lk_dpace_loss", "e2e_tv_loss", "conf_bce", "expected_tok_per_step", "grad_norm"):
                self.assertAlmostEqual(
                    metrics1[key],
                    metrics2[key],
                    places=4,
                    msg=f"TP=1 vs TP=2 mismatch on {key}: {metrics1[key]} vs {metrics2[key]}",
                )

            sd1 = load_file(str(tp1_sidecar))
            sd2 = load_file(str(tp2_sidecar))
            self.assertEqual(set(sd1.keys()), set(sd2.keys()))
            self.assertEqual(len(sd2), len(cfg.expected_serving_shapes()))
            for k in sorted(sd1.keys()):
                max_err = float((sd1[k].float() - sd2[k].float()).abs().max().item())
                self.assertLess(
                    max_err,
                    2e-2,  # BF16 cast rounding floor (~7.8e-3 at O(1))
                    msg=f"Post-Muon consolidated weight mismatch on {k}: max_err={max_err}",
                )

    def test_05_high_entropy_t09_convergence(self) -> None:
        torch.manual_seed(99)
        cfg = _mini_config()
        model = cpt.TrainableDFly21Model(cfg, dtype=torch.bfloat16, gradient_checkpointing=True)
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16) * 0.1
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16) * 0.1
        model.bind_frozen_target_heads(embed_weight=emb_w, lm_head_local_weight=lm_w)
        model.configure_stage(2)

        seq_len = 40
        toks = torch.randint(8, cfg.vocab_size, (seq_len,), dtype=torch.long)
        t_pre = torch.randn((seq_len, cfg.hidden_size), dtype=torch.bfloat16) * 0.4
        t_post = F.normalize(t_pre.float(), dim=-1).to(torch.bfloat16) * 2.2
        p_kv = [
            torch.randn((seq_len, cfg.kv_lora_rank + cfg.qk_rope_head_dim), dtype=torch.bfloat16) * 0.2
            for _ in range(cfg.num_hidden_layers)
        ]
        p_idx = [
            torch.arange(cfg.target_index_topk, dtype=torch.int32).unsqueeze(0).expand(seq_len, -1).clone()
            for _ in range(cfg.num_hidden_layers)
        ]
        pack = cpt.build_anchor_batch_tensors(
            token_ids=toks,
            anchors=[16, 20, 24, 28],
            target_prenorm=t_pre,
            target_postnorm=t_post,
            paired_ckv_kpe=p_kv,
            paired_topk_idx=p_idx,
            num_slots=cfg.logit_correction_num_slots,
        )

        steps = 22
        opt = cpt.HeadwiseMuonAdamW(
            model,
            lr=3.0e-3,
            min_lr=5.0e-4,
            total_steps=steps,
            warmup_ratio=0.05,
            optimizer_type="muon",
        )
        loss_fn = cpt.DFly21AcceptanceLoss(
            temperature=0.9,
            topk=48,
            topk_tail_bucket=True,
            lk_eta=3.0,
            dpace_alpha=0.5,
            e2e_tv_weight=0.5,
            conf_loss_weight=0.2,
        )

        first_m = None
        last_m = None
        for st in range(steps):
            opt.zero_grad()
            m = cpt.train_step_on_sequence_features(
                model, loss_fn, pack, anchor_chunk=2, grad_accum_scale=1.0, global_step=st
            )
            opt.step()
            if first_m is None:
                first_m = m
            last_m = m

        assert first_m is not None and last_m is not None
        self.assertLess(last_m["mean_tv_full"], first_m["mean_tv_full"] - 0.15)
        self.assertGreater(last_m["expected_tok_per_step"], first_m["expected_tok_per_step"] + 1.0)
        self.assertLess(last_m["conf_bce"], first_m["conf_bce"])

    def test_06_serving_override_hook_order_stacking_and_av_cache_digest(self) -> None:
        from safetensors.torch import save_file
        import importlib.util

        # 1. Verify `apply_hy41_hooks.patch_dfly` patches mock vllm dfly.py cleanly and runs
        #    override BEFORE `_quantize_dfly_linears_onload` while updating stacked + W_UK_T/W_UV views!
        hooks_path = REPO_ROOT / "patches" / "apply_hy41_hooks.py"
        spec = importlib.util.spec_from_file_location("hy41_hooks_mod", hooks_path)
        assert spec is not None and spec.loader is not None
        hooks_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hooks_mod)

        with tempfile.TemporaryDirectory() as tmp:
            vroot = Path(tmp) / "vllm"
            (vroot / "models" / "hy_v4" / "nvidia").mkdir(parents=True)
            (vroot / "models" / "hy_v4" / "common").mkdir(parents=True)
            (vroot / "v1" / "worker" / "gpu" / "spec_decode" / "dfly").mkdir(parents=True)

            # Minimal realistic stub files matching patch_dfly's exact anchors
            (vroot / "models" / "hy_v4" / "dfly_config.py").write_text(
                'class X:\n    def f(self):\n        if False:\n            pass\n'
                '        elif target.quantization == "modelopt_fp4":\n'
                '            # ModelOpt NVFP4 target; its exclude list keeps the draft layers BF16\n'
                '            pass\n',
                encoding="utf-8",
            )
            (vroot / "v1" / "worker" / "gpu" / "spec_decode" / "dfly" / "config.py").write_text(
                'class C:\n    parallel_drafting = True\n    supports_adaptive_verification = False\n'
                '    def g(self):\n'
                '                if type(block_size) is not int or not 1 <= block_size <= 16:\n'
                '                    raise ValueError(\n'
                '                        "DFly with sample_from_anchor requires dfly_block_size "\n'
                '                        "in [1, 16]"\n'
                '                    )\n'
                '                n = block_size\n',
                encoding="utf-8",
            )
            (vroot / "models" / "hy_v4" / "nvidia" / "dfly.py").write_text(
                'from typing import Any, Mapping\nimport torch\nfrom torch import nn\n\n'
                'def _flatten_config_groups(groups: Mapping[str, Any]) -> dict[str, Any]:\n    return {}\n\n'
                'class LogitCorrection(nn.Module):\n'
                '    def f(self, low, logits, inplace=False):\n'
                '        delta, _ = self.out_proj(low)\n'
                '        delta = delta.to(logits.dtype)\n'
                '        corrected = (\n'
                '            logits.add_(delta) if inplace and logits.is_contiguous() else logits + delta\n'
                '        )\n'
                '        return corrected, low\n\n'
                'class HYV4DFlyModel(nn.Module):\n'
                '    def forward(self, positions: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:\n'
                '        residual = None\n'
                '        for layer in self.layers:\n'
                '            hidden, residual = layer(positions, hidden, residual)\n'
                '        return self.norm(hidden + residual)\n\n'
                'class HYV4DFlyForCausalLM(nn.Module):\n'
                '    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:\n'
                '        if self.lm_head is None:\n'
                '            raise RuntimeError(\n'
                '                "DFly requires the target LM head before computing logits"\n'
                '            )\n'
                '        return self.logits_processor(self.lm_head, hidden_states)\n\n'
                '    def load_weights(self, seen):\n'
                '        loaded = set(seen)\n'
                '        self.has_own_embed_tokens = "embed_tokens.weight" in seen\n'
                '        if not self.has_own_embed_tokens:\n'
                '            self.model.embed_tokens = None\n'
                '        return loaded\n',
                encoding="utf-8",
            )
            # Only run the 3 file patches on dfly.py directly via patch_dfly up to dfly.py
            # by extracting and compiling the patched dfly.py!
            p_dfly = vroot / "models" / "hy_v4" / "nvidia" / "dfly.py"
            try:
                hooks_mod.patch_dfly(vroot)
            except FileNotFoundError:
                # Expected once patch_dfly reaches step 4 (`dfly_speculator.py`); `dfly.py` is already patched!
                pass

            patched_src = p_dfly.read_text(encoding="utf-8")
            self.assertIn("def _apply_dfly_weights_override(", patched_src)
            self.assertIn("SPARK_HY41_DFLY_WEIGHTS_OVERRIDE", patched_src)
            # Verify override runs strictly BEFORE _quantize_dfly_linears_onload in load_weights
            idx_ov = patched_src.index("_apply_dfly_weights_override(self, _override_path")
            idx_fp8 = patched_src.index("_quantize_dfly_linears_onload(self.model)")
            self.assertLess(idx_ov, idx_fp8)

            # Extract helper functions into an isolated namespace with mocked vllm dependencies
            ns: dict[str, Any] = {
                "torch": torch,
                "nn": nn,
                "Any": Any,
                "Mapping": dict,
            }
            import types

            fake_vllm = types.ModuleType("vllm")
            fake_logger_mod = types.ModuleType("vllm.logger")
            fake_logger_mod.init_logger = lambda _name: SimpleNamespace(info=lambda *a, **k: None)
            fake_wutils = types.ModuleType("vllm.model_executor.model_loader.weight_utils")
            fake_wutils.default_weight_loader = lambda p, t: p.data.copy_(t.to(p.dtype))
            fake_dist = types.ModuleType("vllm.distributed")
            fake_dist.get_tensor_model_parallel_world_size = lambda: 2
            fake_dist.get_tensor_model_parallel_rank = lambda: 1

            saved_mods = {
                k: sys.modules.get(k)
                for k in (
                    "vllm",
                    "vllm.logger",
                    "vllm.model_executor",
                    "vllm.model_executor.model_loader",
                    "vllm.model_executor.model_loader.weight_utils",
                    "vllm.distributed",
                )
            }
            sys.modules["vllm"] = fake_vllm
            sys.modules["vllm.logger"] = fake_logger_mod
            sys.modules["vllm.model_executor"] = types.ModuleType("vllm.model_executor")
            sys.modules["vllm.model_executor.model_loader"] = types.ModuleType("vllm.model_executor.model_loader")
            sys.modules["vllm.model_executor.model_loader.weight_utils"] = fake_wutils
            sys.modules["vllm.distributed"] = fake_dist
            try:
                exec(compile(patched_src, str(p_dfly), "exec"), ns)

                # Build mock TP=2 rank-1 HYV4DFlyModel with stacked projections + W_UK_T/W_UV views
                class MockAttn(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.fused_qkv_a_proj = nn.Linear(16, 12, bias=False, dtype=torch.bfloat16)

                        def _qkv_loader(param: nn.Parameter, loaded: torch.Tensor, shard_id: int) -> None:
                            if shard_id == 0:
                                param.data[:8].copy_(loaded.to(param.dtype))
                            else:
                                param.data[8:].copy_(loaded.to(param.dtype))

                        self.fused_qkv_a_proj.weight.weight_loader = _qkv_loader  # type: ignore[attr-defined]
                        self.kv_b_proj = nn.Linear(8, 2 * (4 + 6), bias=False, dtype=torch.bfloat16)

                        def _tp_col_loader(param: nn.Parameter, loaded: torch.Tensor) -> None:
                            # Rank 1 takes second half
                            half = loaded.shape[0] // 2
                            param.data.copy_(loaded[half:].to(param.dtype))

                        self.kv_b_proj.weight.weight_loader = _tp_col_loader  # type: ignore[attr-defined]
                        self.W_UK_T = nn.Parameter(torch.zeros((2, 4, 8), dtype=torch.bfloat16), requires_grad=False)
                        self.W_UV = nn.Parameter(torch.zeros((2, 8, 6), dtype=torch.bfloat16), requires_grad=False)
                        self.learnable_sink_param = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))

                class MockInner(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.layers = nn.ModuleList([nn.Module()])
                        self.layers[0].self_attn = MockAttn()
                        self.norm = nn.Module()
                        self.norm.weight = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
                        self.confidence_head = nn.Module()
                        self.confidence_head.proj = nn.Linear(20, 1, bias=True, dtype=torch.bfloat16)

                quant_events: list[torch.Tensor] = []
                ns["_quantize_dfly_linears_onload"] = lambda m: quant_events.append(
                    m.norm.weight.detach().clone()
                )
                ns["set_current_vllm_config"] = lambda _c: tempfile.TemporaryDirectory()

                wrapper = ns["HYV4DFlyForCausalLM"]()
                wrapper.model = MockInner()
                wrapper.model.quant_config = None
                wrapper.model._vllm_config = None

                ov_file = Path(tmp) / "dfly21_override.safetensors"
                qa_t = torch.full((8, 16), 1.5, dtype=torch.bfloat16)
                kva_t = torch.full((4, 16), 2.5, dtype=torch.bfloat16)
                kvb_full = torch.arange(4 * 10 * 8, dtype=torch.float32).reshape(40, 8).to(torch.bfloat16)
                sink_full = torch.tensor([0.1, 0.2, 0.7, 0.9], dtype=torch.bfloat16)
                fnorm_t = torch.full((16,), 3.25, dtype=torch.bfloat16)
                c_w = torch.full((1, 20), -0.5, dtype=torch.bfloat16)
                c_b = torch.tensor([0.25], dtype=torch.bfloat16)

                save_file(
                    {
                        "model.dfly_layers.0.self_attn.q_a_proj.weight": qa_t,
                        "language_model.model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight": kva_t,
                        "layers.0.self_attn.kv_b_proj.weight": kvb_full,
                        "model.dfly_layers.0.self_attn.learnable_sink_param": sink_full,
                        "model.dfly_layers.final_norm.weight": fnorm_t,
                        "model.dfly_layers.confidence_head.proj.weight": c_w,
                        "model.dfly_layers.confidence_head.proj.bias": c_b,
                    },
                    str(ov_file),
                )

                old_ov_env = os.environ.get("SPARK_HY41_DFLY_WEIGHTS_OVERRIDE")
                old_fp8_env = os.environ.get("SPARK_HY41_DFLY_ONLOAD_FP8")
                os.environ["SPARK_HY41_DFLY_WEIGHTS_OVERRIDE"] = str(ov_file)
                os.environ["SPARK_HY41_DFLY_ONLOAD_FP8"] = "1"
                try:
                    wrapper.load_weights(set())
                finally:
                    if old_ov_env is None:
                        os.environ.pop("SPARK_HY41_DFLY_WEIGHTS_OVERRIDE", None)
                    else:
                        os.environ["SPARK_HY41_DFLY_WEIGHTS_OVERRIDE"] = old_ov_env
                    if old_fp8_env is None:
                        os.environ.pop("SPARK_HY41_DFLY_ONLOAD_FP8", None)
                    else:
                        os.environ["SPARK_HY41_DFLY_ONLOAD_FP8"] = old_fp8_env

                # `_quantize_dfly_linears_onload` observed the OVERRIDDEN norm weight (3.25), proving pre-FP8 order!
                self.assertEqual(len(quant_events), 1)
                self.assertTrue(torch.equal(quant_events[0], fnorm_t))

                attn0 = wrapper.model.layers[0].self_attn
                self.assertTrue(torch.equal(attn0.fused_qkv_a_proj.weight[:8], qa_t))
                self.assertTrue(torch.equal(attn0.fused_qkv_a_proj.weight[8:], kva_t))
                # Rank 1 TP=2 shard of learnable_sink_param [0.7, 0.9]
                self.assertTrue(torch.equal(attn0.learnable_sink_param, sink_full[2:]))
                # W_UK_T and W_UV views automatically refreshed from rank-1 kv_b_proj shard!
                exp_rank1_kvb = kvb_full[20:].view(2, 10, 8)
                self.assertTrue(torch.equal(attn0.W_UK_T, exp_rank1_kvb[:, :4, :]))
                self.assertTrue(torch.equal(attn0.W_UV, exp_rank1_kvb[:, 4:, :].transpose(1, 2)))
            finally:
                for k, prev in saved_mods.items():
                    if prev is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = prev

            # 2. Verify startup_accel._dfly_override_digest invalidates cache key when sidecar changes
            sa_path = REPO_ROOT / "overlay" / "vllm" / "models" / "hy_v4_flash" / "nvidia" / "startup_accel.py"
            sa_src = sa_path.read_text(encoding="utf-8")
            self.assertIn('"SPARK_HY41_DFLY_WEIGHTS_OVERRIDE"', sa_src)
            self.assertIn('"dfly_override_sha256": _dfly_override_digest()', sa_src)
            # Extract and run _dfly_override_digest directly without needing container vllm package
            import hashlib as _hl

            start_i = (
                sa_src.index("def _file_edge_digest(")
                if "def _file_edge_digest(" in sa_src
                else sa_src.index("def _dfly_override_digest() -> str:")
            )
            end_i = sa_src.index("def _compute_av_cache_file(")
            sa_ns: dict[str, Any] = {"os": os, "Path": Path, "hashlib": _hl}
            exec(sa_src[start_i:end_i], sa_ns)
            digest_fn = sa_ns["_dfly_override_digest"]

            os.environ.pop("SPARK_HY41_DFLY_WEIGHTS_OVERRIDE", None)
            d_stock = digest_fn()
            self.assertEqual(d_stock, "stock")

            os.environ["SPARK_HY41_DFLY_WEIGHTS_OVERRIDE"] = str(ov_file)
            try:
                d_v1 = digest_fn()
                save_file({"model.dfly_layers.final_norm.weight": fnorm_t * 2.0}, str(ov_file))
                d_v2 = digest_fn()
            finally:
                os.environ.pop("SPARK_HY41_DFLY_WEIGHTS_OVERRIDE", None)
            self.assertNotEqual(d_stock, d_v1)
            self.assertNotEqual(d_v1, d_v2)

    def test_07_rollout_collector_stratification_and_own_corpus_conversion(self) -> None:
        dweights = rollout_mod.parse_domain_weights(
            "ko_prose=0.35,en_prose=0.25,reasoning_math_swe=0.25,code_structured=0.15"
        )
        prompts = rollout_mod.build_stratified_prompts(200, dweights, high_think_ratio=0.65, seed=42)
        self.assertEqual(len(prompts), 200)
        domains = {p["domain"] for p in prompts}
        self.assertEqual(domains, {"ko_prose", "en_prose", "reasoning_math_swe", "code_structured"})
        modes = {p["thinking_mode"] for p in prompts}
        self.assertEqual(modes, {"high", "no_think"})
        full_txt, r_txt, _ = rollout_mod.reconstruct_assistant_text(
            {"reasoning_content": "step 1", "content": "final answer"}
        )
        self.assertEqual(full_txt, "<think>\nstep 1\n</think>\nfinal answer")
        self.assertEqual(r_txt, "step 1")

        own_corpus = REPO_ROOT / "docs" / "hy41_own_answers_corpus.json"
        if own_corpus.is_file():
            with tempfile.TemporaryDirectory() as tmp:
                out_jsonl = Path(tmp) / "converted.jsonl"
                tok = rollout_mod.LocalOrRemoteTokenizer(None, None, None)
                n = rollout_mod.convert_own_answers_corpus(own_corpus, out_jsonl, tok, min_response_tokens=16)
                self.assertGreater(n, 0)
                loaded = cpt.load_rollouts_jsonl(out_jsonl, max_seq_len=2048)
                self.assertGreater(len(loaded), 0)
                rng = random.Random(0)
                anchors = cpt.sample_response_anchors(
                    loaded[0]["prompt_len"], len(loaded[0]["token_ids"]), 8, 16, rng
                )
                self.assertGreater(len(anchors), 0)


    def test_08_openrouter_and_litellm_payloads_thinking_and_deferred_tokenize(self) -> None:
        import http.server
        import json as _json
        import threading as _th

        # 1. Verify OpenRouter & LiteLLM payload construction (`provider.only=['Tencent']` + `effort='high'`)
        or_high = rollout_mod.build_chat_completion_payload(
            backend="openrouter",
            model="tencent/hy4.1-flash",
            messages=[{"role": "user", "content": "안녕"}],
            thinking_mode="high",
            temperature=0.9,
            top_p=1.0,
            max_tokens=1024,
            provider_pin="Tencent",
            allow_fallbacks=False,
        )
        self.assertEqual(or_high["provider"], {"only": ["Tencent"], "allow_fallbacks": False})
        self.assertEqual(or_high["reasoning"], {"enabled": True, "effort": "high"})
        self.assertTrue(or_high["include_reasoning"])
        self.assertNotIn("return_token_ids", or_high)

        or_nothink = rollout_mod.build_chat_completion_payload(
            backend="openrouter",
            model="tencent/hy4.1-flash",
            messages=[{"role": "user", "content": "hi"}],
            thinking_mode="no_think",
            temperature=0.9,
            top_p=1.0,
            max_tokens=512,
        )
        self.assertEqual(or_nothink["reasoning"], {"enabled": False})

        ll_high = rollout_mod.build_chat_completion_payload(
            backend="litellm",
            model="openrouter-hy41-dfly21-cpt-test",
            messages=[{"role": "user", "content": "추론 테스트"}],
            thinking_mode="high",
            temperature=0.9,
            top_p=1.0,
            max_tokens=1024,
            provider_pin="Tencent",
            allow_fallbacks=False,
        )
        self.assertEqual(ll_high["reasoning_effort"], "high")
        self.assertEqual(
            ll_high["extra_body"]["provider"],
            {"only": ["Tencent"], "allow_fallbacks": False},
        )
        self.assertEqual(ll_high["extra_body"]["reasoning"], {"enabled": True, "effort": "high"})

        # 2. Verify end-to-end mock LiteLLM HTTP proxy lifecycle (`/model/new`, `/v1/chat/completions`, `/model/delete`)
        recorded: list[tuple[str, dict[str, Any], str]] = []

        class _MockLiteLLMHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = _json.loads(self.rfile.read(length).decode("utf-8"))
                auth = self.headers.get("Authorization", "")
                recorded.append((self.path, body, auth))
                if self.path in ("/model/new", "/model/delete"):
                    resp_obj: dict[str, Any] = {"status": "ok"}
                elif self.path in ("/v1/chat/completions", "/chat/completions"):
                    is_high_req = body.get("reasoning_effort") == "high" or (
                        isinstance(body.get("reasoning"), dict)
                        and body["reasoning"].get("enabled")
                    )
                    resp_obj = {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "reasoning": "깊은 사고 단계 1 -> 단계 2" if is_high_req else "",
                                    "content": "최종 한국어 산문 응답 본문입니다. " * 6,
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 64},
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = _json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockLiteLLMHandler)
        port = srv.server_address[1]
        th = _th.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_jsonl = Path(tmp) / "litellm_rollouts.jsonl"
                rc = rollout_mod.main(
                    [
                        "--via-litellm",
                        f"http://127.0.0.1:{port}",
                        "--litellm-api-key",
                        "sk-litellm-test-master",
                        "--num-prompts",
                        "4",
                        "--min-response-tokens",
                        "16",
                        "--concurrency",
                        "2",
                        "--allow-deferred-tokenize",
                        "--output",
                        str(out_jsonl),
                    ]
                )
                self.assertEqual(rc, 0)
                paths_called = [p for p, _, _ in recorded]
                self.assertEqual(paths_called[0], "/model/new")
                self.assertEqual(paths_called[-1], "/model/delete")
                new_body = recorded[0][1]
                self.assertEqual(new_body["litellm_params"]["litellm_credential_name"], "openrouter")
                self.assertEqual(
                    new_body["litellm_params"]["extra_body"]["provider"],
                    {"only": ["Tencent"], "allow_fallbacks": False},
                )
                self.assertFalse(new_body["model_info"]["discoverable"])
                self.assertTrue(all(a == "Bearer sk-litellm-test-master" for _, _, a in recorded))

                # Verify deferred tokenization resolves seamlessly inside `cpt.load_rollouts_jsonl`
                class _StubHFTokenizer:
                    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                        return [10 + (b % 100) for b in text.encode("utf-8")]

                loaded = cpt.load_rollouts_jsonl(
                    out_jsonl, max_seq_len=2048, tokenizer_obj=_StubHFTokenizer()
                )
                self.assertEqual(len(loaded), 4)
                for row in loaded:
                    self.assertGreater(len(row["token_ids"]), row["prompt_len"] + 20)
        finally:
            srv.shutdown()
            srv.server_close()


    def test_09_build_8k_prompts_dedup_interleave_and_4096_defaults(self) -> None:
        from collections import Counter

        # 1. Verify max_tokens=4096, num_prompts=8000, and 35:25:20:20 defaults in rollout_dfly21_corpus.py
        self.assertEqual(
            rollout_mod.DEFAULT_DOMAIN_WEIGHTS,
            {
                "reasoning_math_swe": 0.35,
                "en_prose": 0.25,
                "code_structured": 0.20,
                "ko_prose": 0.20,
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            dry_out = Path(tmp) / "dry.jsonl"
            rc = rollout_mod.main(["--num-prompts", "40", "--dry-run-prompts", "--output", str(dry_out)])
            self.assertEqual(rc, 0)
        # Check argparse default for --max-tokens is 4096 and --num-prompts is 8000
        import inspect

        src_main = inspect.getsource(rollout_mod.main)
        self.assertIn('"--max-tokens", type=int, default=4096', src_main)
        self.assertIn('"--num-prompts", type=int, default=8000', src_main)

        # 2. Verify Korean classifier, deduplicator, and prefix-preserving 35:25:20:20 interleaver
        self.assertEqual(
            prompts8k_mod._classify_korean_evol_prompt("파이썬과 SQL을 이용해 JSON 스키마 파서를 구현하는 함수를 작성해줘."),
            "code",
        )
        self.assertEqual(
            prompts8k_mod._classify_korean_evol_prompt("O(N log N) 알고리즘의 시간 복잡도와 점화식을 수학적으로 증명해줘."),
            "reasoning",
        )
        self.assertEqual(
            prompts8k_mod._classify_korean_evol_prompt("가을철 한국의 전통 발효 음식 문화가 지역 공동체에 미친 영향을 설명해줘."),
            "prose",
        )

        dedup = prompts8k_mod.PromptDeduplicator()
        p_a = "Write a Python function that computes the shortest path in a weighted DAG with negative edges."
        p_b = "Write a Python function that parses RFC 3339 timestamps and normalizes leap-second offsets."
        self.assertTrue(dedup.try_register(p_a))
        self.assertFalse(dedup.try_register("  " + p_a.upper() + "  "))
        # Distinct body sharing "Write a Python function that" opener MUST NOT collide!
        self.assertTrue(dedup.try_register(p_b))

        buckets = {
            "reasoning_math_swe": [{"domain": "reasoning_math_swe", "i": i} for i in range(70)],
            "en_prose": [{"domain": "en_prose", "i": i} for i in range(50)],
            "code_structured": [{"domain": "code_structured", "i": i} for i in range(40)],
            "ko_prose": [{"domain": "ko_prose", "i": i} for i in range(40)],
        }
        merged = prompts8k_mod.interleave_stratified_buckets(buckets, seed=42)
        self.assertEqual(len(merged), 200)
        head_40 = Counter(x["domain"] for x in merged[:40])
        self.assertEqual(
            dict(head_40),
            {"reasoning_math_swe": 14, "en_prose": 10, "code_structured": 8, "ko_prose": 8},
        )

    def test_10_serving_greedy_tp2_equivalence_strict_sidecar_and_holdout_gate(self) -> None:
        from safetensors.torch import load_file

        torch.manual_seed(314)
        cfg = _mini_config()
        m_tp1 = cpt.TrainableDFly21Model(
            cfg, dtype=torch.float32, gradient_checkpointing=False, own_frozen_embeddings=False
        )
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.08
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.08
        # Pass an nn.Embedding module as embed_fn to verify it NEVER leaks into named_parameters / sidecar!
        ext_emb = nn.Embedding.from_pretrained(emb_w, freeze=False)
        m_tp1.bind_frozen_target_heads(embed_fn=ext_emb, lm_head_local_weight=lm_w)
        m_tp1.configure_stage(2)

        param_names = [n for n, _ in m_tp1.named_parameters()]
        self.assertTrue(all("_external_embed" not in n for n in param_names))

        init_dfly_state = cpt.gather_consolidated_dfly21_state_dict(m_tp1, out_dtype=torch.float32)
        self.assertEqual(set(init_dfly_state.keys()), set(cfg.expected_serving_shapes().keys()))

        seq_len = 56
        toks = torch.randint(8, cfg.vocab_size, (seq_len,), dtype=torch.long)
        # Verify 50/50 think-vs-answer stratified anchor sampling
        strat_anchors = cpt.sample_response_anchors(
            12, seq_len, cfg.block_size, 12, random.Random(7), think_end_pos=30, stratify_think_answer=True
        )
        self.assertEqual(len(strat_anchors), 12)
        self.assertEqual(sum(1 for a in strat_anchors if a <= 30), 6)
        self.assertEqual(sum(1 for a in strat_anchors if a > 30), 6)

        t_pre = torch.randn((seq_len, cfg.hidden_size), dtype=torch.float32) * 0.3
        t_post = F.normalize(t_pre, dim=-1) * (4.5 * (cfg.hidden_size ** 0.5))
        p_kv = [
            torch.randn((seq_len, cfg.kv_lora_rank + cfg.qk_rope_head_dim), dtype=torch.float32) * 0.2
            for _ in range(cfg.num_hidden_layers)
        ]
        p_idx = [
            torch.arange(cfg.target_index_topk, dtype=torch.int32).unsqueeze(0).expand(seq_len, -1).clone()
            for _ in range(cfg.num_hidden_layers)
        ]
        batch = cpt.build_anchor_batch_tensors(
            token_ids=toks,
            anchors=[18, 24, 34, 42],
            target_prenorm=t_pre,
            target_postnorm=t_post,
            paired_ckv_kpe=p_kv,
            paired_topk_idx=p_idx,
            num_slots=cfg.logit_correction_num_slots,
        )

        opt1 = cpt.HeadwiseMuonAdamW(
            m_tp1,
            lr=1.5e-3,
            min_lr=1.5e-3,
            total_steps=4,
            warmup_ratio=0.0,
            optimizer_type="adamw",
            gate12_lr_mult=0.02,
            norm_1d_lr_mult=0.25,
            conf_lr_mult=4.0,
        )
        loss1 = cpt.DFly21AcceptanceLoss(
            objective="serving-greedy",
            temperature=0.9,
            kl_temperature=0.7,
            reverse_kl_weight=0.35,
            topk=24,
            dpace_alpha=0.35,
            conf_loss_weight=0.15,
            tp_size=1,
        )

        # Verify holdout evaluator before & after optimization steps
        holdout_entry = cpt.build_compact_holdout_entry(
            rec={"domain": "ko_prose", "thinking_mode": "high", "think_end_pos": 30, "token_ids": toks.tolist()},
            anchors=[18, 24, 34, 42],
            feats={"target_postnorm": t_post, "paired_ckv_kpe": p_kv, "paired_topk_idx": p_idx},
            num_slots=cfg.logit_correction_num_slots,
            device=torch.device("cpu"),
        )
        val_before = cpt.evaluate_holdout_set(
            m_tp1, loss1, [holdout_entry], anchor_chunk=2, device=torch.device("cpu")
        )

        opt1.zero_grad()
        metrics1 = cpt.train_step_on_sequence_features(
            m_tp1, loss1, batch, anchor_chunk=4, grad_accum_scale=1.0, global_step=0
        )
        ost1 = opt1.step()
        metrics1["grad_norm"] = ost1["grad_norm"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tp1_sidecar = tmp_dir / "tp1_sg.safetensors"
            tp2_sidecar = tmp_dir / "tp2_sg.safetensors"
            init_path = tmp_dir / "init_sg.pt"
            batch_path = tmp_dir / "batch_sg.pt"
            m2_path = tmp_dir / "metrics2_sg.pt"

            cpt.export_dfly21_sidecar_safetensors(m_tp1, tp1_sidecar)
            torch.save(
                {"embed_weight": emb_w, "lm_head_weight": lm_w, "dfly_state": init_dfly_state},
                init_path,
            )
            torch.save(batch, batch_path)

            port = _find_free_port()
            mp.spawn(
                _tp2_serving_greedy_worker,
                args=(2, port, str(init_path), str(batch_path), str(tp2_sidecar), str(m2_path)),
                nprocs=2,
                join=True,
            )

            metrics2 = torch.load(m2_path, map_location="cpu", weights_only=True)
            for key in (
                "loss",
                "distill_loss",
                "fwd_kl",
                "rev_kl",
                "conf_bce",
                "serve_tok_per_step",
                "serve_slot0_p1",
                "serve_slot0_ytree",
                "oracle_slot0_p1",
                "grad_norm",
            ):
                self.assertAlmostEqual(
                    metrics1[key],
                    metrics2[key],
                    places=4,
                    msg=f"serving-greedy TP=1 vs TP=2 mismatch on {key}: {metrics1[key]} vs {metrics2[key]}",
                )

            sd1 = load_file(str(tp1_sidecar))
            sd2 = load_file(str(tp2_sidecar))
            self.assertEqual(set(sd1.keys()), set(cfg.expected_serving_shapes().keys()))
            self.assertEqual(set(sd2.keys()), set(cfg.expected_serving_shapes().keys()))
            for k in sorted(sd1.keys()):
                max_err = float((sd1[k].float() - sd2[k].float()).abs().max().item())
                self.assertLess(max_err, 2e-2, msg=f"serving-greedy TP=2 sidecar mismatch on {k}: {max_err}")

        # Run 15 more steps and verify true serving E[tok/step], slot0_p1, and conf_mae all improve
        for st in range(1, 16):
            opt1.zero_grad()
            cpt.train_step_on_sequence_features(
                m_tp1, loss1, batch, anchor_chunk=4, grad_accum_scale=1.0, global_step=st
            )
            opt1.step()
        val_after = cpt.evaluate_holdout_set(
            m_tp1, loss1, [holdout_entry], anchor_chunk=2, device=torch.device("cpu")
        )
        self.assertGreater(val_after["serve_tok_per_step"], val_before["serve_tok_per_step"] + 0.5)
        self.assertGreater(val_after["serve_slot0_p1"], val_before["serve_slot0_p1"] + 0.1)
        self.assertLess(val_after["conf_mae"], val_before["conf_mae"])

    def test_11_freeze_confidence_head_preserves_91_key_strict_sidecar(self) -> None:
        from safetensors.torch import load_file

        torch.manual_seed(109)
        cfg = _mini_config()
        model = cpt.TrainableDFly21Model(cfg, dtype=torch.float32, gradient_checkpointing=False)
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.08
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.08
        model.bind_frozen_target_heads(embed_weight=emb_w, lm_head_local_weight=lm_w)

        conf_w_before = model.confidence_head.proj.weight.detach().clone()
        conf_b_before = model.confidence_head.proj.bias.detach().clone()
        trainable_n, total_n = model.configure_stage(2, freeze_confidence_head=True)
        self.assertLess(trainable_n, total_n)
        self.assertFalse(model.confidence_head.proj.weight.requires_grad)
        self.assertFalse(model.confidence_head.proj.bias.requires_grad)

        opt = cpt.HeadwiseMuonAdamW(
            model,
            lr=1.0e-3,
            min_lr=1.0e-3,
            total_steps=2,
            warmup_ratio=0.0,
            optimizer_type="adamw",
        )
        self.assertNotIn("confidence_head.proj.weight", opt.param_names)
        self.assertNotIn("confidence_head.proj.bias", opt.param_names)

        loss_fn = cpt.DFly21AcceptanceLoss(
            objective="serving-greedy",
            temperature=0.9,
            kl_temperature=1.0,
            reverse_kl_weight=0.0,
            topk=16,
            conf_loss_weight=0.0,
            tp_size=1,
        )
        seq_len = 48
        toks = torch.randint(8, cfg.vocab_size, (seq_len,), dtype=torch.long)
        t_pre = torch.randn((seq_len, cfg.hidden_size), dtype=torch.float32) * 0.2
        t_post = torch.nn.functional.normalize(t_pre, dim=-1) * (cfg.hidden_size ** 0.5)
        p_kv = [
            torch.randn((seq_len, cfg.kv_lora_rank + cfg.qk_rope_head_dim), dtype=torch.float32) * 0.2
            for _ in range(cfg.num_hidden_layers)
        ]
        p_idx = [
            torch.arange(cfg.target_index_topk, dtype=torch.int32).unsqueeze(0).expand(seq_len, -1).clone()
            for _ in range(cfg.num_hidden_layers)
        ]
        batch = cpt.build_anchor_batch_tensors(
            token_ids=toks,
            anchors=[18, 26],
            target_prenorm=t_pre,
            target_postnorm=t_post,
            paired_ckv_kpe=p_kv,
            paired_topk_idx=p_idx,
            num_slots=cfg.logit_correction_num_slots,
        )
        opt.zero_grad()
        cpt.train_step_on_sequence_features(
            model, loss_fn, batch, anchor_chunk=2, grad_accum_scale=1.0, global_step=0
        )
        opt.step()

        self.assertTrue(torch.equal(model.confidence_head.proj.weight, conf_w_before))
        self.assertTrue(torch.equal(model.confidence_head.proj.bias, conf_b_before))

        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp) / "frozen_conf.safetensors"
            cpt.export_dfly21_sidecar_safetensors(model, sidecar, only_trainable=False)
            sd = load_file(str(sidecar))
            self.assertEqual(set(sd.keys()), set(cfg.expected_serving_shapes().keys()))
            self.assertIn("model.dfly_layers.confidence_head.proj.weight", sd)
            self.assertIn("model.dfly_layers.confidence_head.proj.bias", sd)

    def test_12_cot_length_scaled_anchors_and_fixed_holdout_phase_tok(self) -> None:
        # 1. Long CoT (~4000 resp tokens) gets full 64 anchors; short no_think (~300 resp tokens) floors at 16
        self.assertEqual(
            cpt.compute_effective_num_anchors(200, 4200, 8, 64, scale_by_len=True, min_anchors=16, ref_response_tokens=3584),
            64,
        )
        self.assertEqual(
            cpt.compute_effective_num_anchors(200, 500, 8, 64, scale_by_len=True, min_anchors=16, ref_response_tokens=3584),
            16,
        )
        mid_a = cpt.compute_effective_num_anchors(
            200, 1992, 8, 64, scale_by_len=True, min_anchors=16, ref_response_tokens=3584
        )
        self.assertEqual(mid_a, 32)
        self.assertEqual(
            cpt.compute_effective_num_anchors(200, 500, 8, 64, scale_by_len=False, min_anchors=16, ref_response_tokens=3584),
            64,
        )

        # 2. evaluate_holdout_set reports separate think vs answer E[tok/step] (`by_phase_tok_per_step`)
        torch.manual_seed(123)
        cfg = _mini_config()
        model = cpt.TrainableDFly21Model(cfg, dtype=torch.float32, gradient_checkpointing=False)
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.08
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.08
        model.bind_frozen_target_heads(embed_weight=emb_w, lm_head_local_weight=lm_w)
        loss_fn = cpt.DFly21AcceptanceLoss(
            objective="serving-greedy",
            temperature=0.9,
            kl_temperature=1.0,
            reverse_kl_weight=0.0,
            topk=16,
            dpace_alpha=0.80,
            conf_loss_weight=0.0,
            tp_size=1,
        )
        seq_len = 56
        toks = torch.randint(8, cfg.vocab_size, (seq_len,), dtype=torch.long)
        t_post = torch.nn.functional.normalize(torch.randn((seq_len, cfg.hidden_size)), dim=-1) * (cfg.hidden_size ** 0.5)
        p_kv = [torch.randn((seq_len, cfg.kv_lora_rank + cfg.qk_rope_head_dim)) * 0.2 for _ in range(cfg.num_hidden_layers)]
        p_idx = [torch.arange(cfg.target_index_topk, dtype=torch.int32).unsqueeze(0).expand(seq_len, -1).clone() for _ in range(cfg.num_hidden_layers)]
        entry = cpt.build_compact_holdout_entry(
            rec={"domain": "reasoning_math_swe", "thinking_mode": "high", "think_end_pos": 30, "token_ids": toks.tolist()},
            anchors=[16, 22, 34, 42],
            feats={"target_postnorm": t_post, "paired_ckv_kpe": p_kv, "paired_topk_idx": p_idx},
            num_slots=cfg.logit_correction_num_slots,
            device=torch.device("cpu"),
        )
        res = cpt.evaluate_holdout_set(model, loss_fn, [entry], anchor_chunk=2, device=torch.device("cpu"))
        self.assertIn("by_phase_tok_per_step", res)
        self.assertIn("think", res["by_phase_tok_per_step"])
        self.assertIn("answer", res["by_phase_tok_per_step"])
        self.assertGreater(res["by_phase_tok_per_step"]["think"], 1.0)
        self.assertGreater(res["by_phase_tok_per_step"]["answer"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
