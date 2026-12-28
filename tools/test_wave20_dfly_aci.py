#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Comprehensive CPU unit, hook-wiring, and TP=2 integration test suite for Wave 20 DFly2.1-ACI."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
from typing import Any
import unittest

from safetensors.torch import load_file, save_file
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_dfly21_cpt as cpt  # noqa: E402
from vllm.models.hy_v4_flash.nvidia import dfly_aci  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _mini_dfly_config(num_layers: int = 3) -> cpt.DFly21Config:
    return cpt.DFly21Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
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
        target_kv_layers=tuple(range(num_layers)),
        mask_token_id=5,
        mrope_section=(3, 3, 2),
    )


def _make_synthetic_anchor_pack(
    cfg: cpt.DFly21Config,
    *,
    seq_len: int = 48,
    anchors: list[int] | None = None,
    seed: int = 123,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    toks = torch.randint(8, cfg.vocab_size, (seq_len,), generator=g, dtype=torch.long)
    t_pre = torch.randn((seq_len, cfg.hidden_size), generator=g, dtype=torch.float32) * 0.25
    t_post = F.normalize(t_pre, dim=-1)
    p_kv = [
        torch.randn(
            (seq_len, cfg.kv_lora_rank + cfg.qk_rope_head_dim),
            generator=g,
            dtype=torch.float32,
        )
        * 0.2
        for _ in range(cfg.num_hidden_layers)
    ]
    p_idx = [
        torch.arange(cfg.target_index_topk, dtype=torch.int32)
        .unsqueeze(0)
        .expand(seq_len, -1)
        .clone()
        for _ in range(cfg.num_hidden_layers)
    ]
    anch = anchors if anchors is not None else [12, 20, 28, 36]
    return cpt.build_anchor_batch_tensors(
        token_ids=toks,
        anchors=anch,
        target_prenorm=t_pre,
        target_postnorm=t_post,
        paired_ckv_kpe=p_kv,
        paired_topk_idx=p_idx,
        num_slots=cfg.logit_correction_num_slots,
    )


def _tp2_aci_worker_entry(
    rank: int,
    world_size: int,
    port: int,
    payload_path: str,
    out_unified_path: str,
    out_aci_path: str,
    summary_path: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = _mini_dfly_config(num_layers=3)
        payload = torch.load(payload_path, map_location="cpu", weights_only=True)
        pack = payload["pack"]
        emb_w = payload["embed_weight"]
        lm_w = payload["lm_head_weight"]
        pca = payload["pca"]

        model = cpt.TrainableDFly21Model(
            cfg,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=dist.group.WORLD,
            dtype=torch.float32,
            gradient_checkpointing=False,
        )
        model.bind_frozen_target_heads(
            embed_weight=emb_w,
            lm_head_local_weight=lm_w[model.vocab_start : model.vocab_end].contiguous(),
        )
        cpt.apply_consolidated_dict_to_trainable_dfly(model, payload["dfly_state"])
        model.enable_aci(
            r=32,
            a=16,
            p_r=pca["P_r"].to(torch.float32),
            c_table=pca["C_table"].to(torch.float32),
            init_seed=777,
        )

        base_lkw = {
            "objective": "serving-greedy",
            "temperature": 0.9,
            "kl_temperature": 1.0,
            "reverse_kl_weight": 0.0,
            "topk": 24,
            "dpace_alpha": 0.8,
            "tp_size": world_size,
            "tp_group": dist.group.WORLD,
        }
        summary = cpt.run_aci_three_stage_training(
            model=model,
            base_loss_kwargs=base_lkw,
            pack_supplier=lambda _i, _rng: pack,
            num_items=2,
            grad_accum=1,
            anchor_chunk=4,
            mean_anchor_norm=4.0,
            scale_anchors_by_len=False,
            stage1_epochs=1,
            stage2_epochs=1,
            stage3_epochs=1,
            stage1_lr=3.0e-3,
            stage2_backbone_lr=1.5e-3,
            stage2_min_lr=1.5e-3,
            stage2_aci_lr=3.0e-3,
            stage2_optimizer="muon",
            stage3_lr=5.0e-3,
            warmup_ratio=0.0,
            max_grad_norm=0.5,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
            gate12_lr_mult=0.05,
            norm_1d_lr_mult=0.25,
            head_lr_mult=2.5,
            aci_emb_loss_weight=0.25,
            aci_p_sub_init=0.5,
            conf_stage3_loss_weight=1.0,
            seed=99,
            rank=rank,
            device=torch.device("cpu"),
        )
        cpt.export_dfly21_sidecar_safetensors(
            model,
            Path(out_unified_path),
            include_aci=True,
            aci_sidecar_out=Path(out_aci_path),
        )
        if rank == 0:
            torch.save(summary, summary_path)
    finally:
        dist.destroy_process_group()


class TestWave20DFly21ACI(unittest.TestCase):
    def test_01_step0_0ulp_neg_zero_and_anti_saddle_gradients(self) -> None:
        torch.manual_seed(2026)
        cfg = _mini_dfly_config(num_layers=3)
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16) * 0.05
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16) * 0.05
        pca = cpt.build_aci_whitened_pca_transfer_space(lm_w, r=32)

        self.assertEqual(tuple(pca["C_table"].shape), (cfg.vocab_size, 32))
        self.assertEqual(tuple(pca["P_r"].shape), (cfg.hidden_size, 32))
        norms = pca["C_table"].float().norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-2))

        base_model = cpt.TrainableDFly21Model(
            cfg, dtype=torch.bfloat16, gradient_checkpointing=False
        )
        base_model.bind_frozen_target_heads(embed_weight=emb_w, lm_head_local_weight=lm_w)

        aci_model = cpt.TrainableDFly21Model(
            cfg, dtype=torch.bfloat16, gradient_checkpointing=False
        )
        aci_model.bind_frozen_target_heads(embed_weight=emb_w, lm_head_local_weight=lm_w)
        aci_model.load_state_dict(base_model.state_dict(), strict=True)
        aci_model.enable_aci(
            r=32, a=16, p_r=pca["P_r"], c_table=pca["C_table"], init_seed=42
        )

        pack_f32 = _make_synthetic_anchor_pack(cfg, seed=31)
        pack = {
            k: (
                [t.to(torch.bfloat16) if t.is_floating_point() else t for t in v]
                if isinstance(v, list)
                else (v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            )
            for k, v in pack_f32.items()
        }

        base_model.eval()
        aci_model.eval()
        with torch.no_grad():
            s_base, c_base, h_base = base_model.forward_blocks(
                pack["anchor_tokens"],
                pack["anchor_positions"],
                pack["prev_target_hidden"],
                pack["teacher_prev_ids"],
                pack["layer_ctx_kv"],
                pack["layer_ctx_valid"],
            )
            s_aci, c_aci, h_aci = aci_model.forward_blocks(
                pack["anchor_tokens"],
                pack["anchor_positions"],
                pack["prev_target_hidden"],
                pack["teacher_prev_ids"],
                pack["layer_ctx_kv"],
                pack["layer_ctx_valid"],
            )
        self.assertTrue(
            torch.equal(s_base.view(torch.int16), s_aci.view(torch.int16)),
            "Step-0 student logits differed by >= 1 ULP!",
        )
        self.assertTrue(torch.equal(c_base.view(torch.int16), c_aci.view(torch.int16)))
        self.assertTrue(torch.equal(h_base.view(torch.int16), h_aci.view(torch.int16)))

        # Direct IEEE-754 -0.0 (0x8000) sign-bit preservation check in _ZeroPreservingResidualAdd & apply_inplace
        neg_zero_bf16 = torch.full((16, cfg.hidden_size), -0.0, dtype=torch.bfloat16)
        self.assertTrue((neg_zero_bf16.view(torch.uint16) == 0x8000).all())
        slot_mask = torch.ones((16, 1), dtype=torch.float32)
        out_add = cpt._ZeroPreservingResidualAdd.apply(
            neg_zero_bf16, torch.zeros((16, cfg.hidden_size), dtype=torch.float32), slot_mask
        )
        self.assertTrue((out_add.view(torch.uint16) == 0x8000).all())

        aci_sidecar = cpt.gather_consolidated_aci_state_dict(aci_model)
        rt = dfly_aci.DFly21ACIRuntime.from_sidecar_dict(
            aci_sidecar,
            device="cpu",
            env_mode="1",
            num_active_layers=cfg.num_hidden_layers - 1,
            use_triton=False,
        )
        self.assertIsNotNone(rt)
        assert rt is not None
        h_test = neg_zero_bf16.clone()
        r_test = torch.randn_like(h_test)
        rt.apply_inplace(0, h_test, r_test)
        self.assertTrue(
            (h_test.view(torch.uint16) == 0x8000).all(),
            "DFly21ACIRuntime.apply_inplace failed to preserve IEEE-754 -0.0 (0x8000) at Step 0!",
        )

        # Anti-Saddle proof: Step 0 non-zero W_write & R_proj grads -> Step 1 non-zero ALL ACI grads
        aci_model.train()
        aci_model.configure_aci_stage(1)
        loss_fn = cpt.DFly21AcceptanceLoss(
            objective="serving-greedy",
            temperature=0.9,
            kl_temperature=1.0,
            reverse_kl_weight=0.0,
            topk=24,
            conf_loss_weight=0.0,
        )
        opt = cpt.HeadwiseMuonAdamW(
            aci_model,
            lr=1.0e-2,
            min_lr=1.0e-2,
            total_steps=4,
            warmup_ratio=0.0,
            optimizer_type="adamw",
        )
        opt.zero_grad()
        cpt.train_step_on_sequence_features(
            aci_model,
            loss_fn,
            pack,
            anchor_chunk=4,
            grad_accum_scale=1.0,
            global_step=0,
            aci_p_sub=0.5,
            aci_emb_loss_weight=0.25,
        )
        aci_params = dict(aci_model.aci_named_parameters())
        for l_idx in range(cfg.num_hidden_layers):
            rg = aci_params[f"layers.{l_idx}.adj_inject.R_proj.weight"].grad
            self.assertIsNotNone(rg)
            self.assertGreater(float(rg.abs().max().item()), 0.0, f"Step 0 R_proj[{l_idx}] grad is zero!")
            if l_idx < cfg.num_hidden_layers - 1:
                wg = aci_params[f"layers.{l_idx}.adj_inject.W_write.weight"].grad
                self.assertIsNotNone(wg)
                self.assertGreater(
                    float(wg.abs().max().item()),
                    0.0,
                    f"Saddle point detected: Step 0 W_write[{l_idx}] grad is zero!",
                )
        opt.step()

        # Step 1: W_write is now non-zero -> G_q, G_p, G_bias, A MUST all receive non-zero gradients
        opt.zero_grad()
        cpt.train_step_on_sequence_features(
            aci_model,
            loss_fn,
            pack,
            anchor_chunk=4,
            grad_accum_scale=1.0,
            global_step=1,
            aci_p_sub=0.0,
            aci_emb_loss_weight=0.25,
        )
        for name, p in aci_params.items():
            self.assertIsNotNone(p.grad, f"Step 1 missing grad for {name}")
            self.assertGreater(
                float(p.grad.abs().max().item()),
                0.0,
                f"Step 1 zero gradient on {name}",
            )

    def test_02_multi_request_c1_c2_c4_c8_slot_isolation_and_prefill_guards(self) -> None:
        torch.manual_seed(77)
        h_dim, r_dim, a_dim = 64, 32, 16
        tensors: dict[str, torch.Tensor] = {
            "model.dfly_layers.aci_shared.G_q.weight": torch.randn((a_dim, r_dim), dtype=torch.bfloat16) * 0.3,
            "model.dfly_layers.aci_shared.G_p.weight": torch.randn((a_dim, r_dim), dtype=torch.bfloat16) * 0.3,
            "model.dfly_layers.aci_shared.G_bias": torch.randn((a_dim,), dtype=torch.bfloat16) * 0.1,
            "model.dfly_layers.aci_shared.A.weight": torch.randn((a_dim, r_dim), dtype=torch.bfloat16) * 0.3,
        }
        for l_idx in range(4):
            tensors[f"model.dfly_layers.layers.{l_idx}.adj_inject.R_proj.weight"] = (
                torch.randn((r_dim, h_dim), dtype=torch.bfloat16) * 0.25
            )
            tensors[f"model.dfly_layers.layers.{l_idx}.adj_inject.W_write.weight"] = (
                torch.randn((h_dim, a_dim), dtype=torch.bfloat16) * 0.25
            )

        rt = dfly_aci.DFly21ACIRuntime.from_sidecar_dict(
            tensors, device="cpu", env_mode="1", num_active_layers=4, use_triton=False
        )
        assert rt is not None
        u_ptr_init = rt._u_buf.data_ptr()
        msg_ptr_init = rt._msg_buf.data_ptr()

        for c_reqs in (1, 2, 4, 8):
            m_rows = c_reqs * 8
            blocks_h = [
                torch.randn((8, h_dim), dtype=torch.bfloat16) for _ in range(c_reqs)
            ]
            blocks_r = [
                torch.randn((8, h_dim), dtype=torch.bfloat16) for _ in range(c_reqs)
            ]
            # Put -0.0 (0x8000) in slot 0 and slot 7 of block 0 to verify sender/padding bit preservation
            blocks_h[0][0].fill_(-0.0)
            blocks_h[0][7].fill_(-0.0)

            batched_h = torch.cat([b.clone() for b in blocks_h], dim=0)
            batched_r = torch.cat([b.clone() for b in blocks_r], dim=0)
            self.assertEqual(batched_h.shape, (m_rows, h_dim))

            for l_idx in range(4):
                rt.apply_inplace(l_idx, batched_h, batched_r)

            # Static scratch pointers never reallocated across C=1..8
            self.assertEqual(rt._u_buf.data_ptr(), u_ptr_init)
            self.assertEqual(rt._msg_buf.data_ptr(), msg_ptr_init)

            # Slot 0 and Slot 7 untouched bit-for-bit (-0.0 0x8000 preserved!)
            self.assertTrue((batched_h[0].view(torch.uint16) == 0x8000).all())
            self.assertTrue((batched_h[7].view(torch.uint16) == 0x8000).all())

            # Compare every request block against isolated C=1 execution -> zero cross-request leakage!
            for req_i in range(c_reqs):
                single_h = blocks_h[req_i].clone()
                single_r = blocks_r[req_i].clone()
                for l_idx in range(4):
                    rt.apply_inplace(l_idx, single_h, single_r)
                sl = batched_h[req_i * 8 : (req_i + 1) * 8]
                self.assertTrue(
                    torch.equal(sl.view(torch.int16), single_h.view(torch.int16)),
                    f"Cross-request leakage detected at C={c_reqs}, req={req_i}",
                )

        # Verify causal chain: changing slot 0 propagates slot 0 -> slot 1 (after l=0) -> slot 2 (after l=1) -> slot 4 (after l=3)
        h_a = torch.randn((8, h_dim), dtype=torch.bfloat16)
        h_b = h_a.clone()
        h_b[0] = h_b[0] + 2.5
        res_z = torch.zeros_like(h_a)
        rt.apply_inplace(0, h_a, res_z)
        rt.apply_inplace(0, h_b, res_z)
        self.assertFalse(torch.equal(h_a[1], h_b[1]), "slot 0 failed to transmit causal state to slot 1!")
        self.assertTrue(torch.equal(h_a[2], h_b[2]), "1-hop boundary leaked 2 hops in a single layer!")
        for l_idx in (1, 2, 3):
            rt.apply_inplace(l_idx, h_a, res_z)
            rt.apply_inplace(l_idx, h_b, res_z)
        self.assertFalse(torch.equal(h_a[4], h_b[4]), "4-boundary cascade failed to reach slot 4!")
        self.assertTrue(torch.equal(h_a[7].view(torch.int16), h_b[7].view(torch.int16)))

        # Verify M == 0 and M % 8 != 0 (prefill / warmup / non-aligned batches) are strict 0-mutation no-ops
        for bad_m in (0, 1, 5, 7, 9, 65, 129):
            x_bad = torch.randn((bad_m, h_dim), dtype=torch.bfloat16)
            x_ref = x_bad.clone()
            rt.apply_inplace(0, x_bad, None)
            self.assertTrue(torch.equal(x_bad.view(torch.int16), x_ref.view(torch.int16)))

    def test_03_sm121_ptpc_kernel_direct_dispatch_and_fp8_budget(self) -> None:
        # Full Hy4.1-flash dimensions: H=3072, r=512, a=256, 4 active boundaries
        h_dim, r_dim, a_dim = 3072, 512, 256
        sidecar: dict[str, torch.Tensor] = {
            "model.dfly_layers.aci_shared.G_q.weight": torch.randn((a_dim, r_dim), dtype=torch.bfloat16) * 0.05,
            "model.dfly_layers.aci_shared.G_p.weight": torch.zeros((a_dim, r_dim), dtype=torch.bfloat16),
            "model.dfly_layers.aci_shared.G_bias": torch.zeros((a_dim,), dtype=torch.bfloat16),
            "model.dfly_layers.aci_shared.A.weight": torch.randn((a_dim, r_dim), dtype=torch.bfloat16) * 0.05,
        }
        for l_idx in range(4):
            sidecar[f"model.dfly_layers.layers.{l_idx}.adj_inject.R_proj.weight"] = (
                torch.randn((r_dim, h_dim), dtype=torch.bfloat16) * 0.02
            )
            sidecar[f"model.dfly_layers.layers.{l_idx}.adj_inject.W_write.weight"] = torch.zeros(
                (h_dim, a_dim), dtype=torch.bfloat16
            )

        self.assertEqual(len(sidecar), 12)
        total_params = sum(int(t.numel()) for t in sidecar.values())
        self.assertEqual(total_params, 9_830_656)

        calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

        def _spy_ptpc(x: torch.Tensor, w_row: torch.Tensor, ws_row: torch.Tensor) -> torch.Tensor:
            # Assert exact SM121 try_linear_w8a16_ptpc_bf16 contract
            k_dim = int(x.shape[-1])
            n_dim = int(w_row.shape[0])
            self.assertEqual(k_dim % 64, 0)
            self.assertGreaterEqual(k_dim, 64)
            self.assertEqual(n_dim % 8, 0)
            self.assertEqual(w_row.dtype, torch.float8_e4m3fn)
            self.assertTrue(w_row.is_contiguous())
            self.assertEqual(ws_row.dtype, torch.float32)
            self.assertEqual(tuple(ws_row.shape), (n_dim,))
            self.assertTrue(ws_row.is_contiguous())
            calls.append((tuple(x.shape), tuple(w_row.shape), tuple(ws_row.shape)))
            return dfly_aci.fallback_ptpc_fp8_linear_bf16(x, w_row, ws_row)

        rt = dfly_aci.DFly21ACIRuntime.from_sidecar_dict(
            sidecar,
            device="cpu",
            env_mode="1",
            num_active_layers=4,
            ptpc_linear_fn=_spy_ptpc,
            use_triton=False,
        )
        assert rt is not None
        # 9,830,400 FP8 bytes + 512 BF16 G_bias bytes = 9,830,912 bytes (9.83 MB decimal / 9.38 MiB binary)
        self.assertEqual(rt.ptpc_weight_bytes(), 9_830_912)

        x_h = torch.randn((16, h_dim), dtype=torch.bfloat16)
        x_r = torch.randn((16, h_dim), dtype=torch.bfloat16)
        x_h_orig = x_h.clone()
        for l_idx in range(4):
            rt.apply_inplace(l_idx, x_h, x_r)

        self.assertEqual(len(calls), 12)  # 3 PTPC GEMMs x 4 boundaries
        self.assertEqual(calls[0], ((16, 3072), (512, 3072), (512,)))
        self.assertEqual(calls[1], ((16, 512), (768, 512), (768,)))
        self.assertEqual(calls[2], ((16, 256), (3072, 256), (3072,)))
        self.assertTrue(torch.equal(x_h.view(torch.int16), x_h_orig.view(torch.int16)))

    def test_04_patched_hyv4_dfly_model_forward_and_strict_override_loader(self) -> None:
        hooks_mod = importlib.import_module("patches.apply_hy41_hooks")
        with tempfile.TemporaryDirectory() as tmp:
            vroot = Path(tmp) / "vllm"
            (vroot / "models" / "hy_v4" / "nvidia").mkdir(parents=True)
            (vroot / "models" / "hy_v4" / "common").mkdir(parents=True)
            (vroot / "v1" / "worker" / "gpu" / "spec_decode" / "dfly").mkdir(parents=True)

            (vroot / "models" / "hy_v4" / "dfly_config.py").write_text(
                'class _C:\n    def f(self, target, spec, draft):\n'
                '        if False:\n            pass\n'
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
            p_dfly = vroot / "models" / "hy_v4" / "nvidia" / "dfly.py"
            p_dfly.write_text(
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
            try:
                hooks_mod.patch_dfly(vroot)
            except FileNotFoundError:
                pass

            patched_src = p_dfly.read_text(encoding="utf-8")
            self.assertIn("aci_rt.apply_inplace(", patched_src)
            self.assertNotIn("register_forward_hook", patched_src)

            ns: dict[str, Any] = {"torch": torch, "nn": nn, "Any": Any, "Mapping": dict}
            fake_logger_mod = types.ModuleType("vllm.logger")
            fake_logger_mod.init_logger = lambda _n: SimpleNamespace(info=lambda *a, **k: None)
            fake_wutils = types.ModuleType("vllm.model_executor.model_loader.weight_utils")
            fake_wutils.default_weight_loader = lambda p, t: p.data.copy_(t.to(p.dtype))
            saved = {
                k: sys.modules.get(k)
                for k in (
                    "vllm.logger",
                    "vllm.model_executor",
                    "vllm.model_executor.model_loader",
                    "vllm.model_executor.model_loader.weight_utils",
                )
            }
            sys.modules["vllm.logger"] = fake_logger_mod
            sys.modules["vllm.model_executor"] = types.ModuleType("vllm.model_executor")
            sys.modules["vllm.model_executor.model_loader"] = types.ModuleType("vllm.model_executor.model_loader")
            sys.modules["vllm.model_executor.model_loader.weight_utils"] = fake_wutils
            try:
                exec(compile(patched_src, str(p_dfly), "exec"), ns)

                class _DummyLayer(nn.Module):
                    def __init__(self, h: int) -> None:
                        super().__init__()
                        self.lin = nn.Linear(h, h, bias=False, dtype=torch.bfloat16)

                    def forward(
                        self,
                        _pos: torch.Tensor,
                        hidden: torch.Tensor,
                        residual: torch.Tensor | None,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        base = hidden if residual is None else (hidden + residual)
                        return self.lin(base), base

                def _build_wrapper() -> Any:
                    m = ns["HYV4DFlyModel"]()
                    m.layers = nn.ModuleList([_DummyLayer(32) for _ in range(5)])
                    m.norm = nn.LayerNorm(32, elementwise_affine=False)
                    m.norm_w = nn.Parameter(torch.ones(32, dtype=torch.bfloat16))
                    m.quant_config = None
                    m._vllm_config = None
                    w = ns["HYV4DFlyForCausalLM"]()
                    w.model = m
                    return w

                # Unified override (backbone + 12 ACI keys) under STRICT=1
                unified_path = Path(tmp) / "unified_103.safetensors"
                aci_only_path = Path(tmp) / "aci_12.safetensors"
                backbone_only_path = Path(tmp) / "backbone.safetensors"

                bb_tensors = {
                    "model.dfly_layers.norm_w": torch.full((32,), 2.0, dtype=torch.bfloat16)
                }
                aci_tensors: dict[str, torch.Tensor] = {
                    "model.dfly_layers.aci_shared.G_q.weight": torch.randn((8, 16), dtype=torch.bfloat16) * 0.2,
                    "model.dfly_layers.aci_shared.G_p.weight": torch.randn((8, 16), dtype=torch.bfloat16) * 0.2,
                    "model.dfly_layers.aci_shared.G_bias": torch.zeros((8,), dtype=torch.bfloat16),
                    "model.dfly_layers.aci_shared.A.weight": torch.randn((8, 16), dtype=torch.bfloat16) * 0.2,
                }
                for l_idx in range(4):
                    aci_tensors[f"model.dfly_layers.layers.{l_idx}.adj_inject.R_proj.weight"] = (
                        torch.randn((16, 32), dtype=torch.bfloat16) * 0.2
                    )
                    aci_tensors[f"model.dfly_layers.layers.{l_idx}.adj_inject.W_write.weight"] = (
                        torch.randn((32, 8), dtype=torch.bfloat16) * 0.2
                    )
                save_file(bb_tensors, str(backbone_only_path))
                save_file(aci_tensors, str(aci_only_path))
                save_file({**bb_tensors, **aci_tensors}, str(unified_path))

                pos = torch.arange(8, dtype=torch.long)
                inp = torch.randn((8, 32), dtype=torch.bfloat16)

                env_keys = (
                    "SPARK_HY41_DFLY_WEIGHTS_OVERRIDE",
                    "SPARK_HY41_DFLY_OVERRIDE_STRICT",
                    "SPARK_HY41_DFLY_ACI",
                    "SPARK_HY41_DFLY_ACI_SIDECAR",
                )
                prev_env = {k: os.environ.get(k) for k in env_keys}
                try:
                    # Case A: SPARK_HY41_DFLY_ACI=0 on unified override -> 0-byte Wave 19 identical output
                    torch.manual_seed(55)
                    w_off = _build_wrapper()
                    os.environ["SPARK_HY41_DFLY_WEIGHTS_OVERRIDE"] = str(unified_path)
                    os.environ["SPARK_HY41_DFLY_OVERRIDE_STRICT"] = "1"
                    os.environ["SPARK_HY41_DFLY_ACI"] = "0"
                    os.environ.pop("SPARK_HY41_DFLY_ACI_SIDECAR", None)
                    w_off.load_weights(set())
                    self.assertIsNone(w_off.model.aci_runtime)
                    out_off = w_off.model(pos, inp.clone())

                    # Baseline stock backbone-only override -> bitwise identical to SPARK_HY41_DFLY_ACI=0
                    torch.manual_seed(55)
                    w_bb = _build_wrapper()
                    os.environ["SPARK_HY41_DFLY_WEIGHTS_OVERRIDE"] = str(backbone_only_path)
                    os.environ["SPARK_HY41_DFLY_ACI"] = "auto"
                    w_bb.load_weights(set())
                    self.assertIsNone(w_bb.model.aci_runtime)
                    out_bb = w_bb.model(pos, inp.clone())
                    self.assertTrue(torch.equal(out_off.view(torch.int16), out_bb.view(torch.int16)))

                    # Case B: SPARK_HY41_DFLY_ACI=auto on unified override -> active ACI runtime
                    torch.manual_seed(55)
                    w_auto = _build_wrapper()
                    os.environ["SPARK_HY41_DFLY_WEIGHTS_OVERRIDE"] = str(unified_path)
                    os.environ["SPARK_HY41_DFLY_ACI"] = "auto"
                    w_auto.load_weights(set())
                    self.assertIsNotNone(w_auto.model.aci_runtime)
                    out_auto = w_auto.model(pos, inp.clone())
                    self.assertFalse(torch.equal(out_auto[1], out_bb[1]))
                    # Slot 0 has 0 ancestor injection across all 4 boundaries (DummyLayer is token-independent!)
                    self.assertTrue(torch.equal(out_auto[0].view(torch.int16), out_bb[0].view(torch.int16)))
                    self.assertTrue(torch.equal(out_auto[7].view(torch.int16), out_bb[7].view(torch.int16)))

                    # Case C: Separate SPARK_HY41_DFLY_ACI_SIDECAR with STRICT=1 -> bitwise identical to Case B
                    torch.manual_seed(55)
                    w_sep = _build_wrapper()
                    os.environ["SPARK_HY41_DFLY_WEIGHTS_OVERRIDE"] = str(backbone_only_path)
                    os.environ["SPARK_HY41_DFLY_ACI_SIDECAR"] = str(aci_only_path)
                    os.environ["SPARK_HY41_DFLY_ACI"] = "1"
                    w_sep.load_weights(set())
                    self.assertIsNotNone(w_sep.model.aci_runtime)
                    out_sep = w_sep.model(pos, inp.clone())
                    self.assertTrue(torch.equal(out_sep.view(torch.int16), out_auto.view(torch.int16)))
                finally:
                    for k, pv in prev_env.items():
                        if pv is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = pv
            finally:
                for k, pv in saved.items():
                    if pv is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = pv

    def test_05_real_trainable_dfly21_3stage_cpt_muon_and_export_roundtrip(self) -> None:
        torch.manual_seed(909)
        cfg = _mini_dfly_config(num_layers=3)
        model = cpt.TrainableDFly21Model(
            cfg, dtype=torch.float32, gradient_checkpointing=False
        )
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.05
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.05
        model.bind_frozen_target_heads(embed_weight=emb_w, lm_head_local_weight=lm_w)
        pca = cpt.build_aci_whitened_pca_transfer_space(lm_w, r=32)
        model.enable_aci(
            r=32,
            a=16,
            p_r=pca["P_r"].to(torch.float32),
            c_table=pca["C_table"].to(torch.float32),
            init_seed=101,
        )
        # Deliberately miscalibrate confidence_head so Stage 3 BCE recalibration drop is unambiguous
        with torch.no_grad():
            model.confidence_head.proj.weight.fill_(0.0)
            model.confidence_head.proj.bias.fill_(4.0)

        pack = _make_synthetic_anchor_pack(cfg, seed=88)
        trunk_before_s1 = model.layers[0].self_attn.q_a_proj.weight.detach().clone()
        conf_before_s12 = model.confidence_head.proj.bias.detach().clone()

        # Stage 1 only
        base_lkw = {
            "objective": "serving-greedy",
            "temperature": 0.9,
            "kl_temperature": 1.0,
            "reverse_kl_weight": 0.0,
            "topk": 24,
            "dpace_alpha": 0.8,
        }
        s1_res = cpt.run_aci_three_stage_training(
            model=model,
            base_loss_kwargs=base_lkw,
            pack_supplier=lambda _i, _r: pack,
            num_items=3,
            grad_accum=1,
            anchor_chunk=4,
            mean_anchor_norm=4.0,
            scale_anchors_by_len=False,
            stage1_epochs=1,
            stage2_epochs=0,
            stage3_epochs=1,
            stage1_lr=5.0e-3,
            stage2_backbone_lr=1.0e-3,
            stage2_min_lr=1.0e-3,
            stage2_aci_lr=2.0e-3,
            stage2_optimizer="muon",
            stage3_lr=0.0,  # freeze check first
            warmup_ratio=0.0,
            max_grad_norm=0.5,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
            gate12_lr_mult=0.05,
            norm_1d_lr_mult=0.25,
            head_lr_mult=2.5,
            aci_emb_loss_weight=0.25,
            aci_p_sub_init=0.5,
            seed=12,
        )
        self.assertTrue(
            torch.equal(model.layers[0].self_attn.q_a_proj.weight, trunk_before_s1),
            "Stage 1 mutated frozen DFly backbone!",
        )
        self.assertGreater(
            float(model.layers[0].adj_inject.W_write.weight.abs().max().item()),
            0.0,
            "Stage 1 failed to update W_write!",
        )
        self.assertTrue(torch.equal(model.confidence_head.proj.bias, conf_before_s12))

        # Full 3-Stage run with Muon in Stage 2 + real Stage 3 BCE recalibration
        full_res = cpt.run_aci_three_stage_training(
            model=model,
            base_loss_kwargs=base_lkw,
            pack_supplier=lambda _i, _r: pack,
            num_items=4,
            grad_accum=1,
            anchor_chunk=4,
            mean_anchor_norm=4.0,
            scale_anchors_by_len=False,
            stage1_epochs=1,
            stage2_epochs=1,
            stage3_epochs=2,
            stage1_lr=5.0e-3,
            stage2_backbone_lr=2.0e-3,
            stage2_min_lr=1.0e-3,
            stage2_aci_lr=4.0e-3,
            stage2_optimizer="muon",
            stage3_lr=5.0e-2,
            warmup_ratio=0.0,
            max_grad_norm=0.5,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
            gate12_lr_mult=0.05,
            norm_1d_lr_mult=0.25,
            head_lr_mult=2.5,
            aci_emb_loss_weight=0.25,
            aci_p_sub_init=0.5,
            seed=19,
        )
        self.assertFalse(
            torch.equal(model.layers[0].self_attn.q_a_proj.weight, trunk_before_s1),
            "Stage 2 Muon failed to update DFly Sparse MLA backbone!",
        )
        s3_first_bce = full_res["stage3"]["first"]["conf_bce"]
        s3_last_bce = full_res["stage3"]["last"]["conf_bce"]
        self.assertLess(s3_last_bce, s3_first_bce, "Stage 3 failed to reduce confidence_head BCE!")

        with tempfile.TemporaryDirectory() as tmp:
            u_out = Path(tmp) / "unified.safetensors"
            a_out = Path(tmp) / "aci_sidecar.safetensors"
            cpt.export_dfly21_sidecar_safetensors(
                model, u_out, include_aci=True, aci_sidecar_out=a_out
            )
            u_dict = load_file(str(u_out))
            a_dict = load_file(str(a_out))

            exp_dfly = cfg.expected_serving_shapes()
            exp_aci = cfg.expected_aci_serving_shapes(32, 16)
            self.assertEqual(len(a_dict), len(exp_aci))
            self.assertEqual(len(u_dict), len(exp_dfly) + len(exp_aci))
            # Supervision-only last layer R_proj MUST be stripped
            self.assertNotIn(
                f"model.dfly_layers.layers.{cfg.num_hidden_layers - 1}.adj_inject.R_proj.weight",
                a_dict,
            )
            self.assertNotIn(
                f"model.dfly_layers.layers.{cfg.num_hidden_layers - 1}.adj_inject.R_proj.weight",
                u_dict,
            )

            # Round-trip load into dfly_aci.DFly21ACIRuntime and verify boundary output parity vs TrainableDFly21Model
            rt = dfly_aci.DFly21ACIRuntime.from_sidecar_dict(
                a_dict,
                device="cpu",
                env_mode="1",
                num_active_layers=cfg.num_hidden_layers - 1,
                use_triton=False,
            )
            assert rt is not None
            model.eval()
            x_blk = torch.randn((2, 8, cfg.hidden_size), dtype=torch.bfloat16)
            with torch.no_grad():
                train_out, _ = model._apply_aci_boundary(
                    0,
                    x_blk.float(),
                    slot_offset=0,
                    num_slots=7,
                    p_sub=0.0,
                )
            inf_out = x_blk.clone().view(16, cfg.hidden_size)
            rt.apply_inplace(0, inf_out, None)
            inf_3d = inf_out.view(2, 8, cfg.hidden_size).float()
            cos = F.cosine_similarity(
                train_out[:, 1:7, :].reshape(-1, cfg.hidden_size),
                inf_3d[:, 1:7, :].reshape(-1, cfg.hidden_size),
                dim=-1,
            ).min()
            self.assertGreater(float(cos.item()), 0.999)

    def test_06_tp1_vs_tp2_multiprocess_aci_3stage_equivalence(self) -> None:
        torch.manual_seed(404)
        cfg = _mini_dfly_config(num_layers=3)
        emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.05
        lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32) * 0.05
        pca = cpt.build_aci_whitened_pca_transfer_space(lm_w, r=32)
        pack = _make_synthetic_anchor_pack(cfg, seed=55)

        ref_model = cpt.TrainableDFly21Model(
            cfg, dtype=torch.float32, gradient_checkpointing=False
        )
        ref_model.bind_frozen_target_heads(embed_weight=emb_w, lm_head_local_weight=lm_w)
        init_dfly_state = cpt.gather_consolidated_dfly21_state_dict(
            ref_model, out_dtype=torch.float32
        )

        # TP=1 reference run
        ref_model.enable_aci(
            r=32,
            a=16,
            p_r=pca["P_r"].to(torch.float32),
            c_table=pca["C_table"].to(torch.float32),
            init_seed=777,
        )
        base_lkw_tp1 = {
            "objective": "serving-greedy",
            "temperature": 0.9,
            "kl_temperature": 1.0,
            "reverse_kl_weight": 0.0,
            "topk": 24,
            "dpace_alpha": 0.8,
            "tp_size": 1,
            "tp_group": None,
        }
        sum_tp1 = cpt.run_aci_three_stage_training(
            model=ref_model,
            base_loss_kwargs=base_lkw_tp1,
            pack_supplier=lambda _i, _rng: pack,
            num_items=2,
            grad_accum=1,
            anchor_chunk=4,
            mean_anchor_norm=4.0,
            scale_anchors_by_len=False,
            stage1_epochs=1,
            stage2_epochs=1,
            stage3_epochs=1,
            stage1_lr=3.0e-3,
            stage2_backbone_lr=1.5e-3,
            stage2_min_lr=1.5e-3,
            stage2_aci_lr=3.0e-3,
            stage2_optimizer="muon",
            stage3_lr=5.0e-3,
            warmup_ratio=0.0,
            max_grad_norm=0.5,
            muon_weight_decay=0.0,
            adamw_weight_decay=0.0,
            gate12_lr_mult=0.05,
            norm_1d_lr_mult=0.25,
            head_lr_mult=2.5,
            aci_emb_loss_weight=0.25,
            aci_p_sub_init=0.5,
            conf_stage3_loss_weight=1.0,
            seed=99,
            rank=0,
            device=torch.device("cpu"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tp1_u = Path(tmp) / "tp1_u.safetensors"
            tp1_a = Path(tmp) / "tp1_a.safetensors"
            cpt.export_dfly21_sidecar_safetensors(
                ref_model, tp1_u, include_aci=True, aci_sidecar_out=tp1_a
            )

            payload_path = Path(tmp) / "tp2_payload.pt"
            torch.save(
                {
                    "embed_weight": emb_w,
                    "lm_head_weight": lm_w,
                    "dfly_state": init_dfly_state,
                    "pca": pca,
                    "pack": pack,
                },
                str(payload_path),
            )
            tp2_u = Path(tmp) / "tp2_u.safetensors"
            tp2_a = Path(tmp) / "tp2_a.safetensors"
            sum_path = Path(tmp) / "tp2_sum.pt"
            port = _find_free_port()
            mp.spawn(
                _tp2_aci_worker_entry,
                args=(
                    2,
                    port,
                    str(payload_path),
                    str(tp2_u),
                    str(tp2_a),
                    str(sum_path),
                ),
                nprocs=2,
                join=True,
            )
            sum_tp2 = torch.load(str(sum_path), map_location="cpu", weights_only=True)
            for st_key in ("stage1", "stage2", "stage3"):
                self.assertAlmostEqual(
                    sum_tp1[st_key]["last"]["loss"],
                    sum_tp2[st_key]["last"]["loss"],
                    places=4,
                )
                self.assertAlmostEqual(
                    sum_tp1[st_key]["last"]["grad_norm"],
                    sum_tp2[st_key]["last"]["grad_norm"],
                    places=4,
                )

            u1 = load_file(str(tp1_u))
            u2 = load_file(str(tp2_u))
            self.assertEqual(set(u1.keys()), set(u2.keys()))
            for k in u1:
                self.assertTrue(
                    torch.allclose(u1[k].float(), u2[k].float(), atol=2e-2, rtol=2e-2),
                    f"TP=1 vs TP=2 mismatch on {k}",
                )

    def test_07_english_only_spdx_headers_and_wiring_audit(self) -> None:
        for rel in (
            "overlay/vllm/models/hy_v4_flash/nvidia/dfly_aci.py",
            "tools/test_wave20_dfly_aci.py",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: LicenseRef-MITNC-1.0", txt)

        df_txt = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        tp2_txt = (REPO_ROOT / "scripts/tp2.sh").read_text(encoding="utf-8")
        train_sh_txt = (REPO_ROOT / "scripts/train_dfly21_tp2.sh").read_text(encoding="utf-8")
        sa_txt = (REPO_ROOT / "overlay/vllm/models/hy_v4_flash/nvidia/startup_accel.py").read_text(encoding="utf-8")
        hooks_txt = (REPO_ROOT / "patches/apply_hy41_hooks.py").read_text(encoding="utf-8")
        aci_txt = (REPO_ROOT / "overlay/vllm/models/hy_v4_flash/nvidia/dfly_aci.py").read_text(encoding="utf-8")

        self.assertIn("import vllm.models.hy_v4_flash.nvidia.dfly_aci as hy_dfly_aci", df_txt)
        self.assertIn("try_linear_w8a16_ptpc_bf16", aci_txt)
        self.assertNotIn("linear_w8a16_ptpc_bf16(", aci_txt.replace("try_linear_w8a16_ptpc_bf16(", ""))
        import ast
        aci_tree = ast.parse(aci_txt)
        call_attrs = {
            node.func.attr
            for node in ast.walk(aci_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertNotIn("register_forward_hook", call_attrs)
        self.assertNotIn("clone", call_attrs)
        self.assertIn('SPARK_HY41_DFLY_ACI="${SPARK_HY41_DFLY_ACI:-auto}"', tp2_txt)
        self.assertIn('-e "SPARK_HY41_DFLY_ACI=${SPARK_HY41_DFLY_ACI}"', tp2_txt)
        self.assertIn("SPARK_HY41_DFLY_ACI_SIDECAR", tp2_txt)
        self.assertIn("--enable-aci", train_sh_txt)
        self.assertIn("--build-aci-pca", train_sh_txt)
        self.assertIn('"SPARK_HY41_DFLY_ACI"', sa_txt)
        self.assertIn('"SPARK_HY41_DFLY_ACI_SIDECAR"', sa_txt)
        self.assertIn("aci_rt.apply_inplace(", hooks_txt)

        # 100% English repository check across tracked + untracked files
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
                content = fp.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            m = hangul_re.search(content)
            self.assertIsNone(m, f"Hangul character found in {rel}: {m.group(0) if m else ''!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
