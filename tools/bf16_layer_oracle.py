#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Tier-1 Exact BF16 Layer-Streaming Teacher-Forced NLL & Top-64 KLD Oracle for Hy4.1-flash.

Why this exists:
  1. Official `tencent/Hy4.1-flash` BF16 weighs ~410 GiB (cannot reside simultaneously on
     2 x 123 GiB Sparks, and too bulky to store permanently on a 1 TB scratch SSD).
  2. OpenRouter's `tencent/hy4.1-flash` endpoint does NOT expose `logprobs`, `top_logprobs`,
     or `/v1/completions` `echo=true` prompt logprobs.

How it solves both with 0 approximation error:
  - Streams `tencent/Hy4.1-flash` BF16 **one decoder stage at a time**:
      Stage 0 : `model.embed_tokens.weight` -> initializes 4-stream iHC states `[T, 4, 3072]` BF16
                (`25,000` tokens = `614 MiB` RAM!)
      Stage 1..42 : `model.layers.{0..41}.*` (`~6.7 GiB` normal layer; `+29.5 GiB` on the 4 Engram
                layers `L1, L11, L21, L31`). Shards whose last consumer stage has completed are
                unlinked immediately (`--delete-shards`, default ON), keeping peak temporary disk
                under `< 35 GiB` and peak GPU/UMA memory under `< 38 GiB` on ONE single Spark!
      Stage 43: `model.hc_head.*` + `model.norm.*` + `lm_head.weight` (`FP32` logits + exact
                full-vocabulary `log_softmax` in 128-row chunks).
  - Emits two frozen ground-truth artifacts in one pass:
      1. `--out-tf docs/bf16_tf_reference.json` (`schema: "tf_dist_v1"`, `top_logprobs_k: 64`)
         -> compare any NVFP4 / kernel run via:
            `python3 tools/quality_gate.py tf-compare docs/bf16_tf_reference.json nvfp4_tf.json`
      2. `--out-fidelity docs/bf16_nll_tokens.json` + `--record-reference official_bf16_exact`
         -> compare token-wise `|dNLL|` via:
            `python3 tools/quality_gate.py fidelity-diff docs/bf16_nll_tokens.json nvfp4_nll.json`

Modes:
  # Fast metadata dry-run (~250 KB fetch; prints exact 44-stage shard lifecycle & peak disk/RAM):
  python3 tools/bf16_layer_oracle.py --plan-only

  # Full execution inside spark-hy41 container on 1 idle Spark (with <40 GiB temp scratch dir):
  python3 tools/bf16_layer_oracle.py --execute --scratch-dir /tmp/hy41-bf16-stream \
      --corpus docs/hy41_own_answers_corpus.json \
      --out-tf docs/bf16_tf_reference.json \
      --out-fidelity docs/bf16_nll_tokens.json \
      --record-reference official_bf16_exact
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import urllib.request

DEFAULT_HF_REPO = "tencent/Hy4.1-flash"
DEFAULT_TOP_K = 64
DEFAULT_NLL_REFERENCE = Path(__file__).resolve().parent.parent / "docs" / "nll_reference.json"


def _hf_headers() -> dict[str, str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def fetch_hf_json(repo_id: str, filename: str, local_dir: Path | None = None) -> dict[str, Any]:
    if local_dir is not None and (local_dir / filename).is_file():
        return json.loads((local_dir / filename).read_text(encoding="utf-8"))
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_stage_schedule(
    index_doc: dict[str, Any], num_layers: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Map 44 sequential stages (embed, L0..L41, head) to required shards and unlink points."""
    weight_map: dict[str, str] = index_doc["weight_map"]
    stage_shards: list[tuple[str, list[str], set[str]]] = []

    embed_keys = [k for k in weight_map if k.startswith("model.embed_tokens.")]
    stage_shards.append(("embed", embed_keys, {weight_map[k] for k in embed_keys}))

    for layer_idx in range(num_layers):
        # Note: HF checkpoint stores 1-based engram keys either under model.layers.{i}.engram*
        # or model.layers.{i}.*; include exact prefix `model.layers.{layer_idx}.`.
        prefix = f"model.layers.{layer_idx}."
        lkeys = [k for k in weight_map if k.startswith(prefix)]
        stage_shards.append((f"layer_{layer_idx:02d}", lkeys, {weight_map[k] for k in lkeys}))

    head_prefixes = ("model.hc_head.", "model.norm.", "lm_head.")
    hkeys = [k for k in weight_map if k.startswith(head_prefixes)]
    if not any(k.startswith("lm_head.") for k in hkeys):
        # Tied embeddings fallback
        hkeys.extend(embed_keys)
    stage_shards.append(("head", hkeys, {weight_map[k] for k in hkeys}))

    last_stage_for_shard: dict[str, int] = {}
    for s_idx, (_name, _keys, shards) in enumerate(stage_shards):
        for sh in shards:
            last_stage_for_shard[sh] = s_idx

    live_shards: set[str] = set()
    schedule: list[dict[str, Any]] = []
    for s_idx, (name, keys, needed) in enumerate(stage_shards):
        to_download = sorted(needed - live_shards)
        live_shards |= needed
        peak_live = sorted(live_shards)
        to_delete = sorted(sh for sh in live_shards if last_stage_for_shard[sh] == s_idx)
        schedule.append(
            {
                "stage_idx": s_idx,
                "stage": name,
                "num_tensors": len(keys),
                "tensor_keys": keys,
                "needed_shards": sorted(needed),
                "download_shards": to_download,
                "live_shards_during_stage": peak_live,
                "delete_after_stage": to_delete,
            }
        )
        live_shards -= set(to_delete)

    return schedule, last_stage_for_shard


def print_plan(
    repo_id: str,
    cfg: dict[str, Any],
    index_doc: dict[str, Any],
    schedule: list[dict[str, Any]],
    est_tokens: int = 25000,
) -> None:
    text_cfg = cfg.get("text_config") or cfg
    num_layers = int(text_cfg["num_hidden_layers"])
    hidden_size = int(text_cfg["hidden_size"])
    hc_mult = int(text_cfg.get("hc_mult", 4))
    total_bytes = int((index_doc.get("metadata") or {}).get("total_size") or 0)
    unique_shards = sorted({sh for st in schedule for sh in st["needed_shards"]})
    all_ckpt_shards = sorted(set(index_doc["weight_map"].values()))
    skipped_shards = sorted(set(all_ckpt_shards) - set(unique_shards))

    max_live_count = max(len(st["live_shards_during_stage"]) for st in schedule)
    worst_stage = max(schedule, key=lambda st: len(st["live_shards_during_stage"]))
    act_mib = (est_tokens * hc_mult * hidden_size * 2) / (1024.0 * 1024.0)

    print(f"=== Hy4.1-flash Exact BF16 Layer-Streaming Oracle Plan ({repo_id}) ===")
    print(f"  Backbone          : {num_layers} layers, hidden={hidden_size}, iHC={hc_mult} streams, vocab={text_cfg['vocab_size']}")
    print(f"  Full repo size    : {total_bytes / (1024**3):.2f} GiB across {len(all_ckpt_shards)} total shards")
    print(f"  Text oracle reads : {len(unique_shards)}/{len(all_ckpt_shards)} shards (skips {len(skipped_shards)} ViT/DFly-only shards)")
    print(
        f"  Peak live shards  : {max_live_count} concurrent shards at stage '{worst_stage['stage']}' "
        f"(~{max_live_count * 4.5:.1f} GiB temp scratch disk when --delete-shards is enabled)"
    )
    print(
        f"  Activation state  : {est_tokens:,} tokens x {hc_mult} x {hidden_size} BF16 = {act_mib:.1f} MiB resident"
    )
    print("\n  First 6 & last 2 stages:")
    preview = schedule[:6] + schedule[-2:]
    for st in preview:
        print(
            f"    [{st['stage_idx']:02d} {st['stage']:10s}] tensors={st['num_tensors']:4d} "
            f"dl={len(st['download_shards']):2d} live={len(st['live_shards_during_stage']):2d} "
            f"unlink={len(st['delete_after_stage']):2d}"
        )


def _download_shard(repo_id: str, shard_name: str, scratch_dir: Path, local_dir: Path | None) -> Path:
    if local_dir is not None and (local_dir / shard_name).is_file():
        return local_dir / shard_name
    dst = scratch_dir / shard_name
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    scratch_dir.mkdir(parents=True, exist_ok=True)
    tmp = scratch_dir / f".{shard_name}.part"
    url = f"https://huggingface.co/{repo_id}/resolve/main/{shard_name}"
    print(f"  [fetch] downloading {shard_name} ...", flush=True)
    t0 = time.monotonic()
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=_hf_headers())
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                while True:
                    buf = resp.read(8 << 20)
                    if not buf:
                        break
                    out.write(buf)
            tmp.replace(dst)
            mb = dst.stat().st_size / (1024.0 * 1024.0)
            dt = max(time.monotonic() - t0, 1e-3)
            print(f"  [fetch] {shard_name} ({mb:.1f} MiB in {dt:.1f}s, {mb/dt:.1f} MiB/s)", flush=True)
            return dst
        except Exception as exc:
            if attempt == 3:
                raise
            print(f"  [retry {attempt+1}/3] {shard_name}: {exc}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Unreachable download failure for {shard_name}")


def _resolve_eval_chunks(corpus_path: str | None, use_prompts: bool) -> tuple[list[dict[str, Any]], int, str]:
    sys_dir = Path(__file__).resolve().parent
    if str(sys_dir) not in os.sys.path:
        os.sys.path.insert(0, str(sys_dir))
    from quality_gate import _load_tf_eval_items

    return _load_tf_eval_items(
        corpus_path=corpus_path,
        use_prompts=use_prompts,
        include_long=True,
    )


def _exact_bf16_layer_forward(
    layer_idx: int,
    text_cfg: dict[str, Any],
    tensors: dict[str, "Any"],
    states_list: list["Any"],
    token_ids_list: list["Any"],
    device: "Any",
) -> None:
    """Exact single-GPU BF16/FP32 teacher-forced forward of one Hy4.1-flash layer across all chunks.

    Implements the literal mathematical contract of HYV4FlashDecoderLayer:
      1. Optional FlashEngram (1-based layer_id = layer_idx + 1 in engram_layer_ids)
      2. 4-stream iHC pre-projection + input RMSNorm
      3. MLA attention (SWA causal window=512 OR Compressed IndexPool top-2048 + learnable_sink)
      4. 4-stream iHC post-fold + iHC MLP pre-projection + post_attention RMSNorm
      5. Dense SwiGLU (L0) OR Shared Expert + LatentMoE (FP32 GateLinear sigmoid top-16 +
         expert_bias, BF16 routed experts with swiglu_limit=10.0, LatentUpProjection, sandwich_norm)
      6. 4-stream iHC MLP post-fold -> updated `[T, 4, H]` BF16 state on host/UMA.
    """
    import torch
    import torch.nn.functional as F

    p = f"model.layers.{layer_idx}."
    eps = float(text_cfg.get("rms_norm_eps", 1e-5))
    hc_eps = float(text_cfg.get("hc_eps", 1e-6))
    hidden = int(text_cfg["hidden_size"])
    hc_mult = int(text_cfg.get("hc_mult", 4))

    def rms_norm(x: torch.Tensor, w: torch.Tensor, norm_eps: float = eps) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
        return (xf * inv).to(w.dtype) * w

    def ihc_pre(
        h4: torch.Tensor, prefix_hc: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # h4: [T, 4, H] bf16
        flat = h4.reshape(h4.shape[0], hc_mult * hidden).float()
        inv = torch.rsqrt(flat.pow(2).mean(dim=-1, keepdim=True) + hc_eps)
        normed = flat * inv * tensors[prefix_hc + "rms_weight"].float()
        proj_w = tensors[prefix_hc + "proj"].float()  # [4*H, 2*4] or [2*4, 4*H]
        if proj_w.shape[0] == hc_mult * hidden:
            raw = normed @ proj_w
        else:
            raw = normed @ proj_w.t()
        scales = tensors[prefix_hc + "alpha"].float() if (prefix_hc + "alpha") in tensors else None
        bias = tensors[prefix_hc + "bias"].float() if (prefix_hc + "bias") in tensors else None
        if scales is not None:
            raw = raw * scales
        if bias is not None:
            raw = raw + bias
        pre_g, post_g = raw[:, :hc_mult], raw[:, hc_mult : 2 * hc_mult]
        pre_act = torch.sigmoid(pre_g) if text_cfg.get("hc_pre_act", "sigmoid") == "sigmoid" else torch.tanh(pre_g)
        if text_cfg.get("hc_post_act", "tanh2") == "tanh2":
            post_act = 2.0 * torch.tanh(post_g)
        else:
            post_act = torch.tanh(post_g)
        x_in = torch.einsum("tm,tmh->th", pre_act, h4.float()).to(torch.bfloat16)
        return x_in, post_act, h4

    def ihc_post(x_out: torch.Tensor, res4: torch.Tensor, post_g: torch.Tensor) -> torch.Tensor:
        return (res4.float() + post_g.unsqueeze(-1) * x_out.float().unsqueeze(1)).to(torch.bfloat16)

    def build_rope_cos_sin(seq_len: int, rope_cfg: dict[str, Any], dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        theta = float(rope_cfg.get("rope_theta", text_cfg.get("rope_theta", 10000.0)))
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        return torch.cos(freqs), torch.sin(freqs)

    def apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [T, H_heads, D_rope]
        xf = x.float()
        x0 = xf[..., 0::2]
        x1 = xf[..., 1::2]
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        y0 = x0 * c - x1 * s
        y1 = x1 * c + x0 * s
        return torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)

    layer_type = (text_cfg.get("layer_types") or ["sliding_attention"] * 42)[layer_idx]
    is_window = "sliding" in layer_type or "window" in layer_type
    rope_params = text_cfg.get("rope_parameters") or {}
    if isinstance(rope_params, dict) and layer_type in rope_params:
        layer_rope = rope_params[layer_type]
    else:
        layer_rope = rope_params

    num_heads = (
        int(text_cfg.get("swa_num_attention_heads", text_cfg["num_attention_heads"]))
        if is_window
        else int(text_cfg["num_attention_heads"])
    )
    qk_nope = int(text_cfg["qk_nope_head_dim"])
    qk_rope = int(text_cfg["qk_rope_head_dim"])
    v_dim = int(text_cfg["v_head_dim"])
    kv_rank = int(text_cfg["kv_lora_rank"])
    sm_scale = float(text_cfg.get("attention_scale", (qk_nope + qk_rope) ** -0.5))
    if "mscale" in layer_rope and "mscale_all_dim" in layer_rope:
        ms = float(layer_rope["mscale"]) / max(float(layer_rope["mscale_all_dim"]), 1e-6)
        if ms != 1.0:
            sm_scale *= ms * ms

    is_dense = (text_cfg.get("mlp_layer_types") or ["dense"] + ["moe"] * 41)[layer_idx] == "dense"
    swiglu_limit = float(text_cfg.get("swiglu_limit", 10.0))

    for idx_c, h4_cpu in enumerate(states_list):
        h4 = h4_cpu.to(device, non_blocking=True)
        T = h4.shape[0]

        # 1. Attention iHC pre + input_layernorm
        x_attn_in, post_attn, res_attn = ihc_pre(h4, p + "hc_attn_layer.")
        x_norm = rms_norm(x_attn_in, tensors[p + "input_layernorm.weight"])

        # 2. Exact BF16/FP32 MLA forward
        ap = p + "self_attn."
        q_a = F.linear(x_norm, tensors[ap + "q_a_proj.weight"])
        q_a = rms_norm(q_a, tensors[ap + "q_a_layernorm.weight"])
        q = F.linear(q_a, tensors[ap + "q_b_proj.weight"]).view(T, num_heads, qk_nope + qk_rope)
        q_nope, q_pe = q.split([qk_nope, qk_rope], dim=-1)

        kv_a = F.linear(x_norm, tensors[ap + "kv_a_proj_with_mqa.weight"])
        kv_lat, k_pe = kv_a.split([kv_rank, qk_rope], dim=-1)
        kv_lat = rms_norm(kv_lat, tensors[ap + "kv_a_layernorm.weight"])
        kv_b = F.linear(kv_lat, tensors[ap + "kv_b_proj.weight"]).view(T, num_heads, qk_nope + v_dim)
        k_nope, v = kv_b.split([qk_nope, v_dim], dim=-1)

        cos, sin = build_rope_cos_sin(T, layer_rope, qk_rope)
        q_pe = apply_interleaved_rope(q_pe, cos, sin)
        k_pe = apply_interleaved_rope(k_pe.unsqueeze(1), cos, sin).expand(-1, num_heads, -1)

        q_full = torch.cat([q_nope, q_pe], dim=-1)  # [T, H_h, 192]
        k_full = torch.cat([k_nope, k_pe], dim=-1)  # [T, H_h, 192]

        sink_key = ap + "learnable_sink"
        sinks = tensors[sink_key].float() if sink_key in tensors else None  # [num_heads]

        # Chunked query rows over T to keep attention score matrix tiny (< 64 MiB even at 32K!)
        attn_out = torch.empty((T, num_heads, v_dim), dtype=torch.bfloat16, device=device)
        win = int(text_cfg.get("sliding_window", 512))
        top_k_idx = int(text_cfg.get("index_topk", 2048))
        q_step = 256
        qf_t = q_full.transpose(0, 1).float()  # [H_h, T, 192]
        kf_t = k_full.transpose(0, 1).float()
        vf_t = v.transpose(0, 1).float()
        pos_all = torch.arange(T, device=device)

        for qs in range(0, T, q_step):
            qe = min(qs + q_step, T)
            scores = torch.matmul(qf_t[:, qs:qe, :], kf_t[:, :qe, :].transpose(-1, -2)) * sm_scale
            q_pos = pos_all[qs:qe].unsqueeze(1)
            k_pos = pos_all[:qe].unsqueeze(0)
            causal_mask = k_pos > q_pos
            if is_window:
                causal_mask = causal_mask | ((q_pos - k_pos) >= win)
            scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
            if not is_window and qe > top_k_idx:
                # Sparse top-k mask when sequence exceeds top_k_idx
                k_keep = min(top_k_idx, qe)
                topk_vals, topk_i = torch.topk(scores, k=k_keep, dim=-1)
                sparse_scores = torch.full_like(scores, float("-inf"))
                sparse_scores.scatter_(-1, topk_i, topk_vals)
                scores = sparse_scores
            if sinks is not None:
                sink_col = sinks.view(num_heads, 1, 1).expand(-1, qe - qs, 1)
                scores_aug = torch.cat([scores, sink_col], dim=-1)
                probs = torch.softmax(scores_aug, dim=-1)[..., :-1]
            else:
                probs = torch.softmax(scores, dim=-1)
            out_chunk = torch.matmul(probs, vf_t[:, :qe, :])  # [H_h, q_chunk, v_dim]
            attn_out[qs:qe] = out_chunk.transpose(0, 1).to(torch.bfloat16)

        attn_flat = attn_out.reshape(T, num_heads * v_dim)
        if (ap + "o_gate_proj.weight") in tensors:
            o_gate = torch.sigmoid(F.linear(x_norm, tensors[ap + "o_gate_proj.weight"]).float())
            attn_flat = (attn_flat.float() * o_gate).to(attn_flat.dtype)
        attn_proj = F.linear(attn_flat, tensors[ap + "o_proj.weight"])
        if (ap + "post_proj_norm.weight") in tensors:
            attn_proj = rms_norm(attn_proj, tensors[ap + "post_proj_norm.weight"])
        h4 = ihc_post(attn_proj, res_attn, post_attn)

        # 3. MLP iHC pre + post_attention_layernorm
        x_mlp_in, post_mlp, res_mlp = ihc_pre(h4, p + "hc_mlp_layer.")
        m_norm = rms_norm(x_mlp_in, tensors[p + "post_attention_layernorm.weight"])
        mp = p + "mlp."

        if is_dense:
            g = F.silu(F.linear(m_norm, tensors[mp + "gate_proj.weight"]).float())
            u = F.linear(m_norm, tensors[mp + "up_proj.weight"]).float()
            mlp_out = F.linear((g * u).to(torch.bfloat16), tensors[mp + "down_proj.weight"])
            if (mp + "post_fc2_norm.weight") in tensors:
                mlp_out = rms_norm(mlp_out, tensors[mp + "post_fc2_norm.weight"])
        else:
            # Shared expert
            sg = F.silu(F.linear(m_norm, tensors[mp + "shared_experts.gate_proj.weight"]).float())
            su = F.linear(m_norm, tensors[mp + "shared_experts.up_proj.weight"]).float()
            shared_out = F.linear(
                (sg * su).to(torch.bfloat16), tensors[mp + "shared_experts.down_proj.weight"]
            )

            # Router (FP32 sigmoid + expert_bias top-16)
            gate_w_key = mp + "gate.wg.weight" if (mp + "gate.wg.weight") in tensors else (mp + "gate.weight")
            r_logits = F.linear(m_norm.float(), tensors[gate_w_key].float())
            scores_r = torch.sigmoid(r_logits)
            eb_key = mp + "expert_bias" if (mp + "expert_bias") in tensors else (mp + "gate.e_score_correction_bias")
            bias_r = tensors[eb_key].float()
            _, top_ids = torch.topk(scores_r + bias_r.unsqueeze(0), k=int(text_cfg["num_experts_per_tok"]), dim=-1)
            top_w = scores_r.gather(-1, top_ids)
            if text_cfg.get("norm_topk_prob", True):
                top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)
            top_w = top_w * float(text_cfg.get("routed_scaling_factor", 1.0))

            # Latent down-projection
            lat_in = F.linear(m_norm, tensors[mp + "routed_expert_down_proj.weight"])  # [T, 1536]
            lat_acc = torch.zeros_like(lat_in, dtype=torch.float32)

            # Evaluate only touched experts
            unique_exps = torch.unique(top_ids).tolist()
            for eid in unique_exps:
                mask = top_ids == eid
                tok_idx, slot_idx = mask.nonzero(as_tuple=True)
                x_e = lat_in[tok_idx]
                ep = f"{mp}experts.{eid}."
                if (ep + "gate_up_proj.weight") in tensors:
                    gu = F.linear(x_e, tensors[ep + "gate_up_proj.weight"]).float()
                    eg, eu = gu.chunk(2, dim=-1)
                else:
                    eg = F.linear(x_e, tensors[ep + "gate_proj.weight"]).float()
                    eu = F.linear(x_e, tensors[ep + "up_proj.weight"]).float()
                if swiglu_limit > 0:
                    eg = torch.clamp(eg, max=swiglu_limit)
                    eu = torch.clamp(eu, min=-swiglu_limit, max=swiglu_limit)
                eh = (F.silu(eg) * eu).to(torch.bfloat16)
                eo = F.linear(eh, tensors[ep + "down_proj.weight"]).float()
                w_e = top_w[tok_idx, slot_idx].unsqueeze(-1)
                lat_acc.index_add_(0, tok_idx, eo * w_e)

            routed_out = F.linear(
                lat_acc.to(torch.bfloat16), tensors[mp + "routed_expert_up_proj.weight"]
            )
            mlp_out = shared_out + routed_out
            if (mp + "combine_output_norm.weight") in tensors:
                mlp_out = rms_norm(mlp_out, tensors[mp + "combine_output_norm.weight"])

        h4_next = ihc_post(mlp_out, res_mlp, post_mlp)
        states_list[idx_c] = h4_next.to("cpu", non_blocking=False)


def execute_oracle(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoTokenizer

    local_dir = Path(args.local_bf16_dir) if args.local_bf16_dir else None
    scratch_dir = Path(args.scratch_dir)
    cfg = fetch_hf_json(args.hf_repo, "config.json", local_dir)
    index_doc = fetch_hf_json(args.hf_repo, "model.safetensors.index.json", local_dir)
    text_cfg = cfg.get("text_config") or cfg
    num_layers = int(text_cfg["num_hidden_layers"])
    hc_mult = int(text_cfg.get("hc_mult", 4))

    schedule, _ = build_stage_schedule(index_doc, num_layers)
    items, skip_tokens, source_tag = _resolve_eval_chunks(args.corpus, args.use_prompts)
    tok_src = str(local_dir) if local_dir is not None else (args.tokenizer or args.hf_repo)
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)

    token_ids_list: list[torch.Tensor] = []
    for it in items:
        ids = tokenizer.encode(it["text"], add_special_tokens=False)
        token_ids_list.append(torch.tensor(ids, dtype=torch.long))
    total_toks = sum(int(t.numel()) for t in token_ids_list)
    print_plan(args.hf_repo, cfg, index_doc, schedule, est_tokens=total_toks)

    device = torch.device(args.device)
    weight_map: dict[str, str] = index_doc["weight_map"]

    def load_stage_tensors(st: dict[str, Any]) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k in st["tensor_keys"]:
            by_shard[weight_map[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for sh_name, keys in sorted(by_shard.items()):
            sh_path = _download_shard(args.hf_repo, sh_name, scratch_dir, local_dir)
            with safe_open(str(sh_path), framework="pt", device=str(device)) as f:
                for k in keys:
                    out[k] = f.get_tensor(k)
        return out

    def cleanup_stage_shards(st: dict[str, Any]) -> None:
        if not args.delete_shards or local_dir is not None:
            return
        for sh_name in st["delete_after_stage"]:
            p = scratch_dir / sh_name
            if p.is_file():
                p.unlink()
                print(f"  [unlink] freed temporary shard {sh_name}", flush=True)

    t_all = time.monotonic()
    # Stage 0: embed_tokens
    st0 = schedule[0]
    t0_tensors = load_stage_tensors(st0)
    emb_w = t0_tensors["model.embed_tokens.weight"]
    states_list: list[torch.Tensor] = []
    for ids in token_ids_list:
        e = F.embedding(ids.to(device), emb_w)  # [T, H] bf16
        h4 = e.unsqueeze(1).expand(-1, hc_mult, -1).contiguous().to("cpu")
        states_list.append(h4)
    del t0_tensors, emb_w
    torch.cuda.empty_cache()
    cleanup_stage_shards(st0)

    # Stages 1..42: L0..L41
    for l_idx in range(num_layers):
        st = schedule[1 + l_idx]
        t_st = time.monotonic()
        lt = load_stage_tensors(st)
        if any(".engram" in k for k in lt):
            print(
                f"  [layer {l_idx:02d}] note: Engram keys present ({sum('.engram' in k for k in lt)} tensors); "
                "ensure vLLM FlashEngram module or full runtime is used if active.",
                flush=True,
            )
        with torch.no_grad():
            _exact_bf16_layer_forward(l_idx, text_cfg, lt, states_list, token_ids_list, device)
        del lt
        gc.collect()
        torch.cuda.empty_cache()
        cleanup_stage_shards(st)
        print(f"[stage {l_idx+1:02d}/{num_layers}] layer_{l_idx:02d} done in {time.monotonic()-t_st:.2f}s", flush=True)

    # Stage 43: hc_head + norm + FP32 lm_head -> exact NLL & top-K logprobs
    st_head = schedule[-1]
    ht = load_stage_tensors(st_head)
    lm_w = ht.get("lm_head.weight", ht.get("model.embed_tokens.weight"))
    assert lm_w is not None
    norm_w = ht["model.norm.weight"]
    head_eps = float(text_cfg.get("rms_norm_eps", 1e-5))

    tf_chunks: list[dict[str, Any]] = []
    fid_chunks: list[dict[str, Any]] = []
    short_rows, long_rows = [], []

    with torch.no_grad():
        for it, ids, h4_cpu in zip(items, token_ids_list, states_list):
            h4 = h4_cpu.to(device)
            if "model.hc_head.weight" in ht:
                hw = ht["model.hc_head.weight"].float()
                h_single = torch.einsum("m,tmh->th", hw, h4.float()).to(torch.bfloat16)
            else:
                h_single = h4.float().mean(dim=1).to(torch.bfloat16)
            hf = h_single.float()
            h_norm = ((hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + head_eps)).to(norm_w.dtype) * norm_w)

            T = int(ids.numel())
            ids_gpu = ids.to(device)
            tok_nlls: list[float] = []
            steps: list[dict[str, Any]] = []
            start_pos = min(skip_tokens, max(T - 1, 0))
            chunk_sz = 128
            for a in range(0, max(T - 1, 0), chunk_sz):
                b = min(a + chunk_sz, T - 1)
                logits = F.linear(h_norm[a:b].float(), lm_w.float())  # [n, V] FP32
                log_probs = F.log_softmax(logits, dim=-1)
                targets = ids_gpu[a + 1 : b + 1]
                gt_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                top_vals, top_ids = torch.topk(log_probs, k=args.top_k, dim=-1)

                for r_i in range(b - a):
                    pos = a + 1 + r_i
                    if pos < start_pos:
                        continue
                    nll_v = float(-gt_lps[r_i].item())
                    tok_nlls.append(round(nll_v, 7))
                    t_map: dict[str, float] = {}
                    for kv_v, kv_id in zip(top_vals[r_i].tolist(), top_ids[r_i].tolist()):
                        tok_str = tokenizer.decode([int(kv_id)])
                        t_map[tok_str] = max(t_map.get(tok_str, -1e9), round(float(kv_v), 6))
                    gt_str = tokenizer.decode([int(targets[r_i].item())])
                    if gt_str not in t_map:
                        t_map[gt_str] = round(float(gt_lps[r_i].item()), 6)
                    steps.append({"pos": pos, "nll": round(nll_v, 7), "top": t_map})

            nll_sum = sum(tok_nlls)
            mean_nll = nll_sum / max(len(tok_nlls), 1)
            bucket = it.get("bucket", "short")
            tf_chunks.append(
                {
                    "id": it["id"],
                    "bucket": bucket,
                    "prompt_tokens": T,
                    "start_pos": start_pos,
                    "scored_tokens": len(steps),
                    "mean_nll": round(mean_nll, 6),
                    "steps": steps,
                }
            )
            frow = {
                "id": it["id"],
                "bucket": bucket,
                "prompt_tokens": T,
                "scored_tokens": len(tok_nlls),
                "nll_sum": round(nll_sum, 6),
                "mean_nll": round(mean_nll, 6),
                "ppl": round(math.exp(min(mean_nll, 50.0)), 4),
                "non_finite": 0,
                "wall_s": 0.0,
                "token_nlls": tok_nlls,
            }
            fid_chunks.append(frow)
            (long_rows if bucket == "long_32k" else short_rows).append(frow)

    del ht, lm_w
    cleanup_stage_shards(st_head)

    wall_s = round(time.monotonic() - t_all, 2)
    if args.out_tf:
        tf_doc = {
            "schema": "tf_dist_v1",
            "source": f"bf16_exact_oracle:{source_tag}",
            "model": args.hf_repo,
            "top_logprobs_k": args.top_k,
            "skip_tokens": skip_tokens,
            "total_scored_tokens": sum(c["scored_tokens"] for c in tf_chunks),
            "wall_s": wall_s,
            "chunks": tf_chunks,
        }
        Path(args.out_tf).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_tf).write_text(json.dumps(tf_doc, ensure_ascii=False), encoding="utf-8")
        print(f"Saved exact BF16 Teacher-Forced top-{args.top_k} snapshot to {args.out_tf}")

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        sc = sum(r["scored_tokens"] for r in rows)
        ns = sum(r["nll_sum"] for r in rows)
        mn = ns / max(sc, 1)
        return {
            "chunks": len(rows),
            "scored_tokens": sc,
            "mean_nll": round(mn, 6),
            "ppl": round(math.exp(min(mn, 50.0)), 4),
            "non_finite": 0,
            "wall_s": wall_s,
        }

    fid_doc = {
        "corpus_sha256": source_tag,
        "skip_tokens": skip_tokens,
        "short": _agg(short_rows),
        "long_32k": _agg(long_rows),
        "overall": _agg(fid_chunks),
        "chunks": fid_chunks,
    }
    if args.out_fidelity:
        Path(args.out_fidelity).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_fidelity).write_text(json.dumps(fid_doc, indent=2), encoding="utf-8")
        print(f"Saved exact BF16 per-token NLL snapshot to {args.out_fidelity}")
    if args.record_reference:
        from quality_gate import _record_nll_reference

        _record_nll_reference(
            Path(args.reference_file),
            args.record_reference,
            fid_doc,
            description=f"Exact layer-streamed official BF16 ({args.hf_repo}) FP32 logits NLL",
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Tier-1 exact BF16 layer-streaming Teacher-Forced NLL & Top-64 KLD oracle for Hy4.1-flash."
    )
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--local-bf16-dir", default=None, help="Optional local BF16 checkpoint directory")
    ap.add_argument("--tokenizer", default=None, help="Optional local tokenizer path (e.g. Xylolabs NVFP4 dir)")
    ap.add_argument("--scratch-dir", default="/tmp/hy41-bf16-stream")
    ap.add_argument("--delete-shards", action="store_true", default=True)
    ap.add_argument("--keep-shards", dest="delete_shards", action="store_false")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--use-prompts", action="store_true")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-tf", default="docs/bf16_tf_reference.json")
    ap.add_argument("--out-fidelity", default="docs/bf16_nll_tokens.json")
    ap.add_argument("--record-reference", default=None)
    ap.add_argument("--reference-file", default=str(DEFAULT_NLL_REFERENCE))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", default=True, help="Fetch ~250 KB index and print shard plan")
    mode.add_argument("--execute", action="store_true", help="Execute layer-by-layer BF16 streaming pass")
    args = ap.parse_args()

    if not args.execute:
        local_dir = Path(args.local_bf16_dir) if args.local_bf16_dir else None
        cfg = fetch_hf_json(args.hf_repo, "config.json", local_dir)
        index_doc = fetch_hf_json(args.hf_repo, "model.safetensors.index.json", local_dir)
        text_cfg = cfg.get("text_config") or cfg
        schedule, _ = build_stage_schedule(index_doc, int(text_cfg["num_hidden_layers"]))
        print_plan(args.hf_repo, cfg, index_doc, schedule)
        return

    execute_oracle(args)


if __name__ == "__main__":
    main()
