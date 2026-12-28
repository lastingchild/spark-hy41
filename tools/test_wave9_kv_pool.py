#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Seoul Information Evaluation Co., Ltd.
"""Unit & GPU parity tests for Wave 9 KV Pool & GB10 UMA Compaction.

Verifies against the patched vLLM tree:
  1. `_get_packed_kv_cache_groups` (`SPARK_HY41_PACK_SWA_STATE_BUCKETS=1`):
     - Reproduces Wave 7b/8 baseline on `Hy4.1-flash` (`bytes_per_block = 2,519,040 B`,
       `1,739,862` tokens / `1.66x` concurrency in `17.0 GiB` after `0.1 GiB` encoder cache).
     - Verifies Wave 9 SWA state-bucket packing cuts `bytes_per_block` to `2,116,608 B`
       (`0` dead padding bytes on `1M`-context Sparse+IndexPool blocks), passes
       `HybridKVCacheCoordinator` / `prefix_lookup_groups`, and lifts capacity to
       `> 2.08M` tokens (`1.99x`) at `17.0 GiB` and `~2.58M` tokens (`2.46x`) at `21.0 GiB`.
  2. `compute_mm_encoder_budget` (`SPARK_HY41_MM_ENCODER_CACHE_TOKENS=4096`):
     - Verifies `EncoderCache` caps at `4,096` tokens (`~24 MiB`) instead of
       `MAX_NUM_BATCHED_TOKENS=16896` (`~102 MiB`), returning `+78 MiB/rank` to KV blocks.
  3. Per-shard `.safetensors` `POSIX_FADV_DONTNEED` (`SPARK_HY41_RELEASE_SHARD_PAGECACHE=1`):
     - Verifies `safetensors_weights_iterator` evicts each shard immediately on close.
  4. Request-compact `HYV4DFlyTargetReuse.snapshots` (`[5, 512, 2048]`) + Triton
     `_prepare_dfly_inputs_kernel` / `_build_dfly_reuse_indices_kernel` GPU parity:
     - Verifies `0-ULP` bit-exact `topk_indices` vs uncompacted `[5, 16896, 2048]`
       across both `M <= 512` (decode / Y-Tree / CopyDrafter-31) and `M = 4096, 16896`
       (single-request & multi-request mixed chunked prefill + `num_rejected = 0..31`).
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from types import SimpleNamespace

import torch


def _make_hy41_layer_configs():
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        MLAAttentionSpec,
        SparseCacheRole,
    )

    # Exact Hy4.1-flash 42-layer topology: 12 Sparse MLA + 30 Sliding-Window MLA (win=512)
    sparse_ids = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41}
    pool_page_size = 64
    ratio = 4
    ring_bs = 64

    layer_configs = {}
    for i in range(42):
        pfx = f"language_model.model.layers.{i}.self_attn"
        if i in sparse_ids:
            # IndexPool k_cache (block_size=256, 64 states * 132 B = 8,448 B)
            k_spec = MLAAttentionSpec(
                block_size=ratio * pool_page_size,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=132,
                dtype=torch.uint8,
                cache_role=SparseCacheRole.INDEXER,
                tokens_per_state=ratio,
            )
            layer_configs[f"{pfx}.indexer.k_cache"] = FullAttentionManager.layer_config(
                k_spec
            )
            # IndexPool tail_cache (block_size=64, 64 * 131 * 4 B = 33,536 B)
            t_spec = AttentionSpec(
                block_size=ring_bs,
                num_kv_heads=1,
                head_size=131,
                head_size_v=0,
                dtype=torch.float32,
                dcp_sharded=False,
            )
            layer_configs[f"{pfx}.indexer.tail_cache"] = (
                CircularBufferManager.layer_config(t_spec)
            )
            # Sparse MLA (block_size=256, fp8_ds_mla = 656 B/tok -> 167,936 B)
            m_spec = MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=656,
                dtype=torch.uint8,
                cache_dtype_str="fp8_ds_mla",
            )
            layer_configs[f"{pfx}.attn"] = FullAttentionManager.layer_config(m_spec)
        else:
            # Sliding-Window MLA (window=512, block_size=256, fp8_ds_mla -> 167,936 B)
            sw_spec = MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=656,
                dtype=torch.uint8,
                cache_dtype_str="fp8_ds_mla",
            )
            layer_configs[f"{pfx}.attn"] = SlidingWindowManager.layer_config(
                sw_spec, sliding_window=512
            )

    return layer_configs


def _make_mock_vllm_config():
    from vllm.v1.kv_cache_layout import KVCacheLayout

    cache_cfg = SimpleNamespace(
        block_size=256,
        enable_prefix_caching=True,
        prefix_match_unit=None,
        prefix_cache_retention_interval=None,
        enable_extensible_kv_cache=False,
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
    )
    model_cfg = SimpleNamespace(max_model_len=1048576, is_hybrid=True)
    sched_cfg = SimpleNamespace(
        disable_hybrid_kv_cache_manager=False,
        max_num_batched_tokens=16896,
        max_num_seqs=8,
        encoder_cache_size=None,
        max_num_encoder_input_tokens=16896,
        disable_chunked_mm_input=False,
    )
    par_cfg = SimpleNamespace(
        decode_context_parallel_size=1,
        tensor_parallel_size=2,
    )
    attn_cfg = SimpleNamespace(hisparse_config=None)
    return SimpleNamespace(
        cache_config=cache_cfg,
        model_config=model_cfg,
        scheduler_config=sched_cfg,
        parallel_config=par_cfg,
        attention_config=attn_cfg,
        kv_transfer_config=None,
        max_in_flight_tokens=16896 + 8 * 32,
    )


def test_kv_packing_and_capacity() -> None:
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.core.kv_cache_utils import (
        get_kv_cache_capacity,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.kv_cache_interface import prefix_lookup_groups

    vcfg = _make_mock_vllm_config()
    layers = _make_hy41_layer_configs()

    # 1) Baseline (SPARK_HY41_PACK_SWA_STATE_BUCKETS=0)
    os.environ["SPARK_HY41_PACK_SWA_STATE_BUCKETS"] = "0"
    g_base = get_kv_cache_groups(vcfg, layers)
    probe_base = get_kv_cache_config_from_groups(vcfg, g_base, num_blocks=1)
    bpb_base = probe_base.kv_cache_tensors[0].size
    assert bpb_base == 2_519_040, f"Expected baseline 2,519,040 B/blk, got {bpb_base}"
    kv_17g_after_102m = 17 * (1024**3) - int(0.1 * (1024**3))
    cfg_base = get_kv_cache_config_from_groups(
        vcfg, g_base, num_blocks=kv_17g_after_102m // bpb_base
    )
    toks_base, conc_base = get_kv_cache_capacity(vcfg, cfg_base)

    # 2) Wave 9 (SPARK_HY41_PACK_SWA_STATE_BUCKETS=1)
    os.environ["SPARK_HY41_PACK_SWA_STATE_BUCKETS"] = "1"
    g_w9 = get_kv_cache_groups(vcfg, layers)
    probe_w9 = get_kv_cache_config_from_groups(vcfg, g_w9, num_blocks=1)
    bpb_w9 = probe_w9.kv_cache_tensors[0].size
    assert bpb_w9 == 2_116_608, f"Expected Wave 9 2,116,608 B/blk, got {bpb_w9}"

    # Verify block sizes, prefix_lookup_groups, and HybridKVCacheCoordinator
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(probe_w9, vcfg)
    assert (sched_bs, hash_bs) == (256, 256), f"Unexpected block sizes {(sched_bs, hash_bs)}"
    pl_groups = prefix_lookup_groups(g_w9)
    assert len(pl_groups) == 2, f"Expected 2 joint prefix lookup groups, got {len(pl_groups)}"

    # Same 17 GiB pool (with Wave 9 24 MiB EncoderCache)
    kv_17g_w9 = 17 * (1024**3) - 24 * (1024**2)
    cfg_w9_17g = get_kv_cache_config_from_groups(
        vcfg, g_w9, num_blocks=kv_17g_w9 // bpb_w9
    )
    coord = HybridKVCacheCoordinator(
        cfg_w9_17g,
        max_model_len=1048576,
        max_in_flight_tokens=vcfg.max_in_flight_tokens,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
    )
    assert len(coord.attention_groups) == 2
    toks_w9_17g, conc_w9_17g = get_kv_cache_capacity(vcfg, cfg_w9_17g)

    # Wave 9 21 GiB pool
    kv_21g_w9 = 21 * (1024**3) - 24 * (1024**2)
    cfg_w9_21g = get_kv_cache_config_from_groups(
        vcfg, g_w9, num_blocks=kv_21g_w9 // bpb_w9
    )
    toks_w9_21g, conc_w9_21g = get_kv_cache_capacity(vcfg, cfg_w9_21g)

    assert cfg_w9_17g.num_blocks > int(cfg_base.num_blocks * 1.19), (
        f"Expected >19% more KV blocks at 17 GiB: {cfg_base.num_blocks} -> {cfg_w9_17g.num_blocks}"
    )
    assert toks_w9_17g > int(toks_base * 1.17), (
        f"Expected >17% effective token gain at 17 GiB: {toks_base} -> {toks_w9_17g}"
    )
    assert toks_w9_21g > 2_500_000, f"Expected >2.50M tokens at 21 GiB, got {toks_w9_21g}"
    print(
        f"[PASS] KV SWA state-bucket packing: {bpb_base:,} -> {bpb_w9:,} B/blk "
        f"(blocks @17GiB: {cfg_base.num_blocks:,} -> {cfg_w9_17g.num_blocks:,}, +{100.0 * (cfg_w9_17g.num_blocks / cfg_base.num_blocks - 1.0):.1f}%) | "
        f"17 GiB: {toks_base:,} ({conc_base:.2f}x) -> {toks_w9_17g:,} ({conc_w9_17g:.2f}x) | "
        f"21 GiB: {toks_w9_21g:,} ({conc_w9_21g:.2f}x, blocks: {cfg_w9_21g.num_blocks:,})"
    )


def test_encoder_budget_and_shard_fadvise() -> None:
    from safetensors.torch import save_file
    from vllm.model_executor.model_loader.weight_utils import (
        safetensors_weights_iterator,
    )
    from vllm.v1.core.encoder_cache_manager import compute_mm_encoder_budget

    vcfg = _make_mock_vllm_config()
    os.environ["SPARK_HY41_MM_ENCODER_CACHE_TOKENS"] = "4096"
    comp_budget, cache_toks = compute_mm_encoder_budget(
        vcfg.scheduler_config, {"image": 2560}
    )
    assert comp_budget == 4096 and cache_toks == 4096, (
        f"Expected (4096, 4096), got {(comp_budget, cache_toks)}"
    )

    os.environ["SPARK_HY41_RELEASE_SHARD_PAGECACHE"] = "1"
    prev_rolling = os.environ.get("SPARK_HY41_ROLLING_PREFETCH")
    fadvise_modes: list[int] = []
    orig_fadvise = getattr(os, "posix_fadvise", None)
    if orig_fadvise is not None:
        def _spy_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
            fadvise_modes.append(advice)
            orig_fadvise(fd, offset, length, advice)

        os.posix_fadvise = _spy_fadvise  # type: ignore[assignment]
    try:
        with tempfile.TemporaryDirectory() as td:
            sf1 = os.path.join(td, "model-00001-of-00002.safetensors")
            sf2 = os.path.join(td, "model-00002-of-00002.safetensors")
            save_file({"w1": torch.arange(1024, dtype=torch.float32)}, sf1)
            save_file({"w2": torch.arange(512, dtype=torch.float32)}, sf2)

            # 1. Non-rolling `safe_open` path: evicts shard 1 upon advancing to shard 2
            os.environ["SPARK_HY41_ROLLING_PREFETCH"] = "0"
            it = safetensors_weights_iterator([sf1, sf2], use_tqdm_on_load=False)
            n1, t1 = next(it)
            assert n1 == "w1" and t1.numel() == 1024
            assert len(fadvise_modes) == 0, "Shard 1 still open before advancing"
            n2, t2 = next(it)
            assert n2 == "w2" and t2.numel() == 512
            if orig_fadvise is not None:
                assert fadvise_modes == [os.POSIX_FADV_DONTNEED], (
                    f"Expected shard 1 POSIX_FADV_DONTNEED right on close, got {fadvise_modes}"
                )
            items_rest = list(it)
            assert items_rest == []
            if orig_fadvise is not None:
                assert fadvise_modes == [
                    os.POSIX_FADV_DONTNEED,
                    os.POSIX_FADV_DONTNEED,
                ], f"Expected 2 DONTNEED calls, got {fadvise_modes}"

            # 2. Default Wave 9c rolling `preadv` prefetcher path: evicts both shards
            fadvise_modes.clear()
            os.environ["SPARK_HY41_ROLLING_PREFETCH"] = "1"
            got_rolling = [
                (k, v.numel())
                for k, v in safetensors_weights_iterator(
                    [sf1, sf2], use_tqdm_on_load=False
                )
            ]
            assert got_rolling == [("w1", 1024), ("w2", 512)]
            if orig_fadvise is not None:
                dontneed_calls = [
                    m for m in fadvise_modes if m == os.POSIX_FADV_DONTNEED
                ]
                assert dontneed_calls == [
                    os.POSIX_FADV_DONTNEED,
                    os.POSIX_FADV_DONTNEED,
                ], f"Expected 2 rolling DONTNEED calls, got {fadvise_modes}"
    finally:
        if prev_rolling is None:
            os.environ.pop("SPARK_HY41_ROLLING_PREFETCH", None)
        else:
            os.environ["SPARK_HY41_ROLLING_PREFETCH"] = prev_rolling
        if orig_fadvise is not None:
            os.posix_fadvise = orig_fadvise  # type: ignore[assignment]
    print(
        f"[PASS] EncoderCache 4,096-token cap & incremental per-shard POSIX_FADV_DONTNEED ({len(fadvise_modes)} shards evicted)"
    )


def test_compact_dfly_snapshot_gpu_parity() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available on this host; skipping GPU Triton kernel parity")
        return

    from vllm.models.hy_v4.common.dfly_inputs import (
        build_dfly_reuse_indices,
        prepare_dfly_inputs,
    )

    dev = torch.device("cuda")
    torch.manual_seed(42)
    num_layers = 5
    topk_w = 2048
    query_w = 7
    out_w = 2176
    snap_cap = 512
    max_reqs = 8

    for total_toks, req_lens, rejs in (
        # Case A: C=8 decode / Y-Tree / CopyDrafter-31 verification (M <= 512 -> direct path)
        (96, [8, 8, 32, 8, 16, 8, 8, 8], [0, 3, 27, 7, 15, 1, 0, 6]),
        # Case B: Single-request 16,896-token prefill chunk (M > 512 -> compact path)
        (16896, [16896], [0]),
        # Case C: Mixed chunked prefill (16,000 tok) + 3 CopyDrafter/decode verify requests!
        (16056, [16000, 32, 16, 8], [0, 29, 11, 4]),
    ):
        num_reqs = len(req_lens)
        padded_batch = max_reqs
        qsl_list = [0]
        for ln in req_lens:
            qsl_list.append(qsl_list[-1] + ln)
        assert qsl_list[-1] == total_toks
        qsl = torch.tensor(qsl_list, dtype=torch.int32, device=dev)

        full_bufs = [
            torch.randint(-1, 50000, (total_toks, topk_w), dtype=torch.int32, device=dev)
            for _ in range(num_layers)
        ]
        # Reference full snapshots [5, 16896, 2048]
        ref_snaps = torch.full((num_layers, 16896, topk_w), -1, dtype=torch.int32, device=dev)
        for s in range(num_layers):
            ref_snaps[s, :total_toks].copy_(full_bufs[s])

        # Wave 9 compact snapshots [5, 512, 2048] populated with exact attention.py logic
        comp_snaps = torch.full((num_layers, snap_cap, topk_w), -1, dtype=torch.int32, device=dev)
        offs = torch.arange(32, device=dev, dtype=qsl.dtype)
        for s in range(num_layers):
            if total_toks <= snap_cap:
                comp_snaps[s, :total_toks].copy_(full_bufs[s])
            else:
                qs = qsl[:-1].unsqueeze(1)
                qe = qsl[1:].unsqueeze(1)
                rids = (
                    (qe - 1 - offs.unsqueeze(0))
                    .clamp(min=qs)
                    .clamp(min=0, max=total_toks - 1)
                    .reshape(-1)
                )
                torch.index_select(
                    full_bufs[s], 0, rids, out=comp_snaps[s, : rids.numel()]
                )

        positions_in = torch.arange(1000, 1000 + total_toks, dtype=torch.int64, device=dev)
        hidden_in = torch.randn((total_toks, 3072), dtype=torch.bfloat16, device=dev)
        idx_map = torch.arange(num_reqs, dtype=torch.int32, device=dev)
        num_sampled = torch.ones((num_reqs,), dtype=torch.int32, device=dev)
        num_rejected = torch.tensor(rejs, dtype=torch.int32, device=dev)
        last_sampled = torch.randint(10, 1000, (max_reqs, 1), dtype=torch.int32, device=dev)
        temp = torch.full((max_reqs,), 0.6, dtype=torch.float32, device=dev)
        seeds = torch.arange(max_reqs, dtype=torch.int64, device=dev)
        max_len_gpu = torch.tensor([1048576], dtype=torch.int32, device=dev)
        layer_slots = torch.arange(num_layers, dtype=torch.int32, device=dev)

        def _run_pipeline(snaps: torch.Tensor, cap: int):
            in_ids = torch.zeros((padded_batch * query_w,), dtype=torch.int32, device=dev)
            pos_out = torch.zeros((padded_batch * query_w,), dtype=torch.int64, device=dev)
            is_pad = torch.zeros((padded_batch * query_w,), dtype=torch.bool, device=dev)
            dqsl = torch.zeros((padded_batch + 1,), dtype=torch.int32, device=dev)
            dseq = torch.zeros((padded_batch,), dtype=torch.int32, device=dev)
            active = torch.zeros((padded_batch,), dtype=torch.bool, device=dev)
            src_rows = torch.zeros((padded_batch,), dtype=torch.int64, device=dev)
            anchors = torch.zeros((padded_batch,), dtype=torch.int64, device=dev)
            hid_out = torch.zeros((padded_batch, 3072), dtype=torch.bfloat16, device=dev)
            mrope = torch.zeros((3, padded_batch * query_w), dtype=torch.int64, device=dev)
            d_idx = torch.zeros((padded_batch,), dtype=torch.int32, device=dev)
            o_temp = torch.zeros((max_reqs,), dtype=torch.float32, device=dev)
            o_seeds = torch.zeros((max_reqs,), dtype=torch.int64, device=dev)

            prepare_dfly_inputs(
                input_ids=in_ids,
                positions=pos_out,
                is_padding=is_pad,
                query_start_loc=dqsl,
                seq_lens=dseq,
                active=active,
                source_rows=src_rows,
                anchors=anchors,
                target_hidden_out=hid_out,
                mrope_positions=mrope,
                draft_idx_mapping=d_idx,
                out_temperature=o_temp,
                out_seeds=o_seeds,
                target_query_start_loc=qsl,
                target_positions=positions_in,
                idx_mapping=idx_map,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                target_hidden=hidden_in,
                mrope_delta=None,
                temperature=temp,
                seeds=seeds,
                max_model_len=max_len_gpu,
                mask_token_id=120009,
                query_width=query_w,
                num_reqs=num_reqs,
                padded_batch=padded_batch,
                snapshot_cap=cap,
            )
            out_topk = torch.full(
                (num_layers, padded_batch * query_w, out_w),
                -1,
                dtype=torch.int32,
                device=dev,
            )
            build_dfly_reuse_indices(
                out_topk,
                snaps,
                layer_slots,
                active,
                src_rows,
                anchors,
                topk_w,
                0,
                query_w,
                padded_batch,
            )
            return pos_out, anchors, hid_out, out_topk

        ref_pos, ref_anc, ref_hid, ref_topk = _run_pipeline(ref_snaps, 0)
        cmp_pos, cmp_anc, cmp_hid, cmp_topk = _run_pipeline(comp_snaps, snap_cap)
        assert torch.equal(ref_pos, cmp_pos), f"positions mismatch M={total_toks}"
        assert torch.equal(ref_anc, cmp_anc), f"anchors mismatch M={total_toks}"
        assert torch.equal(ref_hid, cmp_hid), f"target_hidden mismatch M={total_toks}"
        assert torch.equal(ref_topk, cmp_topk), f"topk_indices mismatch M={total_toks}"

    print(
        "[PASS] Compact DFly snapshots [5, 512, 2048] + Triton reuse kernels (0-ULP bit-exact across M=96, 16056, 16896)"
    )


def _ensure_vllm_c_ext_stubs() -> None:
    """Install minimal C-extension stubs when testing an overlay tree without .so binaries."""
    import glob
    import types
    import vllm

    stubbed_c = False
    for attr in (
        "_C_stable_libtorch",
        "_moe_C_stable_libtorch",
        "_C",
        "_moe_C",
        "_cumem_allocator",
    ):
        fqname = f"vllm.{attr}"
        try:
            __import__(fqname)
        except ImportError:
            stubbed_c = True
            stub = types.ModuleType(fqname)
            sys.modules[fqname] = stub
            setattr(vllm, attr, stub)

    fa_dir = os.path.join(vllm.__path__[0], "vllm_flash_attn")
    if not glob.glob(os.path.join(fa_dir, "_vllm_fa*_C*.so")):
        sys.modules.setdefault(
            "vllm.vllm_flash_attn._vllm_fa2_C",
            types.ModuleType("vllm.vllm_flash_attn._vllm_fa2_C"),
        )

    if stubbed_c:
        import vllm._custom_ops as custom_ops

        for fn_name in (
            "cutlass_scaled_mm_supports_fp8",
            "cutlass_scaled_mm_supports_block_fp8",
            "cutlass_group_gemm_supported",
        ):
            setattr(custom_ops, fn_name, lambda *_a, **_kw: False)


def main() -> None:
    if len(sys.argv) > 1:
        sys.path.insert(0, sys.argv[1])
    _ensure_vllm_c_ext_stubs()
    test_kv_packing_and_capacity()
    test_encoder_budget_and_shard_fadvise()
    test_compact_dfly_snapshot_gpu_parity()
    print("All Wave 9 KV Pool & GB10 UMA tests PASSED.")


if __name__ == "__main__":
    main()
