# Wave 18 Phase 1 — `100% 0-ULP` Zero-Unpack & Full-Overlap Prefill Overhaul

- **Base Commit**: `origin/wave16` (`b2954cb`, post-Wave 16.1 locked-clock silicon calibration)
- **Target Hardware**: `2x NVIDIA DGX Spark (GB10, SM121a / ARM64, 48 SMs, 24 MiB L2, 128 GB LPDDR5X @ 245 GB/s, dual-rail 200GbE ConnectX-7 RoCEv2)`, `TP=2`, `ENABLE_EXPERT_PARALLEL=0`
- **Hard Gates**: Strict `0-ULP` mathematical parity across all active Phase 1 paths, `STACK = 0, LOCAL = 0` (`--max-spills 0`) on all AOT CUDA kernels, zero conflict with parallel Wave 17 speculative-decoding work (`ytree_hy41.py` / drafter hooks untouched).

---

## 1. Zero-Decompression / Zero-Unpack `0-ULP` Pillars (`Z1`, `Z2b`, `W18-P3`)

1. **`Z1` — Zero-Unpack Strided `pack_full[:, :1536]` MoE Input (`SPARK_HY41_MOE_ZERO_UNPACK=1`)**:
   - `moe_prefill_w4a4_hy41` and `moe_prefill_w4a8_hy41` natively accept `16B`-row-aligned strided BF16 inputs (`x.stride(1) == 1 && (x.stride(0) & 7) == 0`).
   - Since `pack_full` (`[M, 1600]` BF16) already has `stride(0) == 1600` (`3,200 B/row = 200 * 16 B`), `unpack_moe_sp_route_hy41` (`32` rows/CTA, `256` threads) unpacks only the `128 B/row` routing metadata (`pack_full[:, 1536:1600]` -> `topk_w_full`, `topk_id_full`) and hands `pack_full[:, :1536]` directly to `run_routed_experts_window_hy41`.
   - Cuts per-layer MoE unpack DRAM traffic by `25x` (`100.8 MB -> 4.1 MB/layer` @ `16K`, `-31.7 GB` @ `128K`, `-50.4 MiB/rank` peak buffer) with strict `0-ULP` bit-identity.

2. **`Z2b` — Single-Pass Register `fp8_ds_mla -> per_token_fp8` SWA Prefix (`SPARK_HY41_SWA_PREFIX_DIRECT_FP8=1`)**:
   - `unpack_quant_swa_prefix_fp8_ds_mla_hy41` (`__launch_bounds__(64, 8)`) loads `656 B` `fp8_ds_mla` prefix records, rounds `fp8 * scale_128` to BF16 in registers (`dequant_fp8x8_bf16_round_f32_hy41`), reduces `amax` across two warps in shared memory, and directly emits `[p_rows, 512]` `float8_e4m3fn` + `[p_rows, 1]` `float32` scale + `[p_rows, 64]` BF16 `k_pe`.
   - Eliminates `210` intermediate `[p_rows, 512]` BF16 `p_kv_c` DRAM writes/reads and `210` kernel launches on `128K` chunked prefill while matching `unpack_swa_prefix_fp8_ds_mla_bf16 + per_token_fp8_quant_bf16` byte-for-byte (`0-ULP`, including `1e-12f` zero-row clamp).

3. **`W18-P3` — Intermediate-Chunk Dead Collective Elimination & Quarter-Split Zero-`cat` (`SPARK_HY41_SP_SKIP_INTERMEDIATE_GATHER=1`)**:
   - On intermediate prefill chunks (`logits_indices.numel() == 0` with `prompt_logprobs` OFF, `not is_pooling_model`, and `not dummy_run`), zero target logits are sampled; skipping the `12`-layer `topk_snapshot` AllGathers and Layer-41 `sp_final_gather_bf16` removes `13` blocking RoCE collectives per intermediate chunk (`-91` blocking collectives @ `128K`, `-39` @ `64K`, `-13` @ `32K`).
   - Because `GPUModelRunner` still invokes an inactive (`active = False`) `DFly` `speculator.propose()` step on intermediate chunks, `_sanitize_skipped_topk_snapshot_sp` locally clears active snapshot rows (`256 KiB` for `C=1`) to `-1` and `sp_final_gather_bf16` locally zeroes row `0` + the `64` tail rows per request (`390 KiB` for `C=1`), preventing stale prior-request `block_table` OOB reads and heap `NaN`/`Inf` rank divergence at `0` RoCE wire cost.
   - Eliminates Rank-1 `q12_quant` / `q12_weights` `torch.cat` (`36.7 MB`/layer), `topk_q12` copyback (`33.6 MB`/layer), and redundant `-1` fills on peer-overwritten halves of `my_topk_padded`.

---

## 2. Full Communication-Compute Overlap Pillars (`O1`, `O2`, `O3-AG/RS`, `O4`)

1. **Async P2P Swap Engine (`sp_p2p_swap_async_begin_bf16` / `sp_p2p_swap_async_finish_bf16`, `SPARK_HY41_ASYNC_SP_P2P=1`)**:
   - Dispatches `> 4 MiB` symmetric TP=2 swaps onto `0-SM DirectMesh` (`p2p_exchange_many_async`) with zero extra buffer allocation, and `<= 4 MiB` swaps onto `oneshot_ag`, with strict `try/finally(..., discard=True)` exception safety.

2. **`O1` + `O2` + `O4` — `12`-Layer Sparse MLA Full Async Overlap (`SPARK_HY41_SPARSE_OVERLAP=1`)**:
   - **`O4`**: Moves `indexer.query_projection`, `indexer.head_weight_projection`, and `quantize_query` inside the `kv_pack` async AllGather window (`+0.53 ms/layer` overlap budget).
   - **`O1`**: Overlaps Quarter-Split Swap 1 (`tx_idx_q`) behind local `Q0` (Rank 0) / local `Q2` (Rank 1) DeepGEMM `IndexPool` scoring, and overlaps Quarter-Split Swap 2 (`topk_for_peer`) behind `W_UK/W_UV` hoisting + `192`-row wave-aligned (`48 SMs x 3 x BM=64`) early `[mla_uk_cat -> sink_mla_extend_logical -> mla_uv]` on already-ready un-swapped local rows when `hoisted_w_uk is None` (`-192` blocking swaps @ `128K`, strict `0-ULP` even under opt-in `MLA_BMM_W8A16_MAX_M > 0`).
   - **`O2`**: Overlaps `600`-row Balance Swap 1 (`tx_ext`) behind the remaining un-swapped local rows' `32h` extend, and Balance Swap 2 (`rx_attn`) behind per-row `fused_sigmoid_gate_mul_fp8_quant_bf16` on all non-swapped rows (`-24` blocking swaps on `4K..16K` and chunk 0).

3. **`O3-AG` + `O3-RS` — `41`-Layer MoE Zero-Byte Slab Triple & Dual-Window Overlap (`SPARK_HY41_MOE_AG_OVERLAP_GUP=1`)**:
   - `compact_hy41_prefill_weights` packs `[down (1536) ; own_gup (1536) ; peer_gup (1536)]` contiguously in the 256-MiB zero-hole slab (`0 B` extra memory), exposing both `moe_layer._hy41_down_gup_w_col` (`[:3072].t()`) and `sh._hy41_sp_both_gup_w_col` (`[1536:].t()`).
   - **`O3-AG`**: Runs `down + router + pack` first to launch `sp_allgather_async_begin_bf16(pack_half)` `~0.51 ms` earlier, hiding merged `[own_gup ; peer_gup]` (`N=3072`) + `2x SwiGLU+FP8` (`~1.17 ms`) behind the `26.3 MB` (`~1.20 ms`) RoCE wire.
   - **`O3-RS`**: Moves `act1 @ W_down1` (`residual=shared_half`) inside the `rs_state` window before `sp_reducescatter_plain_finish_bf16`, doubling ReduceScatter compute hiding (`0.26 -> 0.52 ms/layer`).

---

## 3. Preserved Wave 18 Phase 2 Backlog (Kept Intact)

- **`W18-P1` / `Z2a`**: `42`-layer `mrope_norm -> 656 B fp8_ds_mla` direct register quantization, zero-math paged scatter, and causal-asymmetric SWA KV exchange (`-41%` KV wire, `0-ULP`).
- **`W18-P4` / `O5` / `Z4`**: `4`-layer `FlashEngram` (`L1, 11, 21, 31`) cross-layer aux-stream DRAM gather + `0-SM DirectMesh` prefetch behind `L0, 10, 20, 30` MLP + 2-pointer zero-`cat` FP8 quant (`0-ULP`).
- **`Z3`**: `41`-layer `LatentUpProjection` direct FP8 load + in-register `rn_bf16(fp8 * ws)` Tensor-Core W8A16 residual kernel (`-7.74 GB` & `-328` dequant launches @ `128K`).
- **`Z5`**: `PROFILE=reference` `moe_w4a8` per-warp in-register `NVFP4 * rel -> E4M3` unpack eliminating `4.5 KiB` `smB_fp8` SMEM round-trip & inner-loop `__syncthreads()` (`0-ULP` vs `W4A8`).
- **`W18-Track B`**: Opt-in `SPARK_HY41_MOE_W2_BUF_FP8=0` (`buf1536` FP8 compression, `-264 GB` @ `128K`, gated by Tier-3 TF Bounded KLD).

---

## 4. Two-Pass Adversarial Bug-Hunt Audit Log (`Pass 1` & `Pass 2`)

1. **`P1-1` (CRITICAL — `W18-P3` vs Unconditional `DFly` `speculator.propose()`)**: Added `is_pooling_model` guard in `arm_sp_final_gather_plan`, local `-1` active-row sanitization (`_sanitize_skipped_topk_snapshot_sp`, `256 KiB` for `C=1`) across short/long Sparse `topk_snapshot` skips, and local `0.0` zeroing of row `0` + `64` tail rows/req (`390 KiB` for `C=1`) in `sp_final_gather_bf16` (`0` RoCE wire, `0` stale `block_table` OOB, `0` heap `NaN`/`Inf`).
2. **`P1-2` (MEDIUM — `192`-Row Exact-Wave Alignment & `MLA_BMM_W8A16_MAX_M > 0` `0-ULP` Guard)**: Snapped `O1` Swap-2 early extend span to `192`-row multiples (`3,456 = 18 x 192` on Rank 0 and `4,032 = 21 x 192` on Rank 1 at `16K`) and gated `O1`/`O2` extend subrange splitting on `hoisted_w_uk is None` so opt-in cuBLAS BMM mode preserves identical full-range `[0, my_valid_rows)` tile dispatch (`0-ULP`).
3. **`P1-3` (MEDIUM — TP=2 Rank-Symmetry & MoE Op/Alignment Guards)**: Checked rank-global `req_id_per_token.shape[0] >= full_num_tokens` in `can_sparse_sp_full_heads` & `use_logical_extend`, gated `unpack_moe_sp_route_hy41` capability on `_ENABLE_MOE_ZERO_UNPACK` + `down._hy41_w_col.shape[1] == 1536`, and added `.clone()` `16B` alignment normalization on fallback `pack_full`.
4. **`P1-4` (LOW — CUDA Host 0-D & `gridDim.y` Bounds)**: Enforced `query_start_loc.dim() == 1` and `prefix_cap <= 65535` in `unpack_quant_swa_prefix_fp8_ds_mla_hy41` and `pack_in_bf16.dim() == 2` before `size(0)` + 1D grid limit in `unpack_moe_sp_route_hy41`.
5. **`P2-1` (MEDIUM — Unified `_valid_swa_prefix_inputs` Validation)**: Unified `num_reqs <= 65535`, `block_table` (`int32`, 2D, `stride(1) == 1`), and `flat_kv_row_view` `16B` `[rows, 656]` checks across `can_swa_sink_mha_prefill`, `try_swa_sink_mha_prefill_bf16`, `can_swa_sp_full_heads`, `can_sparse_sp_full_heads`, and `run_sparse_sp_full_heads_bf16`.
6. **`P2-2` (MEDIUM — Strided `w_col` Packing in `_run_rowwise_w8a8_gemm_bf16`)**: Moved `w_col.stride(1) != k_dim` scratch packing into `_run_rowwise_w8a8_gemm_bf16` so direct callers (`run_swa_sp_full_heads_bf16` fallback `o_proj`, prefix projection, and MoE SP projections) safely pack strided slab views before `cutlass_scaled_mm`.
7. **`P2-3` (LOW-MEDIUM — Dynamic `n_own_gup` Slicing & Triple-Slab `float32`/16-Align Guard)**: Replaced hardcoded `:1536` / `1536:` slices on `both_gup_out` with dynamic `n_own_gup` + shape/16-alignment validation and added `(peer_gup_col.shape[1] & 15) == 0` + `peer_gup_ws.dtype == torch.float32` checks in `compact_hy41_prefill_weights`.
8. **`P2-4` (LOW — Finite BF16 `k_pe` Test Init)**: Initialized `kv_rows[:, 528:656]` with finite `torch.randn_like` BF16 values in `tools/test_sm121_kernels.py`.
9. **`P3-1` (CRITICAL — Real vLLM V1 Intermediate-Chunk Detection for `W18-P3`)**: In upstream vLLM V1 `GPUModelRunner`, generative models always populate `input_batch.logits_indices` (`numel >= num_reqs >= 1`) and suppress intermediate-chunk outputs inside `_get_num_sampled_and_rejected_kernel` (`seq_len < prefill_len`), making the original `logits_indices.numel() == 0` check dead code in production. Fixed `arm_sp_final_gather_plan` to detect pure intermediate chunks on CPU (`0` GPU syncs) via `num_draft_tokens == 0`, `not has_structured_output_reqs`, `all(is_prefilling_np[:num_reqs])`, and `all(num_computed_prefill_tokens_np[:num_reqs] + num_scheduled_tokens[:num_reqs] < prefill_len_np[:num_reqs])` (guarded against `sampler.compute_nans`, `trace_replay_state`, and `return_sampling_mask`), and zero `logits_indices` alongside row `0` + `64` tail rows in `sp_final_gather_bf16`.
10. **`P3-2` (CRITICAL — `prompt_logprobs_worker` Typo, `np.ndarray` Truthiness Crash, and `prompt_logprob_token_ids`)**: Fixed `apply_hy41_hooks.py` to pass `self.prompt_logprobs_worker` (plural), updated `HYV4FlashModelState.add_request` to track `sp.prompt_logprob_token_ids`, and safely checked NumPy arrays (`uses_prompt_logprobs`, `num_prompt_logprobs`) and dicts (`in_progress_prompt_logprobs`, `token_id_scores`) in `arm_sp_final_gather_plan`.
11. **`P3-3` (HIGH — Runner-Level `is_pooling_model`, `aux_output_connector`, and `pcp_manager` Fail-Closed Guards)**: Wired `self.is_pooling_model`, `self.aux_output_connector is not None`, `self.pcp_manager is not None`, and `self.sampler` from `GPUModelRunner` into `arm_sp_final_gather_plan`.
12. **`P3-4` (MEDIUM — Rank-Symmetric `_ensure_hoisted(m_half)`, `w4a16` Z1 Gating, Active Zero-Row Test, & Hardening)**: Passed rank-symmetric `m_half` to `hoist_mla_uk_uv_dequant_bf16` (preventing odd-token `2*MAX_M+1` rank divergence under opt-in `MLA_BMM_W8A16_MAX_M > 0`), gated `Z1` strided zero-unpack on `prefill_direct_moe_enabled()` when legacy unpack exists (avoiding `+52.4 MiB` peak UMA in `w4a16`), fixed dead zero-row tests in `test_sm121_kernels.py` & `test_wave18.py`, guarded `(rows > 0, cols == 0)` + retained `tx` lifetime in `sp_p2p_swap_async_begin_bf16`, fixed `o_proj._hy41_sp_o_peer_ws_row` typo, strengthened `_run_rowwise_w8a8_gemm_bf16` / CUDA `TORCH_CHECK` stride bounds, and aligned `test_wave16.py` for zero-conflict `wave17` merge.
