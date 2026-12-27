# 2026-12-27 — Wave 15 Silicon-Grounded Prefill Overhaul & Multi-Pass Code Bug Hunt (`wave15`)

## Summary

Derived from Wave 14's locked-clock (`1,989 MHz` GPU / `3,000 MHz` CPU) silicon measurements on `origin/wave14` (`45f0d88`), Wave 15 targets the four remaining hardware-level prefill bottlenecks across `4K..128K` while preserving strict `0-ULP` / `KL = 0.000000` losslessness (`max_rep_chunk_diff == 0.0`), zero extra weight memory (`0 B`), and zero register spills (`STACK = 0, LOCAL = 0` on `sm_121a`):

1. **Pillar 1 — `1D` Tile-Major (`bt = bid / 12, bx = bid % 12`) `BN=128` `W4A4`/`W4A8` MoE Grid + Warp-Coalesced Tail-Pad Clear + Streaming `buf1536` Gather (`csrc/hy41_sm121_ops.cu`)**:
   - Eliminates Wave 14 commit `d097fa7`'s `dim3(max_tiles, 12u)` N-major L2 thrash (`11x` redundant global activation re-reads = `+163.2 GB` / `~666 ms` wasted at `16K` in `PROFILE=fast` and `+298.9 GB` / `~1,220 ms` in `PROFILE=reference`), restoring full **`12x` L2 activation reuse** (`4` simultaneous M-tiles across `48` SMs = `< 400 KiB` L2 working set) while keeping `gridDim.y == 1` (`<= 65,535` permanently).
   - Replaces full-buffer `moe_win_clear_pad_hy41_kernel` (`279,040` rows overwritten before scatter) with `moe_win_clear_tail_pad_hy41_kernel<<<256u, 64>>>` (`1` warp/expert clearing only `< 64` tail padding slots, **`-94.1%` pad writes**).
   - Upgrades `W2` `buf1536` stores (`857 MB/layer`) to `st.global.cs.u32` and `moe_gather_sum16_k1536_bf16_hy41_kernel` loads (`807 MB/layer`) to `ld.global.cs.v4.u32` with 2-way memory-level parallelism in strict `k = 0..15` sequential FP32 sum order (`0-ULP`), preventing `857 MB` of single-use scratch from polluting GB10's `24 MiB` L2.
2. **Pillar 2 — `12`-Layer Sparse MLA `32h` `50.00% / 50.00%` Causal Extend Balance Swap + `4K` Zero-Overhead `IndexPool` Gate (`overlay/vllm/models/hy_v4_flash/nvidia/sm121_ops.py`)**:
   - Fixes the `4K` steady-state regression (`-2.4%` in Wave 14) and `8K` plateau (`+0.1%`): gates `IndexPool` `Q1 <-> Q3` swaps on `eff_max_seq_len >= 6144` (`SPARK_HY41_SPARSE_SP_IDX_SWAP_MIN_SEQ=6144`, saving `24` P2P collectives at `4K` where `IndexPool` scoring takes `< 0.12 ms/layer`) and adds $O(1)$ integer planner `compute_sparse_extend_balance_swap` (`SPARK_HY41_SPARSE_SP_EXTEND_BALANCE=1`, `k_swap = 600` rows at `4K/8K/16K`, `< 0.03%` even-M skew, `0` GPU-CPU syncs).
   - Exchanges `Rank 0 [0:k_swap)` <-> `Rank 1 [my_valid_rows-k_swap:my_valid_rows)` of `(q_32h, topk_phys)` across DirectMesh (`~0.60 ms/layer` fixed wire) before `mla_uk_cat -> sink_mla_extend_bf16_32h -> mla_uv`, eliminating the `[0..2048)` causal ramp straggler (`1.91x` Rank-1 skew at `4K`, `~80 ms` Rank-0 idle stall across `4K`, `8K`, `16K`, and chunk 0 of `32K..128K`).
3. **Pillar 3 — Non-Draining 2-Half `cp.async` Double-Buffering (`smStagedHalf[2][16][41]`, `0 B` Extra SMEM) & Empty-Subtile Skip in `sink_mla_extend_bf16_32h_kernel` & `16h_kernel` (`csrc/hy41_sm121_ops.cu`)**:
   - Reshapes `smStaged[32][41]` in-place (`static_assert` `98,704 B` `32h` / `80,784 B` `16h`, 16B-aligned struct size unchanged) into `smStagedHalf[2][16][41]` + `smSlotsHalf[2][16]` pipelined with `cp.async.wait_group 1`, eliminating `6.3M` full LPDDR5X bus drains per `16K` pass while skipping dead 8-key `QK^T` (`36` MMAs) and inactive `lo16`/`hi16` dequant + `PV` halves (`ki_start = lo16_active ? 0 : 1`).
4. **Pillar 4 — Async `83`-Layer SP AllGather Overlap (`roce_split_ag_begin/finish_bf16` + 0-SM DirectMesh `sp_allgather_async_begin/finish_bf16`) & Zero-Leak `roce_add_sys_bf16_v4` DirectMesh RS Finish (`csrc/hy41_sm121_ops.cu`, `sm121_ops.py`, `startup_accel.py`, `scripts/tp2.sh`)**:
   - Adds `roce_split_ag_begin_bf16` and `roce_split_ag_finish_bf16` (`<= 4 MiB` OneShot, `0` new `__global__` kernels) + `0-SM` DirectMesh `p2p_exchange_many_async` (`> 4 MiB`) under `SPARK_HY41_ASYNC_SP_ALLGATHER=1`.
   - Overlaps `30` SWA (`kv_pack_half`, `1,152 B/tok`) + `12` Sparse (`pack_half`, `1,408 B/tok`) AllGathers behind `q_b_proj + q_pe RoPE`, overlaps `41` MoE (`pack_half`, `3,200 B/tok`) AllGathers behind `peer_gup_out + own_act + peer_act` (freeing `pack_half` early for **`-24 MiB` live activation RAM** across `routed_exp` at `16K`), and routes DirectMesh RS finish through `128`-bit cache-volatile `ld.global.cv.v4.u32` `roce_add_sys_bf16_v4` while removing `24 MiB/layer` unused pre-allocation in `sp_reducescatter_plain_begin_bf16`.

---

## 1. Root-Cause Diagnosis of Wave 14 Silicon Bottlenecks (`1,989 MHz` Locked)

| Regime | Wave 14 Locked-Clock (`PROFILE=fast`) | Root Cause Identified in `origin/wave14` (`45f0d88`) | Wave 15 Fix & Physical Saving |
| :--- | :--- | :--- | :--- |
| **`16K..128K` MoE L2 Reuse** | `16K`: `4.155 s` (`4,127.6 tok/s`); `128K`: `35.474 s` (`3,734.1 tok/s`) | Commit `d097fa7` swapped MoE launches to `dim3(max_tiles, 12u)` (`bt = blockIdx.x, bx = blockIdx.y`) to avoid `gridDim.y > 65,535`. CUDA dispatches `blockIdx.x` fastest, sweeping all `~4,360` tiles (`209–418 MiB >> 24 MiB` L2) for `bx = 0` before `bx = 1` (`11` redundant DRAM sweeps/pass) + `279,040`-row full pad clear + `857 MB/L` L2-evicting `buf1536`. | **Pillar 1**: `1D` `dim3(max_tiles * 12u)` (`bt = bid / 12, bx = bid % 12`) co-schedules all `12` N-tiles of `bt` across `48` SMs (`-163.2 GB` DRAM @ `16K` `fast`, `-298.9 GB` `ref`) + warp tail-pad clear (`-94.1%` writes) + `.cs` streaming `buf1536`. |
| **`4K` (`-2.4%`) & `8K` (`+0.1%`) Sparse SP** | `4K`: `1.148 s` (`4,257.1 tok/s`, vs Wave 13 `4,360.5 tok/s`); `8K`: `2.117 s` (`4,245.4 tok/s`) | (a) At `4K`, `IndexPool` scoring takes `< 0.12 ms/L` while `2x` `Q1 <-> Q3` swaps cost `~0.65 ms/L`. (b) `sink_mla_extend_bf16_32h` KV gathers scale as $\min(\text{pos}+1, 2048)$, leaving `100%` of the `[0..2048)` ramp deficit (`2.10M` gathers) on Rank 0 (`1.91x` Rank-1 straggler = `~80 ms` Rank-0 idle stall). | **Pillar 2**: Gate `IndexPool` `Q1 <-> Q3` swap on `seq >= 6144` (`-24` collectives @ `4K`) + $O(1)$ `compute_sparse_extend_balance_swap` (`k_swap = 600` rows -> `50.00% / 50.00%` KV gathers, `< 0.03%` skew). |
| **`12L` Sparse `32h` Extend Gather** | `~14 ms/layer` @ `16K` (`4.11 us` gather vs `1.09 us` MMA/chunk) | Single-stage `smStaged[32][41]` drained LPDDR5X (`cp.async.wait_group 0`) across `2` barriers + dequant on every 32-key chunk (`6.3M` drains/pass). | **Pillar 3**: In-place `smStagedHalf[2][16][41]` (`0 B` extra SMEM) + `cp.async.wait_group 1` non-draining double-buffer + dead 8-key `QK^T` & inactive `lo16`/`hi16` dequant/`PV` skip. |
| **`83L` Blocking SP AllGathers** | `~1.44 GB` (`83` layers) serialized on critical path @ `16K` | `30` SWA, `12` Sparse, and `41` MoE SP AllGathers blocked stream execution while independent local `M/2` GEMMs (`q_b_proj`, `peer_gup_out`) waited behind them. | **Pillar 4**: `roce_split_ag_begin/finish_bf16` + 0-SM DirectMesh async AllGather overlapped behind local GEMMs (`-80 ~ -105 ms` @ `16K`, `-24 MiB` live RAM) + `0`-leak `roce_add_sys_bf16_v4` RS finish. |

---

## 2. Projected Locked-Clock (`1,989 MHz`) Prefill Trajectory

- **`PROFILE=fast` (`W4A4` MoE)**:
  - `4K` steady: `1.148 s (4,257 tok/s)` -> **`~0.94 – 0.99 s` (`4,900 – 5,200 tok/s` cal, `+15% ~ +22%`)**
  - `8K` steady: `2.117 s (4,245 tok/s)` -> **`~1.72 – 1.82 s` (`5,000 – 5,320 tok/s` cal, `+18% ~ +25%`)**
  - `16K` steady: `4.155 s (4,128 tok/s)` -> **`~3.28 – 3.45 s` (`5,020 – 5,290 tok/s` cal, `+21% ~ +28%`)**
  - `128K` steady: `35.474 s (3,734 tok/s)` -> **`~28.8 – 30.2 s` (`4,365 – 4,580 tok/s` cal, `-5.3 ~ -6.7 s`)**
- **`PROFILE=reference` (`W4A8` MoE)**:
  - `16K` steady: `4.438 s (3,859 tok/s)` -> **`~3.35 – 3.55 s` (`4,850 – 5,180 tok/s` cal, `+26% ~ +34%`)**
  - `128K` steady: `36.389 s (3,622 tok/s)` -> **`~28.5 – 30.0 s` (`4,395 – 4,630 tok/s` cal, `-6.4 ~ -7.9 s`)**
- **Decode & Quality Invariance**: Zero decode path changes (`M <= 64` untouched; `146.19 tok/s` 12-cell geomean preserved) and `0-ULP` bit-exact mathematical equivalence (`max_rep_chunk_diff = 0.0`, `KL = 0.000000`).

---

## 3. Multi-Pass Adversarial Code Bug Hunt (6 Findings Fixed & Verified)

1. **`Dockerfile:368` Stage-3 AOT Symbol Gate (`roce_split_ag_begin_bf16` & `roce_split_ag_finish_bf16`)**:
   - Added both new `TORCH_LIBRARY(hy41_sm121, ...)` bindings to Stage 3's `assert hasattr(torch.ops.hy41_sm121, op_name)` list (`60` registered ops total, `m.def == m.impl | {"set_stream_l2_persisting_hy41"}`).
2. **TP=2 Rank-Asymmetric 8B Slice Pointer Divergence Deadlock Guard (`sm121_ops.py`)**:
   - A contiguous row-sliced BF16 view at an odd 4-element offset (`(ptr & 15) == 8`) on one rank while 16B-aligned on the peer rank would previously cause Rank 0 to enter OneShot/DirectMesh while Rank 1 fell back to PyNCCL/deferred collective (TP=2 deadlock). Normalized `if int(x.numel()) > 0 and (int(x.data_ptr()) & 15) != 0: x = x.clone()` across all 5 SP collective entry points (`sp_allgather_bf16`, `sp_allgather_async_begin_bf16`, `sp_p2p_swap_bf16`, `sp_reducescatter_rmsnorm_bf16`, `sp_reducescatter_plain_begin_bf16`).
3. **Eliminated Redundant `24 MiB/layer` (`984 MiB` cumulative @ `16K`) Pre-Allocated Buffer in `sp_reducescatter_plain_begin_bf16` (`sm121_ops.py`)**:
   - Dropped unused `out = x_even.new_empty((half_rows, cols))` from `"direct_mesh"` `rs_state` (since `roce_add_sys_bf16_v4` allocates & returns `at::empty_like(own_slice)` via 128-bit `ld.global.cv.v4.u32`), allocating `out` only in the `torch.add` fallback branch.
4. **Explicit `num_reqs == 1` Multi-Request Guard on `k_ext_swap` (`sm121_ops.py`)**:
   - Guarded `compute_sparse_extend_balance_swap` on `_ENABLE_SPARSE_SP_EXTEND_BALANCE and num_reqs == 1 and not need_prefix` so multi-request batches never trigger single-ramp swaps.
5. **`startup_accel.py` Default `SPARK_HY41_PREFILL_WARMUP_CTX=4096` Parity**:
   - Synced `startup_accel.py`'s fallback default (`2560 -> 4096`) with `scripts/tp2.sh` and `.env.local.example` so standalone launches warm `eff_max_seq_len = 2560 + 4096 = 6656 >= 6144` (`IndexPool` Quarter-Split) while clamping cleanly when `max_model_len == 4096`.
6. **Unsigned Modular Bit-Mask Arithmetic in `moe_win_clear_tail_pad_hy41_kernel` (`csrc/hy41_sm121_ops.cu`)**:
   - Replaced signed `(-cnt) & bm_mask` with `static_cast<int32_t>((0u - static_cast<uint32_t>(cnt)) & bm_mask)` for strict C++20 `-Wall -Wextra` compliance, alongside `ki_start = lo16_active ? 0 : 1` in `sink_mla_extend_bf16_{32h,16h}_kernel` to prevent `0.0f * NaN` from uninitialized `smK_nope[0..15]` when `lo16_active == false`.
7. **Pre-Silicon Audit Round 1 Fixes (`SinkMla*Smem` `static_assert`, DirectMesh Exchange Arena Parity Race, Peer-First RS Detach, Exception Unwind Safety & `TORCH_CHECK` Hardening)**:
   - Corrected `SinkMla32hSmem` / `SinkMla16hSmem` `static_assert` sizes from raw payload sums (`98,692` / `80,772`) to true 16B-aligned struct sizes (`98,704` / `80,784` B, preventing hard NVCC compile failure).
   - Fixed DirectMesh exchange-arena RDMA write-over-read race in `patches/sparknet-v0.9.4-multicta.patch` (`DirectMesh._alloc_p2p_block`): replaced independent `_ex_p2p_cursor` with shared strict 2-half `_ex_parity` toggle so `reduce_scatter_into` / `reduce_scatterv_into` (Layer 0 Dense MLP) and `p2p_exchange_many_async` (Layer 1+ Engram / SWA / Sparse / MoE) always alternate disjoint halves (`0 -> 1 -> 0`).
   - Preserved the Peer-First contract in `sp_reducescatter_plain_begin_bf16` / `sp_reducescatter_plain_finish_bf16` so misaligned/non-contiguous `x_even` never detaches `own_slice` from the caller's live buffer (`peer_slice`-only normalization on DirectMesh; `orig_own` sync before finish on OneShot).
   - Eliminated double-finish / double-unlock and secondary OOM / unwinding-collective hazards across all 4 async AG/RS `try ... finally` sites by consuming state before `finish` and adding `discard=True` (no-op on `sync_deferred`, wait-only on DirectMesh).
   - Added `hca_count >= 1`, `slots >= 2`, `grid_x <= 65536`, `half_bytes < 1<<30`, `counters` index bounds, and non-partial-overlap checks in `roce_split_ag_begin/finish_bf16`; added `"memory"` clobber on `moe_pf_ld_global_cs_u4` and `__bfloat16_as_ushort` register packing in `moe_pf_st_global_cs_bf162`; freed `dg_out` early (`-49.5 MiB` @ `16K`) in `run_moe_sp_local_latent_bf16`; clamped `warm_toks` by `max_model_len` in `startup_accel.py`; and expanded GPU/CPU regression tests (`num_active >= 4` multi-chunk `sink_mla_extend_bf16`, boundary MoE counts, multi-epoch `roce_split_ag`).

---

## 4. Rejected Alternatives Audited During Wave 15 Design

- **Full-Chunk `[16414, 1536]` FP32 `atomicAdd` Replacing `buf1536`**: Rejected — `96.2 MiB >> 24 MiB` L2 induces `2,580 MB/layer` dirty L2 eviction + non-associative FP32 atomic RMW (`max_rep_chunk_diff != 0.0`), strictly worse than `1,664 MB/layer` `.cs` streaming (`max_rep_chunk_diff == 0.0`).
- **2-CTA Head-Split in `sink_mla_extend_bf16_32h`**: Rejected — splitting `32` heads into `2 x 16h` CTAs duplicates every `656 B` paged `fp8_ds_mla` gather + FP8->BF16 dequant `2x` on the memory-bound bottleneck (`4.11 us` gather vs `1.09 us` MMA).

---

## 5. Locked-Clock (`1,989 MHz` GPU / `3,000 MHz` CPU) Silicon Verification & Humming Stream-K Fix (`85734dd`)

### Pre-Existing Humming W4A16 Stream-K BF16 `atomicAdd` Corruption Root Cause & Fix (`85734dd`)
- **Diagnosis**: Binary search across `M < 512` prefill and `M <= 64` decode plus standalone `humming_forward` reproducer and `humming 0.1.21.post1` CUDA source inspection (`gmem_writer.cuh`, `barrier.cuh`) revealed that upstream SM121 heuristics enabled `use_stream_k=True`, accumulating K-slices via `red.add.bf16x2` (`BF16` `atomicAdd`) and `barrier_release` without `fence.acq_rel.gpu` prior to `__stcg(&lock[0], 0)`. This caused `±0.5..1.0` elementwise corruption across `2,241..10,903` elements/layer on all 41 MoE layers (`±0.3..1.6` logprob jitter and `-0.35` nat bias on `M < 512` prefill and `M <= 64` decode, flipping `T=0` greedy tokens).
- **Fix (`85734dd`)**: Patched `HummingExpertsBase.init_humming_moe` in `patches/apply_hy41_hooks.py` (`SPARK_HY41_HUMMING_NO_STREAM_K=1` default in `scripts/tp2.sh`) to deepcopy `w13_tuning_config` / `w2_tuning_config` and set `use_stream_k=False`. Standalone microbench confirmed `0.000000` repeat diff across `M = 1..512`, `0.0` diff under CUDA Graph capture/replay, and **`-0.23 ms` faster** across 41 layers at `E=512, M=8` (`C=1` speculative verify).

### Silicon Pre-Gates & Runtime Zero-Spill (`spark-hy41:85734dd`)
- **AOT & Runtime Zero-Spill**: `142/142` build-time kernels (`STACK=0, LOCAL=0`) and `150/150` live runtime kernels (`146` unique functions across `hy41_sm121_ops.so` + TileLang cache) -> **`0 B` spills PASS**.
- **Unit & Regression Gates**: `test_sm121_kernels.py` (`28/28`), `test_wave15.py` (`4/4`), `test_wave14_prefill.py` (`5/5`), `test_wave9_kv_pool.py`, `test_wave9c_startup.py`, `test_dfly21_cpt.py` (`12/12`) -> **ALL PASS**.

### Locked-Clock PrefillBench (`1,989 MHz` GPU / `3,000 MHz` CPU, CPT v3 Sidecar `fb19acd9db6601ec`)

| Context Tier (`pt`) | Wave 14 `fast` Cal Med | Wave 15 `fast` TTFT Med / Cal Med | Gain vs W14 | Wave 15 `ref` TTFT Med / Cal Med |
| :--- | ---: | ---: | ---: | ---: |
| `4K` (`4,126`) | `4,257.1 tok/s` | `1.050 s` / **`4,726.6 tok/s`** | **`+11.0%`** | `1.175 s` / **`4,150.9 tok/s`** |
| `8K` (`8,230`) | `4,245.4 tok/s` | `1.947 s` / **`4,649.3 tok/s`** | **`+9.5%`** | — |
| `16K` (`16,414`) | `4,127.6 tok/s` | `3.759 s` / **`4,581.6 tok/s`** | **`+11.0%`** | `4.113 s` / **`4,174.3 tok/s`** |
| `32K` (`32,806`) | `4,166.1 tok/s` | `7.410 s` / **`4,535.5 tok/s`** | **`+8.9%`** | — |
| `64K` (`65,566`) | `3,982.3 tok/s` | `15.410 s` / **`4,308.6 tok/s`** | **`+8.2%`** | — |
| `128K` (`131,110`) | `3,734.1 tok/s` | `32.051 s` / **`4,124.2 tok/s`** | **`+10.4%`** (`-3.42 s`) | — |

### Locked-Clock DecodeBench (`PROFILE=fast`, `85734dd`, CPT v3 Sidecar)
- **12-Cell (`thinking=false`, `C=1,2,4,8`)**: Geomean **`148.23 tok/s` median (`148.00` mean)** (`+1.4%` vs Wave 14 `146.19 tok/s`):
  - `structured`: `C=1 141.7` / `C=2 247.9` / `C=4 402.1` / `C=8 642.0 tok/s`
  - `code`: `C=1 80.5` / `C=2 121.8` / `C=4 179.6` / `C=8 261.2 tok/s`
  - `prose`: `C=1 38.5` / `C=2 57.2` / `C=4 91.0` / `C=8 134.7 tok/s`
- **Thinking (`thinking=true`, `C=1,4`)**: `structured 88.9 / 144.5`, `code 43.0 / 96.6`, `prose 38.4 / 96.0 tok/s`.

### Quality & Repeatability Gates (`85734dd`)
- **`PROFILE=fast` TF KLD (`19,574` tok vs Wave 0 BF16)**: Bounded KLD **`0.078106 nats`**, TVD `5.55%`, Top-1 agree **`94.10%`** (improved over Wave 14 `0.078183 nats` / `94.06%`).
- **`PROFILE=reference` TF KLD (`19,574` tok vs Wave 0 BF16)**: Bounded KLD **`0.059224 nats <= 0.066` PASS**, TVD `4.61%`, Top-1 agree **`94.97%`**.
- **Tier-3 `167,970`-tok NLL Fidelity (`PROFILE=fast`)**: `overall dNLL = +0.004605 <= +0.035`, `non_finite = 0`; `long_32k` (`26,897` tok) **`0.000000` bit-exact** vs Wave 14 across all 4 position quartiles; `79/80` chunks `0.000000` repeatable (1 chunk `ko_tax_kifrs1115_think` `pt=4181` had `0.000118` discrete upstream `IndexPool` Top-512 tie-break variance starting at `pos=3076`, verified `0.000000` across 5 isolated repeats).
- **`M < 512` & Decode Bit-Exact Repeatability**: Both `PROFILE=fast` (`pt = 1, 2, 37, 64, 511, 512` + `16`-tok spec decode) and `PROFILE=reference` (`pt = 61, 241` + `16`-tok spec decode) verified **`0.000000` max logprob diff** and `text_eq=True`.
- **Tier-2 OpenRouter 80-Rollout `T=0` (`PROFILE=fast`, `C=8`)**: `exact=3/80 (3.8%)`, `mean_prefix_agree=10.7%`, `mean_similarity=33.5%`.
