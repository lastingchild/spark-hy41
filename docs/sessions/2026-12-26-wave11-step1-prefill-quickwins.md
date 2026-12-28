# Wave 11 Step 1 — Low-Risk Immediate Prefill Recovery (`2026-12-26`)

Base commit: `origin/wave10` (`7292224`) -> single consolidated commit on `wave11`.

## Summary of 5 Step-1 Optimizations

1. **Overlapped `1,536d` MoE ReduceScatter via SparkNet `DirectMesh` (`SPARK_HY41_ASYNC_DIRECT_MESH_RS=1`)**
   - Under the `4 MiB` One-Shot capacity (`SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=4194304`), `16K` prefill `half_bytes = 24.0 MiB` previously caused `sp_reducescatter_plain_begin_bf16` to fall back `41/41` times to synchronous post-`shared_experts` `DirectMesh.reduce_scatter_into` (including a `48 MiB` temporary FP32 accumulator per layer).
   - `sp_reducescatter_plain_begin_bf16` now dispatches `DirectMesh.p2p_exchange_many_async` (`ROCE_MESH_OP_P2P_TP2`, Zero-SM RDMA on the isolated fast CPU core) on the completed peer half while `main_st` computes own-half routed/shared experts, finishing with rank-commutative `torch.add(r0, r1, out=out)` (`0-ULP` FP32 sum -> BF16 RN, `-5.9 GB` DRAM traffic).

2. **`FlashEngram` `1/20` Pre-`proj` P2P All-to-All (`SPARK_HY41_ENGRAM_SP_ALL2ALL=1`)**
   - Replaces post-`proj` `[M, 15360]` ReduceScatter (`251.66 MB/layer` = `1,006.6 MB` wire across `L1, 11, 21, 31` + `503.3 MB` peak BF16 buffer) with pre-`proj` `[M/2, 768]` P2P exchange (`12.58 MB/layer` = `50.3 MB` wire, `-95.0%`) followed by local `M/2` `[M/2, 1536 -> 15360]` `W8A8` `proj` over slab-packed `[15360, 1536]` joint-scale FP8 weights (`+45.0 MiB/rank` peer weight shard, rebinding `holder._hy41_w_row` to its 16B row-strided half).

3. **Layer-41 Selective Tail + `logits_indices` Gather (`SPARK_HY41_SP_FINAL_TAIL_GATHER=1`)**
   - Tracks `sampling_params.prompt_logprobs` in `HYV4FlashModelState._prompt_lp_req_ids` (plus `GPUModelRunner.prompt_logprob_worker`).
   - Whenever `prompt_logprobs` is inactive and `r_count < m_half`, `sp_final_gather_bf16` gathers only the last `64` rows per request (covering all DFly2.1 / CopyDrafter-31 / Y-Tree `source_row = q_end - 1 - num_rejected` accesses) plus explicit `logits_indices` (`65` rows = `0.78 MB` wire at `C=1` vs `100.66 MB`, fitting inside the `4 MiB` One-Shot GPU slot with `0-ULP` bit-exact `torch.where` selection and duplicate-free `unique_dst` `index_copy_`).

4. **30-Layer SWA 64h SP Full-Heads Unified `K=16384` `o_proj` (`0 B` Extra UMA) & `SUBCHUNK_M=8192`**
   - Extends the 5 `linear_w8a16_ptpc_*` CUDA kernels and `dequant_fp8_rowscale_bf16` with 16B-aligned row-stride (`w_stride_n`) support (`STACK=0, LOCAL=0`, zero `TORCH_LIBRARY` schema changes).
   - Packs canonical joint-scale `[3072, 16384]` `o_full_nk` (`48 MiB/layer`, replacing `24 MiB own + 24 MiB peer = 48 MiB` for **`0 Bytes` net UMA delta**) into the `256-MiB` zero-hole slab, rebinding decode `o_proj._hy41_w_row` to its `[3072, 8192]` `stride=(16384, 1)` half while `run_swa_sp_full_heads_bf16` runs 1 contiguous `K=16384` `fused_sigmoid_gate_mul_fp8_quant_bf16` + 1 `K=16384` `cutlass_scaled_mm` (`-180` launches and `-4.53 GB` DRAM RMW across 30 SWA layers). Raises `SPARK_HY41_PREFILL_W8A8_SUBCHUNK_M` default `4096 -> 8192`.

5. **`SPARK_HY41_MLA_BMM_W8A16_MAX_M=128`**
   - Switches `M > 128` Sparse MLA (`seq > 2048`) prefill `W_UK_T` and `W_UV` projections back to `1x dequant_fp8_rowscale_bf16 + cuBLAS bmm` while keeping `M <= 128` decode on 4-stage register-unpack `mla_uk_cat_w8a16_bf16` / `mla_uv_w8a16_bf16`.
