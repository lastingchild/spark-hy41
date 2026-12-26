# Hy4.1-flash TP=2 Hardware Roofline & Ideal `tok/s` Analysis (2x DGX Spark GB10)

This document derives the first-principles hardware ceilings for serving **`tencent/Hy4.1-flash`** (checkpoint **`Xylolabs/Hy4.1-flash-NVFP4`**, `153.64 GiB`, unmodified on-disk weights) at **`TP=2` (`2x NVIDIA DGX Spark GB10`, `sm_121a`)**, anchored against:

1. **Primary Locked Campaign Baseline (`1,989 MHz` GPU / `3,000 MHz` CPU)**:
   - GPU locked via `nvidia-smi -lgc 0,2000` (GB10 PLL step **`1,989 MHz`**, `48` SMs, `24 MiB` L2/rank = `48 MiB` cluster L2):
     - Theoretical Tensor Core peaks: **`97.8 TFLOP/s` BF16**, **`195.5 TFLOP/s` FP8**, **`391.1 TFLOP/s` NVFP4**.
     - Sustained GEMM ceilings at `1,989 MHz`: **`~82.8 TFLOP/s`** (`HummingFp8` `W8A16` measured), **`~104-115 TFLOP/s`** (`FP8 W8A8` DeepGEMM/Cutlass), **`~185-200 TFLOP/s`** (`Packed-FP4 W4A4` MMA), **`~44-50 TFLOP/s`** (unquantized `BF16` cuBLAS).
   - CPU `performance` governor with Cortex-X925 (`cpu5-9, 15-19`) capped at **`3,000 MHz`** and Cortex-A725 (`cpu0-4, 10-14`) at **`2,808 MHz`**.
   - Unified LPDDR5X memory (`123.18 GiB/rank` with `0.5 GB` UEFI display carveout): **`245 GB/s` practical raw stream ceiling** (`273 GB/s` theoretical; **`246-322 GB/s` L2-amplified effective decode bandwidth** across `C=1..8`), clock-invariant across SM frequency caps.
   - Interconnect: Direct dual-rail `200GbE` ConnectX-7 RoCEv2 (`rocep1s0f0,roceP2p1s0f0`, `~20-23 GB/s` single-rail / `~36-40 GB/s` dual-rail striped payload).
2. **Cross-Reference Clock Regimes** (for 1:1 comparison with `spark-ernie55` and `SparkModelBench`):
   - **House Cap (`2,200 MHz` GPU / `3,000 MHz` CPU)**: `+10.6%` Tensor Core math vs `1,989 MHz`; identical `245 GB/s` LPDDR5X ceiling.
   - **Unlocked Turbo (`3,003 MHz` GPU / `3,900 MHz` CPU)**: `+51.0%` Tensor Core math (`155-158 TFLOP/s` FP8 DeepGEMM, `255-289 TFLOP/s` Packed-FP4 MMA, `66.8 TFLOP/s` BF16 cuBLAS); identical `245 GB/s` LPDDR5X ceiling.

---

## 1. Executive Summary: Wave 0 -> Wave 3A Measured (`1,989 MHz`) vs Physical Dual-Roofline

| Workload / Metric | Wave 0A/0B Stock (`1,989 MHz`) | **Wave 3A Measured (`1,989 MHz`)** | **`Hy4.1` True Dual-Roofline (`1,989 MHz` Locked)** | `Hy4.1` Dual-Roofline (`2,200` / `3,003 MHz`) | Ref: `spark-ernie55` Measured (`2,200` / `3,003 MHz`) | Wave 3A % of `1,989 MHz` Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Prefill `4K`** (`raw` / `cal med`) | `2,018.9` / `2,218.1` | **`2,489.0` / `2,787.9 tok/s`** | **`4,810` / `6,080 tok/s`** | `5,120` / `6,120` raw | `-` / `4,320.8` raw | `51.7%` / `45.9%` |
| **Prefill `8K`** (`raw` / `cal med`) | `2,075.2` / `2,176.0` | **`2,584.4` / `2,737.1 tok/s`** | **`5,690` / `6,490 tok/s`** | `6,090` / `7,390` raw | `4,448` / `4,599.8` raw | `45.4%` / `42.2%` |
| **Prefill `16K`** (`raw` / `cal med`) | `2,122.5` / `2,174.1` | **`2,666.5` / `2,745.8 tok/s`** | **`6,280` / `6,740 tok/s`** | `6,760` / `8,280` raw | `4,573` / `4,734.1` raw | `42.5%` / `40.7%` |
| **Prefill `32K`** (`raw` / `cal med`) | `2,139.5` / `2,165.4` | **`2,682.8` / `2,722.4 tok/s`** | **`6,405` / `6,635 tok/s`** | `6,900` / `8,510` raw | `4,380` / `4,725.3` raw | `41.9%` / `41.0%` |
| **Prefill `64K`** (`raw` / `cal med`) | `2,076.6` / `2,088.8` | **`2,567.7` / `2,585.6 tok/s`** | **`6,355` / `6,470 tok/s`** | `6,855` / `8,480` raw | `3,975` / `4,583.3` raw | `40.4%` / `40.0%` |
| **Prefill `128K`** (`raw` / `cal`) | - | - | **`6,120` / `6,170 tok/s`** | `6,600` / `8,170` raw | `3,871` / `4,188.9` raw | - |
| **Prefill `256K`** (`raw` / `cal`) | - | - | **`5,635` / `5,655 tok/s`** | `6,080` / `7,520` raw | `3,332` / `3,292.4` raw | - |
| **Decode Step `C=1`** (`ITL p50`: `prose` .. `struct`) | `72.0 - 78.0 ms` | **`53.0 - 59.0 ms`** *(unpruned)* | **`35.0 ms` (`prose` adp) - `45.5 ms` (`struct`)** | `34.5` / `33.5 ms` (`prose`) | `48.0` (`prose`) - `53.0 ms` (`struct`) | `61.5%` (`prose`) - **`85.8%`** (`struct`) |
| **Decode Step `C=2`** (`ITL p50`: `prose` .. `struct`) | `84.0 - 100.0 ms` | **`66.0 - 79.7 ms`** *(unpruned)* | **`42.3 ms` (`prose` adp) - `58.5 ms` (`struct`)** | `41.5` / `40.0 ms` (`prose`) | `64.0` / `61.5 ms` | `56.4%` (`prose`) - **`88.6%`** (`struct`) |
| **Decode Step `C=4`** (`ITL p50`: `prose` .. `struct`) | `93.2 - 128.8 ms` | **`75.8 - 108.1 ms`** *(unpruned)* | **`58.9 ms` (`prose` adp) - `80.0 ms` (`struct`)** | `57.5` / `55.5 ms` (`prose`) | `88.0` / `83.9 ms` | `59.4%` (`prose`) - **`100%`** (`struct`) |
| **Decode Step `C=8`** (`ITL p50`: `prose` .. `struct`) | `117.1 - 168.5 ms` | **`94.9 - 148.7 ms`** *(unpruned)* | **`80.6 ms` (`prose` adp) - `103.0 ms` (`struct`)** | `79.0` / `76.5 ms` (`prose`) | `112.5` / `107.0 ms` | `59.9%` (`prose`) - **`100%`** (`struct`) |
| **Decode `structured` `C=1/2/4/8`** | `107.4/185.5/332.3/524.5` | **`144.8/226.7/404.8/649.1`** *(W2A C=8: `681.4`)* | **`162 / 255 / 445 / 725`** | `165/260/455/740` | `115.0` (`C=1`) / `149.4/255.3/385.1/615.2` | **`89.4% - 94.0%`** |
| **Decode `code` `C=1/2/4/8`** *(Adaptive / +YTree)* | `58.4/89.1/127.0/198.5` | **`73.2/109.3/145.8/228.6`** *(W2A: `74.6/111.4/161.0/220.1`)* | **`100 / 157 / 219 / 328`** *(+YTree C=1: **`103`**; unpruned: `89..285`)* | `102/160/224/335` | `67.6/98.5/147.2/219.6` (`2200`) / `93.5..283.2` (`3003+YTree`) | **`70.0% - 74.6%`** |
| **Decode `prose` `C=1/2/4/8`** *(Adaptive / +YTree)* | `24.3/37.6/58.6/89.6` | **`31.5/46.8/71.5/105.2`** *(W2A: `31.3/47.7/72.9/104.8`)* | **`51 / 84 / 121 / 177`** *(+YTree C=1: **`55`**; unpruned: `38..128`)* | `52/86/124/182` *(adp)* | `46.4` (`2200`) / `47.1/75.6/115.6/175.5` (`3003+YTree`) | **`55.7% - 61.8%`** |

---

## 2. Exact Checkpoint Footprint & `1M` UMA KV Budget (`TP=2`, `123.18 GiB/rank`)

Parsed directly from the 49 `.safetensors` headers of `Xylolabs/Hy4.1-flash-NVFP4` (`165.00 GB` = **`153.64 GiB`** on disk):

| Module Group | Checkpoint Dtype & Total Size | `TP=2` Placement | Stock Wave 0B Per-Rank RAM | Wave 3A Per-Rank RAM (`332` FP8 Linears) | Target Full-FP8/BF12 Per-Rank RAM |
| --- | --- | --- | ---: | ---: | ---: |
| **Routed MoE (`41L`, `E=512`, `1536->768/rank`)** | NVFP4 + F8 scale (`83.58 GB` / `77.84 GiB`) | Sharded (`/2`) | `41.79 GB` (`38.92 GiB`) | `41.79 GB` (`38.92 GiB`) | `41.79 GB` (`38.92 GiB`) |
| **FlashEngram Tables (`4L`, `165.0M x 96`)** | FP8 + BF16 `scale_inv` (`64.68 GB` / `60.24 GiB`) | Head-sharded (`8h/rank`) | `32.34 GB` (`30.12 GiB`) | `32.34 GB` (`30.12 GiB`) | `32.34 GB` (`30.12 GiB`) |
| **MLA `q_b` + `linear_gate` + `o_proj` (`30` SWA + `12` Sparse)** | BF16 (`8.39 GB` sharded + `0.83 GB` `qkv_a` rep) | Sharded (`/2`) + `qkv_a` rep | `5.02 GB` (`4.68 GiB`) | `2.52 GB` (`2.34 GiB`, FP8) | `2.52 GB` (`2.34 GiB`, FP8) |
| **MLA `kv_b_proj` (`W_UK_T` + `W_UV`, `42L`)** | BF16 (`1.057 GB` / `0.984 GiB`) | Head-sharded (`/2`) | `0.53 GB` (`0.49 GiB`) | `0.53 GB` *(still BF16)* | `0.26 GB` (`0.25 GiB`, FP8) |
| **Layer 0 Dense MLP + `41` Shared Experts** | BF16 (`0.275 + 1.161 = 1.436 GB`) | Sharded (`/2`) | `0.72 GB` (`0.67 GiB`) | `0.36 GB` (`0.33 GiB`, FP8) | `0.36 GB` (`0.33 GiB`, FP8) |
| **Latent `routed_expert_{down,up}_proj` (`41L`)** | BF16 (`0.387 + 0.387 = 0.774 GB`) | **Replicated** (`1x/rank`) | `0.77 GB` (`0.72 GiB`) | `0.58 GB` *(`down` FP8, `up` BF16)* | `0.39 GB` (`0.36 GiB`, both FP8) |
| **Sparse Indexer (`12L`) + Router (`41L`) + Engram Proj (`4L`) + iHC** | BF16/FP32 (`0.06 + 0.13 + 0.19 + 0.03 GB`) | Rep (`idx/router/ihc`), Sharded (`eng`) | `0.32 GB` (`0.30 GiB`) | `0.27 GB` *(`eng` FP8)* | `0.17 GB` (`0.16 GiB`, FP8) |
| **Target `embed_tokens` + `lm_head` (`120,832 x 3,072`)** | BF16 (`0.742 + 0.742 = 1.485 GB`) | Vocab-sharded (`60,416/rank`) | `0.74 GB` (`0.69 GiB`) | `0.74 GB` (`0.69 GiB`) | `0.65 GB` (`lm_head` BF12) |
| **DFly2.1 (`5L` Dense + `eh_proj` + `logit_correction` + `lm_head`)** | BF16 (`1.704 GB` + shared/untied `lm_head`) | Sharded + `eh/qkv_a` rep | `0.89 GB` *(shared head)* | `0.65 GB` *(35 FP8 incl untied head)* | `0.63 GB` *(+ `kv_b` FP8)* |
| **SigLIP2-So400m ViT (`27L`, `0.43B`)** | BF16 (`~0.86 GB`) | Sharded / Rep | `0.52 GB` (`0.48 GiB`) | `0.52 GB` (`0.48 GiB`) | `0.52 GB` (`0.48 GiB`) |
| **Total Resident Weights Per `TP=2` Rank** | - | - | **`83.64 GB` (`77.90 GiB`)** | **`80.30 GB` (`74.78 GiB`)** | **`79.63 GB` (`74.16 GiB`)** |

- **Hybrid KV + IndexPool Scaling (`1M = 1,048,576` tokens)**:
  - `30` SWA MLA layers (`sliding_window = 512`) recycle fixed ring blocks under `--no-disable-hybrid-kv-cache-manager` (`< 25 MiB` total even at `C=8`).
  - Only `12` Sparse MLA layers (`656 B/tok/layer` in `fp8_ds_mla`) + `12` `IndexPool` caches (`132 B / 4 tok = 33 B/tok/layer`) grow with sequence length = **`8,268 B/tok/rank` (`7.70 GiB` raw / `~8.07 GiB` paged per `1M` tokens)**.
  - With `74.16-74.78 GiB/rank` weights (Wave 3A+), `19.0-21.5 GiB/rank` KV pool (`2.01M-2.27M` tokens) leaves **`~9.0-11.5 GiB/rank` steady `MemAvailable` headroom** above `memguard`'s `3.0 GiB` tripwire.

---

## 3. Architectural Workload Comparison: `ERNIE-5.5-Flash` vs `Hy4.1-flash` (`TP=2`)

| Dimension | `ERNIE-5.5-Flash-Preview` (`TP=2`) | `tencent/Hy4.1-flash` (`TP=2`) | Physical Ceiling Implication for `Hy4.1-flash` |
| --- | --- | --- | --- |
| **Backbone Shape & Vocab** | `43L` (`1` Dense + `42` MoE), `H=4096`, `V=201,216` (`multimax`) | **`42L`** (`1` Dense + `41` MoE), **`H=3072`**, **`V=120,832`** | Smaller hidden state (`0.75x`), standard `lm_head` (`0.45x` params) |
| **Non-Routed Compute / tok / GPU** | **`6.70 GFLOP/tok/GPU`** (with `M/2` SP on `fc1`) | **`6.25 GFLOP/tok/GPU`** with `M/2` SP (`6.94` without SP) | `30` wide `64h x 256d` (`16,384`) SWA layers make Dense FLOPs comparable (`0.93x` of ERNIE) |
| **Routed MoE Compute & Total Weights** | `42L`, `E=512, top-10`, `2048->1024/rank`, `3.34 MB/exp/rank` (**`73.60 GB/rank`**) | `41L`, `E=512, top-16`, `1536->768/rank`, **`1.991 MB/exp/rank`** (**`41.79 GB/rank`**) | **`0.57x` expert weight DRAM floor** (`314 ms` vs `630-680 ms` @ `16K`), `0.88x` MoE FLOPs (`4.64` vs `5.28 GFLOP/tok`) |
| **MoE Combine Surface (`16K` chunk)** | `[16384, 4096]` FP32 = `256 MiB` (`10.7x` L2) | **`[16384, 1536]` FP32 = `96 MiB`** (`2,048`-row window = **`12 MiB < 24 MiB` L2**) | Latent-space (`K=1536`) combine cuts L2 capacity evictions by **`2.67x`** |
| **Attention & Long-Context Indexer** | `37` HCA (`128 + L/128` + `37` compressors + VHA) + `6` `64h` uncompressed DSA | **`30` SWA (`win=512` `O(1)`)** + `12` Sparse (`top-2048`) + **`12` `L/4` `16h` FP8 `IndexPool`** | Zero compressor/VHA layers; **`4x` fewer indexer keys x `4x` fewer heads = `16x` lighter `128K-256K` indexer** |
| **Hyper-Connections & Collectives** | `4`-stream `mHC` (`24` projections + 20-iter Sinkhorn `fdiv`), `3->2` AR/layer | `4`-stream **`iHC`** (`8` gates, **`comb = I_4`, 0 Sinkhorn iters**), `2` Sandwich AR/layer | Simpler boundary math, but Sandwich RMSNorm disables stock `vLLM` `M/2` SP unless fused |
| **Decode Bytes / Step (`C=1`)** | `U = 44.4` (`struct/code`) / `~28` (`prose` pruned) -> **`10.0 - 12.48 GB/rank`** (`48.0 - 53.8 ms`) | `U = 75.9` (`struct`) / **`43.5` (`prose` `confidence_head` pruned)** -> **`7.97 - 10.62 GB/rank` (`35.0 - 45.5 ms`)** | **`15-20%` fewer DRAM bytes/step -> faster step latency (`ITL`) than ERNIE across all domains** |
| **Speculative Drafter & Acceptance** | Zero-layer Markov `DSpark (k=7)` + **Adaptive `dead_rows`** + **1-Split Y-Tree** (`prose acc ~2.36`) | `0.85B` 5-layer masked-block **`DFly2.1 (k=7)`** + trained **`confidence_head` (`[1, 3200]`)** (`prose` 1D `acc ~1.80`, +Y-Tree `~2.04`) | Parallel `[anchor, MASK x 7]` lowers raw `prose` `acc` vs `DSpark`, but `confidence_head` pruning drops `prose` `T_step` to **`35.0 ms`** -> **`51-55 tok/s` (> ERNIE `47.1`)** |

---

## 4. Prefill Dual-Roofline Model (`4K - 256K`)

### 4.1 `16K` (`16,384` tokens) Component-by-Component Breakdown at `1,989 MHz` Locked

Scaling the Wave 3A Rank-0 CUDA kernel trace (`13,700` tokens = `5,172.96 ms` total GPU time across `2` chunks) by `16,384 / 13,700 = 1.1959x` matches the independent HTTP `PrefillBench` calibrated median (`5,977.8 ms` = `2,745.8 tok/s`) to **`0.35%` (`5,956.6 ms` vs `5,977.8 ms`)**, exposing the exact millisecond gap to the `1,989 MHz` physical ceiling:

| Subsystem (`16,384` tokens, `TP=2`) | **Wave 3A Measured (`1,989 MHz`)** | **`1,989 MHz` Dual-Roofline Floor** | `2,200` / `3,003 MHz` Floor | Achievement (`1,989 MHz`) | Root Cause of Remaining Gap & Wave 4+ Lever |
| --- | ---: | ---: | ---: | ---: | --- |
| **1. Dense FP8 Linears (`293` modules + `4` Engram)** | `1,097.1 ms` *(W8A16, `~82.8 TF`)* | **`960 ms`** *(incl. item 2, `W8A8` + `M/2` SP)* | `890` / `675 ms` | `64.2%` *(combined 1+2)* | `HummingFp8` runs `W8A16` (`BF16` MMA pipe) without `M/2` SP on replicated `qkv_a/down`; switch prefill to `W8A8 FP8` (`195.5 TF` peak) |
| **2. Unquantized BF16 Linears (`LatentUp` `41L`, `Indexer` `12L`, `kv_b` BMM `42L`, `Router`)** | `398.9 ms` *(BF16 `~20-50 TF`)* | *(folded into `960 ms` above)* | *(folded above)* | *(see above)* | `399 ms` on BF16 pipe; quantize `LatentUpProjection` (`W8A16` TP-commutative), `Indexer`, and `kv_b_proj` to FP8 |
| **3. Routed LatentMoE + SwiGLU + Combine (`41L`, `E=512, top-16`)** | `1,759.1 ms` *(`1,384` W4A16 + `219` SwiGLU + `156` mul_sum)* | **`485 ms`** *(Packed-FP4 `W4A4` + fused SwiGLU/L2 combine; `314 ms` DRAM floor)* | `440` / `365 ms` | **`27.6%`** *(Largest gap: `-1,274 ms`)* | `HummingIndexedExperts` runs `W4A16` (`~57.5 TF` BF16 pipe) + standalone DRAM SwiGLU (`40 GB`) & Triton combine (`27 GB`); switch prefill to `W4A4` (`391 TF` peak) |
| **4. `30`-Layer SWA MLA (`32h/rank`, `win=512`, FP8 QK)** | `492.0 ms` | **`245 ms`** *(`64h` `M/2` SP single-chunk)* | `222` / `168 ms` | `49.8%` | FlashInfer 2-chunk gather/launch overhead + redundant KV prep without `64h` `M/2` SP |
| **5. `12`-Layer Sparse MLA (`16h/rank`, `top-2048`) + `IndexPool` (`L/4`)** | `511.2 ms` *(`464.5` MLA + `46.8` MQA logits)* | **`295 ms`** | `268` / `205 ms` | `57.7%` | 2-chunk `Dsv41PrefillGatherSchedule` + unquantized indexer setup |
| **6. `4`-Stream `iHC` Boundaries (`85` calls, `H=3072, hc=4`)** | `439.7 ms` *(`192.3 GB/s`, no SP)* | **`180 ms`** *(`M/2` SP = `42.3 GB` @ `235 GB/s`; `360 ms` without SP)* | `180` / `175 ms` | **`81.9%` of no-SP floor** (`40.9%` w/ SP) | Kernel already reaches `78.5%` raw DRAM BW; remaining `2x` requires `M/2` SP across Sandwich RMSNorm |
| **7. `84x` RoCE Collectives (`48 MiB`/call)** | `654.7 ms` *(1-phase `64`-CTA spin, `12.9 GB/s`)* | **`145 ms`** *(3-phase 0-SM split / `M/2` SP overlap @ `36 GB/s` dual-rail)* | `140` / `130 ms` | **`22.1%`** *(`-510 ms` available)* | `64` resident CTAs spin-poll across NVLink-C2C during `50.3 MB` CX7 DMA; split `>512 KiB` into `stage -> 1-warp nanosleep wait -> reduce+rmsnorm` |
| **8. Gated MLA Mul + Norm/RoPE + KV Write + Strided Copies** | `603.9 ms` *(`124` gate + `220` DtoD/copy + `260` norm/rope/KV)* | **`120 ms`** *(fuse strided RoPE/split copies)* | `110` / `95 ms` | `19.9%` | `220 ms` of strided `.split()` / RoPE / `q_cat` `DtoD` copies + Triton `_fused_norm_rope` |
| **Pure GPU Kernel Total (`16,384` tok, Calibrated)** | **`5,956.6 ms` (`2,750.5 tok/s`)** *(HTTP: `5,977.8 ms` = `2,745.8`)* | **`2,430 ms` (`6,742 tok/s`)** *(No-SP ceiling: `~2,980 ms` = `5,498 tok/s`)* | **`2,250 ms` (`7,282`)** / **`1,813 ms` (`9,037`)** | **`40.8%`** *(`50.0%` of No-SP)* | **`-3,527 ms` total headroom** (`-1,274` MoE W4A4 + `-536` Dense W8A8 + `-510` Split RoCE + `-484` copies/gate) |
| **End-to-End TTFT (`+178 ms` fixed HTTP/verify step, Raw)** | **`6,155.5 ms` (`2,666.5 tok/s`)** | **`2,608 ms` (`6,282 tok/s`)** *(No-SP: `~3,158 ms` = `5,188 tok/s`)* | **`2,425 ms` (`6,756`)** / **`1,978 ms` (`8,283`)** | **`42.4%`** | Surpasses `spark-ernie55` (`4,448-4,734 tok/s`) once W4A4/W8A8 + Split RoCE land |

### 4.2 Context-Length Scaling (`4K - 256K` Dual-Roofline Ceilings, `TP=2`)

Because `30` of `42` attention layers are fixed-window SWA (`win = 512`) and the `12` Sparse layers score `L/4` compressed `IndexPool` tokens (`16` FP8 heads), quadratic long-context decay is roughly **`16x` gentler** than uncompressed `64`-head indexing (`IndexPool` adds only `~30 ms` at `16K`, `~480 ms` at `64K`, and `~1.9 s` at `128K`):

| Context `L` | Wave 0A Measured (`1,989 MHz` Raw / Cal) | Wave 3A Measured (`1,989 MHz` Raw / Cal) | **`1,989 MHz` Locked Ceiling (Raw / Cal `tok/s`, TTFT)** | `2,200 MHz` House Ceiling (Raw / Cal `tok/s`) | `3,003 MHz` Unlocked Ceiling (Raw / Cal `tok/s`) | Practical `1,989 MHz` Target (`85-90%` eff.) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`4K`** | `2,018.9` / `2,218.1` | `2,489.0` / `2,787.9` (`1.66 s`) | **`4,810` / `6,080 tok/s`** (`0.85 s`) | `5,120` / `6,560` | `6,120` / `8,120` | **`4,100 - 4,350 tok/s`** |
| **`8K`** | `2,075.2` / `2,176.0` | `2,584.4` / `2,737.1` (`3.18 s`) | **`5,685` / `6,490 tok/s`** (`1.44 s`) | `6,090` / `7,005` | `7,395` / `8,690` | **`4,850 - 5,150 tok/s`** |
| **`16K`** | `2,122.5` / `2,174.1` | `2,666.5` / `2,745.8` (`6.16 s`) | **`6,280` / `6,740 tok/s`** (`2.61 s`) | `6,755` / `7,280` | `8,285` / `9,035` | **`5,350 - 5,650 tok/s`** |
| **`32K`** | `2,139.5` / `2,165.4` | `2,682.8` / `2,722.4` (`12.23 s`) | **`6,405` / `6,635 tok/s`** (`5.12 s`) | `6,905` / `7,165` | `8,515` / `8,895` | **`5,450 - 5,750 tok/s`** |
| **`64K`** | `2,076.6` / `2,088.8` | `2,567.7` / `2,585.6` (`25.54 s`) | **`6,355` / `6,470 tok/s`** (`10.31 s`) | `6,855` / `6,985` | `8,480` / `8,665` | **`5,400 - 5,700 tok/s`** |
| **`128K`** | - | - | **`6,120` / `6,170 tok/s`** (`21.42 s`) | `6,600` / `6,660` | `8,170` / `8,255` | **`5,200 - 5,500 tok/s`** |
| **`256K`** | - | - | **`5,635` / `5,655 tok/s`** (`46.52 s`) | `6,075` / `6,100` | `7,515` / `7,550` | **`4,800 - 5,050 tok/s`** |

---

## 5. Decode & Concurrency Roofline Model (`C = 1 .. 8`, `DFly2.1 k=7`)

### 5.1 Per-Rank LPDDR5X Weight-Stream Equation

Low-batch speculative verification (`M = 8C` rows/step) is strictly governed by clock-invariant LPDDR5X weight reads plus non-overlapped RoCE collective latency:

$$
T_{\text{step}}(C) = \frac{W_{\text{fixed, rank}} + 41 \cdot \mathbb{E}\!\left[U(C)\right] \cdot w_{\text{expert, rank}}}{B_{\text{eff}}(C)} + T_{\text{RoCE + non-GEMM}}(C)
$$

- **Per-Expert Shard (`TP=2`)**: $w_{\text{expert, rank}} = 1536 \times (1536 + 768) \times (0.5 + \tfrac{1}{16})\text{ B} = \mathbf{1.9907\text{ MB}}$.
  - **Wave 3A Silicon Proof**: In the Rank-0 `C=1` Decode trace (`28` verification steps), `HummingIndexedExperts` (`W4A16`, after `clamped_swiglu_bf16_vec8` removed `process_input_kernel`) executed `41` layers of `gate_up + down` in **`27.05 ms/step`** (`18.01 + 9.03 ms`). Streaming `6.20 GB` (`U = 75.9` unique experts/layer) in `27.05 ms` achieves **`229.2 GB/s` = `93.5%` of GB10's `245 GB/s` raw LPDDR5X ceiling**.
- **Fixed Non-MoE Weights Streamed Per Step (`Target + DFly2.1`)**:
  - **Wave 0B (Stock BF16 Dense + Shared Head)**: **`8.61 GB/rank`**
  - **Wave 3A (`332` On-Load FP8 `W8A16` Linears)**: **`5.08 GB/rank`** (`-3.53 GB/step`, cutting `C=1` ITL from `72-78 ms` -> **`53-59 ms`**)
  - **Ideal Full-FP8 + BF12 Target** (+ FP8 `LatentUp`, `kv_b_proj`, `Indexer`, `DFly kv_b`, BF12 `target.lm_head`): **`4.42 GB/rank`** (`-0.66 GB/step` further)

| Concurrency `C` | Unpruned (`M_eff ~ 6.2C`) $\mathbb{E}[U]$ & Bytes / Step (`structured` Ideal) | **Adaptive `prose` (`M_eff ~ 3.3C`) $\mathbb{E}[U]$, Bytes & Step Ceiling** | **Adaptive `code` (`M_eff ~ 5.0C`) $\mathbb{E}[U]$, Bytes & Step Ceiling** | `structured` Ceiling (`acc~7.4`) | **`code` Ceiling (Adaptive / +Y-Tree)** | **`prose` Ceiling (Adaptive / +Y-Tree vs Unpruned)** |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`C = 1`** | `U=75.9` · `10.62 GB` / **`44.7-46.5 ms`** *(W3A: `53.0 ms`)* | **`U=43.5` · `7.97 GB` / `35.0 ms`** *(W3A unpruned: `56.9 ms`)* | **`U=62.8` · `9.54 GB` / `40.6 ms`** *(W3A unpruned: `59.0 ms`)* | **`158 - 165 tok/s`** *(W3A: `144.8`)* | **`100` / `103 tok/s`** *(unpruned `89`; W3A `73.2`)* | **`51` / `55 tok/s`** *(unpruned `38`; W3A `31.5`)* |
| **`C = 2`** | `U=134.3` · `15.38 GB` / **`57.0-60.0 ms`** *(W3A: `66.0 ms`)* | **`U=80.2` · `10.97 GB` / `42.3 ms`** *(W3A unpruned: `75.0 ms`)* | **`U=115.1` · `13.81 GB` / `51.7 ms`** *(W3A unpruned: `79.7 ms`)* | **`245 - 260 tok/s`** *(W3A: `226.7`)* | **`157 tok/s`** *(unpruned `132`; W3A `109.3`)* | **`84` / `87 tok/s`** *(unpruned `59`; W3A `46.8`)* |
| **`C = 4`** | `U=220.8` · `22.44 GB` / **`78.5-82.0 ms`** *(W3A: `75.8 ms`)* | **`U=145.3` · `16.28 GB` / `58.9 ms`** *(W3A unpruned: `99.2 ms`)* | **`U=202.2` · `20.92 GB` / `74.0 ms`** *(W3A unpruned: `108.1 ms`)* | **`430 - 455 tok/s`** *(W2A/3A: `410.3`)* | **`219 tok/s`** *(unpruned `192`; W2A `161.0`)* | **`121` / `126 tok/s`** *(unpruned `83`; W2A `72.9`)* |
| **`C = 8`** | `U=332.3` · `31.54 GB` / **`100.0-105.0 ms`** *(W3A: `94.9 ms`)* | **`U=247.6` · `24.63 GB` / `80.6 ms`** *(W3A unpruned: `134.7 ms`)* | **`U=323.2` · `30.80 GB` / `98.8 ms`** *(W3A unpruned: `148.7 ms`)* | **`700 - 735 tok/s`** *(W2A: `681.4`)* | **`328 tok/s`** *(unpruned `285`; W3A `228.6`)* | **`177` / `184 tok/s`** *(unpruned `128`; W3A `105.2`)* |

### 5.2 Why `prose` Step Latency Was Inverted in Wave 3A (`56.9 ms > 53.0 ms`) and How `confidence_head` Restores the Ceiling

A telling diagnostic contrast between `spark-ernie55` (`v0.4.6+`) and `spark-hy41` Wave 3A is the ordering of `C=1` step latency (`ITL p50`) across prompt domains:

- **`spark-ernie55` (`enable_adaptive_verification: true`)**: `prose` (`48.0 ms`) is **`5.0 ms` faster per step** than `structured` (`53.0 ms`). Even though `DFly2.1`'s parallel masked-block draft (`[anchor, MASK x 7]`, where the 5 MLA layers do not attend to intermediate drafted tokens and only the `rank=128` `logit_correction` head conditions on `prev_embed`) yields lower 1D `prose` acceptance (`acc ~ 1.80` vs `DSpark` `2.15` / `Y-Tree` `2.36`), high-entropy `prose` steps only need `M_eff ~ 3.3` live verification rows when trailing low-confidence slots (`4..7`) are pruned.
- **`spark-hy41` Wave 3A (`enable_adaptive_verification: false`)**: `prose` (`56.9 ms`) and `code` (`59.0 ms`) were **`3.9 - 6.0 ms` slower per step** than `structured` (`53.0 ms`). Because `enable_adaptive_verification` was not yet enabled in `SPEC_CONFIG`, all `8` rows were verified unconditionally: on `structured`, 8 coherent counting tokens share hot experts (`U ~ 68`), whereas on `prose`, `5-6` doomed trailing draft tokens scatter across uncorrelated `top-16` experts in all `41` MoE layers (`U ~ 80+`).
- **Activating In-Checkpoint `dfly_layers.confidence_head` (`[1, 3200]`)**: `Xylolabs/Hy4.1-flash-NVFP4` includes the trained per-slot `confidence_head` and `HYV4DFlySpeculator` natively wires `enable_adaptive_verification` to it. Pruning `prose` verification from `8 -> ~3.3` live rows drops expected unique experts per layer from `~79 -> 43.5` (`-2.91 GB/step` MoE DRAM reads = **`-12.1 ms/step`** at `C=1`, **`-31.9 ms/step`** at `C=8`), lowering the `C=1` `prose` physical step floor to **`35.0 ms`** and raising the `prose` throughput ceiling to **`51 tok/s` (1D Adaptive) and `55 tok/s` (+ `1-Split Y-Tree`), surpassing `spark-ernie55` (`47.1 tok/s`) across every domain and concurrency.**

### 5.3 Exact Breakdown of the Remaining Unpruned `~7.5 ms/step` `C=1` Kernel Gap (`Wave 3A` Rank-0 Trace)

In Wave 3A (`53.0 ms` `structured`, `56.9 ms` `prose`, `59.0 ms` `code` vs `~45.5 ms` physical floor), Routed MoE (`27.05 ms` vs `25.30 ms` DRAM floor) and `HummingFp8` dense projections (`14.47 ms` across `328` quantized modules) are already operating at **`91-94%` of physical LPDDR5X bandwidth**. Virtually the entire remaining `~7.5 ms/step` gap sits in four identifiable non-roofline items measured in Rank-0 Trace 2 (`28` steps):

1. **Unquantized BF16 MLA `kv_b_proj` (`W_UK_T` + `W_UV`) Batched BMMs (`114.5 ms / 28 = 4.09 ms/step`)**:
   - `47` MLA layers (`42` target + `5` DFly) stream `359 MB/rank` of BF16 `kv_b_proj` weights through cuBLAS `cutlass_80_wmma_tensorop_bf16_16x16` fallback (`~88 GB/s`, `36%` DRAM utilization). Converting `W_UK_T` / `W_UV` to FP8 `W8A16` (`180 MB/rank`) at `220 GB/s` drops this from `4.09 ms` -> **`~0.82 ms/step` (`-3.27 ms/step`)**.
2. **Unquantized BF16 `LatentUpProjection` (`routed_expert_up_proj`, `41L`, `386.9 MB/rank`) + `target.lm_head` (`64.1 ms / 28 = 2.29 ms/step`)**:
   - Preserving `reduce_commutative = True` under linear `W8A16` `Fp8PtpcOnlineLinearMethod` halves `routed_expert_up_proj` reads (`386.9 -> 193.5 MB/rank`), saving **`~0.80 ms/step`** and freeing `193.5 MiB/rank` UMA.
3. **`DFly2.1` Redundant Full-Vocab (`120,832`) RoCE AllGathers (`39.0 ms / 28 = 1.39 ms/step` at `C=1`, `~5-8 ms/step` at `C=8`)**:
   - Even under `draft sampling=greedy` (`draft_logits = None`), `DFly2.1` performs `1` `[7B, 120832]` AllGather in `compute_logits` + `7` `[B, 120832]` AllGathers in `logit_correction.out_proj` (`6.77 MB/step` at `C=1`, `54.1 MB/step` at `C=8`). Keeping `base_logits + delta` TP-sharded (`[B, 60416]`) and reducing local `(max_val, argmax_id)` (`16 B`) eliminates all `8` draft vocab AllGathers (`0-ULP`, **`-1.25 ms/step` at `C=1`, `-6+ ms/step` at `C=8`**).
4. **Triton `_fused_norm_rope_kernel` Dispatch (`37.2 ms / 28 = 1.33 ms/step`, `47` calls/step)**:
   - Replacing with an AOT zero-spill `sm_121a` CUDA kernel drops `28.3 us/call` -> `~4 us/call` (**`-1.14 ms/step`**).

---

## 6. Wave 9b Prefill Architecture Overhaul (`wave9b` Branch over `wave8` `e8910f5`)

Wave 9b closes the remaining four structural prefill gaps identified in Section 4.1 across four cleanly separated commits while keeping `M <= 64` decode (`HummingIndexedExperts` `W4A16` @ `229.2 GB/s`, `linear_w8a16_ptpc_bf16`, `FlashSM120*`, `1-Split Y-Tree`, `CopyDrafter(31)`, `TP-Local Greedy`, `AdaptiveVerification`) and `PROFILE=lossless` **100% untouched**:

1. **Commit 1 — Unified SM121 Cutlass `W8A8` Dense Prefill & Co-Located Merged Slab GEMMs (`SPARK_HY41_PREFILL_DENSE_W8A8=1`)**:
   - Routes all `16`-aligned prefill (`M >= 129`) dense FP8 linears through `per_token_fp8_quant_bf16` + `torch.ops._C.cutlass_scaled_mm` (`195.5 TFLOP/s` FP8 Tensor-Core pipe, `SUBCHUNK_M = 4096`, reusable in-place residual scratch) over the **exact same zero-hole `256-MiB` FP8 weight slabs** (`0 B` weight duplication), and co-locates `[fused_qkv_a_proj ; linear_gate]` and `[routed_expert_down_proj ; shared_experts.gate_up_proj]` for single-launch merged GEMMs.
2. **Commit 2 — `30`-Layer SWA `64h` SP Full-Heads & `41`-Layer Local `M/2` Latent MoE Projections (`+2.233 GiB/rank` Zero-Own-Duplication Peer Shards)**:
   - Packs peer shards for `30` SWA layers (`+1.963 GiB/rank`) and `41` `shared_experts` (`+0.270 GiB/rank`) into `256-MiB` slabs (`KV_CACHE_MAX_BYTES = 19.00 GiB`, `HY41_NON_KV_RSS_GIB = 88.4`).
   - Eliminates `30` SWA `[M, 3072]` AllGathers + `30` ReduceScatters (`1,152 B/tok` strided `kv_pack` DirectMesh gather + window-trimmed `kv_b` + `64h` `swa_sink_mha_prefill_bf16_offset` + rank-ordered `o_proj`), and halves all `41` replicated `routed_expert_down_proj`, `router`, and `routed_expert_up_proj` projections onto local `M/2` rows (`3,200 B/row` `pack_moe_sp_latent_route_hy41` gather + `1,536d` latent RS).
3. **Commit 3 — Zero-Duplication Phase-Split Prefill (`M >= 129`) Packed-FP4 MoE, `12 MiB` L2 Combine & Mid-`W2` 0-SM DirectMesh RS (`prefill_moe_fp4.py`)**:
   - Keeps `38.92 GiB/rank` NVFP4 MoE weights at **`0 B` duplication**: probes zero-copy Dual-`LayerConfig` Humming (`W4A4`/`W4A8`) first, or runs `TileLang 0.1.16` SM121 `m16n8k64.kind::mxf4nvf4.scale_vec::4X` Packed-FP4 GEMMs with startup-verified 1-expert bijective unswizzling of active experts (`1.991 MiB/exp`), 1-pass `clamped_swiglu_nvfp4_quant_bf16_hy41` (`13.5 MiB` L2-resident intermediate), and `2,048`-row (`[2048, 1536]` FP32 = **`12.0 MiB < 24 MiB` L2**) atomic FP32 combine (`0` `[M*16, 1536]` DRAM scatter/gather).
   - Executes Peer-First `2,048`-row windows and triggers 0-SM `roce_split_rs_begin_bf16` immediately after the peer half completes so Own-Half MoE windows and local `M/2` `shared_experts` overlap behind ConnectX-7 RDMA.
4. **Commit 4 — `12`-Layer Sparse MLA `seq > 2048` Zero-Spill `16h` Extend (`SPARK_HY41_SM121_MLA_EXTEND=2`)**:
   - Activates `sink_mla_extend_bf16_16h_kernel` (`STACK=0, LOCAL=0`, `cp.async` double-buffered `656 B` `fp8_ds_mla` gather + `-1` chunk bitmask compaction + L2-retaining output stores into `_v_up_proj`) strictly for non-capturing `M >= 65` prefills (`seq > 2048`), eliminating `Dsv41PrefillGatherSchedule` workspace copies while preserving `DFly2.1` `L25,29,33,37,41` `topk_snapshot` and `16h` `swa_sink_mha_prefill_bf16(win=2048)` on `seq <= 2048`.

---

## 7. Wave 10 Track A Lossless Decode Roofline Overhaul (`wave10` Branch over `wave9b` `3c07388`)

Wave 10 Track A attacks the remaining `M <= 64` decode LPDDR5X stall, barrier, launch, and unpruned-drafter bottlenecks across three cleanly separated `0-ULP` Target-Lossless commits (`STACK=0, LOCAL=0`, `100%` FULL CUDA Graph compatible across `[1..64]`, `0.000000 max_dlp` batch-invariant, `0%` prefill change):

1. **Commit 1 — `4`-Stage Register-Unpack (`smB`-Free) `W8A16` PTPC & MLA BMM, CTA-Partitioned Decode Pair GEMMs & Fused `gate_mul -> o_proj`**:
   - Eliminates the `8 KiB` `smB` unpack buffer and `2` of `3` `__syncthreads()` barriers per `K=64` tile across `linear_w8a16_ptpc_*`, `mla_uk_cat_w8a16_*`, and `mla_uv_w8a16_*` via bank-conflict-free (`w_swz4`) direct register unpack (`cvt_fp8x2_to_bf16x2_u32`), lifting `BM=16`/`BM=32` pipeline depth from `2` -> **`4` `cp.async` stages** (`16-24 KiB` SMEM) and `BM=64` (`BN=32`/`64`) to **`3` `cp.async` stages** (`30-36 KiB` SMEM) while preserving the exact `mma.sync.aligned.m16n8k16` reduction tree (`0.000000 max_dlp` across `M = 1..64`).
   - Adds CTA-partitioned single-launch `linear_w8a16_ptpc_pair_bf16` (`[fused_qkv_a_proj ; linear_gate]` x `42`L and `[routed_expert_down_proj ; shared_experts.gate_up_proj]` x `41`L, `-83` launches/step, `0 B` extra RAM on Rank 0 & Rank 1) and `linear_w8a16_ptpc_gated_bf16` (fusing `x * sigmoid(gate)` into `o_proj` `smA` staging, `-42` launches/step).
2. **Commit 2 — Fused `384`-Thread `RoCE AllReduce + Sandwich RMSNorm + 4-Stream iHC Boundary`, Single-Launch `router_gemm_topk16_512_bf16` & Engram RoCE Overlap**:
   - Exploits the exact `384`-thread (`col = tx * 8`) isomorphism between `roce_oneshot_allreduce_rmsnorm_bf16` and `ihc_boundary_h3072_hc4_bf16` to pass normalized `[M, 3072]` BF16 activations directly in registers (`uint4 xu`) across `42` attention->MLP and `38` MLP->next-layer/head boundaries (`-80` launches/step, `-4.7 MB/tok` DRAM traffic, `0-ULP`).
   - Fuses `GateLinear(3072 -> 512)` + `topk16_sigmoid_bias_512` into `16`-CTA `router_gemm_topk16_512_bf16` (`-41` launches/step, `0-ULP` `BM=16`/`BM=64` batch-invariant) and overlaps `L1, 11, 21, 31` `engram_lookup_norm_bf16` on a CUDA-Graph fork-join auxiliary stream behind `L0, 10, 20, 30` MLP RoCE wire wait.
3. **Commit 3 — In-Graph `DFly2.1` Dual-RMSNorm Concat, TP=2 Rank-Identical Survival-Gated `dfly_out_proj_add_top2_ptpc_bf16` & `8 MiB` L2 Persistence**:
   - Fuses `LogitCorrection` `[hidden_norm ; embed_norm]` into 1-launch `dfly_lc_dual_rmsnorm_cat_bf16` and replaces `slot_scale + out_proj + cast + dfly_local_add_top2_bf16` (`4` launches + `[B, 60416]` `local_delta` DRAM write/read) with `64`-CTA `8`-lane sub-warp `dfly_out_proj_add_top2_ptpc_bf16` pinned in an `8 MiB` L2 persisting window (`set_stream_l2_persisting_hy41`).
   - Gates `step >= max(2, AV_MIN_DRAFTS)` `out_proj` (`7.73 MB/slot`) DRAM reads in-graph via `dfly_conf_survival_gate_f32` whenever all active rows fall below `SPARK_HY41_AV_MIN_SURVIVAL` (`0.08`), cutting `~280` decode kernel launches/step across Track A while keeping `16 B/req` SparkNet collectives `100%` rank-synchronized.

### Wave 11 Step 1 — Low-Risk Immediate Prefill Recovery (`SPARK_HY41_ASYNC_DIRECT_MESH_RS=1`, `ENGRAM_SP_ALL2ALL=1`, `SP_FINAL_TAIL_GATHER=1`, `SUBCHUNK_M=8192`, `MLA_BMM_W8A16_MAX_M=128`)
- **Zero-SM DirectMesh Overlapped MoE ReduceScatter**: Restores asynchronous `1,536d` MoE ReduceScatter overlap behind `shared_experts` when `half_bytes > 4 MiB` (`24.0 MiB` at `16K`) via `DirectMesh.p2p_exchange_many_async` (`ROCE_MESH_OP_P2P_TP2`) + direct BF16 `torch.add(r0, r1, out=out)` (`-38 ms/16K` wire + `-5.9 GB` FP32 scratch DRAM).
- **`FlashEngram` `1/20` Pre-`proj` P2P All-to-All**: Replaces post-`proj` `[M, 15360]` ReduceScatter (`1,006.6 MB` wire across `L1,11,21,31` + `503.3 MB` peak buffer) with pre-`proj` `[M/2, 768]` P2P All-to-All (`50.3 MB` wire, `-95%`) + local `[M/2, 1536 -> 15360]` `W8A8` `proj` (`+45.0 MiB/rank` peer shard).
- **Layer-41 Selective Tail + `logits_indices` Gather**: Skips full-sequence `[16384, 3072]` (`100.7 MB`) Layer-41 AllGather when `prompt_logprobs` is inactive, gathering only `<=64` tail rows/req + explicit `logits_indices` (`0.78 MB` at `C=1`, `0-ULP` bit-exact, `0` CPU syncs).
- **Unified `K=16384` SWA 64h `o_proj` (`0 B` UMA Delta) & `SUBCHUNK_M=8192`**: Replaces 2-split `[m_half, 8192]` `o_proj` GEMMs + residual scratch RMW with 1 contiguous `K=16384` `fused_sigmoid_gate_mul_fp8_quant_bf16` + 1 `K=16384` `cutlass_scaled_mm` (`-180` launches & `-4.53 GB` DRAM RMW across 30 SWA layers, `0 B` extra UMA via 16B row-strided `w_stride_n` PTPC decode views).
- **`SPARK_HY41_MLA_BMM_W8A16_MAX_M=128`**: Routes `M > 128` Sparse MLA (`seq > 2048`) prefill `W_UK_T` / `W_UV` projections to `1x dequant_fp8_rowscale_bf16 + cuBLAS bmm` while preserving 4-stage `mla_uk_cat_w8a16_bf16` / `mla_uv_w8a16_bf16` for `M <= 128` decode (subsequently restored to `0` after `BM=64` fused `mla_uk_cat`/`mla_uv` verification).

---

## 8. Wave 13 Measured Baseline & Wave 14 Silicon Prefill Bottleneck Audit (`wave13` `eb6b416`, `1,989 MHz` Locked)

- **Wave 13 Measured (`1,989 MHz` GPU / `3,000 MHz` CPU Locked)**:
  - **Decode (`PROFILE=fast`, `T=0.9, top_p=1.0`)**: **`145.71 tok/s` 12-cell median geomean** (`structured`: `139.6 / 232.3 / 393.0 / 639.6`, `code`: `83.1 / 123.7 / 177.6 / 252.2`, `prose`: `33.8 / 59.0 / 87.9 / 139.3 tok/s`).
  - **Quality (`PROFILE=reference`, `W4A8` Prefill MoE)**: `19,574`-tok Teacher-Forced **`Bounded KLD = 0.057393 nats <= 0.066` PASS**.
  - **Prefill (`4K..128K` Calibrated)**: `PROFILE=fast` warm **`4,360.5` (`4K`) / `4,240.2` (`8K`) / `3,846.4` (`16K`, `4,292 ms` pure GPU) / `3,764.4` (`32K`) / `3,216.8` (`64K`) / `2,905.6 tok/s` (`128K`)**; `PROFILE=reference` **`3,946.0 / 3,753.4 / 3,522.6 / 3,473.1 / 2,887.5 / 2,439.1 tok/s`**.
- **Remaining `~1,010 - 1,210 ms` `16K` Prefill Gap (`4,292 ms -> ~3,080 - 3,280 ms` = `5,000 - 5,330+ tok/s`): Four Clean-Silicon Verified Bottlenecks** (full data in [docs/sessions/2026-12-26-wave13-results-and-wave14-prefill-bottlenecks.md](sessions/2026-12-26-wave13-results-and-wave14-prefill-bottlenecks.md)):
  1. **Un-subchunked `cutlass_scaled_mm` when `residual is None` (`sm121_ops.py:2487`, `-262 ms` @ `16K`, `-2,100+ ms` @ `128K`, `0-ULP`)**: Monolithic `M=8,192` thrashes GB10's `24 MiB` L2 (`79.9 - 101.3 TFLOP/s`); unconditional `out[s:e]` subchunking at the measured global optimum **`SUBCHUNK_M = 1024`** lifts sustained Cutlass throughput to **`150.7 TFLOP/s` (`77.1%` of `195.5 TFLOP/s` peak)** (`1,020.8 -> 758.3 ms`).
  2. **`12`-Layer Sparse MLA Non-SP Fallback + `25% / 75%` Causal `IndexPool` Skew (`-500 ~ -650 ms` @ `16K`, `-6.5 ~ -9.0 s` @ `128K`, `+0.393 GiB/rank`)**: Adding `32h` Sparse SP Full-Heads (`1,408 B/tok` `[kv_c|k_pe|idx_key]` gather = `-88.5%` wire, `32h` `sink_mla_extend_bf16` `651 -> 405-464 ms`, and Complementary Quarter-Split `[0:M/4) U [3M/4:M)` vs `[M/4:3M/4)` balancing causal `IndexPool` work `50% / 50%` instead of `25% / 75%`).
  3. **Synchronous Global `A_sf` / `A_sfa32` Stalls in `moe_w4a4_bn128_hy41_kernel` & `moe_w4a8_mxf8_1x_bn128_hy41_kernel` (`csrc/hy41_sm121_ops.cu:14050, 14331`, `-180 ~ -250 ms` @ `16K`, `0-ULP`, `0 B` spills)**: Preloading `smSFA_all[64][K_STEPS]` once before the `ko` loop via coalesced `16 B` `cp.async` cuts `BM=64` (`2` CTAs/SM, `102/105` regs) MoE GEMM time by **`-25.3%` (`29.54 -> 22.08 ms/L`)**, beating `BM=128` (`27.69 ms/L`, `1` CTA/SM).
  4. **Post-KV `num_tokens = 2,560` (`seq > 2,048`) Startup Dummy Warmup (`startup_accel.py:422`)**: Eliminates `1.3 - 6.5 s` first-request Triton/DeepGEMM/Cutlass JIT spikes (`4K` cold `2.425 s` -> warm `1.124 s`).
