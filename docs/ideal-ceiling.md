# Hy4.1-flash TP=2 / TP=4 Hardware Roofline Ceilings (DGX Spark GB10)

Anchored against measured GB10 (`sm_121a`) ceilings from `spark-ernie55` (`245 GB/s` raw LPDDR5X stream / `246-325 GB/s` L2-amplified decode, `155 TFLOP/s` FP8 DeepGEMM, `255-289 TFLOP/s` Packed-FP4 MMA, `66.8 TFLOP/s` BF16 cuBLAS, `24 MiB` L2/rank, `~20 GB/s` CX7 RoCE).

## 1. Memory & KV Budget (`TP=2`, `123.18 GiB/rank`)

- `Xylolabs/Hy4.1-flash-NVFP4` (`153.61 GiB` total): `~78.0 GiB/rank` weights (`38.92 GiB` NVFP4 MoE + `30.12 GiB` FP8 Engram + `~8.9 GiB` BF16 Attn/Shared/ViT/DFly/replicated).
- Hybrid SWA recycling (`30` SWA layers fixed at `win=512`, `< 0.15 GiB`) leaves only `12` Sparse MLA (`656 B/tok`) + `12` IndexPool (`33 B/tok`) scaling with context = **`8,268 B/tok/rank` (`8.07 GiB / 1M tokens / rank`)**.
- Steady KV capacity at `TP=2`: `~19-21 GiB/rank` (`~2.35-2.60M` tokens @ `1M` context), expanding to `~22-24 GiB/rank` with on-load FP8 Attn/DFly packing.

## 2. Decode Ceilings (`TP=2`, `DFly2.1 k=7`)

| Concurrency `C` | Expected Unique Experts (`E=512, top-16`) | `NVFP4 + BF16` Dense Bytes / Step | `spark-hy41` (`FP8/BF12` Dense) Bytes / Step (`3,003 / 2,200 MHz`) | `spark-hy41` Throughput Ceiling (`3,003 / 2,200 MHz`) |
| :---: | ---: | ---: | ---: | --- |
| `C=1` | `75.9` | `14.42 GB` (`58.6 ms`) | `10.22 GB` (`41.6` / `43.9 ms`) | `prose`: `45-48` / `43-45`, `code`: `85-92` / `81-86`, `structured`: `132-142` / `125-134 tok/s` |
| `C=2` | `129.6` | `18.79 GB` (`65.5 ms`) | `14.36 GB` (`50.0` / `52.8 ms`) | `code` agg: `~138` / `~131 tok/s` |
| `C=4` | `213.5` | `25.64 GB` (`88.1 ms`) | `20.82 GB` (`71.6` / `74.9 ms`) | `code` agg: `~193` / `~184 tok/s` |
| `C=8` | `327.8` | `34.97 GB` (`107.6 ms`) | `29.64 GB` (`91.2` / `95.6 ms`) | `code` agg: `~303` / `~289 tok/s` |

## 3. Prefill Dual-Roofline Ceilings (`TP=2`, `M/2` SP + FP8 Dense + TileLang L2-Ticket MoE)

- `4K / 8K / 16K / 32K / 64K / 128K / 256K` Raw (`3,003 MHz`): **`~5,300 / 7,080 / 8,400 / 8,840 / 9,020 / 9,010 / 8,810 tok/s`** (`2,200 MHz`: `~4,950 / 6,460 / 7,260 / 7,570 / 7,690 / 7,660 / 7,470 tok/s`).
- Practical target (`85-92%` of dual-roofline): **`7,200 - 8,300 tok/s`** across `16K-128K` on `TP=2`.
