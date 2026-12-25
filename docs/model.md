# Tencent Hy4.1-flash Model Facts

Based on checkpoint headers (`tencent/Hy4.1-flash`, `tencent/Hy4.1-flash-INT4`, `Xylolabs/Hy4.1-flash-NVFP4`) and upstream `vllm/models/hy_v4_flash/` (`2026-12-25`).

## Layer Structure

- `42` layers = `1` dense (`L0`) + `41` LatentMoE (`L1..L41`). `hidden_size = 3,072`, `vocab_size = 120,832` (standard FP32-accumulated `ParallelLMHead`, no `multimax`).
- **Hybrid MLA Attention (`q_lora=1024, kv_lora=512, qk_nope=192, qk_rope=64, v=256`, `linear_gate`, `learnable_sink`, `post_proj_norm`, no VHA)**:
  - `30` **SWA MLA** layers (`64` heads, `sliding_window = 512`, RoPE base `10,000`).
  - `12` **Sparse MLA** layers (`L0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41`; `32` heads, `top-2048`, RoPE base `10,000,000`) + `12` **IndexPool** compressed indexers (`ratio = 4`, `16h × 128d`, `group_topk = 512 -> candidate_topk = 2,048`).
- **iHC (Identity Hyper-Connections)**: `hc_mult = 4`, `N = 8` (`pre` + `post` gates only, `comb = I_4`, no 20-iter Sinkhorn loop). `HYV4FlashModel` carries pending MLP posts in `IHCCarry(mlp_out, residual, post_gates)` across layers, folding before `engram_layer` on Engram layers.
- **LatentMoE**: `3072 -> 1536` latent -> `E = 512, top-16` routed experts (`I_moe = 1536`, Clamped SwiGLU `swiglu_limit = 10.0`, single sigmoid + `e_score_correction_bias`) + `1` shared expert -> `1536 -> 3072` (`combine_output_norm`).
- **Engram N-gram Embeddings**: `4` layers (`config` 1-based `[2, 12, 22, 32]` -> 0-based `L1, 11, 21, 31`), `16` hash heads (`8` bigram + `8` trigram, `dim = 96`, `~165.0M` rows/layer, `63.36B` params). Sharded by `TP` (`8` heads/rank at `TP=2`). Per-row FP8 (`F8_E4M3 [N, 96]` + `BF16` `weight_scale_inv [N]`) = `60.24 GiB` total (`30.12 GiB/rank` at `TP=2`, KL delta `+0.0001`).
- **DFly2.1 Speculative Drafter**: `5` dense MLA layers (`I = 9216, 32h`), `block_size = 8` (`k = 7`), sharing KV and sparse indices with target layers `[25, 29, 33, 37, 41]` (`0 B` extra KV), plus `logit_correction` (`rank = 128, 7` slots) and `confidence_head`.
- **Vision**: `27`-layer SigLIP2-So400m ViT (`0.43B`, `H=1152`, `2×2` spatial merge, interleaved MRoPE `[12, 10, 10]`).
- **Chat Template Constraint**: `reasoning_effort` strictly accepts `'no_think'` or `'high'` only (any other value or `None` raises a Jinja exception).
