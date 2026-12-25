# spark-hy41 — Working Guidelines

- **Language**: Write all repository documentation, session logs, plans, comments, and commit messages in **100% English** (keep Korean only inside benchmark/test prompt fixtures).
- **Benchmarking**: Always run engine tuning and modification benchmark comparisons with unlocked GPU and CPU clocks (`nvidia-smi -rgc` and full `cpuinfo_max_freq` / `performance` governor on `spark-head` and `spark-worker`), never capped clocks.
- **Logging**: Add one session log per session under `docs/sessions/`. Record verified kernel timings in `docs/kernel-map.md` and rejected attempts in `docs/rejected.md`.
- **Base image & thin overlay**: Build on top of the public ARM64 `vllm/vllm-openai:hy41-flash` image and keep `overlay/vllm/` + `patches/vllm/` minimal and surgical (GLP v1-v4 steering, `SparkNet v0.9.4` DirectMesh, on-load `DFly2.1` quantization, and GB10 SM121 kernels).
