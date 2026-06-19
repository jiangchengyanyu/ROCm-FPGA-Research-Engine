# ROCm vs H100 Platform Comparison Report

H100 is used as a high-end CUDA reference baseline. In this project, ROCm evidence is collected on the remote website-access ROCm platform, while H100 evidence is collected from a local LAN CUDA/H100 server through an OpenAI-compatible vLLM endpoint.

The ROCm competition value is not a claim that ROCm single-card latency always exceeds H100. The value is that the AMD ROCm platform completes reproducible Qwen2.5-14B serving, concurrent serving, task-level multi-GPU scaling, ROCm profiling, VRAM stress testing, and the FPGA/HLS Agent engineering loop.

This report never hides failed tasks. Missing files are shown as `missing, need rerun`.

## Summary Table

| platform | gpu_name | backend | model | concurrency | max_tokens | mean_latency_s | p90_latency_s | aggregate_output_tokens_per_second | success_rate | wall_time_s | source_file | evidence_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rocm | W7900_or_remote_ROCm_GPU | vllm_rocm | Qwen2.5-14B-Instruct |  |  |  |  |  |  |  | benchmark/results/platform_compare/rocm_single_card/*_summary.json | missing, need rerun |
| cuda | H100 | vllm_cuda | Qwen2.5-14B-Instruct |  |  |  |  |  |  |  | benchmark/results/platform_compare/h100_baseline/*_summary.json | missing, need rerun |


## Interpretation Rules

- Do not claim pure single-request optimized mode gives significant speedup unless reproduced evidence supports it.
- Treat 8 GPU results as task-level data parallelism, not one 8-GPU chatbot.
- Treat LoRA and HIP/MaxSim as prepared or smoke-test evidence unless real remote metrics prove quality/performance gains.
