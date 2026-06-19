# ROCm vs H100 Summary Table

| platform | gpu_name | backend | model | concurrency | max_tokens | mean_latency_s | p90_latency_s | aggregate_output_tokens_per_second | success_rate | wall_time_s | source_file | evidence_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rocm | W7900_or_remote_ROCm_GPU | vllm_rocm | Qwen2.5-14B-Instruct |  |  |  |  |  |  |  | benchmark/results/platform_compare/rocm_single_card/*_summary.json | missing, need rerun |
| cuda | H100 | vllm_cuda | Qwen2.5-14B-Instruct |  |  |  |  |  |  |  | benchmark/results/platform_compare/h100_baseline/*_summary.json | missing, need rerun |
