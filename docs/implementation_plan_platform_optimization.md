# Platform Optimization and H100 Comparison Implementation Plan

## 1. Current Capabilities

The project already has a robust ROCm-FPGA Research Engine foundation:

- Processed FPGA/HLS knowledge base in `data/processed`.
- Benchmark tasks and demo cases in `data/benchmark`.
- Agent pipeline with Evidence Pack retrieval, HLS/C++ generation, verifier report, repair history, run manifest, and metrics.
- Result collection and final report scripts:
  - `scripts/collect_rocm_results.py`
  - `scripts/make_paper_tables.py`
  - `scripts/generate_final_report.py`
- Remote ROCm scripts for preflight, demo, full benchmark, profiling, 8 GPU task-level parallelism, LoRA smoke, vLLM sweep, VRAM stress, and MaxSim benchmark.
- Evidence inventory with graceful `missing, need rerun` handling.

## 2. Missing Capabilities

This round focuses on platform-level evidence rather than Agent logic changes. Missing items are:

- A unified cross-platform benchmark schema for ROCm and H100/CUDA vLLM endpoints.
- H100 baseline scripts that do not assume an H100 is available.
- ROCm single-card serving sweep with concurrency/max_tokens/prompt_type dimensions.
- ROCm 1/2/4/8 GPU task-level scaling wrapper.
- Automatic ROCm vs H100 report generation.
- Plot/figure data generation without hard dependency on matplotlib.

## 3. Scripts That Must Not Be Broken

Do not break or change the semantics of:

- `scripts/run_8gpu_benchmark.py`
- `deployment/run_8gpu_benchmark.sh`
- `deployment/start_vllm_8gpu.sh`
- `deployment/stop_vllm_8gpu.sh`
- `scripts/collect_rocm_results.py`
- `scripts/analyze_failed_tasks.py`
- `scripts/validate_run_artifacts.py`
- `src.benchmark.run_end2end`

Failure cases must remain visible. Failed tasks are evidence for the engineering loop and must not be hidden or deleted.

## 4. ROCm Single-Card Optimization Plan

The ROCm single-card story should focus on serving behavior, not exaggerated single-request speedup. The valid optimization variables are:

- concurrency
- aggregate output tokens/s
- p50/p90/p99 latency
- prompt type
- max tokens
- max model length
- max_num_seqs
- GPU memory utilization
- TTFT if available in future endpoint logs

Correct answer framing:

> ROCm single-card optimization is mainly a serving-layer throughput study. We do not claim pure single-request optimized mode gives significant speedup. The valuable evidence is how the ROCm/vLLM service behaves under FPGA/HLS Agent workloads with increasing concurrency and long technical prompts.

## 5. ROCm 8 GPU Task-Level Parallel Plan

8 GPU scaling is task-level data parallelism. It is not one chatbot using 8 GPUs for one conversation.

The wrapper should reuse existing 8 GPU scripts and produce a scaling table for 1/2/4/8 workers. Each worker connects to a separate local vLLM endpoint.

Important binding rule:

```bash
ROCR_VISIBLE_DEVICES=$i HIP_VISIBLE_DEVICES=0
```

Do not use:

```bash
ROCR_VISIBLE_DEVICES=$i HIP_VISIBLE_DEVICES=$i
```

## 6. H100/CUDA Comparison Plan

H100 is introduced only as a high-end CUDA reference baseline. In the current setup, the H100 machine is a local LAN server, while the ROCm platform is a remote website-access platform. The default H100 workflow is therefore endpoint mode: connect to an existing OpenAI-compatible vLLM service through `LLM_BASE_URL`. Only use `START_SERVER=1` when running the deployment script directly on the H100 server.

The goal is not to prove ROCm single-card performance always exceeds H100. The goal is to validate the same FPGA/HLS Agent serving workload under two software stacks:

- AMD ROCm + vLLM
- CUDA/H100 + vLLM

Correct answer framing:

> The competition value on ROCm is reproducible Qwen2.5-14B serving, concurrent serving, task-level multi-GPU scaling, ROCm profiling, VRAM stress testing, and the complete FPGA/HLS Agent engineering loop.

## 7. Result File Schema

Cross-platform detail CSV:

- `request_id`
- `prompt_type`
- `prompt_tokens_est`
- `output_tokens_est`
- `latency_s`
- `success`
- `error`

Cross-platform summary JSON:

- `platform`
- `gpu_name`
- `backend`
- `model`
- `dtype`
- `max_model_len`
- `max_num_seqs`
- `concurrency`
- `max_tokens`
- `num_requests`
- `wall_time_s`
- `mean_latency_s`
- `p50_latency_s`
- `p90_latency_s`
- `p99_latency_s`
- `aggregate_output_tokens_per_second`
- `success_rate`
- `failed_count`
- `token_count_method`
- `evidence_status`

If the endpoint is unavailable, scripts must still create detail and summary files with `endpoint_unavailable`.

## 8. Final Defense Tables

Required table:

`docs/tables/table_rocm_vs_h100.md`

Columns:

- platform
- gpu_name
- backend
- model
- concurrency
- max_tokens
- mean_latency_s
- p90_latency_s
- aggregate_output_tokens_per_second
- success_rate
- wall_time_s
- source_file
- evidence_status

The table must show missing evidence explicitly.

## 9. Implementation Order

1. Add `configs/platform_compare_rocm.yaml` and `configs/platform_compare_h100.yaml`.
2. Add `scripts/benchmark_cross_platform.py`.
3. Add `scripts/compare_rocm_h100.py`.
4. Add `scripts/plot_platform_results.py`.
5. Add deployment wrappers:
   - `deployment/run_h100_baseline.sh`
   - `deployment/run_rocm_single_card_sweep.sh`
   - `deployment/run_rocm_8gpu_scaling.sh`
6. Fix GPU binding in `deployment/start_vllm_8gpu.sh`.
7. Generate placeholder reports that mark missing evidence as `need rerun`.
8. Package everything without including `benchmark/results`.

## 10. Files Changed In This Round

Planned files:

- `configs/platform_compare_rocm.yaml`
- `configs/platform_compare_h100.yaml`
- `scripts/benchmark_cross_platform.py`
- `scripts/compare_rocm_h100.py`
- `scripts/plot_platform_results.py`
- `deployment/run_h100_baseline.sh`
- `deployment/run_rocm_single_card_sweep.sh`
- `deployment/run_rocm_8gpu_scaling.sh`
- `deployment/start_vllm_8gpu.sh`
- `docs/tables/table_rocm_vs_h100.md`
- `docs/paper_assets/platform_comparison_report.md`
- `docs/paper_assets/platform_figures.md`

## 11. Platform Access Boundary

- ROCm: remote website platform. All ROCm/vLLM/model/profiling/multi-GPU evidence must be produced there.
- H100: local LAN CUDA server. Prefer connecting to the H100 vLLM endpoint from the local network.
- Local workstation: code preparation, data preparation, unavailable-endpoint validation, report generation, and packaging only.

Recommended H100 endpoint command:

```bash
export LLM_BASE_URL=http://<H100_LAN_IP>:9000/v1
export START_SERVER=0
bash deployment/run_h100_baseline.sh
```
