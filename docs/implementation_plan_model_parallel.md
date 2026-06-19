# Model Parallel Enhancement Plan: TP / DP / Hybrid Evidence

## 1. Purpose

This enhancement adds a missing part of the ROCm multi-GPU story: **one task can use multiple GPUs through Tensor Parallel serving**.

The project already has task-level data parallelism:

- 8 independent ROCm/vLLM endpoints
- one GPU per endpoint
- FPGA/HLS benchmark tasks sharded across endpoints
- merged CSV and summary

This is still valuable, but it proves batch throughput, not single-request multi-GPU inference. The new enhancement keeps the existing DP path and adds:

- Single GPU baseline
- Tensor Parallel TP2/TP4/TP8
- Hybrid TPxDP groups, such as TP2-DP4 and TP4-DP2
- 14B model and configurable larger Qwen-family model
- OOM and endpoint failures as explicit evidence, not hidden failures

## 2. Correct Story

The final defense should use this wording:

> We did not rely on only one multi-GPU pattern. For FPGA/HLS benchmark workloads, we use task-level data parallelism to shard benchmark tasks across multiple ROCm/vLLM services and improve system throughput. To show that a single HLS code-generation request can also use multiple AMD GPUs, we add Tensor Parallel experiments using vLLM `--tensor-parallel-size 2/4/8`. For larger Qwen-family models, we further test single-GPU feasibility, TP serving, and TPxDP hybrid serving. This demonstrates that the ROCm platform can support both batch task throughput scaling and single-task multi-GPU model serving.

Do not claim:

- TP8 is always faster than single GPU.
- 14B must use TP8.
- DP8 is one 8-GPU chatbot.
- Large model OOM means failure. OOM is useful feasibility evidence.
- HIP/TP/LoRA improved anything before real remote results exist.

## 3. Model Setup

### 14B Main Model

Environment variables:

```bash
MODEL_14B_PATH=/app/agent/models/Qwen2.5-14B-Instruct
MODEL_14B_NAME=Qwen2.5-14B-Instruct
```

14B is expected to be single-GPU feasible. TP for 14B is mainly used to prove single-task cross-GPU serving capability.

### Larger Qwen-Family Model

Environment variables:

```bash
LARGE_MODEL_PATH=/app/agent/models/<large-qwen-model>
LARGE_MODEL_NAME=<large-qwen-model-name>
LARGE_MODEL_FAMILY=qwen_large
```

Do not hard-code a specific large model repository. The actual model may be Qwen-family 27B/32B or another available large Qwen model on the ROCm platform.

## 4. Multi-GPU Modes

### Single GPU

One vLLM endpoint uses one GPU.

Purpose:

- baseline
- feasibility
- latency and throughput reference

### Data Parallel / Task Parallel

Eight independent endpoints use eight GPUs.

Purpose:

- batch FPGA/HLS benchmark throughput
- wall-time reduction for 50 benchmark tasks
- robust multi-service orchestration

Binding rule:

```bash
ROCR_VISIBLE_DEVICES=$i HIP_VISIBLE_DEVICES=0
```

### Tensor Parallel

One endpoint sees multiple GPUs and runs one model service with:

```bash
--tensor-parallel-size 2
--tensor-parallel-size 4
--tensor-parallel-size 8
```

Purpose:

- one request uses multiple GPUs
- larger model feasibility
- single-task multi-GPU inference evidence

Binding example:

```bash
ROCR_VISIBLE_DEVICES=0,1,2,3
HIP_VISIBLE_DEVICES=0,1,2,3
```

### Hybrid TPxDP

Examples:

- TP2-DP4: four endpoints, each endpoint uses two GPUs
- TP4-DP2: two endpoints, each endpoint uses four GPUs

Purpose:

- each request can use multiple GPUs
- multiple such endpoints can process benchmark shards in parallel
- demonstrates flexible ROCm resource partitioning

## 5. P0 Must-Run Experiments

| Experiment | Model | Mode | Goal | Output |
|---|---|---|---|---|
| `14B_single_gpu_baseline` | 14B | single GPU | Baseline endpoint serving | platform compare summary |
| `14B_data_parallel_8gpu` | 14B | DP8 | Batch benchmark throughput | merged CSV + summary |
| `14B_tp8_single_task` | 14B | TP8 | Prove one request can use 8 GPUs | TP summary |
| `large_single_gpu_feasibility` | large Qwen | single GPU | Check if larger model fits one GPU | success or OOM evidence |
| `large_tp4_single_task` | large Qwen | TP4 | Larger model multi-GPU serving | TP summary |
| `large_tp8_single_task` | large Qwen | TP8 | Larger model 8-GPU serving | TP summary |

## 6. P1 Strong Additions

| Experiment | Goal |
|---|---|
| `14B_tp2_tp4_tp8_sweep` | Compare TP sizes for 14B single-task serving |
| `large_tp2_tp4_tp8_sweep` | Compare larger model TP feasibility |
| `large_hybrid_tp2_dp4` | Four TP2 endpoints process benchmark shards |
| `large_hybrid_tp4_dp2` | Two TP4 endpoints process benchmark shards |

## 7. P2 Optional

| Experiment | Goal |
|---|---|
| `large_long_context_tp8` | Test long context under TP8, record OOM if failed |
| `tp_with_rocprof` | Profile TP8 if rocprof is available |

## 8. Output Directory Standard

All TP and hybrid results should be placed under:

```text
benchmark/results/model_parallel/
```

Expected structure:

```text
benchmark/results/model_parallel/
  logs/
  pids/
  tp_single_task/
  tp_matrix/
  hybrid_tp_dp/
  gpu_samples/
  summaries/
  experiment_matrix.md
  model_parallel_result_index.json
  model_parallel_result_index.md
  tp_dp_comparison_summary.json
  tp_dp_comparison_summary.md
```

Report outputs:

```text
docs/tables/table_tp_vs_dp.md
docs/tables/table_model_parallel_feasibility.md
docs/tables/table_hybrid_tp_dp.md
docs/paper_assets/model_parallel_report.md
```

## 9. Remote ROCm Recommended Order

P0:

```bash
python scripts/print_model_parallel_plan.py
bash deployment/preflight_remote.sh
bash deployment/run_tp_single_task.sh
bash deployment/run_tp_matrix.sh
bash deployment/run_model_parallel_suite.sh
python scripts/collect_model_parallel_results.py
python scripts/compare_tp_dp.py
python scripts/generate_model_parallel_report.py
```

P1:

```bash
export HYBRID_MODE=tp2_dp4
bash deployment/run_hybrid_tp_dp_benchmark.sh

export HYBRID_MODE=tp4_dp2
bash deployment/run_hybrid_tp_dp_benchmark.sh
```

## 10. Local Boundary

Local machine only prepares code, configs, reports, and fallback validation. It must not be used as ROCm evidence.

