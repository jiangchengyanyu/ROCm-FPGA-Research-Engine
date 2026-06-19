# Model Parallel ROCm Evidence Report

## Role in the Competition Story

This enhancement separates two different multi-GPU capabilities. Data parallelism shards FPGA/HLS benchmark tasks across multiple vLLM services and proves batch throughput. Tensor parallelism starts one vLLM service with multiple visible AMD GPUs and proves that one request can consume multiple GPUs. Hybrid TPxDP combines both: each request uses multiple GPUs, while multiple endpoint groups process benchmark shards in parallel.

The report intentionally preserves missing, OOM, and endpoint-unavailable states. These states should be rerun or explained on the remote ROCm platform instead of being hidden.

## Current Evidence Status

- Remote candidate endpoint summary count: 0
- Local validation summary count: 1
- DP evidence status: missing, need rerun
- Local endpoint-unavailable smoke files are validation artifacts only, not final ROCm evidence.

## TP vs DP

# TP vs DP Evidence Table

| Evidence | Mode | Model | GPUs per request | Parallel endpoints | Success | Latency / Wall Time | Tokens/s | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| DP8 benchmark | data_parallel | 14B | 1 | 8 | missing | missing | missing | missing, need rerun |


## Model Feasibility

# Model Parallel Feasibility Table

| Model | Mode | TP | GPU List | Status | Error Sample |
|---|---|---:|---|---|---|
| missing | missing |  |  | missing, need rerun |  |


## Hybrid TPxDP

# Hybrid TPxDP Evidence Table

| Model | Mode | TP | DP Groups | GPU List | Success | Tokens/s | Status |
|---|---|---:|---:|---|---:|---:|---|
| missing | hybrid_tp_dp |  |  |  |  |  | missing, need rerun |


## Remote Run Recommendation

1. Run `bash deployment/preflight_remote.sh` and keep the generated environment report.
2. Run `bash deployment/run_tp_single_task.sh` for a quick TP8 smoke on 14B.
3. Run `bash deployment/run_tp_matrix.sh` for 14B TP2/TP4/TP8 evidence.
4. Set `LARGE_MODEL_PATH` and `LARGE_MODEL_NAME`, then run `bash deployment/run_model_parallel_suite.sh`.
5. Run `python scripts/collect_model_parallel_results.py`, `python scripts/compare_tp_dp.py`, and `python scripts/generate_model_parallel_report.py` after each remote round.
