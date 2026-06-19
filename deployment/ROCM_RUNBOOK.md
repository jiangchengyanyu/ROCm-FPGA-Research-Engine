# ROCm Runbook

Use this checklist after uploading the prepared repository to the ROCm server.

## 1. Prepare config

The local side should already contain:

- `data/processed/*.jsonl`
- `data/processed/indexes/*`
- `data/benchmark/*.jsonl`
- `configs/rocm_platform.yaml`

Update `configs/rocm_platform.yaml` only if the vLLM endpoint or model path changes:

- `model.base_url`
- `model.model_name`
- `model.model_path`

## 2. Start Qwen2.5-14B-Instruct service

Example vLLM command, adjust model path and ROCm image/environment as needed:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/Qwen2.5-14B-Instruct \
  --served-model-name Qwen2.5-14B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.88
```

## 3. Smoke test

```bash
python -m src.benchmark.run_end2end \
  --config configs/rocm_platform.yaml \
  --input data/benchmark/sample_tasks.jsonl \
  --output benchmark/results/smoke.csv \
  --limit 1 \
  --continue-on-error
```

## 4. Run demo cases

```bash
bash deployment/run_demo.sh
```

## 5. Run full benchmark

```bash
bash deployment/run_benchmark.sh
```

## 6. Run profiling

```bash
bash deployment/run_rocm_profile.sh
```

## 7. Collect outputs

Copy back:

- `benchmark/results/demo_results.csv`
- `benchmark/results/e2e_results.csv`
- `benchmark/results/*.summary.json`
- `benchmark/results/profile/*`
- screenshots of `rocm-smi` or dashboard output
