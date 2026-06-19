# Remote ROCm Quickstart

This repository should be uploaded after local preparation has produced `data/processed`.

## 1. Install Python Dependencies

```bash
pip install -r requirements.txt
pip install vllm
```

Use the ROCm-compatible vLLM installation method required by the remote server image.

## 2. Start Qwen2.5-14B-Instruct

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /models/Qwen2.5-14B-Instruct \
  --served-model-name Qwen2.5-14B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.88
```

If the API endpoint differs, edit `configs/rocm_platform.yaml`.

## 3. Smoke Test

```bash
python -m src.benchmark.run_end2end \
  --config configs/rocm_platform.yaml \
  --input data/benchmark/sample_tasks.jsonl \
  --output benchmark/results/smoke.csv \
  --limit 1 \
  --continue-on-error
```

## 3.1 Add New Knowledge After Upload

If a new manual, paper, code file, or error-pattern file is uploaded on the remote server, append it to the processed corpus with:

```bash
python -m src.kb_ingest.ingest_cli \
  --input uploads/new_file.pdf \
  --output data/processed \
  --merge-existing \
  --build-index
```

The ingester auto-detects manual, paper, code, error-pattern, ROCm document, and markdown files. Use `--doc-type` only when you need to override the detector.

## 4. Demo And Full Benchmark

```bash
bash deployment/run_demo.sh
bash deployment/run_benchmark.sh
```

## 5. Profiling

```bash
python -m src.runtime.rocm_env
bash deployment/run_profile.sh
```

Collect `benchmark/results/`, screenshots of GPU utilization, and the vLLM startup log for the final report.
