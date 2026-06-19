# ROCm-FPGA Research Engine

面向中国研究生电子设计竞赛 AMD ROCm 赛题二的 FPGA/HLS 科研设计 Agent 系统。

本项目不是普通的 RAG 问答助手，而是一个面向 FPGA/HLS 工程任务的可验证闭环系统：它将多源知识检索、14B/32B 大模型推理、HLS/C++ 代码生成、pragma 与规则检查、错误诊断、自动修复、运行 artifact 留存和 ROCm 多卡性能实验连接起来，用于证明 AMD ROCm 软件生态与 Radeon PRO 多 GPU 平台在 AI for EDA 场景中的工程价值。

## Highlights

- **FPGA/HLS Agent 闭环**：支持论文检索、官方手册查询、HLS 代码生成、代码解释、综合错误诊断、设计建议和知识图谱查询。
- **Evidence Pack 机制**：每次任务保留输入、检索证据、模型输出、生成代码、verifier 报告、repair history、metrics 和 final output，便于复现与答辩展示。
- **ROCm 多卡实验主线**：支持 14B 单模型、14B 8GPU task-parallel、32B tensor parallel 和服务层推理加速实验。
- **HLS Verifier 与 Repair Loop**：对 HLS/C++ 输出进行语法、pragma、接口、规则和错误模式检查，并支持修复循环。
- **可持续知识库入库**：支持 PDF、Markdown、代码、错误模式、ROCm 文档等不同类型资料的分流解析和索引构建。
- **比赛演示 UI**：Gradio 双栏界面，左侧用于模型/工具/知识库控制，右侧展示 GPT-like 对话和 Claude Code-like execution trace。

## Key Experimental Results

> 模型权重与远程运行数据包不随仓库提交。以下结果来自 ROCm 远程平台的有效实验记录。

| Experiment | Result | Purpose |
| --- | ---: | --- |
| 14B full50 benchmark | 46 / 50 passed, 92.00% | 验证 14B 主模型的端到端 Agent 能力 |
| 8GPU task-parallel | about 6.05x speedup | 展示 Radeon PRO 多卡并行执行价值 |
| 32B TP matrix | TP1 OOM, TP2/TP4/TP8 success | 展示多卡 tensor parallel 与显存边界 |
| 32B TP8 hard subset | 12 / 12 passed | 证明更大模型处理 hard cases 的能力 |
| 32B TP8 rescue failed4 | 4 / 4 passed | 救回 14B 失败任务 |
| 14B serving acceleration | 75.08 -> 501.33 tokens/s, about 6.68x | 展示 ROCm/vLLM 服务层优化 |
| 32B serving acceleration | 36.49 -> 254.01 tokens/s, about 6.96x | 展示大模型多卡推理优化 |

## Repository Layout

```text
fpga-knowledge-agent/
  src/
    agent/               # Agent orchestration, routing, tools, verifier/repair flow
    benchmark/           # End-to-end benchmark runners and metrics
    kb_ingest/           # Typed ingestion pipeline and processed corpus builders
    llm/                 # vLLM/OpenAI-compatible and mock clients
    retrieval/           # Evidence pack and hybrid retrieval
    runtime/             # ROCm environment/profiling helpers
    service/             # Service-layer schemas and app service
    ui/                  # Gradio competition cockpit
    verifier/            # HLS/C++ syntax, pragma and rule checkers
  scripts/
    run_8gpu_benchmark.py
    run_prefix_cache_benchmark.py
    run_profile_suite.py
    run_vllm_sweep.py
    summarize_inference_accel.py
    start_ui_local.ps1
  configs/
    benchmark.yaml
    rocm_platform.yaml
    model_parallel_14b.yaml
    model_parallel_large.yaml
    tp_dp_experiment_matrix.yaml
  config/
    settings.yaml
    settings_rocm.yaml
    prompts/
  data/
    benchmark/           # 50-task FPGA/HLS benchmark and demo cases
    raw/                 # Small structured seed data such as error patterns
    code_samples/        # Lightweight code samples for local retrieval tests
  docs/                  # Architecture and operation documents
  plan/                  # Competition planning and execution notes
```

Large generated assets are intentionally excluded from Git:

- model weights under `models/`
- Chroma/vector databases
- downloaded PDFs and manuals
- remote ROCm result bundles
- generated analysis figures and TIFF/PDF exports
- logs, runs and local session files

## Quick Start: Local UI

The local UI is used for demo recording, knowledge upload, tool routing and interaction flow visualization. It does not require a local ROCm GPU.

### Windows / conda

```powershell
cd D:\agent\fpga-knowledge-agent
.\start_ui_local.bat
```

or:

```powershell
cd D:\agent\fpga-knowledge-agent
powershell -ExecutionPolicy Bypass -File .\scripts\start_ui_local.ps1
```

Open:

```text
http://127.0.0.1:7860
```

Change port:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_ui_local.ps1 -Port 7861
```

## Quick Start: Python Environment

```bash
conda create -n agent_dev python=3.10 -y
conda activate agent_dev
pip install -r requirements.txt
```

Check basic imports:

```bash
python -m py_compile src/ui/app.py src/agent/agent.py src/benchmark/run_end2end.py
```

## Build or Update the Knowledge Base

Build a processed local corpus:

```bash
python -m src.kb_ingest.ingest_cli \
  --input data \
  --output data/processed \
  --doc-type all \
  --reset \
  --build-index
```

Incrementally add a new document:

```bash
python -m src.kb_ingest.ingest_cli \
  --input uploads/new_file.pdf \
  --output data/processed \
  --merge-existing \
  --build-index
```

The ingestion router detects document types such as `paper`, `manual`, `code`, `error_pattern`, `rocm_doc` and `markdown`, then applies the corresponding chunking, metadata and indexing strategy.

## Run a Local Mock Benchmark

Use mock LLM mode to verify the benchmark pipeline before uploading to a ROCm server:

```bash
python -m src.benchmark.run_end2end \
  --config configs/benchmark.yaml \
  --input data/benchmark/sample_tasks.jsonl \
  --output benchmark/results/sample_results_processed.csv
```

## ROCm Remote Platform Workflow

The ROCm platform is remote. The local repository prepares code, benchmark data, configs, UI and scripts; model serving and profiling are executed on the remote ROCm environment.

Typical remote flow:

1. Upload the project package without model weights.
2. Start vLLM/OpenAI-compatible model service for 14B or 32B.
3. Check ROCm environment and visible GPUs.
4. Run end-to-end FPGA/HLS benchmark.
5. Run task-parallel or tensor-parallel scaling tests.
6. Run prefix-cache / chunked-prefill serving acceleration tests.
7. Collect CSV/JSON/Markdown artifacts and ROCm resource logs.

Example benchmark command:

```bash
python -m src.benchmark.run_end2end \
  --config configs/rocm_platform.yaml \
  --input data/benchmark/fpga_hls_tasks.jsonl \
  --output benchmark/results/e2e_results.csv
```

## Demo Prompts

Good prompts for video recording and live demonstration:

```text
生成一个带 m_axi 和 s_axilite 接口的 Vitis HLS vector add kernel，并解释 pragma。
```

```text
查询 DATAFLOW、PIPELINE、ARRAY_PARTITION 在 HLS 中的区别和使用风险。
```

```text
分析一段 HLS 代码为什么无法达到 II=1，并给出修复建议。
```

```text
围绕 FPGA Transformer 加速器，给出论文调研、架构方案和 HLS 实现路线。
```

## Engineering Notes

- Public repository code should not include model weights, large ROCm logs, downloaded manuals or private experiment bundles.
- For ROCm experiments, update `configs/rocm_platform.yaml` or environment variables to point to the active vLLM endpoint.
- If the local UI cannot connect to a live model server, it will still show routing, fallback status and the execution trace for demo purposes.
- Final competition evidence should be reported from valid ROCm result folders, not from failed debug runs caused by model name, port or context-length mismatch.

## License

This repository is prepared for research and competition demonstration. Check the licenses of external models, papers, manuals and code samples before redistribution.
