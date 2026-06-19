# FPGA Knowledge Agent 竞赛驾驶舱升级说明

## 目标

本项目面向第二十一届中国研究生电子设计竞赛 AMD 专项赛题一，定位为运行在 AMD 锐龙 AI MAX+ 平台上的端侧 FPGA/EDA 知识智能体。升级目标是让系统在 UI、报告、评测和知识库更新中明确展示：

- 本地部署与隐私保护
- AMD AI MAX+ 平台适配
- CPU/GPU/NPU/UMA 异构分工
- RAG 检索深度与可解释来源
- Agent 多工具协同
- Benchmark 与可持续知识库更新

## 已新增模块

- `src/utils/system_monitor.py`
  - CPU、内存、GPU、NPU、LLM endpoint、embedding、RAG index 状态检测
  - 所有硬件探测均带 fallback，不会因命令不存在导致 UI 崩溃

- `src/rag/retrieval_trace.py`
  - 定义 `RetrievalTrace` 与 `TraceResult`
  - 用于 Dense / BM25 / RRF / rerank / final context 可视化

- `src/benchmark/metrics.py`
  - 统一保存 benchmark 指标
  - 输出 `data/benchmark/latest_metrics.json`
  - 输出 `data/benchmark/history.jsonl`
  - 输出 `data/benchmark/summary.md`

## 已增强模块

- `src/rag/retriever.py`
  - `search(..., return_trace=True)` 可返回 `(hits, trace)`

- `src/agent/intent_router.py`
  - 增加竞赛 intent：
    - `paper_search`
    - `doc_qa`
    - `code_analysis`
    - `code_generation`
    - `design_advice`
    - `synthesis_diagnosis`
    - `report_generation`
    - `benchmark_query`
    - `knowledge_update`
    - `multi_tool_research`
  - 支持 top-3 候选、置信度、证据、推荐工具链

- `src/rag/auto_update.py`
  - 支持三种模式：
    - `discover_only`
    - `download_only`
    - `ingest`
  - 支持 ArXiv / Semantic Scholar / Crossref 兜底
  - 支持 `data/pending_review/`
  - 支持 `data/update_history.jsonl`

- `scripts/evaluate.py`
  - 输出 benchmark JSON/JSONL/Markdown
  - 记录 intent routing、端到端延迟、answer length、citation count、tool count、success/failure

- `src/ui/app.py`
  - 增加 AMD Platform Status
  - 增加 Local Inference Evidence
  - 增加 CPU/GPU/NPU/UMA 分工说明
  - 增加 Benchmark 摘要
  - 增加 Privacy & Security 面板
  - Full Report 增加硬件分工、本地部署、隐私安全、资源估计章节

## 真实检测与 fallback/demo 说明

### 真实检测

- CPU 与内存：若安装 `psutil`，读取真实利用率、核心数、内存占用
- RAG index：通过 ChromaDB 读取真实 collection 数和 chunk 数
- LLM endpoint：读取 `config/settings.yaml` 并尝试访问 `/health`
- GPU：优先探测 `rocm-smi`，其次 `vulkaninfo`，其次 `clinfo`
- NPU：优先探测 `xrt-smi` / `xbutil`，其次 ONNX Runtime providers

### fallback/demo

- 当前环境未检测到 AMD GPU/NPU 工具时，UI 会显示 `not_detected` 或 `simulation`
- 当前 LLM endpoint 若为远程地址，UI 会标注 `Remote Fallback`
- NPU embedding 当前是部署目标，未完成真实 Ryzen AI EP 加速前不能写成已完成

## 启动命令

```powershell
cd D:\agent\fpga-knowledge-agent
conda run -n agent_dev python src\ui\app.py
```

打开：

```text
http://127.0.0.1:7860
```

## 测试命令

```powershell
cd D:\agent\fpga-knowledge-agent
conda run -n agent_dev python -m py_compile src\ui\app.py src\utils\system_monitor.py src\rag\retrieval_trace.py src\benchmark\metrics.py
conda run -n agent_dev python scripts\update_knowledge.py --mode discover_only --max 1 --max-keywords 1
conda run -n agent_dev python scripts\evaluate.py --limit 3
```

## NPU embedding 部署路线

1. 导出 embedding 模型到 ONNX
   - 模型：`BAAI/bge-large-zh-v1.5` 或轻量版 `bge-small-zh-v1.5`
   - 输入：token ids、attention mask
   - 输出：sentence embedding

2. 量化
   - 使用 ONNX Runtime quantization 或 Ryzen AI 推荐流程
   - 优先 INT8 动态/静态量化
   - 保留 CPU baseline 精度对比

3. Ryzen AI / Vitis AI EP 适配
   - 安装 Ryzen AI SDK
   - 检查 ONNX Runtime providers 是否包含 VitisAI / DML / NPU 相关 provider
   - 将 `EmbeddingModel` 增加 ONNX backend

4. 接入项目
   - `config/settings.yaml` 增加：
     - `embedding.backend: cpu|gpu|npu|onnx`
     - `embedding.onnx_path`
     - `embedding.provider`
   - `src/models/embedding.py` 根据 backend 选择 sentence-transformers 或 ONNX Runtime

5. 实验
   - CPU embedding latency
   - NPU embedding latency
   - recall@k 对比
   - end-to-end latency 对比
   - 能效说明

## 下一步建议

1. 将 LLM endpoint 从远程 vLLM 切换到本地 llama.cpp Vulkan/ROCm。
2. 完成 ONNX embedding backend。
3. 将 `RetrievalTrace` 接入每个工具输出，UI 展示真实 Dense/BM25/RRF/rerank 结果。
4. 增加 synthesis report parser，解析 LUT/FF/BRAM/DSP/II/latency。
5. 为 Demo 准备 3 个固定问题和截图流程。
