# ROCm 实现方式与整体架构说明

## 1. 当前定位

`ROCm-FPGA Research Engine` 当前的 ROCm 实现方式不是把项目做成一个普通问答助手，而是把远程 AMD ROCm 平台作为 **14B 模型服务、Agent 批量评测、并发 serving、多卡任务级并行、profiling 与证据采集平台**。

本地负责：

- 代码重构与打包
- FPGA/HLS 知识库准备
- benchmark 数据准备
- SFT 数据准备
- 脚本语法与不可用 endpoint 容错验证
- 报告模板和证据清单生成

远程 ROCm 平台负责：

- `Qwen2.5-14B-Instruct` vLLM 服务
- 单卡 Agent benchmark
- 单卡并发 serving sweep
- 8 卡任务级并行 benchmark
- ROCm 环境 preflight
- ROCm profiling
- VRAM stress
- LoRA smoke，可选
- MaxSim/Rerank benchmark，可选

H100 服务器只作为本地局域网 CUDA 高端参考基线，不属于 ROCm 平台。

## 2. 总体架构

```text
+-------------------------------------------------------------+
| Local Development Machine                                   |
|                                                             |
| data/processed        configs/         scripts/              |
| data/benchmark        deployment/      docs/                 |
| data/sft              src/             plan/                 |
|                                                             |
| Role: prepare KB, tasks, scripts, report templates, bundle   |
+------------------------------+------------------------------+
                               |
                               | zip upload
                               v
+-------------------------------------------------------------+
| Remote ROCm Website Platform                                |
|                                                             |
| Qwen2.5-14B-Instruct                                        |
| vLLM OpenAI-compatible endpoint                             |
| ROCm / HIP / torch / amd-smi / rocprof                      |
|                                                             |
| Run: preflight, demo, full benchmark, profile, 8GPU          |
+------------------------------+------------------------------+
                               |
                               | generated evidence
                               v
+-------------------------------------------------------------+
| Evidence and Report Layer                                   |
|                                                             |
| benchmark/results/*.csv                                     |
| benchmark/results/*.json                                    |
| benchmark/results/*.md                                      |
| runs/<task_id>/*                                            |
| docs/tables/*.md                                            |
| docs/paper_assets/*.md                                      |
|                                                             |
| Role: paper, PPT, video, and defense evidence                |
+-------------------------------------------------------------+
```

## 3. Agent 工作流

远程 ROCm 上的主工作流如下：

```text
User/Benchmark Task
        │
        ▼
Task Planner
        │
        ▼
Processed FPGA/HLS Retriever
        │
        ▼
Evidence Pack
        │
        ▼
Qwen2.5-14B-Instruct via ROCm/vLLM
        │
        ▼
Generated Answer + HLS/C++ Code
        │
        ▼
HLS Rule Verifier
        │
        ├── passed ──► Final Answer
        │
        └── failed ──► Repair Prompt ──► vLLM Repair ──► Re-verify
        │
        ▼
Run Artifacts
        │
        ▼
Benchmark CSV + Summary + Failure Analysis
```

每条任务会保存：

- `input.json`
- `evidence_pack.json`
- `model_output.md`
- `generated_code.cpp`
- `initial_verifier_report.json`
- `verifier_report.json`
- `repair_history.json`
- `run_manifest.json`
- `metrics.json`
- `final_output.md`

这保证系统输出不是口头结果，而是可检查、可复现、可追溯的工程闭环。

## 4. ROCm 单卡实现

单卡 ROCm 实现以 `vLLM OpenAI-compatible API` 为核心。

配置文件：

```text
configs/rocm_platform.yaml
```

关键配置：

```yaml
model:
  backend: vllm
  base_url: http://127.0.0.1:8000/v1
  model_name: Qwen2.5-14B-Instruct
  dtype: float16
  max_model_len: 8192
  max_tokens: 2048
```

远程运行顺序：

```bash
bash deployment/preflight_remote.sh
bash deployment/run_demo.sh
bash deployment/run_benchmark.sh
```

单卡优化重点不是夸大单请求速度，而是：

- concurrency
- aggregate output tokens/s
- P50/P90/P99 latency
- max_tokens
- prompt_type
- max_model_len
- max_num_seqs
- GPU memory utilization
- endpoint stability

对应脚本：

```text
deployment/run_rocm_single_card_sweep.sh
scripts/benchmark_cross_platform.py
scripts/run_vllm_sweep.py
scripts/run_vram_stress.py
```

## 5. ROCm 8 卡实现

当前 8 卡方案是 **任务级数据并行**，不是一个 8 卡聊天机器人。

实现方式：

1. 每张 GPU 启动一个独立 vLLM 服务。
2. 端口一般为 `8000-8007`。
3. benchmark 任务按 worker 分片。
4. 每个 worker 连接一个 endpoint。
5. 最后合并 CSV，并生成 8 卡 summary。

关键脚本：

```text
deployment/start_vllm_8gpu.sh
deployment/stop_vllm_8gpu.sh
deployment/run_8gpu_benchmark.sh
scripts/run_8gpu_benchmark.py
deployment/run_rocm_8gpu_scaling.sh
```

重要绑定规则：

```bash
ROCR_VISIBLE_DEVICES=$i HIP_VISIBLE_DEVICES=0
```

原因是：`ROCR_VISIBLE_DEVICES=$i` 将单张物理 GPU 映射进当前进程后，该进程内 HIP 应看到它为 device 0。

不要使用：

```bash
ROCR_VISIBLE_DEVICES=$i HIP_VISIBLE_DEVICES=$i
```

8 卡结果应表述为：

```text
ROCm 平台上的任务级并行扩展能力
```

不要表述为：

```text
8 个聊天机器人同时回答
```

## 6. ROCm Profiling 实现

profiling 目标是证明项目使用了 ROCm 工具链做系统分析，而不是只跑模型。

入口：

```text
deployment/run_profile.sh
scripts/run_profile_suite.py
```

采集内容：

- `benchmark/results/rocm_env.json`
- `benchmark/results/profile/tool_snapshots.json`
- `benchmark/results/profile/amd_smi_samples.csv`
- `benchmark/results/profile/e2e_profiled.csv`
- `benchmark/results/profile/agent_stage_breakdown.csv`
- `benchmark/results/profile/profile_run_summary.json`
- `benchmark/results/profile/profile_bottleneck_report.md`

如果 `rocprof` 可用：

```bash
USE_ROCPROF=1 bash deployment/run_profile.sh
```

如果 `rocprof` 不可用，仍然保留：

- amd-smi
- torch/ROCm/vLLM 环境
- Agent stage latency
- benchmark summary
- bottleneck report

## 7. H100 对照实现

H100 是本地局域网 CUDA/H100 服务器，只作为参考基线。

默认方式是连接已有 LAN endpoint：

```bash
export LLM_BASE_URL=http://<H100_LAN_IP>:9000/v1
export MODEL_NAME=Qwen2.5-14B-Instruct
export START_SERVER=0
bash deployment/run_h100_baseline.sh
```

H100 对照脚本：

```text
deployment/run_h100_baseline.sh
scripts/benchmark_cross_platform.py
scripts/compare_rocm_h100.py
scripts/plot_platform_results.py
```

输出：

```text
benchmark/results/platform_compare/h100_baseline/
benchmark/results/platform_compare/rocm_vs_h100_summary.md
docs/tables/table_rocm_vs_h100.md
docs/paper_assets/platform_comparison_report.md
```

正确口径：

```text
H100 是 CUDA 高端参考基线，ROCm 的竞赛价值不是证明单卡绝对性能超过 H100，而是在 AMD ROCm 平台上完成可复现 serving、并发、多卡、profiling、显存压力和 FPGA/HLS Agent 工程闭环。
```

## 8. 数据与训练准备

本地已准备 SFT 数据，但训练只作为远程可选 smoke。

文件：

```text
scripts/build_sft_dataset.py
data/sft/fpga_hls_sft_train.jsonl
data/sft/fpga_hls_sft_val.jsonl
data/sft/fpga_hls_sft_test.jsonl
data/sft/dataset_card.md
data/sft/quality_report.json
deployment/run_lora_smoke.sh
scripts/run_lora_smoke.py
```

当前定位：

- 用于展示可持续领域适配能力。
- 不是主线。
- 没有真实远程训练结果前，不能声称 LoRA 显著提升模型效果。

## 9. MaxSim/Rerank 原型

MaxSim 是 P2 加分项，用于说明检索链路可以进一步下沉到 ROCm 原生算子优化。

文件：

```text
src/rocm_ops/maxsim.py
scripts/run_maxsim_benchmark.py
deployment/run_maxsim_benchmark.sh
extensions/maxsim_hip/
```

定位：

- PyTorch baseline：远程可跑 benchmark。
- HIP prototype：可选 build smoke。
- 不作为主系统依赖。
- 没有远程结果前，不能声称 HIP kernel 一定快于 PyTorch。

## 10. 证据闭环

所有结果统一进入：

```text
benchmark/results/
runs/
docs/tables/
docs/paper_assets/
```

核心脚本：

```text
scripts/collect_rocm_results.py
scripts/make_paper_tables.py
scripts/generate_final_report.py
scripts/analyze_failed_tasks.py
scripts/validate_run_artifacts.py
```

原则：

- 有文件就读取。
- 没文件就标记 `missing, need rerun`。
- 不编造指标。
- 不隐藏失败任务。
- 不把 previous observed results 写死成最终结果。

## 11. 当前还需要考虑的方面

### 11.1 远程 ROCm 首次运行

还需要确认：

- 远程项目路径是否固定为 `/app/agent/project/rocm_fpga_research_engine`
- 模型路径是否固定为 `/app/agent/models/Qwen2.5-14B-Instruct`
- vLLM 是否已经启动
- endpoint 是否是 `http://127.0.0.1:8000/v1`
- `amd-smi`、`rocprof` 是否可用
- 多卡端口是否可以使用 `8000-8007`

### 11.2 单卡 sweep 参数是否过重

当前 sweep 支持：

- concurrency: `1,2,4,8,16`
- max_tokens: `128,256,512`
- prompt_types: 4 类

如果远程时间有限，建议先跑：

```text
concurrency = 1, 4, 8
max_tokens = 256
prompt_type = short_hls, code_generation
```

### 11.3 8 卡启动等待时间

`start_vllm_8gpu.sh` 启动后需要等待模型加载。当前 wrapper 默认等 `60s`，实际 14B 可能需要更久。

建议远程观察：

```bash
tail -f benchmark/results/8gpu_parallel/logs/vllm_gpu0.log
```

确认服务 ready 后再跑 benchmark。

### 11.4 H100 对照的公平性

需要记录：

- H100 型号
- CUDA 版本
- vLLM 版本
- max_model_len
- max_num_seqs
- concurrency
- max_tokens
- prompt_type

否则 ROCm/H100 表格缺乏可解释性。

### 11.5 失败任务分析

不要追求 100% 通过率而隐藏失败。失败样例可以用于说明：

- verifier 有效
- repair loop 有价值
- 工程系统会保留 artifacts
- 失败原因可归因

### 11.6 最终 PPT 结构

建议最终展示顺序：

1. 问题背景：FPGA/HLS 科研工作流复杂
2. 系统架构：知识库 + Agent + ROCm/vLLM + verifier + repair
3. ROCm 单卡：14B serving 和并发能力
4. ROCm 多卡：任务级并行扩展
5. Profiling：ROCm 工具链分析瓶颈
6. H100：CUDA 参考 baseline
7. 工程闭环：artifacts、失败分析、复现脚本
8. 可扩展方向：LoRA smoke、MaxSim/HIP

## 12. 当前最推荐的远程执行顺序

ROCm：

```bash
bash deployment/preflight_remote.sh
bash deployment/run_demo.sh
bash deployment/run_benchmark.sh
bash deployment/run_profile.sh
bash deployment/run_rocm_single_card_sweep.sh
bash deployment/run_rocm_8gpu_scaling.sh
```

H100：

```bash
export LLM_BASE_URL=http://<H100_LAN_IP>:9000/v1
export MODEL_NAME=Qwen2.5-14B-Instruct
export START_SERVER=0
bash deployment/run_h100_baseline.sh
```

最终汇总：

```bash
python scripts/collect_rocm_results.py
python scripts/make_paper_tables.py
python scripts/compare_rocm_h100.py
python scripts/plot_platform_results.py
python scripts/generate_final_report.py
```
