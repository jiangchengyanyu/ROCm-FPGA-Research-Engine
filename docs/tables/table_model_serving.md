# Table: ROCm Model Serving Evidence

| Item | Reproduced evidence | Previous observed reference |
|---|---|---|
| ROCm environment | missing, need rerun | torch=2.9.1+rocm7.12.0rc1 |
| vLLM startup log | missing, need rerun | vLLM=0.16.1.dev10+g11515110f.d20260323 |
| Model | need remote log | Qwen2.5-14B-Instruct, 28G, 8 safetensor shards |
| Endpoint | need remote `/v1/models` evidence | http://127.0.0.1:8000/v1 |