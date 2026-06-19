"""Deterministic local LLM client for tests and no-GPU development."""

from __future__ import annotations

import time

from src.llm.base import LLMResponse


class MockLLMClient:
    backend = "mock"

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        start = time.perf_counter()
        prompt = "\n".join(m.get("content", "") for m in messages)
        text = self._mock_answer(prompt)
        latency = time.perf_counter() - start
        output_tokens = max(1, len(text.split()))
        return LLMResponse(
            text=text,
            input_tokens=len(prompt.split()),
            output_tokens=output_tokens,
            latency_s=latency,
            tokens_per_second=output_tokens / max(latency, 1e-6),
            backend=self.backend,
            raw={"mock": True, "temperature": temperature, "max_tokens": max_tokens},
        )

    def _mock_answer(self, prompt: str) -> str:
        lower = prompt.lower()
        if "hls::stream" in lower or "hls_stream" in lower:
            return """## 诊断结论
该问题通常是使用 `hls::stream` 但缺少 `#include <hls_stream.h>`，需要补充头文件并保持流对象作为函数参数或局部对象。

## HLS C/C++ 代码
```cpp
#include <hls_stream.h>

void stream_passthrough(hls::stream<int>& in, hls::stream<int>& out, int n) {
#pragma HLS INTERFACE axis port=in
#pragma HLS INTERFACE axis port=out
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
        int v = in.read();
        out.write(v);
    }
}
```
"""
        if "repair" in lower or "修复" in prompt:
            return """## 修复说明
补充标准函数结构，并将 PIPELINE 放在循环体入口附近。

## 修复后 HLS C/C++ 代码
```cpp
void vector_add(const float* a, const float* b, float* c, int n) {
#pragma HLS INTERFACE m_axi port=a offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi port=b offset=slave bundle=gmem1
#pragma HLS INTERFACE m_axi port=c offset=slave bundle=gmem2
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
        c[i] = a[i] + b[i];
    }
}
```

## 仍需人工确认
需要结合目标板卡和接口带宽确认 bundle 划分。
"""
        return """## 设计说明
该实现采用 Vitis HLS 常见的 m_axi 数据接口和 s_axilite 控制接口，并在主循环中加入 `PIPELINE II=1` 以提升吞吐。

## HLS C/C++ 代码
```cpp
void vector_add(const float* a, const float* b, float* c, int n) {
#pragma HLS INTERFACE m_axi port=a offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi port=b offset=slave bundle=gmem1
#pragma HLS INTERFACE m_axi port=c offset=slave bundle=gmem2
#pragma HLS INTERFACE s_axilite port=a bundle=control
#pragma HLS INTERFACE s_axilite port=b bundle=control
#pragma HLS INTERFACE s_axilite port=c bundle=control
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    for (int i = 0; i < n; ++i) {
#pragma HLS PIPELINE II=1
        c[i] = a[i] + b[i];
    }
}
```

## 验证建议
优先检查 pragma 是否被识别，再使用 Vitis HLS 做综合和接口报告确认。
"""

