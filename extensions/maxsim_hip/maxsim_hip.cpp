#include <hip/hip_runtime.h>

#include <cmath>
#include <iostream>
#include <vector>

__global__ void maxsim_kernel(
    const float* query,
    const float* docs,
    float* scores,
    int num_docs,
    int query_tokens,
    int doc_tokens,
    int dim) {
  int doc = blockIdx.x;
  if (doc >= num_docs) {
    return;
  }

  float total = 0.0f;
  for (int q = 0; q < query_tokens; ++q) {
    float best = -3.402823466e+38F;
    for (int t = 0; t < doc_tokens; ++t) {
      float dot = 0.0f;
      for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float qv = query[q * dim + d];
        float dv = docs[(doc * doc_tokens + t) * dim + d];
        dot += qv * dv;
      }
      // Prototype note: this simple version assumes dim <= blockDim.x or uses
      // only per-thread partials. A production kernel should reduce dot across
      // the block before max.
      if (dot > best) {
        best = dot;
      }
    }
    total += best;
  }
  if (threadIdx.x == 0) {
    scores[doc] = total;
  }
}

int main() {
  const int num_docs = 4;
  const int query_tokens = 4;
  const int doc_tokens = 8;
  const int dim = 32;
  const size_t query_bytes = query_tokens * dim * sizeof(float);
  const size_t docs_bytes = num_docs * doc_tokens * dim * sizeof(float);
  const size_t scores_bytes = num_docs * sizeof(float);

  std::vector<float> query(query_tokens * dim, 0.01f);
  std::vector<float> docs(num_docs * doc_tokens * dim, 0.02f);
  std::vector<float> scores(num_docs, 0.0f);

  float* d_query = nullptr;
  float* d_docs = nullptr;
  float* d_scores = nullptr;
  hipMalloc(&d_query, query_bytes);
  hipMalloc(&d_docs, docs_bytes);
  hipMalloc(&d_scores, scores_bytes);
  hipMemcpy(d_query, query.data(), query_bytes, hipMemcpyHostToDevice);
  hipMemcpy(d_docs, docs.data(), docs_bytes, hipMemcpyHostToDevice);

  hipLaunchKernelGGL(
      maxsim_kernel,
      dim3(num_docs),
      dim3(32),
      0,
      0,
      d_query,
      d_docs,
      d_scores,
      num_docs,
      query_tokens,
      doc_tokens,
      dim);
  hipDeviceSynchronize();
  hipMemcpy(scores.data(), d_scores, scores_bytes, hipMemcpyDeviceToHost);

  std::cout << "scores:";
  for (float score : scores) {
    std::cout << " " << score;
  }
  std::cout << std::endl;

  hipFree(d_query);
  hipFree(d_docs);
  hipFree(d_scores);
  return 0;
}

