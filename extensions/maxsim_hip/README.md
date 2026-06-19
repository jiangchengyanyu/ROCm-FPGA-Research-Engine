# MaxSim HIP Prototype

This directory contains a minimal ROCm/HIP prototype for ColBERT-style MaxSim reranking.

The main competition system does not depend on this extension. It is an optional P2 artifact used to show a concrete ROCm-native optimization direction for the retrieval/rerank stage.

## Target Operation

Given:

- query embeddings `Q` with shape `[Q_LEN, DIM]`
- document embeddings `D` with shape `[DOCS, D_LEN, DIM]`

Compute:

```text
score[doc] = sum_q max_d dot(Q[q], D[doc, d])
```

## Remote Build Smoke

Run only on the remote ROCm platform:

```bash
cd extensions/maxsim_hip
bash build.sh
```

Expected output:

- `build/maxsim_hip_smoke`
- build log from the remote platform

If `hipcc` is unavailable, record that as a blocked optional artifact. Do not install or modify the remote environment just for this prototype.

