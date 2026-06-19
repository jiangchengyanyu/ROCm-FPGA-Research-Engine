# Benchmark Expected Output Guide

This file defines what should be checked for local/ROCm benchmark cases. It is not a golden-answer file; it is a submission-oriented rubric.

## Required common fields

- The answer should include a direct response to the user task.
- If code is requested, the answer should include a fenced `cpp` code block.
- If documentation is used, the answer should cite at least one source title, document, or local example name.
- If verification is run, the answer should include pass/fail status and detected issues.

## HLS code generation

Expected:

- A clear top-level function.
- Relevant include headers when using HLS-specific types.
- Pragmas placed near the target function, loop, interface, or array.
- Brief explanation of resource/performance tradeoffs.

## Error diagnosis

Expected:

- Error category.
- Likely cause.
- Concrete repair suggestion.
- Validation step after repair.

## Design advice

Expected:

- Architecture-level explanation.
- HLS implementation guidance.
- Resource/latency/bandwidth tradeoff.
- Reference to papers, docs, or code samples.
