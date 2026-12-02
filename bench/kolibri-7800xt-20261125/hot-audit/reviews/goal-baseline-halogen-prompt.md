You are the external milestone reviewer for a local inference-engine research goal. Review only the evidence below; do not claim access to files you cannot see. Be concise, technical, and skeptical.

Goal: on RX 7800 XT gfx1101, reach at least 47.23 tok/s non-speculative Kolibri-1 Q4_K_M 8K decode and at least a fresh same-day PolyStrata control, while being at least as accurate as PolyStrata on the full paired 33-case suite, retaining a 700 MiB VRAM reserve, and not regressing prefill. Numerical changes must be qualified; material logit drift needs explicit user approval.

Baseline evidence (2026-11-29):
- Fresh same-day PolyStrata, archived command with --no-graphs, 8,191-token prompt, 128 generated: 46.734 and 46.556 tok/s; prefill 35.290/35.364 s; binary SHA256 44e780f74428fcae91994e1449095f2bffd879910fb124026a4a346984c0cef0. Archived target remains 47.2255 tok/s.
- Current Q8_1 dynamic placement, same prompt/128 forced tokens: 32.558/32.431 tok/s; prefill 25.794/25.814 s.
- Batched static Q8_K resident path, same prompt/128 forced tokens: 36.687/36.600 tok/s; prefill 30.278/25.787 s (first arm had an outlier); 93 slots/layer, 704 MiB free at startup. Binary SHA256 533441e5... (current build).
- Q8_K vs Q8_1 arithmetic screen at frozen seeded placement: 128 records, mean/worst KL 0.276/8.640, 8/128 top-1 disagreements, worst reference rank 270. With same dynamic policy: mean/worst 0.174/8.493, 8/128. Six-case task screen tied 6/6 (math, factual, compile-only code, one 8K retrieval); not a full task qualification.
- Within Q8_K: dynamic -> static and per-pick -> batched resident placement were byte-identical on all 128 8K full-logit records.
- Profile of batched static: attention kernels 7.81 ms/token; resident expert kernels 2.54 ms/token; CPU pool 5.01 ms/token; GPU publication 0.625 ms/token; about 1.0 ms/token of GPU work remained after the pool returned. A trace-only merge-gap proxy was 7.54 ms/token but includes CPU/dispatch/profiler overhead and is not recoverable-time evidence.
- Rejected: single-pass exact attention (`DEC_ATTN_DP`) at 23.8 tok/s; ordered sliding-window loads at 23.9 tok/s. Both were bitwise candidates but slower.
- 700 MiB reserve held at 704 MiB. Poly prefill is 35.3 s; current prefill is 25.8 s, but no fresh matched prefill comparison under the exact candidate was completed.

Questions:
1. Is the baseline evidence sufficient to establish the target and current gap, or is a measurement error/non-counterbalanced claim present?
2. Is Q8_K at 8/128 top-1 drift and worst KL 8.64 defensible to take into the full task qualification, or should it be rejected now?
3. Given the profile, what is the single best next exact experiment, and what should be explicitly not pursued?
4. State a clear milestone verdict and the minimum evidence needed before promotion.

Return: numbered findings, a verdict line, and a short next-step recommendation. Do not edit or run anything.