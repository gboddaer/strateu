Read-only milestone review for the same goal baseline already reviewed. Do not claim access to files you cannot see.

Evidence:
- Batched static Q8_K at 8K: 36.687/36.600 tok/s; 93 slots, 704 MiB free. Q8_1 control 32.558/32.431. Fresh PolyStrata 46.734/46.556.
- Trace: 8 decode intervals, 400 merges; attention kernels 7.81 ms/token, resident Q8_K expert kernels 2.54, CPU pool 5.01, publication 0.625.
- Pool-vs-merge probe: pool 5.0 ms/token, post-pool GPU tail 1.0 ms/token. Trace-only merge gap 7.54 ms/token includes CPU/dispatch/profiler overhead.
- Rejected exact attention variants: single-pass DEC_ATTN_DP 23.8 tok/s, ordered sliding loads 23.9 tok/s; both slower.
- Q8_K vs Q8_1 at frozen placement: 8/128 top-1 disagreements, mean/worst KL 0.276/8.640; not qualified. Within Q8_K placement and batching are byte-identical.

Questions:
1. Is the profile sufficient to rank attention above CPU pool/resident experts as the next target? Identify any measurement flaw.
2. What single exact experiment should follow, and what should be explicitly excluded?
3. State a milestone verdict and minimum promotion evidence.

Return numbered findings, one verdict line, and a short next-step recommendation.