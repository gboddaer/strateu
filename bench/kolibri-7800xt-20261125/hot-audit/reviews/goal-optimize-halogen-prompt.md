Read-only milestone review. Do not claim access to files you cannot see.

Goal: reach >=47.23 tok/s 8K Kolibri decode on RX 7800 XT, at least fresh PolyStrata, at least PolyStrata accuracy, 700 MiB reserve, prefill non-regression.

Optimization milestone evidence:
- Candidate: batched static Q8_K resident experts plus grouped exact attention tile rows 32 (`STRATA_KOLIBRI_ATTN_TILE_ROWS=32`); no arithmetic change from tile 64.
- 8K, 128 forced records, 93 slots, 704 MiB free, exact Q8_K output: tile 32 arms 37.152 and 37.678 tok/s; tile 64 arms 37.152 and 36.605; prefill 25.6-32.8 s with outliers; all logits byte-identical to the tile-64 Q8_K baseline.
- Current Q8_1 baseline 32.56/32.43. Fresh PolyStrata 46.73/46.56. Archived target 47.23.
- Rejected earlier: single-pass exact attention 23.8; ordered sliding loads 23.9.
- Q8_K vs Q8_1 remains unqualified: 8/128 top-1 changes, mean/worst KL 0.276/8.640.

Questions:
1. Is tile 32 a defensible exact optimization, or is the gain too small/noisy to record as a milestone win?
2. What is the next highest-value experiment: fuse/optimize exact attention, or move to numerical packed attention + full 33-case accuracy?
3. State a milestone verdict and minimum evidence for promotion.

Return numbered findings, verdict line, next-step recommendation.