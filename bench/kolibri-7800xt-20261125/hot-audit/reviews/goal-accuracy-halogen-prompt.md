Read-only accuracy milestone review for the goal. Do not claim access to files you cannot see.

Goal: 8K Kolibri-1 Q4_K_M decode on RX 7800 XT; target >=47.23 tok/s and >= fresh PolyStrata; full 33-case accuracy >= PolyStrata; full-logit screen; 700 MiB reserve; prefill non-regression; material drift requires explicit user approval.

Candidate: batched static Q8_K residents + packed FP16 attention + one explicit stream.

Evidence:
- Candidate 8K decode: 46.48/46.46 tok/s, 120 steady steps; 700 MiB free at startup; prefill ~25.6 s. Current Q8_1 default 32.5; fresh PolyStrata 46.73/46.56, archived target 47.23.
- Full 33-case paired suite: candidate 32/33, PolyStrata 32/33, 33 ties, pass. Categories: math 16/16, fact 8/8, code 3/4 (one failure both), needle 5/5.
- Candidate 128-record full-logit screen versus current Q8_1 dynamic baseline: mean/worst KL 0.220/7.522, max abs 11.70, 10/128 top-1 disagreements, worst baseline-winner rank 10390. Candidate repeat is byte-identical.
- Q8_K versus Q8_1 at frozen placement earlier: 8/128 top-1, KL 0.276/8.640.
- Full suite is a paired 33-case task screen, not a broad benchmark; uncertainty is not quantified.

Questions:
1. May the full 33-case tie (32/33 each, 33 ties) count as “at least as accurate as PolyStrata” for promotion, despite the 10/128 material logit drift?
2. Is explicit further user approval required before promotion, or does the goal’s stated accuracy standard authorize it?
3. What minimum additional evidence is needed before combining/gates?
4. Verdict on this accuracy milestone.

Return numbered findings, verdict line, and next-step recommendation.