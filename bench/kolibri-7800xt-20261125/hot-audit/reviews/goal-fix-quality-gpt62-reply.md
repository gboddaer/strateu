# gpt-6.2-sol review: packed quality fix

Review id `d7c7fd97-1ebf-48d7-8344-66d32674e029`. Numbers-only review; no file access.

- **OK with notes for the packed regression fix.** On the supplied 128-record logs, full-only+shares16 passes where default-all failed: mean KL vs C drops from .2085 to .0823, worst rank from 25,308 to 10, and top-1 agreement rises from 92.19% to 94.53%. It also beats shares32 and sliding-only on KL and worst rank.
- **The tested execution toggles show no drift.** One-queue is byte-identical within each Q8_1 mode; Q8_K is byte-identical across static/dynamic and batched/unbatched runs. Those toggles don’t explain the observed gaps to shipping.
- **Default promotion remains blocked.** Against shipping, static Q8_1 has .2573 mean KL and 13/128 top-1 mismatches; Q8_K has .1737 and 8/128; full-only packed has lower mean KL (.1424) but 11/128 mismatches and a worst rank of 2,359. Passing against C is not shipping qualification.
- **Proceed to 8,192 positions for validation only.** Test full-only+shares16 on matched teacher-forced positions against both C and shipping. Set gates in advance for mean KL, top-1 disagreement, worst rank, and high-margin flips. Keep shipping defaults unchanged pending separate accuracy qualification and explicit approval.

The regression test is
`bench/kolibri-7800xt-20261125/test_packed_scope_regression.py`; the before/after raw dumps
are under `bench/kolibri-7800xt-20261125/hot-audit/goal-isolate/`.
