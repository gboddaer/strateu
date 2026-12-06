# gpt-6.2-sol review: functional milestone

Review id `5ef6a2e3-3af0-4db1-9566-f174a2508cd0`. Numbers-only review; no file access.

- **Functional milestone: pass for the tested opt-in scope.** On candidate `35d5705`, Strateu and PolyStrata tied on all 33 cases: 32/33 each, with the same code failure. Both also passed all four structured cases semantically; the regex’s 0/4 was a scoring artifact. Tool execution was not tested.
- **PPL target: packed passes both 8K streams** (+0.217%, +0.349%); batched Q8_K passes only the fixed stream (+0.481% vs. +0.688% on independent documents), against the +0.5% limit.
- **Numerical qualification: not met.** The reported gates still fail at 8K (mean KL .054–.062, top-1 93.5–94.1%, centered cosine .994) and on the 128-row 32K sample (mean KL .011–.021, top-1 98.44%, top-5 .919, centered cosine .984–.990).
- **Proceed with opt-in qualification, not promotion.** Fix the structured scorer, broaden task and held-out stream coverage, test end-to-end tool execution, and expand context coverage at 32K, 64K, and 128K. Keep defaults unchanged: the gates have not passed and no promotion approval exists.

Artifacts: `bench/kolibri-7800xt-20261125/hot-audit/goal-functional.md`,
`.../goal-functional/full33-88/summary.json`, `.../heldout-nll.json`,
`.../structured-semantic.json`.
