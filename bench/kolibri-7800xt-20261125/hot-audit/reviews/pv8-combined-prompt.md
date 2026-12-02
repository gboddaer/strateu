# External review: load-8 plus mixed executor, combined milestone

## Status
Both arms are independently opt-in and unchanged-arithmetic. Ordered V prefetch depth 8 (`STRATA_KOLIBRI_ATTN_PV_LOAD8=1`) was reviewed as a promising opt-in win after 5/5 production-default pairs. The mixed-layer executor (`STRATA_KOLIBRI_DEC_MIXED_EXEC=1`) was reviewed earlier and passed as opt-in. This review asks whether combining them is a sound, separately qualified candidate.

## Correctness
- 8K auto-fit 93 slots, forced n=3: load-8 vs load-8+mixed full logits are **byte-identical** (`COMBINED_BITWISE`).
- The mixed executor retains per-pick rows and `k_moe_sum2` order; load-8 keeps the PV p-order accumulator. No arithmetic change in either arm.
- 89 focused Python tests and 4 focused CTests pass after the final code cleanup.
- CUDA 13.1 preview build completed (`strata-kolibri` linked).
- No default changed. Both arms remain off unless their env vars are set.

## Performance
8K auto-fit, 93 slots, 120 steady forwards, five alternating-order pairs:

| Pair | Load-8 ms/120 | Load-8 + mixed ms/120 | Difference |
|---:|---:|---:|---:|
| 1 | 5,386.190 | 4,846.708 | +539.482 |
| 2 | 5,273.910 | 4,885.341 | +388.569 |
| 3 | 5,340.078 | 4,841.823 | +498.255 |
| 4 | 5,337.179 | 4,888.939 | +448.240 |
| 5 | 5,274.087 | 4,843.435 | +430.652 |

- Load-8 mean **5,322.3 ms = 22.55 tok/s**.
- Load-8 + mixed mean **4,861.2 ms = 24.69 tok/s**.
- Paired gain **+461.0 ms (+8.66%)**, 95% CI **+387.9…+534.2 ms**, **5/5 faster**.
- Prefill: 25.874 s load-8 vs 25.831 s combined (paired −42.9 ms; no regression claim beyond this set).
- Against the current default's five-pair mean of **20.27 tok/s**, the combined opt-in path is **+21.8%**.

## Evidence / caveats
- Raw: `bench/kolibri-7800xt-20261125/hot-audit/pv8-mix-pair-*`, `pv8-final-*`.
- `DEC_STREAM` is unsupported with expert slots (`--expert-slots must be zero`), so that interaction could not be run. The graph path does not use the ordered-value kernel and is also disabled with slots.
- No ISA disassembly tool is installed.
- The mixed arm has occasional slow samples historically; this five-pair set is tight, but the earlier review noted distribution risk.
- Load-8's own randomized production-default confirmation was 5/5, +10.2% (5,200.6 vs 5,793.1 ms/120).

## Questions
1. Is combining two separately reviewed opt-in arms acceptable without a new accuracy gate, given the combined full logits are byte-identical?
2. Does the +8.66% combined gain justify a distinct opt-in recommendation, or should it stay an unadvertised combination until more pairs are run?
3. Any remaining interaction risk between the mixed executor's early shared-expert enqueue and the load-8 PV branch?
4. Minimum next action before this can be considered for a gated default.

Return a clear disposition.
