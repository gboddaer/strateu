# Follow-up: production-default confirmation for ordered V prefetch depth 8

Prior review: promising opt-in, keep default off, request five fresh randomized-order auto-fit pairs against the current executable default, production settings, residency/prefill/clocks recorded.

## Confirmation run
Five independently restarted pairs, fixed order alternating by pair (l8,d / d,l8 / l8,d / d,l8 / l8,d), 8K forced histories, auto-fit hot profile. Every arm fitted **93 slots/layer** (11,506 MiB free, 700 MiB reserve, 53 MiB left). Prefill and decode were reported separately. `rocm-smi --showtemp --showclocks` was captured before/after each run. `STRATA_KOLIBRI_DECODE_BENCH=1` was the only timing instrumentation; no phase syncs or counters.

| Pair | Default ms/120 | Load-8 ms/120 | Difference |
|---:|---:|---:|---:|
| 1 | 5,916.775 | 5,373.493 | +543.282 |
| 2 | 5,925.049 | 5,219.733 | +705.316 |
| 3 | 5,903.884 | 5,347.266 | +556.618 |
| 4 | 5,923.336 | 5,254.544 | +668.792 |
| 5 | 5,927.797 | 5,175.599 | +752.198 |

- Default mean **5,919.368 ms/120 = 20.27 tok/s**.
- Load-8 mean **5,274.127 ms/120 = 22.75 tok/s**.
- Paired **+645.24 ms = +10.90%**; 95% CI **+531.03…+759.45 ms**; **5/5 faster**.
- Prefill: default mean 25,851.35 ms; load-8 mean 25,816.64 ms; paired **−34.71 ms** (no regression).
- Raw: `bench/kolibri-7800xt-20261125/hot-audit/pv8-prod-pair-*`.

## Dispatch and lifetime checks
- `g_attn_pv8` is a `__device__ bool`, default false; the host mirrors `attn_pv8_on()` once at startup with `cudaMemcpyToSymbol`, next to `g_attn_coalesced` and `g_attn_pv4`.
- The ordered branch is entered only when `load4 && !sliding && vtc == nullptr`; `load8` implies the ordered arm.
- `vtc` (transposed V) and sliding attention cannot enter the depth-8 branch.
- The loop guards `p + 7 < n_pos`, and scalar half loads have no wider alignment requirement. `n_pos <= rows`, `i < D`, and `kvh` indexing are unchanged from the bitwise load-4 arm.
- `DEC_STREAM` still uses the same `attn_pv8_on()` device flag; no per-iteration env read. Graph capture selects the same template and reads the startup-mirrored flag.
- 89 focused Python tests and 4 focused CTests pass.
- No `roc-objdump` or `llvm-objdump` is installed, so generated gfx1101 ISA was not inspected. The empirical parity is the evidence.

## Questions
1. Does the +10.9% production-default confirmation now support a real benchmark-local win, given 5/5 and the CI?
2. Is there any remaining correctness risk in the device-flag/startup/graph/DEC_STREAM interaction not covered by the source checks above?
3. Should it remain opt-in, or is a context-gated gfx1101 default now defensible? State the approval boundary and any minimum extra check.

Return disposition and smallest next action.
