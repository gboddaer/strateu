# Final review request: mixed-layer executor milestone 1

This answers your second review. Same target/constraints: single-stream non-speculative Kolibri Q4_K_M, RX 7800 XT gfx1101, prefill and auto-fit residency hard gates, opt-in.

## Changes addressing review 1b
- Mixed execution now **rejects** `st != 0` (legacy decode stream) with a named startup error, so the unsupported `DEC_STREAM` path cannot run unqualified.
- CPU-result H2D is followed by `cpu_copy_done`; before the next layer overwrites pinned `ey_h`, mixed mode synchronizes that event.
- `g_q8_slots` is allocated only when mixed is enabled, before any slot graph capture; `gemv_ids` uses it only if non-null, otherwise `g_q8`. Env is fixed at startup.
- `s.dec_h16` audit: shared expert uses it on `st`; slot graph and CPU pool do not reference it. Next layer's preparation is on `st` after the merge/event order.
- Slot/`ey2` reuse: host synchronizes the published `pick_done` every layer; `g_st` is a blocking stream, and the legacy default stream (`st == 0`) is implicitly ordered with it. The next slot graph is launched only after that host wait, so the prior default-stream merge is complete. No `merge_done` event is used; adding one serialized the layers and was removed.
- Marker prints only when early shared work actually starts.

## Measurements
Ten predeclared matched auto-fit 8K pairs, alternating order, no exclusions; 120 steady forwards each, forced 128-token inputs, 93 slots every run:

| Pair | Control tok/s | Mixed tok/s | Difference |
|---:|---:|---:|---:|
| 1 | 20.064 | 21.723 | +1.660 |
| 2 | 20.616 | 21.582 | +0.967 |
| 3 | 20.228 | 21.483 | +1.255 |
| 4 | 20.109 | 21.703 | +1.595 |
| 5 | 19.785 | 21.697 | +1.912 |
| 6 | 20.316 | 21.567 | +1.251 |
| 7 | 20.433 | 21.648 | +1.214 |
| 8 | 20.630 | 20.618 | -0.013 |
| 9 | 20.101 | 20.674 | +0.573 |
| 10 | 20.514 | 21.616 | +1.102 |

Mean control 20.280, mixed 21.431; mean paired +1.152 tok/s (+5.68%), sample sd 0.556, 95% t interval **+0.754 to +1.549**, 9/10 pairs faster. Prefill control 25.82–26.08 s, mixed 25.82–26.05 s. Post-qualification repeats showed slow mixed samples (20.4, 18.3), so the distribution is not tight; those are retained in the log.

Additional evidence:
- 8K forced 11-step full logits byte-identical after the final ordering changes.
- 520 forced steps crossing the 1,024-position reselect boundary: control 22.11, mixed 22.82 tok/s, all 521 full-logit records byte-identical.
- Normal serve smoke 16 tokens: 22.97 tok/s engine, 23.42 steady.
- 41 Python tests and 3 CTests pass.

## Request
1. Given the explicit `st == 0` restriction and blocking-`g_st`/host-`pick_done` ordering, is the reverse dependency now closed, or is a dedicated post-merge event still required?
2. Is the `g_q8_slots` capture/fallback lifetime argument sufficient?
3. Does the 10-pair result support an opt-in milestone pass with the stated +5.7% paired mean, despite occasional slow samples?
4. Any remaining blocker before proceeding to compact resident batches?

Return a clear pass/revise/reject disposition and the minimum next action.
