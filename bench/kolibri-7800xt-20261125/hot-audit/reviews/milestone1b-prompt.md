# Follow-up review: mixed-layer executor revision

You reviewed milestone 1 and said: revise pending ordering proof and longer parity. This is the response. Same objective and constraints: single-stream non-speculative Kolibri Q4_K_M on RX 7800 XT gfx1101; prefill speed and auto-fit residency hard gates; opt-in only.

## Fixes made since your review
1. `gemv_ids` now uses `g_q8_slots` when allocated, otherwise `g_q8`. `g_q8_slots` is allocated only when `STRATA_KOLIBRI_DEC_MIXED_EXEC` is set, so default allocation/headroom is unchanged.
2. CPU-result H2D on `g_st` is followed by `cudaEventRecord(s.cpu_copy_done, g_st)`; if `st != g_st`, `cudaStreamWaitEvent(st, s.cpu_copy_done, 0)` before merge.
3. Before the next layer's `memset(s.ey_h)`, mixed mode synchronizes `s.cpu_copy_done` so the pinned host buffer is not overwritten while an earlier H2D may still read it.
4. The active marker now prints only when early `run_shexp()` actually happens in the CPU-pool slot branch, not merely when the flag is set.
5. `s.cpu_copy_done` is created with the other decode events; no cleanup path added yet.

## Verification after the fixes
- 8K forced 11 steps: control vs mixed full logits byte-identical; marker only candidate.
- 520 forced steps at 512 prompt, auto-fit: this crosses the 1,024-position reselection boundary. Control 22.11 tok/s, mixed 22.82 tok/s (513 scored steady forwards each). All 521 full-logit records byte-identical; `hot-audit/mixed-reselect`.
- 8K auto-fit, 120 scored forwards, post-fix mixed runs: 21.79, 21.81, 21.91, and one 20.42 outlier. Control 21.10 / 21.45. Prefill 25.98–26.15 s, 93 slots in every arm.
- Fixed 88 before the lifetime fix: control 23.02/22.95, mixed 24.29/24.37; fixed wasn't repeated after the host-wait fix.
- Normal `--serve` 16-token smoke at 8K: 22.97 tok/s engine, 23.42 steady, marker present.
- 41 Python tests and 3 CTests pass. `st != g_st` path was not executed; it is guarded by the new wait but not tested.
- An earlier mixed run page-faulted because shared expert and slot graph shared `g_q8`; the separate buffer fixed that, and a gfx1101 malloc/memset/memcpy probe is healthy.

## Current ordering picture
- slot graph: `slot_st`; record `slot_done`; mixed waits on `st`; merge on `st`.
- CPU pool: host writes `s.ey_h`, then H2D to `s.ey_cpu` on `g_st`, records `cpu_copy_done`; host waits before reusing `ey_h`; `st` waits if different from `g_st`.
- shared expert: `run_shexp()` on `st` before CPU `pool_experts`; sets `shexp_done`; merge follows on `st`.
- other CPU scratch (`s.act`, `s.h_host`) is written synchronously by the CPU before its next use; `s.h` is read-only during overlap and next written by the next layer on `st`.

## Questions
1. Do these fixes close the ordering/lifetime findings? Any missing edge, especially `s.slot_done` reuse, `s.ey_cpu`/`s.ey_h`, or shared `s.dec_h16`?
2. Is the conditional `g_q8_slots` allocation safe for captured slot graphs, which may be created before/after? Is fallback to `g_q8` when mixed is off correct?
3. The post-fix auto result has a 20.42 outlier. Does that invalidate the 2.5% mean gain? What is the minimal repeat/statistical rule before calling it a win?
4. Should the lack of an executed `st != g_st` test block this milestone? What exact test would you require?
5. Should milestone 1 pass as an opt-in experiment, or remain revise/reject?

Return critical findings and a clear disposition.
