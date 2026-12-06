# External review: Kolibri decode mixed-layer executor, milestone 1

## Objective and constraints
- Target: single-stream, non-speculative Kolibri-1 Q4_K_M decode on RX 7800 XT (gfx1101), Linux ROCm 7.2.2, 16 GiB. Archived PolyStrata reference is 47.23 tok/s at 8K with --no-draft --lookup 0 --window 1. Our current auto-fit 8K is 21.1-21.45 tok/s control.
- Prefill must not regress. Auto-fit slots/residency must not regress. No speculative decoding. Current defaults must remain unchanged; new path is opt-in.
- Change under review: `STRATA_KOLIBRI_DEC_MIXED_EXEC=1`, decode-only mixed CPU/GPU slot path.

## Exact code changes (current file, not a git commit)
`src/kolibri/kolibri_engine.cu`:
- Line 2037 adds `void* g_q8_slots`; line 7553 allocates it. `gemv_ids` now quantizes the slot graph's activation into `g_q8_slots` (lines 2168-2177), leaving `g_q8` for the shared expert/dense work. This fixes an observed page fault when both ran concurrently.
- Lines 3151-3154 add `dec_mixed_exec_on()` (`STRATA_KOLIBRI_DEC_MIXED_EXEC`).
- Lines 3535-3537: in the CPU-pool branch, if mixed exec is on and shared expert has not run, call `run_shexp()` before `pool_experts()`.
- Lines 3564-3575: slot graph records `s.slot_done`; mixed exec enqueues `cudaStreamWaitEvent(st, s.slot_done, 0)` instead of host `cudaEventSynchronize`. Counter mode still synchronizes for timing. A one-time marker prints `kolibri: mixed-layer executor active`.
- All arithmetic, per-pick rows, expert placement and sum order are intended unchanged. `post_body` then runs `k_moe_sum2` on `st`.

Relevant sequence: router publication → host picks/activation → CPU pool (`pool_experts`) → resident slot graph on `slot_st` → mixed waits on event at merge. Shared-expert work uses `st`, `s.h`, `s.dec_h16`, `s.sg/su/sh/sy`; slot graph uses `s.h`, `s.slot_ids_d`, `s.eg2/eu2/eh2/ey2`, and now `g_q8_slots`; CPU pool uses `s.ey_h` and `s.act`.

## Measurements and commands
Harness: direct CLI, teacher-forced histories, `STRATA_KOLIBRI_DECODE_BENCH=1`; timing excludes load, prefill and first 8 decode forwards; 120 scored forwards. Fixed 88 slots or auto-fit 93 (profile seed, promotions 96/2048, reselect 1024). Full command is in each `run`/log under `bench/kolibri-7800xt-20261125/hot-audit/mixed-*`.

| 8K fixed 88 | control steady | mixed steady | control prefill | mixed prefill |
|---|---:|---:|---:|---:|
| order 1/2 | 23.02 tok/s (5.212728 s) | 24.29 tok/s (4.940965 s) | 26.187 s | 26.201 s |
| order 2/1 | 22.95 tok/s (5.229488 s) | 24.37 tok/s (4.923293 s) | 26.188 s | 26.105 s |

| 8K auto 93 | control | mixed |
|---|---:|---:|
| steady tok/s | 21.45 / 21.10 | 22.05 / 21.71 |
| prefill | 25.998 / 26.106 s | 25.970 / 26.168 s |
| slots | 93 / 93 | 93 / 93 |

Full-logit checks: 512 and 8K, 3 forced steps, control vs mixed byte-identical (`hot-audit/mixed3-512-*`, `mixed3-8k-*`); mixed marker present only in candidate. Focused tests: 41 Python tests and 3 CTests pass. The earlier mixed run caused an amdgpu page fault; the cause was the shared expert and slot graph sharing `g_q8`; after the separate buffer and stopping stale processes, the smoke and parity runs pass and the GPU is healthy (`hipcheck` on gfx1101: malloc/memset/memcpy ok).

## Prior context to avoid repeating
- Ordered PV loads are already implemented opt-in (`STRATA_KOLIBRI_ATTN_PV_LOAD4`) and verified bitwise; not part of this change. Grouped-value structural port was removed after invalid/unsupported tests.
- Earlier standalone gate/up fusion and compact resident submission experiments were flat/slower. Do not treat this review as approval to bring them back.
- PolyStrata's mixed path also fuses pre-router norms/Q8 and uses compact resident batches; those are later stages.

## Review request
Review this change for correctness and scheduling risks:
1. Is `cudaStreamWaitEvent(st, slot_done)` sufficient for all readers of `s.ey2`/`s.yc` and for reuse of `s.slot_done` next layer? Are there missing waits for `s.ey_cpu` (H2D on `g_st`) or shared-expert buffers when `st != g_st`?
2. Is early `run_shexp()` safe with the slot graph and CPU pool given the new `g_q8_slots`? Any other shared workspace (`g_q8`, pinned buffers, `dec_h16`, `s.act`, `s.ey_h`) race?
3. Does the branch cover only the intended CPU-pool slot path? Are no-CPU, no-slot, non-graph, counters, or first-token paths adversely affected?
4. Is the measured 8K gain credible given forced history and identical hits/placement? What minimal additional A/B would you require before promotion?
5. Any issue with opt-in default status and prefill/residency regression checks?
Return: critical findings, concrete code/test fixes, and whether this milestone should pass, be revised, or be rejected. Do not claim a performance number without evidence.
