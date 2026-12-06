## Review

- **Correct — scope and opt-in isolation.** This implements mapped, unweighted CPU result rows and one-queue expert scheduling—not the whole PolyStrata recipe. Initialization rejects incompatible execution modes (`src/kolibri/kolibri_engine.cu:3232–3244,5683–5688`). Resident execution retains fixed-width MMVQ and zero-slot handling; only its separate slot graph is disabled (`:3646–3668`). Attention remains on the legacy stream.

- **Correct — stream ordering and buffer reuse.** `g_st` is created as a blocking stream (`:7760`), preserving ordering with the legacy-stream prelude. Shared work, resident work, merge and residual use the intended queue (`:3290–3301,3503–3508,3649–3668`). Before clearing the mapped rows, the host waits on `pick_done`, recorded on `g_st` after the preceding merge (`:3517–3532,3728–3733`). CPU jobs write distinct, unweighted selection rows; pool completion waits for workers before returning (`:2796–2809`; `src/kernels/cpu/pool.cpp:1286–1293,1365–1389`). The merge is submitted afterward and retains the original weighting and selection order (`kolibri_engine.cu:1566–1571`). No premature reuse or stale-row defect was found in this supported path.

- **Correct — final-layer and exception lifetime.** Normal token completion device-synchronizes (`:5669–5674`). The separate mapping is null-initialized and noncopyable; destruction drains its consumer stream before unpinning, intentionally retaining the mapping if synchronization fails (`:2283–2293`). This protects C++ unwinding after partial initialization or later exceptions. `KC` failures terminate the process rather than unwind (`:80–88`); this is not recoverable in-process cleanup. Persistent serving, cancellation and reset remain runtime-unqualified.

- **Correct — counters.** The mapped branch removes result DMA and its H2D counter increment together; the ordinary branch retains both (`:3746–3762`). Residency accounting remains upstream (`:3574–3584`). Counter-enabled phase collection adds synchronization (`:3951–3963`), so those timings must remain separate from unprofiled performance evidence.

- **Correct — benchmark controls and correctness evidence.** `decode_one_queue.py:7–16` holds mixed execution and PV8 fixed. `decode_forced.py:30–42,76–105` checks dispatch, actual forced history and timing records. Archived metadata matches rebuilt binary and prompt hashes; packed attention is absent. The red run executed nine forwards but lacked the candidate marker, as expected (`hot-audit/one-queue-red/0-1/stdout:9–10`, `stderr:34–36`). The 8K comparison records 128 distributions with zero KL and zero error (`one-queue-parity/compare.json:2–7,138–143`). Supplied independent binary comparisons cover 32/128/521/9 records at 512/8K/reselection/32K; I did not rerun them. Both reselection logs show 96 experts moved at position 1024.

- **Correct — performance claims remain bounded.** The six `one-queue-speed/*/run.json:44–47` records support:
  
  | Pair | Control | Candidate |
  |---|---:|---:|
  | 1 | 23.11 | 26.79 tok/s |
  | 2 | 20.81 | 26.77 tok/s |
  | 3 | 22.11 | 26.79 tok/s |

  Each measures 120 steady forwards. Candidate prefill averages **119.5 ms higher**, leaving the hard no-regression gate open. Speed logs retain 93 slots and 706 MiB free. At 32K, both arms retain 88 slots but report **676 MiB free against 700 MiB reserved** (`one-queue-32k/{0-0,1-1}/stderr:12–15`). That gate fails in both arms; this A/B does not attribute the shortfall to one-queue. The approximately 47 tok/s target remains unmet.

- **Fixed:** None; read-only review.
- **Finding:** No issues found.
- **Merge verdict: OK with notes** for retaining this **opt-in experimental milestone**, not default or release promotion.

### Next action

Establish paired prefill/first-token/tail non-regression, resolve the common 32K reserve shortfall without lowering the reserve, and exercise persistent reset/reuse/cancellation and final-layer teardown. Qualify CUDA runtime separately.

### Review limits

No edits, commands, tests, builds or GPU execution. HIP/CUDA compilation and 90 Python/4 CTest passes are supplied results, not independently verified here. The available working-tree diff combined earlier experiments and was context-truncated; no bounded one-queue-only patch was available. This verdict covers the named current-source seams and inspected evidence—not every working-tree change or a committed range.

Evidence paths abbreviated above are under `bench/kolibri-7800xt-20261125/`.