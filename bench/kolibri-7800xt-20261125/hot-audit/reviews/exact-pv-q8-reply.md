## Review

**Scope:** the initially inspected exact packed-pairs and resident gate/up Q8 milestone, its runner, campaign section, prior packed-live review and raw `exact-{pv,q8}-*` artifacts. Line numbers below refer to that initial snapshot. Concurrent shared-Q8 activation-image edits are excluded, as agreed with the supervisor.

### Correct

- **Head-pair geometry is correct for 48 query / 4 KV heads.** Each KV group has 12 queries, so adjacent pairs cannot cross groups. The producer’s interleaved indexing matches the `float2` consumer, which selects KV head `(2*pair)/12`. Four 32-thread tiles cover all 128 dimensions (`src/kolibri/kolibri_engine.cu:1797–1806,2003–2026`). Allocation requires an even queries-per-KV-head ratio (`:5788–5791`).

- **The inspected arithmetic is preserved.** Grouped scores and the existing 128-thread softmax reduction remain unchanged. Packed weights are **unnormalized exponentials**; each head retains its own position-ordered accumulator and original final division (`:1751–1807,1844–1881,1995–2026,3410–3420`). This is distinct from the earlier numerical packed prototype.

- **Dispatch is bounded and opt-in.** Allocation requires `ATTN_PACKED_ORDERED`, grouped attention, one-queue storage and compatible geometry. Dispatch additionally requires eligible single-pass grouped scores, full attention, no transposed V and no KV-int8. Sliding, long-context and other execution paths retain their existing branches (`:3373–3427,5771–5792`). Neither new optimization is selected without its flag. No new prefill arithmetic is introduced.

- **Scratch and Q8 ownership look sound in this supported path.** Packed producer and consumer run sequentially on `st`; every visible weight and denominator is rewritten before consumption. For resident reuse, gate quantizes `s.h`; gate and up consume the same Q8 image with identical shape and zero input stride on `slot_st`. Down subsequently quantizes its separate SwiGLU activation (`:2248–2273,3713–3740`). Reuse requires one-queue execution, excluding independent stream/graph/compact modes (`:3294–3296,3709–3718,5755–5764`). Shared work follows resident submission (`:3804–3816`). `native_mmvq_ids` launches consumers without replacing that activation (`src/kernels/cuda/native_mmvq.cu:3675–3684`). No intervening Q8 overwrite was found.

- **The runner isolates the experiments.** `decode_exact_experiments.py:8–23` holds PV8 and one-queue fixed while changing the selected flag. `decode_forced.py:30–42,76–106` checks dispatch markers, actual forced history, timing validity, scored steps and dump size. The retained red-run logs lack both new markers while showing ordinary PV8/one-queue dispatch (`hot-audit/exact-{pv,q8}-red/0-1/stderr:18–21`).

### Correctness evidence

Both experiments have separate 16- and 128-record comparisons reporting:

- 128,000 logits per record;
- zero bidirectional KL;
- zero maximum absolute error;
- complete top-1 agreement.

Sources: `exact-{pv,q8}-8k/compare.json:2–7,26–31` and `exact-{pv,q8}-8k-128/compare.json:2–7,138–143`, under `bench/kolibri-7800xt-20261125/hot-audit/`.

Metadata matches binary SHA `55541886…` and prompt SHA `6848ffbb…`; the 128-record pairs reverse execution order. The comparator rejects non-finite inputs (`tools/kolibri/logit_compare.py:27–35`).

I inspected stored comparisons, metadata and logs, but did **not** independently recompute binary equality. The JSON establishes numerical equality, not a standalone byte-equality certificate; the separate byte-identical claim remains supplied evidence.

### Performance and memory evidence

Each speed set uses OFF/ON/ON/OFF order, separate from logit dumping, with 120 scored forwards per run:

| Experiment | Pair 1 control → candidate | Pair 2 control → candidate |
|---|---:|---:|
| Packed ordered | 26.673 → 27.148 tok/s | 26.783 → 27.206 tok/s |
| Resident Q8 reuse | 26.746 → 26.756 tok/s | 26.938 → 27.173 tok/s |

Sources: `exact-{pv,q8}-speed/*/run.json:44–47` and `stdout:10`. Matching hashes appear at `run.json:2,28`; stderr confirms the expected dispatches.

These support approximately **+1.7% packed throughput** and **+0.45% resident-Q8 throughput** in this set. The latter is too small to bank. Mean prefill deltas are approximately −5.8 ms and −8.9 ms; two pairs do not establish broad prefill non-regression.

All speed arms retain **93 slots/layer**:

- Packed control/candidate: **53/49 MiB** fitted headroom; **706/702 MiB** startup free.
- Q8 control/candidate: **53 MiB** fitted headroom; **706 MiB** startup free.
- Reserve remains **700 MiB**.

Evidence: each speed arm’s `stderr:12–15`.

The approximately 4 MiB figure describes observed fit/free-memory movement. The new logical weight payload is **2.25 MiB** at 48×12,288 floats, plus 48 float denominators. Startup headroom does not establish a long-request memory floor.

### Fixed

None. Read-only review; no edits, shell commands, tests, builds or GPU execution.

### Finding

No issues found.

### Limits

This covers one 8K prompt, 12K allocated context, forced histories and the measured gfx1101 configuration. It does not qualify:

- stacked PV+Q8 gains;
- 32K or threshold-transition behavior;
- serving prefix reuse, reset or cancellation;
- latency tails;
- CUDA runtime.

HIP/CUDA 13.1 builds and 90 focused Python passes are campaign-reported results (`docs/experiments/kolibri-rx7800xt-campaign.md:786–797`), not independently rerun here. The original numerical packed arm remains unqualified.

Approximately **27.2 tok/s is not the archived 47.23 tok/s milestone**, nor a same-day matched comparison with it.

### Most promising next architecture experiment

Test a coherent **grouped-score → packed unnormalized weights → wider query-sharing ordered-PV pipeline covering sliding layers**, rather than another isolated quantizer removal.

Preserve per-head score/reduction order and chronological PV accumulation. First compare identical captured Q/K/V around ring wrap and the single-pass boundary; then require full-logit equality and separate unprofiled timing, charging packing/cache work and reserve costs.

The diagnostic attention gap motivates this direction but does not predict recoverable wall time (`docs/experiments/kolibri-polystrata-decode-recipe.md`, “Fresh diagnostic traces” and “Priority 1”). Normalized weights or position-partial reductions would require the numerical qualification track.

Immutable Q8 images at the two actual norm boundaries remain a separate experiment—not established by this small resident-only result. Concurrent implementation was excluded.

Suggested supervisor CPU checks: run `python -m pytest tools/kolibri/test_logit_compare.py bench/kolibri-7800xt-20261125/test_decode_forced.py`, then independently verify finiteness and exact bytes for all four parity pairs.

### Merge verdict

**OK with notes** for retaining these two opt-in experimental milestones. This is **not** approval for default promotion, general runtime qualification or a 47 tok/s claim. Preserve existing full-logit, prefill and reserve gates.

The full review was also transmitted through the supervisor progress channel for artifact recovery.