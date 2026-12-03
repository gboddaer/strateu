# Task ledger: tier-2 certificate for the packed decode arm (D)

Prepared 2026-12-03 on branch `p4-gfx1101-default`. Policy:
[docs/KOLIBRI_ACCURACY_POLICY.md](../../../docs/KOLIBRI_ACCURACY_POLICY.md),
"Opt-in fast arms: the two-tier track" (owner-approved thresholds, 2026-12-02).
Certificate tool: `tools/kolibri/fast_arm_certificate.py`. This ledger tracks the
work; `run-certificate.sh` drives the GPU stages. Statuses are only `DONE`,
`FAIL` (with numbers), or `NOT-RUN(reason)`. Nothing here flips a default.

## Arm under certificate

The "Q8_K + packed" decode arm, previously arm **D**:

- `STRATA_KOLIBRI_SLOT_Q8K=1` + `STRATA_KOLIBRI_SLOT_Q8K_BATCH=1` (Q8_K resident
  expert slots, batched/static placement)
- `STRATA_KOLIBRI_DEC_ONE_QUEUE=1`, `STRATA_KOLIBRI_DEC_STREAM=1`
- `STRATA_KOLIBRI_ATTN_PACKED=1` (full layers, the packed attention path)
- CLI: `--expert-slots 88 --expert-slots-hot --expert-slots-profile seed.tsv`
  (counterbalanced block) or `--expert-slots auto` (dump instrument)
- Recipe of record: `bench/kolibri-7800xt-20261125/run_numerical_8192.py`
  (`d-packed` arm, lines 53-77); speed block: `hot-audit/goal-report.md`,
  "Counterbalanced A/D block".

**Blocking fact:** `STRATA_KOLIBRI_SLOT_Q8K` and
`STRATA_KOLIBRI_DEC_ONE_QUEUE` exist only on the candidate-tree branch
`tile32-default` (commit `d4947d3c`); the cleaned tree that `p4-gfx1101-default`
descends from removed them ("clean split" `ce03226c`). The port (T1) is the
first task; without it the arm cannot run against the current engine.
`STRATA_KOLIBRI_ATTN_PACKED`, `DEC_STREAM` and `ATTN_PV_LOAD8` are in the
current tree. Port surface per `git diff main tile32-default -- src/kolibri/`:
~1,100 engine lines, `packed_attention.cuh` (+106),
`expert_stream_kernels.cuh` (+122), plus tests.

## Gates (owner-approved 2026-12-02; no local changes allowed)

| # | Gate | Threshold |
|---|---|---|
| 1 | Teacher-forced top-1 on identical forced histories, full-logit dumps | >= 98%; mean/P95/P99 KL recorded |
| 2 | Free-run greedy chase (`tools/kolibri/greedy_chase.py`, >= 4 prompts) | median first-divergence >= 12 steps; no step-0 |
| 3 | Divergence character (dump replay at divergence) | arm pick in default top-5, gap <= 0.5 nats; no > 2.0-nat majority overturn |
| 4 | Held-out PPL vs the current default | point <= +0.35%; paired bootstrap interval recorded (interval not required to pass) |
| 5 | Functional: degeneration, needle, 33-case | no new failures; 33-case >= recorded PolyStrata (32/33, 33 ties) |
| 6 | Cross-engine chase vs llama.cpp / PolyStrata | context only, recorded |

## Prior evidence (all on the campaign box; candidate-tree binaries, pre-clean)

| Item | Result | Source |
|---|---|---|
| Decode speed, counterbalanced static 88 | D 34.257 vs A 23.440 tok/s = **+46.2%** | `hot-audit/goal-report.md` |
| Decode speed, dynamic reference | D 38.11-38.57 vs A 32.1-32.7 tok/s | same |
| Teacher-forced top-1, 128 rows | **91.41%**, mean KL 0.1424 | `hot-audit/goal-isolate/compare-a-ship-vs-d-scope2-full.json`; `goal-numerical-gates.md` |
| Teacher-forced top-1, 8,192 rows | **93.49%**, mean KL 0.0624, gates FAIL | `hot-audit/goal-numerical/8192/compare-a-d.json` |
| Teacher-forced top-1, 32K/1024 rows | 98.44%, mean KL 0.0177 (mixed-row sample) | `hot-audit/goal-numerical/32k/compare-a-d.json` |
| Held-out PPL point | D 12.1227 vs A 12.0805 = **+0.349%** | `hot-audit/goal-functional/heldout-nll.json` |
| Held-out PPL interval (20k draws, seed 8032) | **-0.67% to +1.41%** (crosses +0.35%) | `hot-audit/goal-functional/heldout-paired-ci.json`; tool `heldout_paired_ci.py`; corpus `heldout_ids8191.txt` |
| Functional 33-case | 32/33 both engines, 33 ties | `hot-audit/goal-report.md` "Functional breadth" |
| Greedy chase for D | none exists with the new tool | - |

Expectation, stated before any run: gate 4's point estimate passed on the prior
measurement by ~0.001 pp; gate 1 failed it by ~4.5 pp at 8K. The certificate is
run to measure these on the **current** trees and record the result, and the
prior numbers are not grandfathered. A gate-1 FAIL ends the sequence with the
remaining tasks `NOT-RUN(gate 1 failed)`; that is a completed, honest
certificate, and the arm stays unpromoted.

## T1 port record (2026-12-03)

Ported from `tile32-default` (`d4947d3c`) onto `p4-gfx1101-default`: `kolibri_engine.cu` (plus
`expert_stream_kernels.cuh`, new `packed_attention.cuh`, the `native_mmvq.hpp`/`native_mmvq.cu`
slot-kernel additions, the q8k-quantizer test change, and the unregistered `tests/kolibri/packed_attention.cu`
probe). `kolibri_expert_partition.hpp` and its test were NOT ported: nothing in either tree includes the
header. CMakeLists is unchanged (its only candidate-side delta registered the unported partition test).

The candidate tree diverges from the shipped default in eight default-behavior decisions, identified by
reading the full 1,655-line `main..tile32-default` engine diff. Each was reconciled so the default path
(no arm envs) stays byte-identical:

1. `STRATA_MMVQ_SLOTS` default ON -> OFF (the shipped tree has no `native_mmvq_slots` dispatch).
2. `STRATA_KOLIBRI_PF_HOT_FEED` default ON -> OFF (the recipe sets it explicitly when replicating arm D).
3. `STRATA_KOLIBRI_SLOTS_GRAPH` default ON -> OFF.
4. `STRATA_KOLIBRI_SLOTS_OVERLAP` default ON -> derived: ON only with `DEC_ONE_QUEUE` or `SLOT_Q8K`; an
   explicit env value (including 0) always wins. This keeps the candidate's added `slots_use_stream` and
   one-queue-auto gates inert on the default path (they now require an arm env).
5. The selected-MMVQ gate regained the shipped `g_expert_no_pin` requirement (the candidate relaxed it).
6. `MMQ_DEFER_CPU_PREP` and `MMQ_TAIL_ONLY` gfx1101 arch-auto defaults -> env-only.
7. The tile-rows whitelist regained `64` (the shipped tree kept the 64-row control).
8. `STRATA_KOLIBRI_SLOTS_PER_LAYER` was checked and LEFT AS SHIPPED (it exists in `main` with the same
   `env_on_default_on` default - candidate and shipped agree here).

Build: `build-kolibri-7800xt/strata-kolibri`, SHA-256 `ae4d320c57cfb71c…`
(binary copy `/tmp/packed-cert/strata-kolibri-packed`; full hash at `/tmp/packed-cert/packed.sha`).
`dequant_bf16_test --selftest` passed after the build (7,168 values covered -> OK).

## T2 record (2026-12-03)

Instrument: the recorded `clean-scratch-probe` fixed-86 command and environment
(`hot-audit/clean-scratch-probe/command.json`; `PF_MMQ=1` + the shared-experimental tuning table +
`ATTN_PV_LOAD8=1`, `--expert-slots 86`, 5 forced tokens, 12 logits rows). Chosen because its preserved
Dec-2 logits are a byte-exact campaign artifact - run 1 on the default binary (`6832e2dfa493…`) reproduced
them byte-for-byte (`f839d6ed…`, cmp 0), validating the instrument.

- v1 ported binary (`ae4d320c…`): DIVERGED (`ac9376b0…`; row 0 differs, whole-state magnitude).
- Root cause (read from the full diff, confirmed by v3): the port silently changed the DEFAULT path in
  three ways: (9) `pf_layer_pair_on()` auto-enabled the MMQ layer-pair prefill whenever `PF_MMQ=1` - which
  this command sets; (10) `MMQ_PIPE`/`MMQ_DMA`/`PF_SLOTSRC` staging paths were default-on (the shipped
  tree has no DMA staging); (11) the decode slot gemv was replaced (shipped `native_mmvq_selected` over
  the host id list -> `gemv_ids`/`native_mmvq_ids` over device ids) and the pool-pick predicate changed
  (`slot_ids[k] == S` vs the shipped `g_ids_host[k] >= S`).
- Fix: (9) and (10) made env-only; (11) the shipped slot-gemv block, pool predicate and `g_st` sync are
  restored verbatim on a new `arm_slots` gate (one-queue, resident Q8_K, compact, slot-graph, mixed-exec
  arms take the ported block). Reconciled port list now items 1-11 in the T1 record.
- v2 (`99bc3a5b…`) reproduced v1's divergence (the fix for (11) was not yet in); v3 (`68ed2e39…`)
  gives `cmp` 0 against the default binary. Dumps: `/tmp/packed-cert/pair/h_{def,packed}.bin`;
  v1 dump kept as `h_packed-diverged.bin` for the record.

## Gate-1 record (2026-12-03)

Both arms ran the 8,191-id forced history (`tools/kolibri/decode_ids8191.txt`), 8,192 logits rows each,
rc=0, shared seed profile, serialized on the GPU. Reference = a-ship on the default binary
(`6832e2dfa4936e03…`); candidate = d-packed on the ported binary (`68ed2e395b190637…`); d-packed stderr
carries all four arm markers (resident Q8_K, batched resident Q8_K, one-queue mixed expert, packed FP16
attention). Verdict: **top-1 74.58%** (4096-row sample, vocab 128000 verified), **mean KL 0.4648**,
p95 1.874, p99 6.746, max 18.84; high-confidence (margin > 1.0) flips 253 of 2371 - a wide FAIL of the
98% gate, and far worse than the campaign-era D arm (93.49%, mean KL 0.0624 at the same row count).

Disclosures: (1) the first metric pass passed rows=8193 - vocab computed 127984, every sampled row
shifted by 16 floats; that pass was discarded and recomputed at the verified 8192 rows (note stored in
the compare JSON). (2) `seed.tsv` is a disclosed substitution (the preserved clean-scratch-probe
profile): the campaign's MMQTOUCH-derived seed was not reproducible; both arms share the same profile so
the arms stay matched to each other. (3) Why the ported arm measures far worse than the campaign D arm
is NOT confirmed; candidates: the batched resident Q8_K path vs the campaign's replay-checked per-pick
path, packed-attention interactions on the merged tree, cross-binary context in the campaign numbers
(its A side was the pre-clean `35d570…` binary). No hypothesis is claimed as cause.

## Tasks

| # | Task | How | GPU | Est. | Status |
|---|---|---|---|---|---|
| T0 | Preconditions | branch `p4-gfx1101-default`, GPU free, >= 20 GB disk, `run_numerical_8192.py` imports, model file present | no | 5 min | DONE 2026-12-03 (branch, GPU free, 77 GB, no engine running, model present) |
| T1 | Port the arm default-off | port `SLOT_Q8K`, `SLOT_Q8K_BATCH`, `DEC_ONE_QUEUE` (+ their hunks of `expert_stream_kernels.cuh`, `packed_attention.cuh`, tests) from `tile32-default`/`d4947d3c` onto `p4-gfx1101-default`; every new flag must default off; build | no | 2-4 h | DONE 2026-12-03 (v3 build SHA `68ed2e395b190637…`; v1 `ae4d320c…` failed T2, see T2 record) |
| T2 | Default-vs-default bit-identity after the port | two forced runs, no env, on the ported tree vs the current binary on the recorded fixed-86 command; `cmp` must be 0 | yes | ~25 min | DONE 2026-12-03 (`cmp` 0: default `f839d6ed86ebea46…` == packed-v3 `f839d6ed…`; the default dump also reproduces the preserved Dec-2 record byte-for-byte. v1/v2 binaries DIVERGED (`ac9376b0…`) - root cause and fix in the T2 record) |
| T3a | Instrument: add `--binary` to `run_numerical_8192.py` | 5-line argparse + cmd change; default argument keeps today's path | no | 10 min | DONE 2026-12-03 (commit da065e7e; smoke T3b passed: rc=0, all four arm markers) |
| T3 | Gate 1: teacher-forced 8,192 rows | `run_numerical_8192.py a-ship` (default binary) vs `d-packed` (candidate binary), fresh out/log roots; compare with the existing compare tooling; evidence in `packed-tier2/gate1/` | yes | ~25 min | **FAIL 2026-12-03: top-1 74.58% (gate >= 98%), mean KL 0.4648, p95 1.874, p99 6.746; high-conf flips 253/2371; both arms rc=0, d-packed carries all four arm markers. `gate1/compare-a-d.json`; record below** |
| T4 | Gate 2: chase | `greedy_chase.py` candidate vs default on the 5 chase prompts (`chase-20261202/prompts/`) | yes | ~35 min | NOT-RUN(gate 1 failed - early-exit rule) |
| T5 | Gate 3: divergence character | `fast_arm_certificate.py` divergence analysis at the T4 divergences (needs gate 1 dumps + T4 tokens) | no | 20 min | NOT-RUN(gate 1 failed) |
| T6 | Gate 4: held-out PPL | re-run the D and A dumps on `heldout_ids8191.txt` with the current binaries, then `heldout_paired_ci.py` (20k draws, seed 8032 as recorded); new tool if the old script no longer imports | yes | ~30 min | NOT-RUN(gate 1 failed; prior +0.349% point / [-0.67%, +1.41%] CI stays context only) |
| T7 | Gate 5: functional | `degeneration_gate.py`, `needle_audit.py`, the 33-case suite with the recorded runner; pin the runner from the goal-functional record before running; 33-case >= 32/33 with 33 ties recorded as ties | mixed | ~1 h | NOT-RUN(gate 1 failed) |
| T8 | Gate 6: cross-engine context | the llama.cpp CPU reference chase as in `chase-20261202/`; recorded, not a gate | no | ~30 min | NOT-RUN(sequence ended at gate 1; the 2 December three-engine chase stays as context) |
| T9 | Assembly + decision | `fast_arm_certificate.py` emits `certificate.json` + summary; per-gate table; docs update only if all gates pass and the owner approves the opt-in; otherwise record FAIL verbatim | no | 30 min | DONE 2026-12-03 (`packed-tier2/certificate.json`: **NOT CERTIFIED**; arm stays unpromoted, not offered as a qualified opt-in; no default changed) |

Order and early exit: T0 -> T1 -> T2 -> T3a -> T3 -> T4 -> T5 -> T6 -> T7 ->
T8 -> T9. The first failed gate ends the GPU sequence; later tasks record
`NOT-RUN(gate N failed)`. T8 may be skipped entirely; it is context.

## Honesty rules

1. Numbers land in this ledger and the certificate as measured, with the binary
   SHAs they came from; no post-hoc editing.
2. A re-run to confirm a near-boundary result (gate 4 will be near-boundary:
   prior point +0.349%) is allowed once, pre-declared, same instrument, and
   both runs are recorded.
3. Anything not measured on this box today is labelled as prior evidence of the
   candidate-tree binaries, never merged into the new numbers.
4. Gate thresholds are the owner-approved ones; changing any number needs
   owner approval recorded before the run it would be judged by.
