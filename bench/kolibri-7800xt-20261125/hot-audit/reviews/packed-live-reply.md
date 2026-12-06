## Review

### Correct

- **Live-input replay addresses the previous main evidence gap.** Packed attention runs after KV preparation; its output is saved, ordinary attention runs on the same Q/K/V, and packed output is restored before output projection (`src/kolibri/kolibri_engine.cu:3291–3310,3393–3418`). No indexing or restoration fault was demonstrated in this seam by static inspection.
- **The shadow control respects geometry.** Sliding mirrors are rebuilt completely at each probe, avoiding stale mirrors skipped by intermediate packed tokens (`:3256–3259,3314–3327`). Their allocation uses the physical row count (`:6041–6055`). At 32K, visible rows exceed the default 11000-row threshold, so the full-layer control is the ordinary long-context fallback—not PV8 (`:742,3331–3389`).
- **The FP64 reducer is appropriate.** It reads KV-head-major FP16 storage, selects chronological modulo-ring slots, and computes stable softmax and attention in FP64 (`bench/kolibri-7800xt-20261125/packed_probe.py:10–37`). The poisoned-invisible-slot test checks ring ordering and truncated-file rejection (`test_packed_probe.py:9–22`). That test validates the reducer, not GPU integration independently.

The six distinct stored snapshots report:

| Position/layer | Packed maximum absolute FP64 error |
|---|---:|
| 8190/L0 | 1.37e-7 |
| 8190/L4 | 2.49e-7 |
| 8207/L0 | 1.59e-7 |
| 8208/L0 | 1.34e-7 |
| 32767/L0 | 1.55e-7 |
| 32767/L4 | 4.00e-7 |

Sources: `bench/kolibri-7800xt-20261125/hot-audit/packed-live-8k/attention.json:1–38` and `packed-live-32k/attention.json:1–20`. Positions 8207/8208 cover immediately before and at the 513-row ring wrap.

At 8190/L4, control error is 3.68e-6 versus packed 2.49e-7. At 32767/L4, control is better: 2.07e-7 versus 4.00e-7. Packed is therefore not uniformly more accurate, and neither implementation is an exact-real oracle.

- **Router scores have the intended meaning.** The dump adds selection bias to raw router logits, matching native selection; expert weights instead use unbiased sigmoid logits (`src/kernels/cuda/native_router.cu:215–254`; probe at `src/kolibri/kolibri_engine.cu:3435–3457`). I used the newline-correct `packed-live-router` rerun, not the intentionally malformed original router file.
- **The router A/B is meaningfully matched.** Binary hash, prompt hash, forced IDs, context and mixed execution match (`packed-live-router/{0-0,1-1}/run.json:2–48`). Raw stderr confirms the same 12 decode inputs and expected dispatches. Both retain matching MMQ reuse/admission counts and 93 slots/layer. Packed leaves 702 MiB free versus control 706 MiB, against the same 700 MiB reserve (`stderr:10–36`). That is unchanged residency, not zero scratch cost.

### Finding

**P2 — The new 32K evidence does not clear the auto-fit reserve gate.**

`packed-live-32k/0-1/run.json:9–18` requests context 36864 and `--expert-slots auto`, but its `stderr:12–16` reports **666 MiB free against the 700 MiB reserve**, with an explicit warning.

Smallest correction: record this as an unmet gate, establish a matched 32K control, and account for the shortfall before acceptance. Do not lower the reserve. Without that control, this does **not** establish that packed caused a regression or that the diagnostic diff introduced an allocator bug.

### Amplification: supported, not causally localized

`packed-live-router/router-compare.json:8–31,1048–1123` reports:

- L0 router maximum difference: **4.196e-5**.
- L40: **0.0163064**, with the first recorded pick-order change.
- L42: **0.01834369**, with the first membership change: expert **128 → 64**. Control sixth/seventh margin: **0.00271058**.

Raw router TSV rows 41–43 corroborate the selected IDs. Differences grow before membership changes, so changed membership cannot explain their initial appearance. Growth is not monotonic. Also, unchanged expert IDs do not imply unchanged expert weights: unbiased sigmoid weights can already differ.

This supports **downstream amplification of small attention differences**, but does not identify quantization, routing, residuals or normalization as the dominant cause. Every packed layer changes arithmetic; only selected layers received same-input FP64 checks. Later packed-trajectory inputs are not reference-trajectory inputs. An unsampled local attention defect remains unexcluded.

The earlier end-to-end divergence remains material: mean forward KL **0.219804**, maximum KL **2.338619**, maximum absolute logit error **5.649460**, and worst reference-winner rank **17** (`packed-8k-logits/compare.json:2–42`). Small sampled operator errors do not qualify those full-logit differences.

### Baseline equivalence and stream effects

`packed-live-router/router-compare.json:2–5` records that both probed arms reproduce their respective prior logits; the supplied claim covers 12 aligned records per arm. This supports output noninterference on those samples. I inspected the stored checks and source, but did not independently recompute binary equality or FP64 reductions.

Shadow attention, copies and restoration use `st`; router capture follows and synchronizes the router-selected stream (`kolibri_engine.cu:3291–3310,3396–3403,3437–3444`). The mixed executor rejects a nonlegacy decode stream (`:3220–3224`).

Nevertheless, added synchronization, host I/O and full mirror rebuilds change scheduling and memory traffic. They can conceal timing-sensitive behavior. Replay equivalence is not a general race-freedom or lifecycle proof.

**All probe timings remain diagnostic.** Neither their apparent A/B direction nor the one-step 32K timing establishes a speedup.

### Smallest decisive next experiment

Before another speed campaign:

1. At the first forced token, position 8190, extend same-input shadow attention checks through L42. Compare each layer against FP64 and capture post-projection/residual/norm activations, actual Q8 images, router logits and unbiased selected weights around the first large amplification.
2. If local attention errors remain small, run a **single-layer intervention**: packed at L0 only, ordinary attention thereafter, versus all-ordinary control on the identical history. This separates propagation of one perturbation from continual perturbations at every layer.

Frozen routing is a secondary diagnostic, not acceptance evidence or a substitute for checking weights.

**Keep packed shelved as an opt-in numerical experiment while pursuing arithmetic-preserving one-queue mixed execution** (`docs/experiments/kolibri-polystrata-decode-recipe.md:41`). Preserve CPU/GPU partition, per-pick arithmetic and merge order; use correctly scoped immutable Q8 images and mapped unweighted rows first. Prove ownership at the next-router fence and separately for the last layer, reset, cancellation and teardown. Require finite, bit-identical full logits.

Packed still needs the separate numerical, repeatability/lifecycle and paired task-quality qualification required by `docs/KOLIBRI_ACCURACY_POLICY.md`, plus explicit promotion approval.

### Validation and verdict

- **Fixed:** None. Read-only review; no edits, shell commands, tests or GPU execution.
- HIP/CUDA 13.1 compilation and 90 passing focused Python tests are supplied campaign claims (`docs/experiments/kolibri-rx7800xt-campaign.md:764`), not independently rerun here. No CUDA runtime qualification is inferred.
- Suggested supervisor CPU check: `python -m pytest bench/kolibri-7800xt-20261125/test_packed_probe.py`, followed by regeneration of reductions and byte comparisons.
- Scope: the named diagnostic seam and supplied milestone evidence—not the entire unrelated working-tree delta or a committed range.

**Merge verdict: OK with notes for retaining the opt-in diagnostic milestone. BLOCK numerical acceptance, default promotion or a claimed ~47 tok/s milestone.** Diagnosis has improved; performance and accuracy qualification have not been established. Prefill, reserve and end-to-end gates remain intact.

Full review also transmitted through the supervisor progress channel for recovery.