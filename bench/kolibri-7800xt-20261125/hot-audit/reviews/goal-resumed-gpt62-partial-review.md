# Kolibri resumed-evidence review — `mx2bcqi9-wop8ss`

**Reviewer model:** `openai-codex/gpt-6.2-sol`  
**Scope:** Independent, read-only review of the dirty `performance1` worktree. `.git/HEAD` and the branch ref resolved to `c71b6a522ea467535fa4008bc4cee989ad84d9b8`. No edits, builds, engine runs, or GPU use.  
**Disposition:** The earlier rejection is partly addressed. Tile32 has strong evidence of exact logits on the tested histories, but no established speed gain, no demonstrated prefill non-regression, and no passing real 32K reset/EOF qualification. Q8_K/packed remains numerically disqualified. This review is not completion, commit, default-change, or promotion authorization.

In the pointers below, `H` means `bench/kolibri-7800xt-20261125/hot-audit`. I inspected saved raw text output, test logs, run records, and derived metrics. This was not a new binary-dump comparison: where the earlier auditor independently ran `cmp`, hashing, or KL recomputation, I attribute that verification to the auditor. No `source_check` or shell tool was exposed in this review.

## 1. Verified claims and milestone verdicts

| Milestone | Verdict | Evidence and limits |
|---|---|---|
| **Logit audit** | **Supported** | `H/goal-audit-methodology.md` records matching binary, prompt/seed, context, and forced IDs, finite float32 dumps, and directed float64 natural-log KL on aligned histories. The original, confounded shipping-to-candidate screen was **118/128 agreements**, not 10/128; reference→candidate mean/max KL was **0.220/7.522**. It measured total drift, not an isolated packed-attention effect. |
| **CPU/scalar reference** | **Supported for the host probes** | `H/goal-reference/q8k_quant_parity*.log` shows byte-identical AVX2 and forced AVX1 results across the sampled rows/sizes. `q4k_multiblock.log` shows 2,048 bit-identical trials **at each** of four block counts and detection of the wrong-sign mutation in 64/64 cases. `q6k_host_parity.log` shows finite, tolerance-level rather than bitwise agreement: worst relative errors `1.24e-4` versus generic and `1.32e-4` versus double. These are not device-operand or full-model parity. CUDA runtime remains unqualified on this driver. |
| **Matched isolation** | **Supported on the 128-position screen** | `H/goal-isolate/pair-summary.json`: static Q8_1→B had **8 disagreements** (93.75% agreement; mean KL 0.2757); B→C recorded identity; C→D had **10 disagreements** (92.19%; mean KL 0.2085; worst rank 25,308). The static matched A is not shipping dynamic A. Shipping→static also drifts; the original contrast changed placement and scheduling together. Do not add the pairwise KLs or generalize B/C identity to other histories without evidence. |
| **Packed-quality fix** | **Supported as a partial fix; not qualification** | `H/goal-fix-quality.md` records the old all-layer failure and the full-only/shares-16 regression pass: mean KL 0.2085→0.0823, worst rank 25,308→10. This removes a severe failure in the screen; the regression test has looser limits than numerical qualification. The hybrid and Q8_1-plus-packed experiments did not close the drift gap. |
| **Representative numerical qualification** | **Coverage improved; C/D fail** | `H/goal-representative/metrics/` and the 17:50 audit support six segments totaling **8,196 aligned rows** and a mixed **32K-context/512-row** sample. Mean KL for A→C / A→D / C→D was **0.13658 / 0.14047 / 0.13321** at 8K and **0.12854 / 0.12585 / 0.11792** at 32K, against a 0.005 limit. All eight gates failed for these comparisons. Median and tail metrics are now reported. This corrects the earlier docs-only coverage objection, not the numerical failure. |
| **Tile32 exactness** | **Supported on the sampled histories** | The 20:35 auditor records raw `cmp=0` and matching SHA-256 for 8K docs (`f96554c4…`), representative 8K/8,196 (`38aba283…`), and 32K/512 (`df4bf142…`). I read `H/goal-representative/metrics/A-A32-32k1024.json`: 1,024 finite rows, zero KL/RMSE, unit agreement/cosine, eight gates passed. `goal-report.md` reports `cmp=0` and `66db90e9…` for that pair; I did not independently verify its dump bytes. The 8K representative comparison is cross-binary, with shipping A recorded as `35d570…` in `logs/text/a-ship/run.json` and the tile side reported as `3d817…`. None of these results implies full 32K-position coverage or serving reset exactness. |
| **Functional** | **Useful bounded evidence, not broad equivalence** | `H/goal-representative/saved-checks.json` records actual add/search execution and eight compiled/run code outputs, **six passing** with the same `code-line-edit` failure (`-6`) on both engines. Structured/tool rows were 8/8. Earlier auditors checked the 16K/32K needles and the tile32 33-case rerun (**32/33 each, 33 ties**). These are small suites; the Strateu/PolyStrata supplemental checks are not a fresh tile32 A/T functional matrix. `H/goal-functional/heldout-nll.json` supports packed PPL +0.349% and Q8_K +0.688%; the former does not override full-logit failures. |
| **Qualification and reporting** | **Partial** | `H/goal-qualification/ctest_relevant_fresh2.log` records **2/2** passing (`res_top_zero`, dequant); the report attributes the improved result to selecting the current binary with `KOLIBRI_BIN`. This addresses those two failures in that run, not the whole historical relevant suite. `known_gaps_tile32.log` and `/home/gbo/kolibri-goal-qual/known-gaps-tile32/gaps.json` support 4/4 prefix/cancel properties, not reset/EOF. `H/goal-representative/tile32ship32k/reserve.log` records **774 MiB free** against 700 MiB for that numerical setup. |

## 2. Contradicted claims: exact-path timing

The older 106-slot/no-MMQ tile block and the static-88 A/D block are not shipping-A controls. That configuration gap **was corrected for one preserved block**: `H/goal-representative/shipping-tile32-bench/summary.json` and per-run `run.json` record `--expert-slots auto`, the same hot profile, token file and forced IDs, `--ctx 12288`, and `PF_MMQ=1`, with `ATTN_TILE_ROWS=32` on T. The A and T stderr I checked both confirm MMQ active, **93 slots/layer**, and **704 MiB free** against the 700 MiB reserve. Those stderr lines corroborate the path; they are not a binary hash.

I read all six preserved `*/stdout` outputs. These are the raw `DECODE_BENCH` fields, not numbers copied from the summary:

| Order | Arm | Steady steps | Steady ms | Prefill s |
|---:|:---:|---:|---:|---:|
| 01 | A | 113 | 3466.614 | 25.998247 |
| 02 | T | 113 | 3377.612 | 31.632469 |
| 03 | T | 113 | 3414.042 | 26.038378 |
| 04 | A | 113 | 3411.802 | 28.476750 |
| 05 | A | 113 | 3408.802 | 26.462957 |
| 06 | T | 113 | 3429.698 | 26.061826 |

Using `1000 × steady_steps / steady_ms`, then averaging by arm, gives **32.9555 vs 33.1672 tok/s**, T−A **+0.2117 tok/s (+0.64%)**. The sample SDs from those six values are approximately **0.311 / 0.261**, not the report’s **0.319 / 0.284**. The point estimate is supported; a reproducible gain is not. The matched prefill table now includes both slow runs. The report opening’s **34.40 s A** figure does not occur in the preserved block or either of the two historical summaries inspected; cite its source separately or do not attribute it to this evidence. No prefill non-regression is established.

**Six per arm is summary-level evidence only.** `/tmp/shipping_block1.json` survives as a summary; `/tmp/shipping_block2.json` matches the preserved block. Combining their rates supports the historical **32.708 vs 33.003 tok/s (+0.90%)** arithmetic. The previous auditor reproduced the reported interval (−0.086 to +0.677 tok/s), which spans zero. I found no recovery of block 1’s overwritten raw stdout/stderr. These are two six-run summaries, not twelve inspectable raw runs.

## 3. Weak, unclear, or unsupported claims

- **Real lifecycle qualification — not passed.** The 14/14 result uses the fake engine, as `tests/terminal/test_lifecycle_matrix.py` explicitly states. The real prefix/cancel results are separate. The supplied WIP status says the initial 32K auto run stopped at **674 MiB** and the **88-slot** candidate trial exited cleanly on EOF but produced different reset logits. I did not independently inspect that WIP probe. Neither the clean EOF nor the older 774 MiB numerical log can turn that into a matched serving pass.
- **Complete relevant CTest or Python suite — not established.** `ctest-relevant.log` still records three failures out of 19: missing `/data4` load fixture, invalid-kernel `res_top_zero`, and dequant. `ctest_relevant_fresh2.log` covers only two tests. The Q6_K signed-zero classification and Python environment explanations are narrower findings; the latter are not proof of a persisted clean suite. The formerly missing `known_gaps_current3.log` now exists and is readable, but does not expand the properties tested.
- **Every historical milestone independently reviewed with traceable provenance — not established.** The audit/reference fallback reply names `halogen-qwen3.8-flash-next` but contains only “complete,” with no substantive verification. Older `gpt-6.2-sol` labels do not establish the model actually used. The saved final matched review still says **not complete** and predates these corrections. This artifact provides new review evidence for its stated scope; it does not retroactively authenticate those calls.

## 4. Material source-quality concerns

`.pi/goals/goal_events.jsonl` records the latest rejection I found at `2026-11-30T20:35:54.821Z`, audit `279bb4e5-9410-41ba-bf05-233b1ab11cad`. Its byte-comparison checks are stronger evidence than a current report table. Its timing finding is independently corroborated by the raw files above. Neither a JSON summary nor a command path proves the exact executable bytes or complete inherited environment at launch. The timing report attributes the build to `3d817…`; the checked timing record preserves the path and configuration, not a contemporaneous digest. The quality gate document specifies thresholds, but timestamp ordering alone does not prove preregistration.

## 5. Missing evidence

- Block 1 raw timing files or a fresh, separately preserved shipping A/T block with per-run command, environment, hashes, stdout/stderr, and uncertainty.
- Matched real 32K serving reset and EOF records, including reserve, repeat runs, and full-logit comparison against the appropriate fresh state. The supplied WIP reset mismatch remains unresolved.
- A fresh relevant CTest suite with the model fixture and current binary, retained clean-environment Python output if claiming a suite pass, and device/runtime evidence if claiming CUDA parity.

## 6. Material contradictions remaining in the report

The headline now correctly separates **exactness** from **unestablished speed**. The stale “~102 minutes” claim is gone, and the report attributes removal of the time cap to a Dec. 2 user instruction; the goal events I read show resumption, not the instruction text. The same budget section still says work stopped because “no gate-passing change was found,” which conflicts with the report’s own numerical gate results for tile32. The representative 8K binary paragraph also first suggests `3d817…` for the whole comparison, then correctly describes the cross-binary comparison. State the two sides once, explicitly. Likewise, use “passed exact-logit checks on the tested histories,” not “eligible” or “qualified” without naming the outstanding gates.

## 7. Implications for the original conclusion

**Warranted:** On this RX 7800 XT and model, tile32 preserved full logits on the checked offline histories. The preserved shipping-config block observed a **+0.64%** decode point estimate, with no established speed gain or prefill non-regression. Q8_K/packed still fails the numerical gates despite positive functional checks and higher throughput in its own configurations.

**Not warranted:** A promotion-ready optimization, a real serving lifecycle pass, CUDA runtime qualification, or closure of the previous auditor’s evidence objections. Keep the exact-logit result and the negative numerical result; do not turn either into authorization to commit, promote, or change defaults.