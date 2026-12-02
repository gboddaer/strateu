# Kolibri accuracy policy

Accuracy takes priority over speed in Kolibri work. Permit justified floating-point rounding differences only
when qualified; do not knowingly trade accuracy for speed. This policy applies to CPU, GPU, prefill and decode
changes. The decode-specific gates remain in [KOLIBRI_DECODE.md](KOLIBRI_DECODE.md#gates-and-decision-rules).

## Choose the gate from the change

| Change | Requirement |
|---|---|
| Scheduling, prefetch, allocation or memory layout with unchanged arithmetic | Finite, bit-identical full logits on identical forced histories |
| Different accumulation order, or different CPU/GPU expert arithmetic | Separate numerical-fidelity and task-quality qualification; experimental and opt-in until approved |
| Lower precision, new quantization or approximate attention | Separate, higher-risk accuracy project; not part of routine performance work |

Moving computation between CPU and GPU may change accumulation order or activation quantization. Do not call
that a scheduling-only change. Equally, placement alone is not permission to waive bitwise checks if the
arithmetic is meant to stay unchanged.

Matching greedy tokens is not proof of correctness or accuracy. Different tokens can arise from harmless
near-ties, while a small average logit error can hide rare serious failures. No single error threshold proves
that a numerical change is safe.

## Qualification for numerical changes

Require all three:

1. **Numerical fidelity.** Compare complete output distributions on aligned, identical forced histories.
   Measure KL divergence, error percentiles and worst cases, and token-ranking changes relative to the
   reference's winning margin. Include long contexts, attention transitions and mixed expert formats. Do not
   compute cross-arm KL on divergent generated histories.
2. **Correctness and repeatability.** Reject non-finite values, stale results, races and unexplained same-arm
   variability. Check first use, replay, prefix reuse, reset and cancellation. Rounding differences do not
   excuse implementation bugs.
3. **Task quality.** Run paired evaluations of reasoning, coding, factual answers and long-context retrieval.
   Establish reference variability and evaluation sensitivity. Agree the maximum acceptable regression margin,
   sample size and statistical decision rule before seeing candidate results. Report uncertainty; an
   inconclusive result is not a pass. A nonzero margin requires explicit approval, not an assumed speed/quality
   trade-off.

The current engine is a regression reference, not proof of perfect model fidelity. Where practical, also use a
trusted higher-precision reference. Record model, build, hardware, configuration, prompts and raw results so
comparisons can be reproduced. Do not invent measurements or choose convenient thresholds after the run.

## Opt-in fast arms: the two-tier track

The default path stays bit-identical to the last released default (tier 1). A numerically different arm
(tier 2) may ship only as an explicit opt-in — never as a default, never silently — and must carry a
behavioral certificate measured against the *current default binary*, recorded as JSON plus a text summary
beside the arm's documentation. The certificate answers one question: how far does the arm's behavior lie
from the default's, and is that distance characterized? (Cross-engine greedy agreement with llama.cpp or
PolyStrata is recorded as context only; three engines diverge from each other at near-tie steps, so
matching another engine is not a reference — see the 2 December 2026 chase record.)

Agreed thresholds (owner-approved 2026-12-02; any future change to these numbers needs the same approval,
before the qualification run they are judged by):

1. **Teacher-forced argmax agreement**: >= 98% of positions choose the default's top-1 on identical forced
   histories (full-logit dumps; mean/P95/P99 KL recorded alongside).
2. **Free-run greedy prefix agreement**: over >= 4 mixed-language/reasoning/code prompts (tool:
   `tools/kolibri/greedy_chase.py`), median first-divergence step >= 12, and no prompt diverging at step 0.
3. **Divergence character**: every flipped pick sits within the default distribution's top-5 at that
   position with a logit gap <= 0.5 to the default's pick, and no flip overturns a > 2.0-nat majority
   decision (dump-replay at the divergence context).
4. **Held-out perplexity**: point estimate <= +0.35% versus the default on the fixed held-out corpus, with
   the paired bootstrap interval recorded (an interval is reported, not silently dropped).
5. **Functional**: the existing degeneration, needle and 33-case suites — no new failures and 33-case score
   at least the recorded PolyStrata reference.
6. **Cross-engine context**: one greedy chase against llama.cpp and/or PolyStrata on the same model file,
   recorded for context only.

A tier-2 arm that passes ships with the certificate numbers printed in its documentation, with the flag or
environment switch that selects it, and with the default preserved one switch away. Prefill-only arithmetic
changes (which do not alter decode behavior) follow the existing P4 qualification template instead
(`KOLIBRI_P4_SHIPPING.md`: repeatability on full logits, independent teacher-forced screens, the MMQ gate
profile, and a paired speed ledger); a tier-2 decode certificate is not a substitute for it.

## Promotion and immediate scope

- Keep bit-identical full logits mandatory for the next unchanged-arithmetic CPU/prefetch and KV-placement
  experiments. Retain the existing full-logit, reuse and repeatability gates.
- GPU-resident experts with different arithmetic may enter an experimental, opt-in qualification track. They
  must not become a default based only on matching answers, greedy agreement or a single KL threshold.
- Preserve the existing pool and MMQ prefill expectations. Never overwrite them to make a candidate pass.
- Correctness failure rejects an optimization regardless of speed. Numerical acceptance and default promotion
  are separate decisions requiring actual results and explicit approval.
- Measure speed separately from accuracy, with an unprofiled same-day control. Keep load, prefill, capture and
  steady decode timings distinct. A qualified numerical change still needs a demonstrated performance gain.

No universal numerical tolerance is approved by this policy. Limits must be justified and agreed for the
specific change before its qualification results are examined.
