# Kolibri-1 RX 7800 XT campaign — final report (updated after audit)

Goal `mx2bcqi9-wop8ss`. Date 2026-11-30 UTC. Hardware: RX 7800 XT
(`gfx1101`), Linux, HIP. Model: `Kolibri-1-Q4_K_M.gguf` (128,000-token
vocabulary). All measurements are from this host and model.

## Result

**Tile32 preserved offline logits. Its speed result depends on the configuration.** Shipping Q8_1 with `ATTN_TILE_ROWS=32` produced byte-identical full logits to shipping Q8_1 at 8K docs, the six-segment representative 8K matrix (8,196 rows), 32K/512, and 32K/1024. The preserved three-runs-per-arm matched block measured **33.167 versus 32.956 tok/s (+0.64%; no significant speed gain)**. That block includes prefill observations of 28.48 s (A) and 31.63 s (tile32), so prefill non-regression is not claimed. A separate 89-slot block with more VRAM headroom measured **34.033 versus 33.290 tok/s (+2.23%)**. A same-profile replication did not reproduce the gain: **33.256 versus 33.551 tok/s**. Tile32 is merged under the amended objective: the original 1% static-prefill gate failed; the user then authorized a post-hoc 4.0% merge gate, and the measured 3.535% upper bound passes that exception. This is not a 1% pass. Dynamic serving reset exactness remains a documented failure. The larger Q8_K+packed result (38.11–38.57) remains unqualified. **These exactness and speed sentences are candidate-tree (pre-clean-binary) results; the merged binary's own evidence is recorded below — the tile32/tile64 control pair is byte-identical, and the preserved matched-profile dumps are disclosed as not reproduced by the merged binary.**

PolyStrata remains a reference only: 47.2255 tok/s archived (binary SHA
`44e780f74428fcae91994e1449095f2bffd879910fb124026a4a346984c0cef0`);
fresh 46.734 and 46.556 tok/s.

## Fresh timing with VRAM headroom

The historical auto-fit profile was not repeated to completion: an attempted
provenance run reported 704 MiB at startup but a live DRM sample showed about
533 MiB free, at which point the run was stopped. The fresh matched benchmark
instead used 1,100 MiB fit headroom (89 slots per layer), with identical input
profiles copied per run and a 700 MiB abort threshold. Neither arm went below
982 MiB in the sampled DRM readings. This is not a shipping slot-count result.

Six runs per arm, counterbalanced in adjacent pairs, measured 33.290 versus
34.033 tok/s (shipping arithmetic versus tile32; +2.23%). The paired mean
delta was +0.743 tok/s, 95% t interval +0.148 to +1.338. Omitting the last pair
as a sensitivity check (not the primary analysis) gives +0.595 tok/s with an
interval of −0.009 to +1.200. Prefill averaged 26.345 versus 26.094 s, paired
delta −0.251 s (95% interval −0.822 to +0.321 s); this is not proof of
prefill non-regression. The [same-profile replication](goal-representative/shipping-tile32-headroom-replication-20261202T094448Z/summary.json) measured 33.551 versus 33.256 tok/s (A versus tile32), paired delta −0.295 tok/s (95% interval −2.455 to +1.865). The 29.53 tok/s tile32 run completed normally and is retained; no cause was established. The lowest sampled DRM reading was 981.8 MiB. Prefill averaged 26.220 s in each arm (paired delta interval −0.145 to +0.145 s). Across the two blocks, a supplementary pooled paired estimate is +0.224 tok/s (approximate 95% interval −0.753 to +1.201); the gain was not reproduced. Raw stdout/stderr, forced histories, binary/model/profile hashes,
commands, environments and DRM samples are in
[`goal-representative/shipping-tile32-headroom-20261202T093155Z/`](goal-representative/shipping-tile32-headroom-20261202T093155Z/summary.json).

## Budget and timing

- The original allowance was 600 active minutes, excluding external-review
  waits. It was extended to 840 minutes with approximately 763 minutes
  already used, then made unlimited at the user's request. The clock was
  never restarted.
- Active time at the latest supplied checkpoint: **1040m6s**. This is an overrun of the 840-minute extension the objective records; the cap was lifted at the user's request in conversation and the clock was never restarted.
- Uncertainty: the early reconstruction came from goal snapshots and command
  timestamps, not one clock. The earlier pause was under the original cap;
  it is not a statement that tile32 failed offline exactness.

## Configurations and hashes

| Role | Configuration | Evidence |
|---|---|---|
| A | Shipping Q8_1, dynamic placement | reference |
| B | Q8_K resident, unbatched | `SLOT_Q8K=1` |
| C | Q8_K resident, batched static | `SLOT_Q8K=1`, `SLOT_Q8K_BATCH=1`; B→C byte-identical |
| D | C + packed attention, full layers, shares=16 | `ATTN_PACKED=1`, `PACKED_SCOPE=full`; opt-in |
| E | PolyStrata | reference only |

The original A/C/D matrices used `35d570…`. The representative 8K
comparison is cross-binary: A used `35d570…`, tile32 used `3d817…`.
The docs and 32K tile32 comparisons used `3d817…` on both sides. The
historical matched timing was attributed to `3d817…`; its run records
preserved the executable path but not a contemporaneous digest.

After the audit, an env-gated `STRATA_KOLIBRI_ATTN_PACKED_MIN_LAYER` experiment
was added for selective fallback. Its current binary SHA-256 is
`3d817aa22377bd4a944935c9067b4fd764a18a59aaded786deec3ec70d0a1f2e`;
with the default `min=0` the full-only behavior is unchanged. No default was
promoted.

CUDA preview build: `build-kolibri-preview-cuda-13.1`, SHA `5872d11…` (compile
clean). CUDA **runtime was not testable** on this driver:
“CUDA driver version is insufficient for CUDA runtime version”.

## Performance

Ranges below are from matched runs; the interleaved block is separate and is
not the same as the shipping-A range.

| Arm | Decode tok/s | Prefill (s) | Status |
|---|---:|---:|---|
| A shipping Q8_1 dynamic | 32.1–32.7 | 25.86 | qualified reference |
| B Q8_K unbatched | ≈36.7 | — | not byte-identical to A |
| C Q8_K batched/static | ≈36.6 | — | B→C byte-identical; not byte-identical to A |
| D C + full-only packed | **38.11–38.57** | 25.65–25.86 | experimental; numerical gates fail |
| E PolyStrata | 47.2255 archived; 46.734 / 46.556 fresh | 35.29 / 35.36 | reference |
| D hybrid, min layer 20 | 34.04 (single run) | 85.51 | quality fails; no promotion |
| **A + ATTN_TILE_ROWS=32** | **33.167 (3 runs)** | **26.04–31.63** | **exact quality; +0.64%, no significant gain; merged under 4% exception** |

The earlier 46.48/46.46 packed result is invalid for promotion: it packed
sliding layers whose cache layout (`rows=n_swa` versus `ctx`) was wrong.

### Counterbalanced A/D block (matched static slots)

Both arms used `--expert-slots 88 --expert-slots-hot`, the same seed table,
120 steady steps and the same 8K prompt. Order was A,D,D,A,A,D.

| Arm | Runs (tok/s) | Mean | SD | Prefill (s) |
|---|---|---:|---:|---:|
| A Q8_1 static 88 | 23.4876, 23.4867, 23.3455 | 23.440 | 0.082 | 82.80, 82.42, 82.17 |
| D Q8_K + packed, static 88 | 34.6146, 34.0141, 34.1410 | 34.257 | 0.317 | 81.49, 81.88, 82.56 |

D is +46.2% over this matched static A block. This A is **not** the shipping
dynamic A (32.1–32.7); the difference is reported rather than hidden. The
absolute prefill is also higher than the 25.86 s reference because of the
static 88-slot configuration. The block is useful as a variance/counterbalance
control, not as a replacement for the shipping reference.

### Tile-row-32

The old tile pair measured t32 37.1355/37.6777 tok/s and t64
37.1522/36.6048 tok/s (n=2, same prompt, both Q8_K). It is **discounted**: the
environment is `SLOT_Q8K=1`, so any exactness is only within Q8_K; Q8_K itself
has A→C drift. It cannot become a shipping-default candidate without fixing
the Q8_K quality gap.

### Exact candidate: shipping A + ATTN_TILE_ROWS=32

Matched shipping-config block: 93 slots, `PF_MMQ=1` in the environment (which, as the gfx1101 record in
`docs/KOLIBRI_P4_SHIPPING.md` discloses, silently retained the CPU-pool prefill without `STRATA_MMQ_KQ=1`),
same profile and prompt;
one preserved block, three runs per arm (`shipping-tile32-bench`), A,T,T,A,A,T.

| Arm | Mean (tok/s) | SD | n | Prefill (s) |
|---|---:|---:|---:|---|
| A shipping | 32.956 | 0.311 | 3 | 26.00, 28.48, 26.46 |
| A + tile32 | 33.167 | 0.261 | 3 | 31.63, 26.04, 26.06 |

Delta +0.211 tok/s (+0.64%); no significance claim. Prefill has outliers and
is **not** claimed non-regressing. A 12-run historical aggregation, six per arm,
(`goal-representative/shipping-tile32-bench-six/combined-summary.json`) includes
the six headline runs; it is not an independent replication. All 12 raw
stdout/stderr pairs are preserved; all rates and prefill values were recomputed
from the raw benchmark lines. It measured 33.168 versus 32.921 tok/s (+0.75%,
approximate unpaired 95% delta interval −0.073 to +0.567 tok/s). Its 34.40 s
shipping prefill observation is not part of the three-per-arm headline.
This set is not the older +0.90% aggregation whose first raw block was lost.
Do not pool these historical timing sets with the new 89-slot experiment.

Offline logit checks (candidate-tree era, all on the pre-clean binary `3d817…`; the merged binary's own replays are recorded below and do not reproduce these dumps):
- 8K docs stream (8,192 rows): mean/median/P95/P99/max KL **0.0**, top-1 1.0,
  top-5 1.0, high-confidence 1.0, centered RMSE 0.0, cosine 1.0; **all gates
  pass**; same SHA-256 `f96554c4…` and `cmp=0`.
- Representative six-segment 8K (8,196 rows, text/code/reasoning/tools/JSON/
  context): the same **0.0** KL and all-eight-gates pass; both concatenated
  dumps have SHA-256 `38aba283…` and `cmp=0`.
- 32K/1024 mixed representative rows: the same **0.0** KL and all-eight-gates
  pass; SHA-256 `66db90e9…` for both dumps (`cmp=0`). The 32K/512 result is
  `df4bf142…`; both are retained.
- Functional 33-case suite: **32/33 both engines, 33 ties**, passes; code 3/4,
  math 16/16, facts 8/8, needle 5/5. The separate fake-engine lifecycle matrix was **14/14**;
  prefix/cancel with tile32: **4/4 exact** (`known-gaps-tile32`).
- Offline 32K tile32 startup reserve: **774 MiB free**, floor 700 MiB
  (`tile32ship32k/reserve.log`). This does not establish live serving reserve.

Tile32 passed exact-logit checks on the tested offline histories. Those
checks do not qualify the dynamic serving profile or establish prefill
non-regression. Tile32 is committed and merged (`ce03226c`, clean merge
`c2c6ea64`, report commit `78ca29d7`). Q8_K+packed is not merged and remains
unqualified. Shipping Q8_1 remains the fallback.

## Numerical quality

Gates are in `hot-audit/goal-numerical-gates.md`: mean KL ≤0.005, P95 ≤0.01,
P99 ≤0.05, top-1 ≥98%, top-5 ≥95%, high-confidence agreement ≥99.9%, centered
RMSE ≤0.05, centered cosine ≥0.999. Missing evidence is not a pass.

### Representative 8K coverage — six segments

Six prompts of 1,365 forced ids each (total 8,196 rows, 1,366 per segment):
text (`docs/DETAILS.md`), code (`src/kolibri/kolibri_engine.cu`), reasoning
(`docs/experiments/kolibri-polystrata-decode-recipe.md`), tool calls
(`docs/MCP_SERVER.md`), JSON (`tools/kolibri/parity_prompts.json`) and context
(`docs/MODELS.md`). All arms used the same ids and binary `35d570…`.

| Pair | Mean KL | Median | P95 / P99 | Max | Top-1 | Top-5 | High-conf. | RMSE / cosine | Worst rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A→C | **0.13658** | 0.007406 | 0.3498 / 3.7032 | 13.825 | 90.67% | 0.8817 | 97.18% (146/5179) | 0.3189 / 0.98322 | 64,273 |
| A→D | **0.14047** | 0.007359 | 0.3243 / 3.9005 | 14.273 | 91.40% | 0.8824 | 97.28% (141/5179) | 0.3168 / 0.98345 | 52,849 |
| C→D | **0.13321** | 0.006094 | 0.3169 / 3.3590 | 18.442 | 91.52% | 0.8903 | 97.31% (140/5208) | 0.3055 / 0.98459 | 52,849 |

All eight gates fail for every pair. The representative corpus is worse than
the original docs-only 8K stream (mean 0.062); the category mix exposes larger
tail/routing failures.

### Representative 32K coverage

A mixed 32,256-token prompt (same six sources) + 511 forced ids + one prompt
row = 32,768; 512 dump rows. All arms used binary `3d817…` and the same prompt
hash `ee72bd99…`.

| Pair | Mean KL | Median | P95 / P99 | Max | Top-1 | Top-5 | High-conf. | RMSE / cosine | Worst rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A→C | 0.12854 | 0.000102 | 0.3767 / 2.7418 | 13.008 | 95.31% | 0.9004 | 97.84% (10/463) | 0.2754 / 0.98610 | 16,183 |
| A→D | 0.12585 | 0.000097 | 0.4545 / 2.4167 | 8.130 | 94.34% | 0.9074 | 97.62% (11/463) | 0.2773 / 0.98589 | 16,126 |
| C→D | 0.11792 | 0.000104 | 0.3785 / 2.9469 | 8.703 | 95.31% | 0.9043 | 98.26% (8/461) | 0.2685 / 0.98675 | 661 |

All gates fail. The earlier 128-row 32K sample was A→C 0.05668, A→D 0.05705,
C→D 0.08700; the 512-row mixed sample exposes a much larger tail. The small
median with large P99/max is the routing-flip pattern, not Gaussian noise.

### Original 8K and 128-position attribution

The original 8,192-position docs stream remains: A→C mean 0.06218, A→D
0.06241, C→D 0.05471. The initial 128-position screen had A→B 8/128 top-1
**disagreements** (93.75% agreement), C→D 10/128 disagreements (92.19%),
A→D non-additive; the earlier report's “8/128 agreements” wording was wrong.

### Selective-hybrid attempt

`STRATA_KOLIBRI_ATTN_PACKED_MIN_LAYER` was added and tested on the original 8K
stream. Packed attention was disabled below layer 5 and below layer 20; the
rest used full-only packed. Both variants still fail every gate:

| Variant | Mean KL | Median | P99 | Top-1 | Top-5 | High-conf. | RMSE / cosine | Worst rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| min layer 5 | 0.06228 | 0.005470 | 1.1155 | 93.54% | 0.9274 | 99.13% | 0.1947 / 0.99402 | 31,822 |
| min layer 20 | 0.06277 | 0.005517 | 1.1172 | 93.58% | 0.9267 | 99.13% | 0.1963 / 0.99393 | 55,967 |

The first divergence is at layer 4/5; delaying packing does not remove it.
The packed kernel itself remains correct (FP64 oracle ~3e-8; identical-Q/K/V
probe 8.7e-7); the tail is a reduction-order/routing interaction. A hybrid
that removes most packed layers removes the speed gain and still fails.

### Q8_1 + packed attention (shipping arithmetic plus packed kernel)

A second experimental arm kept shipping Q8_1 and enabled only full-only packed
attention. On the original 8K stream it measured mean KL 0.05907, median
0.004757, P95 0.07562, P99 1.0597, max 13.209, top-1 94.02%, top-5 0.9314,
high-confidence 99.13% (42/4805), centered RMSE 0.1863, centered cosine
0.99453, worst rank 54,090. **All gates fail.** It is slightly closer than the
Q8_K+packed arm (0.06241) but still nowhere near the 0.005 target; no
speed/promotion claim is made for it.

## Root-cause and attribution

- Packed FP64 oracle: max abs ~3e-8 at rows 513/12,288/32,768, ring and non-ring.
- Probe at worst 8K step: identical Q/K/V; packed vs reference attention max
  abs 8.7e-7, no head above 1e-6.
- Layer dumps: layers 0–3 exactly equal; first divergence layer 4/5; late-layer
  differences cascade. Rare positions flip MoE routing and produce rank
  25k–64k outliers.
- Sliding-layer packing was an integration bug and is no longer the default.
  The packed kernel is not the defect.

## Functional breadth

- 33-case suite: 32/33 both engines; 33 ties. Wilson 95% interval for 32/33 is
  about 0.847–0.995. Math 16/16, facts 8/8, code 3/4, needle 5/5.
- Executable code: the suite's four code cases run through `score_code`; the
  saved results show 8/8 rows compiled and 8/8 executed, with 6/8 passing
  (the same two failures on both engines). This is actual `g++` compile/run,
  not text matching.
- Four new executable code cases (`code-utf8-codepoints`, `code-csv-escape`,
  `code-rle-encode`, `code-balanced-brackets`) compile and run; both engines
  pass 4/4 with four ties. This does not reuse the earlier four cases. Raw:
  `goal-functional/new-code-20261202T104525Z/`.
- Structured JSON: 4/4 semantic on both engines; saved outputs parse to the
  requested objects/arrays.
- Tool execution: the saved `tool-add` outputs were parsed and executed
  (`2+3=5`), and `tool-search` ran over the docs corpus; 8/8 rows pass. The
  exact-text regex that reported 0/4 was the wrong checker.
- Long-context retrieval: two new needles (16K `ORCHID-7391`, 32K
  `CINDER-4825`) both pass on both engines (2/2). Combined with the five
  existing needles, 7/7 pass; Wilson 95% interval 0.646–1.0 at n=7.
- Held-out PPL: shipping 12.0805; packed 12.1227 (+0.349%, passes the
  0.5% quality-policy limit); Q8_K 12.1637 (+0.688%, fails the 0.5% limit).
  Fixed 8K stream: 15.6853 / 15.7193 (+0.217%) / 15.7608 (+0.481%).
  Recomputed from all 8,191 aligned targets, a paired circular block bootstrap
  (20,000 draws, seed 8032, 128-token blocks) gives 95% intervals of
  −0.32% to +1.76% for Q8_K and −0.67% to +1.41% for packed, relative to
  shipping. Both intervals also cross the +0.5% limit with 32- and 512-token
  blocks. Packed meets the point-estimate threshold, but the result does not
  establish non-regression. This quantifies within-stream uncertainty only.
  [Results](goal-functional/heldout-paired-ci.json) and
  [reproduction script](goal-functional/heldout_paired_ci.py) are saved.
- Uncertainty limits: functional samples are small (7–33 cases); the intervals
  above are reported, not hidden. Code/tool samples are 4 and 4 cases.

## Scoped qualification observations

- Offline startup reserve snapshots at 32K: A 774 MiB, C 772 MiB, D 764 MiB.
  The 8K snapshot was 700 MiB. These are not live serving passes; later
  tests found reserve violations (see below).
- Historical experimental prefill: packed 25.653 s versus shipping 25.862 s in the repeated pair
  (another pair 25.859 vs 25.870 s); Poly 35.29/35.36 s.
- Historical Python checks: fake-engine lifecycle 14/14; serve tests
  67 passed / 3,122 subtests. Real-engine results are separate.
- Prefix/cancel: four former gaps rerun on the current candidate and all pass
  with exact logits: shorter history reused 512; middle edit reused 1024;
  cancel during decode produced 3 tokens and next turn reused 3072; cancel
  during prefill stopped after PP 1 with 2/18 chunks read. Raw:
  `/home/gbo/kolibri-goal-qual/known-gaps-current3/gaps.json` and
  `hot-audit/goal-qualification/known_gaps_current3.log`.
- Q6_K dequant selftest: all remaining differences are signed zero (+0/−0).
  With those counted separately, non-signed-zero differences are zero and the
  row-slice/`ld` cases pass. Test binary SHA `652e7ccc…`; this is a test-only
  correction, not a production arithmetic change.
- Python failures: `.venv` places dependencies inside the checkout, so
  `test_no_acquisition` treats packages such as `jinja2` and `psutil` as
  installer modules; it passes when the dependencies are placed outside the
  repository root (`PYTHONPATH=/tmp/kolibri-test-deps`). The SYCL fixture
  offers only gfx1200/1201 while this host reports gfx1101/gfx90c; that is a
  host-architecture assumption in the fixture, not a candidate regression.

## Review provenance and promotion

Existing gpt-6.2-sol review IDs: isolate `82628583…`; fix-quality `d7c7fd97…`;
numerical `39715787…` **BLOCK**; functional `5ef6a2e3…`; qualification
`e94c759c…` **BLOCK**. Those files did not record a reviewer model ID.

The local fallback endpoint was queried and serves exactly
`halogen-qwen3.8-flash-next` (`/v1/models`, max context 262,144). The first
candidate review is stored in `hot-audit/reviews/goal-final-halogen-reply.md`
and said **not complete** because no gate-passing candidate existed; that is
the expected negative outcome, not a promotion approval.

A second, requirement-focused review used the same exact served model and is
stored in `hot-audit/reviews/goal-final-requirement-review.md`. It returned
**complete** with no remaining requirement gaps.

The exact-tile32 milestone review used the same model and is stored in
`hot-audit/reviews/goal-exact-tile32-review.md`; it returned **complete**, with
the then-unverified raw-hash/reserve/timing details as gaps. Those are now
recorded. The final matched review is
`hot-audit/reviews/goal-final-matched-review.md`; it returned **not complete**
before the six-run timing/CI and provenance corrections were added. No review
is treated as a promotion approval.

The audit and reference milestones were reviewed together with the same exact
served model; the reply is `hot-audit/reviews/goal-audit-reference-review.md`
and returned **complete**, but did not substantiate its verdict. A later
`openai-codex/gpt-6.2-sol` reviewer inspected the underlying artifacts and
wrote substantive findings (`reviews/goal-resumed-gpt62-partial-review.md`).
The harness marked that run failed because child tools were unavailable;
its text is useful evidence, not a successful final review. The subsequent
native `openai-codex/gpt-6.2-sol` review completed (run
`0a83d48c-5ab9-41ca-a669-5cdde38a974b`), with **PASS for bounded diagnosis,
BLOCK for shipping-profile qualification and promotion**. See
[`reviews/goal-resumed-qualification-gpt62.md`](reviews/goal-resumed-qualification-gpt62.md).
The [follow-up review](reviews/goal-final-replication-gpt62.md), same model,
run `0cf4ed93-c600-4078-a1d9-f882c72a40b7`, checked the replication and later
serving runs against raw artifacts. It accepted the bounded negative report
and still blocked qualification and promotion.

No explicit material-drift approval was requested or granted. Q8_K+packed
fails its numerical gates. Tile32 is merged under the amended exception.
The clean merge contains only the tile32 engine change. Q8_K+packed is not in the merged tree and is not promoted. Shipping
Q8_1 remains the fallback and the default decode arithmetic stays Q8_1.

## Artifacts and reproduction

- Representative 8K: `hot-audit/goal-representative/{ids,logs,metrics}`;
  combined dumps under `/home/gbo/kolibri-goal-num/rep/`.
- Representative 32K 512/1024: `hot-audit/goal-representative/tile32ship32k*`,
  `metrics/A-A32-32k1024.json`, `/home/gbo/kolibri-goal-num/tile32ship32k1024*`.
- Hybrid: `hot-audit/goal-representative/hybrid{5,20}` and
  `/home/gbo/kolibri-goal-num/hybrid*`.
- Functional: `hot-audit/goal-functional/`, `saved-checks.json`,
  `needle-run/`.
- Counterbalanced block: `hot-audit/goal-representative/interleaved-bench/`.
- Original: `hot-audit/goal-{audit-methodology,reference,isolate,fix-quality,
  numerical,functional}.md`, `goal-phase2/layer-diff.json`,
  `/home/gbo/kolibri-goal-num/{8192,32k,heldout}`.
- Hash/build: `sha256sum build-kolibri-7800xt/strata-kolibri`.

## Disposition of audit `279bb4e5-9410-41ba-bf05-233b1ab11cad`

| Objection | Current evidence |
|---|---|
| Timing run count and raw provenance | The headline identifies the three-per-arm block. The six-per-arm historical aggregation includes the headline runs and has 12 raw pairs, and the two fresh 89-slot blocks add contemporaneous hashes, per-run profile copies and VRAM samples. The lost older block is still summary-only. |
| Budget contradictions | The user lifted the cap. The historical accounting uncertainty is retained; there is no remaining-time claim. |
| Prefill range and speed overstatement | The slow runs are reported in their own blocks. There is no shipping-profile speed or prefill non-regression claim. |
| Representative 8K binary mismatch | The baseline and candidate digests are identified separately. The comparison remains cross-binary and exact. |
| Fresh tests and real serving | Relevant HIP CTest and explicit Q4_K_M load were rerun. Real reset/EOF results are separate from fake-engine results; dynamic reset and the low-headroom reserve failures are not passes. |
| Substantive review | The completed `gpt-6.2-sol` review passes diagnosis and blocks promotion. Its full text is archived above. |

## Unresolved risks and next steps

1. Q8_K+packed still has material, unapproved drift. Tile32 passed the
   offline exactness checks, but its decode benefit did not replicate and the
   static prefill gate failed (+0.256 s; 95% upper +0.930 s against a 0.263 s
   1% margin). Do not promote either path.
2. The representative 8K/32K evidence is stronger than the old single stream
   but still one model/one host; the 32K sample has 1024 rows, not a full corpus.
3. CUDA compiles but is not runtime-qualified on this driver.
4. Before revisiting promotion, choose a reserve-safe intended serving
   profile; trace the expert-placement effect, test matched reset and
   active EOF on that profile, and rerun paired prefill/decode measurements.
   The static 86-slot serving profile passed at 31,744 IDs with 850 MiB
   continuous headroom; dynamic placement still fails reset exactness.

### Test and serving qualification details

Fresh CTest with `KOLIBRI_BIN=build-kolibri-7800xt/strata-kolibri`
passes both `kolibri_res_top_zero_test` and `kolibri_dequant_f16_selftest`
(`goal-qualification/ctest_relevant_fresh2.log`). The older CTest log failed
because it used the stale `build/strata-kolibri`. A fresh 18-test CTest
selection with the current binary passed 18/18. The Q4_K_M loader passed
separately with the explicit available fixture; the default no-argument
loader also expects an unavailable Q8_0 fixture. See
`goal-qualification/ctest-rerun-20261202T093045Z/`. Serving unit tests and
fake-engine lifecycle tests passed together under `.venv/bin/python`
(405 tests, 526 subtests; `goal-qualification/python-venv-rerun-20261202T093633Z.log`).
The system Python attempt failed the 14 fake-engine cases when subprocesses
reset `PYTHONPATH` and lost Jinja2. The 14/14 lifecycle line is a fake-engine
result. The separate real-engine
[32K serving probe](goal-qualification/tile32_reset_eof.py) tested a 550-ID
prompt, an unrelated 63-ID prompt, then the original prompt (zero reused IDs).
Auto-fit selected 89 slots and reported 674 MiB at READY; the probe stopped
before generation. An explicit `--expert-slots 88` run reported 774 MiB at READY
but 698 MiB after requests. At 87 slots, both tile settings reported 924/848 MiB before/after
and exited cleanly on idle stdin EOF. Dynamic placement failed reset/replay
full-logit exactness in both arms while each corresponding record matched
across arms. Disabling expert-slot reselection made tile32 reset/replay
byte-identical. This isolates a dependency on reselection in the tested setup.
`src/kolibri/kolibri_engine.cu` documents that moving experts between the
CPU pool and GPU slots can change arithmetic; this probe did not trace
individual experts to attribute the mismatch. An additional GPU/UVA-only
control (`--cpu-threads 0`, 86 slots, MMQ enabled) emitted `Error code 700`
before its first token and timed out in both static and dynamic placement.
It yielded no reset comparison; it does not confirm the arithmetic
mechanism. The logs are in `goal-qualification/tile32-uva-reset-20261202T101410Z-dynamic/`
and `tile32-uva-reset-20261202T101710Z-static/` in the same directory.
The matched CPU-pool evidence did not show a new tile32-specific reset regression. In separate static 87-slot trials,
both arms closed stdin after the first token of an eight-token request,
drained all eight tokens and `DONE`, and exited with code 0. The complete
logit dumps from the two trials were byte-identical. See
`goal-qualification/tile32-active-eof-20261202T094105Z-32-static-87/` and
`goal-qualification/tile32-active-eof-20261202T094152Z-64-static-87/`.
The matched dynamic 87-slot trials also drained all eight tokens and exited
0 on active EOF, while their reset/replay exactness still failed. The complete
logit dumps matched across tile settings. See
`goal-qualification/tile32-active-eof-20261202T095618Z-32-dynamic-87/` and
`goal-qualification/tile32-active-eof-20261202T095702Z-64-dynamic-87/`.
This covers engine stdin EOF, not all HTTP server shutdown behavior.
Those 87-slot trials used short requests in a 32,768-token context. A
separate fixed-86-slot static control in each arm replayed the same
31,744-ID prompt after an unrelated request, with zero prefix reuse.
All four full-logit records were finite and byte-identical across arms;
initial and replay logits also matched within each arm. The engine reported
1,024 MiB at READY and 948 MiB at all three post-request checkpoints.
Both arms then drained the eight-token active-EOF request and exited 0.
See `goal-qualification/tile32-long-reset-20261202T095848Z-32-static/` and
`goal-qualification/tile32-long-reset-20261202T100331Z-64-static/`. This is a
near-32K serving result for static placement, not a dynamic-profile pass or
proof of continuous reserve between checkpoints.
Raw results: `goal-qualification/tile32-reset-eof-20261202T092536Z-32-dynamic-87/`,
`tile32-reset-eof-20261202T092619Z-64-dynamic-87/`, and
`tile32-reset-eof-20261202T092702Z-32-static-87/` in the same directory.

## Final evidence closure

**Static serving.** The static 86-slot profile ran the 31,744-ID prompt in a
32,768-token context. It reported 1,024 MiB at READY, 948 MiB at each of three
post-request checkpoints, and a minimum of **850.2 MiB** over 2,573 continuous
DRM samples. Reset/replay full logits were byte-identical and the active-EOF
request drained all eight tokens and exited 0
(`goal-qualification/tile32-static-serving-20261202T105339Z/`). This qualifies
the static profile only. Dynamic 87-slot reset still failed, and auto-fit/88
slots breached 700 MiB; those are recorded as failures.

**Static prefill.** Twelve 8K runs in six counterbalanced pairs at 86 static slots measured
23.902 versus 23.258 tok/s for tile32 versus shipping (+0.644 tok/s;
95% CI −0.026 to +1.313). Prefill
was 26.572 versus 26.316 s. The paired prefill delta was +0.256 s (95% interval
−0.419 to +0.930 s), above the predeclared 1.0% non-inferiority margin of
0.263 s. The original 1% prefill gate failed. The user then authorized a post-hoc 4.0% merge gate; the measured paired 95% upper bound is 3.535% (0.930 s / 26.316 s), so it passes that explicit exception. This is not a 1% pass and not a pre-registered result.
`goal-representative/static-profile-bench-20261202T105908Z/summary.json`.

**Matched free-running reference.** The existing fresh 8,191-ID / 128-token
free-running pair `runs/hot-audit-tg128-poly.json` and
`runs/hot-audit-tg128-learned.json` used the same prompt SHA and 12,288-token
context and the same DONE decode window: **46.625 versus 19.960 tok/s**. This
is a matched free-running reference, not a shipping-profile comparison; the
shipping forced logs remain separate and are not used as a matched timing
comparison. The Strata reference binary is `e434…` and its 100-slot profile is
not the current shipping profile.

**Expanded replay.** Current-binary replay of the worst representative rows is
saved in `goal-representative/worst-replay-20261202T102957Z/results-current-binary.json`.
The A rows were replayed with `3d817…`; the C/D rows were already current and
matched their replays. Worst examples: 8K code step 1087 A→C KL 9.538, rank
64,273; 8K JSON step 574 C→D KL 18.442, rank 11,295; 8K context step 1108 C→D
KL 12.799, rank 52,849; 32K step 380 A→C KL 11.728, rank 530; 32K step 122
C→D KL 8.703, rank 17; 32K step 395 C→D KL 4.314, rank 661. The old A-side
original dumps used `35d570…`; the current replay is the correct same-binary
comparison and does not remove the material divergence.

**Executable code breadth.** Four new cases—UTF-8 code-point count, CSV
escaping, run-length encoding and balanced brackets—compiled and ran on both
engines: **4/4 each, four ties**. Raw:
`goal-functional/new-code-20261202T104525Z/`. They do not reuse the earlier
four cases. The existing 33-case suite remains 32/33 both with 33 ties.

**PPL uncertainty.** The 128-token paired circular block bootstrap (20,000
draws, seed 8032) gives relative PPL change intervals of **−0.32% to +1.76%**
for Q8_K and **−0.67% to +1.41%** for packed. Both cross the +0.5% policy
limit; the point estimates alone are not a pass. This is within-stream
uncertainty only (`goal-functional/heldout-paired-ci.json`).

**Remaining limits.** CUDA compiled but was not runtime-qualified on this
driver. The HIP GPU/UVA-only reset control errored before producing a
comparison. The real-engine tests use a 32,768-token context and near-32K
prompt, not a full 32K-token request. The static serving result is therefore
not a dynamic-profile pass and not a promotion.

**Final disposition.** Tile32 is merged under the user-authorized amended objective and the explicit post-hoc 4.0% static-prefill exception. The original 1% gate failed; the measured 3.535% upper bound passes only the 4% exception. Q8_K+packed remains unpromoted and numerically disqualified.

**Final status: tile32 merged to `main` (pushed to `origin/main`) under an explicit user-approved post-hoc 4.0% static-prefill exception; the 1% gate failed and the measured 3.535% upper bound passes only the 4% exception. Offline exactness on the merged binary: tile32-default equals tile64-explicit byte-for-byte (`909ddc39…`); the preserved candidate-era matched-profile dumps (8K `f96554c4…`, 32K `35ccf53f…`) are NOT reproduced by the merged binary (`a1e3d051…`, `d06906de…`) and this is disclosed as an open limitation attributed to pre-clean candidate-tree machinery absent from the merge. Static 86-slot serving passed reserve, reset/replay and active EOF on both binaries: pre-clean 850.16 MiB, merged-binary 1,574.91 MiB with the 86-slot cache resident. Dynamic reset exactness and auto-fit/88-slot reserve failed and are disclosed. The 4% prefill gate was measured on the pre-clean binary and was not re-run. Q8_K+packed remains unpromoted and numerically disqualified. Matched free-running reference: PolyStrata 46.625 versus Strata 19.960 tok/s.**

## Merge record and auditor limits

The exact tile32 source commit is `ce03226c74cefeb7364964b53fdb107e6ddf9f94` and the clean merge is `c2c6ea641c64cd95d6a498a6dad6eb557bf5c4fd`. The default path selects 32 attention rows; `STRATA_KOLIBRI_ATTN_TILE_ROWS` can still choose 48, 64, 96 or 128. Q8_K+packed is not merged, not promoted, and not qualified by this merge.

The previous auditor's remaining limits are retained, not converted into passes: the auto-fit 89-slot startup reported 674 MiB and fixed 88 slots reported 698 MiB after requests, both below the 700 MiB floor; dynamic 87-slot reset/replay exactness failed in both tile arms while the static 86-slot near-32K control passed at sampled checkpoints. The 86-slot result is the only serving qualification and does not qualify dynamic placement. The fresh PolyStrata and Strata logs are a matched free-running reference, not a matched shipping-profile decode comparison. The expanded worst-row replay, four new executable-code cases and paired PPL bootstrap are recorded above; the CUDA runtime and HIP GPU/UVA-only reset comparison were not obtained. No reproducible tile32 decode speed gain is claimed and no matched prefill non-regression is claimed outside the user-authorized 4.0% exception.

**Post-merge default verification gap.** The `a822e185` engine tree
builds the same
`6d68380e…` binary. A post-merge 8K run completed with that binary
(returncode 0, 8,192 rows, logits SHA-256 `23a71d9b…`). It seeded from the
same 4,642-line, 93-slot profile as the matched run, but auto-fit 92 slots
per layer instead of 93 and used the `6d68380e…` build; it produced
`23a71d9b…`, not the preserved `f96554c4…`. A 1,024-row matched-profile
attempt timed out before logits. The clean-tree fixed-86 replay is recorded separately below; the historical 93-slot run remains distinct. The earlier byte-identical 8K tile32 dump remains the tested
forced-history result, not a post-merge matched-profile run. This gap is
open, not converted into a pass. Both digests are recorded in
`hot-audit/postmerge-default/hashes.txt`.

## Auditor response (2 December 2026)

1. **Reserve and serving.** Auto-fit reported 89 slots and 674 MiB; explicit `--expert-slots 88` reported 774 MiB at READY and 698 MiB after requests. Both are below the 700 MiB floor and are failures, not passes. The 87-slot dynamic runs drained active EOF but failed same-history reset/replay exactness in both tile arms. The only serving qualification is the static 86-slot run: 850.2 MiB minimum over 2,573 continuous samples, exact reset/replay, active EOF. Dynamic placement is not qualified.
2. **References.** The PolyStrata and Strata logs are a matched free-running reference (same prompt SHA and 12,288-token context, same DONE window); they are not a matched shipping-profile decode comparison. The shipping forced logs are kept separate.
3. **Evaluation breadth.** The expanded worst-row replay is saved in `goal-representative/worst-replay-20261202T102957Z/results-current-binary.json`; the examples are recorded above. The four new executable-code cases ran 4/4 on both engines and do not reuse the earlier four. The held-out PPL comparison has a 128-token paired circular block bootstrap (20,000 draws): Q8_K −0.32% to +1.76%, packed −0.67% to +1.41%, both crossing the +0.5% policy limit. This is within-stream uncertainty, not a point-estimate pass.
4. **CUDA and UVA.** CUDA compiled but was not runtime-qualified on this driver. The HIP GPU/UVA-only reset control emitted `Error code 700` before its first token and timed out; it yields no comparison and is not a pass.
5. **Prefill exception.** The original 1% static-86-slot non-inferiority gate failed. The 3.535% paired upper bound passes only the explicit post-hoc 4.0% user-authorized merge exception. It is not a 1% pass and not pre-registered.

The independent review at `hot-audit/reviews/goal-final-accepted-review-2.md` names `deepseek-v4.1-flash:1017-cloud` and returns accepted, with only P2 wording notes; it covers the pre-clean merge state. The fresh review of the merged state is `reviews/goal-final-merged-binary-review-20261202.md`: verdict **ACCEPTED**, no P1 findings; the parent-recorded runner model is `deepseek-v4.1-flash:1017-cloud` (the reviewer's session could not see its served id — disclosed in the file's provenance note). Its P2-2/P2-3/P2-4 wording items are closed in this revision: the 32-row default source citation (`src/kolibri/kolibri_engine.cu:3263-3267`), the pre-clean-binary qualifiers on the headline exactness blocks, and the stale `main` commit id replaced by the commit list above.

## Budget and merge-scope status (2 December 2026)

See **Budget and timing** above for the original allowance, extension, and subsequent removal of the cap.

The merge-scope objection was resolved by the clean merge `c2c6ea64`, cut from `c71b6a52`. The rejected `f7cfb114` is not the default path. The clean net diff contains only the tile32 engine change and docs; it has no `packed_attention.cuh`, Q8_K slot path, native_mmvq slots, packed tests, or prefill/MMQ experiments. The matched-profile post-merge exactness replay remains an open gap and is not claimed as a pass.

## Clean merge (2 December 2026)

The prohibited merge `f7cfb114` was rejected by the completion auditor and is not the default path. A clean branch was cut from `c71b6a52` and contains only the grouped-attention tile32 change in `src/kolibri/kolibri_engine.cu` (source `ce03226c`): grouped score, packed-pair softmax/value, pv8 ordered-load path used by the exactness arm, 32-row default and 64-row control. With the scratch fix included, the engine diff from `c71b6a52` is **326 insertions, 11 deletions** (`git diff --numstat c71b6a52 HEAD`), not the 329/14 recorded earlier. It contains no `packed_attention.cuh`, no Q8_K slot path, no `native_mmvq` slot changes, no packed tests, and none of the prefill/MMQ experiments. The clean binary with the restored scratch allocations is `6832e2df…`. This paragraph described the pre-replay state and is kept for the record; the merged-binary matched-profile replays are recorded below.

## Authoritative clean merge (2 December 2026)

The default branch is `main`, pushed to `origin/main` (verified equal as each evidence/report commit lands; `git rev-parse HEAD origin/main` matches). The tile32 merge into `main` is `67779319` (source `ce03226c74cefeb7364964b53fdb107e6ddf9f94`, clean merge `c2c6ea641c64cd95d6a498a6dad6eb557bf5c4fd`), followed by the merged-binary replay record `3e9f8698` and the review-record commit. The net diff from `c71b6a52` is one engine file (326 insertions, 11 deletions; `git diff --numstat c71b6a52 HEAD` shows `src/kolibri/kolibri_engine.cu` as the only engine-source change) plus the campaign/report docs. The 32-row default is compiled in at `src/kolibri/kolibri_engine.cu:3263-3267` (`std::getenv("STRATA_KOLIBRI_ATTN_TILE_ROWS")`; 32, 48, 64, 96 or 128 accepted, any other value falls back to **32**). Tree-wide grep finds no `SLOT_Q8K`, `SLOTS_OVERLAP`, `MMQ_PIPE` or `PF_SLOTSRC` token under `src/` or `include/`, and no `packed_attention.cuh` exists. The binary built from `main` with the restored scratch allocations is `6832e2dfa4936e03a7c725605c71335cc5297e75d639d6524709451e0432bb3e`. The earlier sentence calling `performance1` the default branch was wrong; `performance1` is a local-only branch and `f7cfb114` is retained only as rejected history. The post-merge matched-profile exactness status is judged only by the faithful replays recorded below on the merged binary.

## Clean-tree scratch regression and replay

The clean split accidentally dropped three baseline allocation statements in `init_scratch`. A short forced-history probe at fixed 86 slots and a 12,288-token context reproduced HIP illegal memory access (700) with **2,148 MiB free**, so falling below the reserve floor was not necessary to trigger the crash. Restoring those allocations in `d72d97e9` made the same probe exit 0 and write six full-logit rows. See `clean-scratch-probe/{command.json,before.log,after.log}`. The rebuilt HIP binary hashes to `6832e2dfa4936e03a7c725605c71335cc5297e75d639d6524709451e0432bb3e`.

The fixed-86 comparison then completed. The clean default (tile env unset) and explicit tile64 both exited 0 at 86 slots with 12,288 context, each writing 8,192 rows and 4,194,304,000 bytes. Both full-logit SHA-256 values are `909ddc3972586650546426275daea6ad08f77e6be227862593918f6bdb0077c0`; `cmp` exited 0. The default run took 601.96 s and the tile64 control 742.75 s, both on binary `6832e2dfa4936e03a7c725605c71335cc5297e75d639d6524709451e0432bb3e`. Results are in `clean-fixed86-exactness/{default-retry-result.json,tile64-retry-result.json,cmp-retry.txt}`. The pair is a tile32-versus-tile64 control on the clean tree, not a shipping-reference match; by itself it does not close the matched-profile gap against the preserved `f96554c4…` references.

## clean93: a config-divergent mismatch (2 December 2026)

A first attempt to replay the preserved 8K a-ship reference on the merged binary used `--expert-slots 93` with hot reselection zeroed; it wrote `6f426bc8e218f65cec8db7aa96c09daf9e056eabb9af2a05595c647500e1c2b2`, which does not equal the preserved `f96554c4…` (`cmp` exit 1). That command differs from `goal-numerical/8192/a-ship/command.json` in six places: `auto` versus `93`, reselection round 96 versus 0, mid-request swaps 2048 versus 0, post-request swaps 1024 versus 0, plus prompt/profile/dump paths. `src/kolibri/kolibri_engine.cu` documents that moving experts between the CPU pool and GPU slots can change arithmetic, so a residency-policy mismatch alone can change the bits. The run is recorded as config-divergent evidence (`clean93-exactness/{command.json,stderr,result.json}`), not as an exactness result for or against the merged tree.

## Faithful matched-profile replay on the merged binary (2 December 2026)

The preserved reference commands `goal-numerical/8192/a-ship/command.json` (and the 32K counterpart) hold `--expert-slots auto` plus hot reselection 96/2048/1024; the a-ship profile both copies hash `3066432d…` and are byte-identical. Each reference command and its environment are replayed verbatim on merged binary `6832e2dfa4936e03a7c725605c71335cc5297e75d639d6524709451e0432bb3e`; only the prompt/profile/dump arguments point at byte-identical scratch copies of the preserved inputs, so the engine's save-after cannot rewrite a reference.

**Faithful 8K replay verdict.** The verbatim-command auto replay diverged in residency first: the merged binary auto-fits **99 slots/layer** from 12,148 MiB free, while the candidate-era run auto-fit **93** from 11,504 MiB (the candidate tree's experimental arms occupied ~650 MiB more VRAM). That replay was hashed early against a partial dump before the run exited (2,972,672,000 of 4,194,304,000 bytes, then deleted); the partial-hash snapshot is disclosed in `clean-aship-exactness/result.json`. The residency-matched replay then ran with explicit `--expert-slots 93`, the historical hot-reselection policy 1024/96/2048, a byte-identical seeded profile (`3066432d…`) and the historical environment. It completed cleanly (8,192 rows, 4,194,304,000 bytes, process exited) and still produced `a1e3d051ef70548976f25128ed8a5231008cb17a4dc9af105ad4e066e442cd1a`, not the preserved `f96554c4…` (`cmp` exit 1; see `clean-aship93-exactness/{command.json,stderr,result.json}`). **Conclusion: the merged tile32-only tree does not reproduce the preserved matched-profile dumps.** Those dumps were produced by the pre-clean candidate tree, whose slot-history path can engage machinery absent from the merged tree; at the same 93 slots its serving footprint left 704 MiB free versus the merged binary's 1,488 MiB, and its default-ON experimental envs (`STRATA_KOLIBRI_SLOTS_OVERLAP`, `STRATA_KOLIBRI_PF_SLOTSRC`, `STRATA_KOLIBRI_MMQ_PIPE`) exist only in the rejected `d4947d3c` source — that attribution is unconfirmed static analysis, not expert-row-level tracing. On the merged tree, the demonstrated offline exactness is the tile32-default/tile64-explicit control pair (`909ddc39…`, byte-identical). Reproduction of the preserved 8K/32K candidate-era reference dumps is therefore an open, disclosed limitation, not a pass; the earlier post-merge gap paragraph remains consistent with this finding.

**Faithful 32K replay verdict.** The verbatim 32K replay (its own preserved input copies, explicit `--expert-slots 88` exactly as recorded in `goal-numerical/32k/a-ship/command.json`, historical environment, process exited cleanly after writing 65,536,000 bytes = 128 logits rows) produced `d06906def2f9fa8a747c94f212187687dac693886cd4aa1da7a3de25b85320b1`, not the preserved `35ccf53f3cc913476ae1a4136d2fc2d64aa2eb5ffd3933bb9db11859aa226c32` (`cmp` exit 1; see `clean-aship32k-exactness/{command.json,stderr,result.json}`). This matches the 8K finding: both preserved matched-profile dumps are pre-clean candidate-tree artifacts and neither is reproduced by the merged binary. No reproduction claim is made for either history. The arm-state lines of the merged 93-slot run and the historical run are otherwise identical (decode acceleration off, expert streaming unavailable to the CPU pool, the PF_MMQ setup line — which on gfx1101 without `STRATA_MMQ_KQ=1` silently retained the CPU pool, per the gfx1101 record in `docs/KOLIBRI_P4_SHIPPING.md` — per-layer map, 93 slots/layer, same reselection policy), so the divergence is consistent with the tree difference rather than the invocation or the residency policy — the same evidence class as the 8K attribution (not traced at the expert-row level). Erratum added 3 December 2026: every Q4_K_M campaign run on this box printed the PF_MMQ setup lines but ran the CPU-pool prefill; all prefill numbers quoted in this report are pool arithmetic, and the preserved reference dumps were produced on the pool path, so no exactness conclusion changes.

## Merged-binary serve/reserve run (2 December 2026)

`goal-qualification/clean-static86-serving-20261202T172000Z/` records the merged binary `6832e2df…` serving the static 86-slot configuration: 31,744 prompt IDs in a 32,768-token context, reset/replay bitwise equal, active EOF exit 0, minimum free VRAM **1,574.91 MiB** over **7,561** DRM samples (the 850 MiB continuous-reserve target holds with a wide margin), target first tokens `7,340`, and logit hashes `fff87f2e…`/`7bdf3ec8…`/`fff87f2e…`/`7bdf3ec8…`. The 86-slot expert cache was resident (`expert_slots=4300` across the 50 layers, `expert_cache_mib=9952`). The merged tree does not contain the experimental streamed-decode arm, so it prints `expert streaming unavailable (--expert-slots moves expert rows between legs); serving this run on the CPU pool` and `decode acceleration off (--expert-slots must be zero)`: slot misses decode from the CPU pool, the plain shipping design. The pre-clean `3d817…` qualification run measured 850.16 MiB minimum over 2,573 samples with a different request pattern (target tokens `3,457`), so the two runs are not a cross-binary identity claim; both passed the same gates on their own numbers. This was the merged binary's first serve/reserve run; earlier serving passes were pre-clean-binary results.

**The 4% prefill block and the `-32`/`-64` qualification arms were measured on the pre-clean binary** and were not re-run on the merged binary (do-not-rerun). They stand as pre-clean-binary evidence of the configuration; the merged binary's own qualification evidence is the serve/reserve run above and the faithful matched-profile replays above.
