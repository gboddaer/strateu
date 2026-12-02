## Review

Evidence paths beginning `hot-audit/` are under `bench/kolibri-7800xt-20261125/`.

- **Correct — controlled experiment.** Inspected the exact harness, all eight new `run.json`/`result.json`/`stderr` files, relevant protocol sections, both prior matched 32K runs, and `alloc_slots`. Recorded executable hashes match. The serving order is control/candidate/candidate/control; PV8, mixed execution, MMQ, CPU threads and residency settings are held fixed. Environment construction removes inherited experiment flags (`decode_forced.py:18–26`). The harness checks completion counts/reasons, dispatch markers and clean EOF exit (`one_queue_serving.py:53–103`). Recorded hashes were not independently recomputed.

- **Correct — bounded lifecycle coverage.** All four A/B processes report 93 slots/layer and 706 MiB free. Their saved token streams match for cold 8K, reset, extension, cancellation and after-stop requests (`hot-audit/one-queue-serve-ab/{0-0,1-1,2-1,3-0}/result.json:5–226`). The 584-ID extension reports **zero reuse**, so its archived `reuse` label must not be interpreted as KV reuse. Each protocol shows first token → `STOP` → one additional token → `DONE … cancel` (`protocol.log:104–107`), then a successful subsequent request. All processes exit zero on stdin EOF. This covers ordinary completion and one specific cancellation path—not arbitrary mid-layer cancellation, prefill cancellation, in-flight EOF, concurrent HTTP requests or exception teardown.

- **Correct — actual append reuse is separate.** Both short append-only runs disable reuse alignment, produce matching outputs, and report **487 reused IDs out of 504, with 17 fresh** (`hot-audit/one-queue-serve-reuse/{0-0,1-1}/protocol.log:16–28`). This does not qualify default alignment or wrapped-ring reuse. Source deliberately replays partial chunks and falls back cold for unsafe ring rewinds (`src/kolibri/kolibri_engine.cu:7175–7233`). Exact prefix checkpoints are disabled with expert slots (`:6977–6981`). Matching generated tokens are not proof of bit-identical serving logits.

- **Correct — decode improves, but prefill/TTFT remain uncleared.**

  | Cold 8K measurement | Control | One-queue |
  |---|---:|---:|
  | Engine decode, tok/s | 27.46 / 27.20 | 29.91 / 30.00 |
  | Prefill, seconds | 25.8234 / 25.9094 | 25.9406 / 26.1128 |
  | First token, seconds | 25.8824 / 25.9672 | 25.9763 / 26.1498 |

  Evidence: the four A/B `result.json:7,74` records and `protocol.log:79`.

  Candidate prefill is higher in both pairs, by **117.2 and 203.4 ms**; TTFT is higher by **93.9 and 182.6 ms**. The hard no-regression gate is therefore not established. These observations do not identify a causal prefill regression: engine prompt timing includes post-prompt residency work (`kolibri_engine.cu:7313–7335`). Client TTFT starts at `GEN`, after `READY`, and includes first decode plus host/protocol overhead—not model loading (`one_queue_serving.py:54–69`).

- **Correct — tail claims remain observational.** The saved streamed intervals support the reported observed maximum of **39.93 ms control versus 36.36 ms candidate**. These are pipe-reader wall intervals from two processes per arm, not a qualified population tail or proof that the earlier process-level slow tail disappeared. The 64-token generated-history rate is also not interchangeable with earlier warmup-excluded forced-history timing. Approximately **30 tok/s remains below the ~47 tok/s goal**. The serving loop performs one forward and emits one token per iteration; this measurement does not use speculation (`kolibri_engine.cu:7341–7389`).

- **Correct — reserve accounting remains unresolved.** Both prior matched 32K arms predict **745 MiB free** but measure **676 MiB**, below the unchanged 700 MiB reserve (`hot-audit/one-queue-32k/{0-0,1-1}/stderr:12–16`). The approximately **69 MiB gap** is observed at logged precision; neither allocator rounding nor a particular runtime workspace has been established as its cause. `slots_sum_stride` sums payload strides (`kolibri_engine.cu:6468–6472`); auto-fit calculates capacity before layer allocations, then only warns after measuring the result (`:6628–6664,6703–6750`). Its extra 128 MiB margin applies only to no-pin mode, unlike these pinned runs. There is no corrective measured refit here.

  Fixed87 reports **826 MiB at READY** in both arms, but both results contain `requests=[]`, and both protocols end after `VRAM` (`hot-audit/one-queue-32k-fixed87/{0-0,1-1}/result.json:1–6`, `protocol.log:1–5`). This establishes **startup-only headroom**, not a long-request floor, fixed87 numerical parity or an auto-fit repair. No candidate dispatch occurred because no request ran. Do not lower the reserve.

- **Fixed:** None; read-only.
- **Finding:** No issues found.
- **Merge verdict: OK with notes** for retaining this bounded experimental evidence and the campaign wording (`docs/experiments/kolibri-rx7800xt-campaign.md:776–782`). **No runtime/default promotion approval:** prefill/TTFT and auto-fit reserve gates remain uncleared.

### Follow-up and limits

Before promotion: obtain a larger predeclared paired prefill/TTFT/tail study, qualify aligned full serving logits and broader cancellation/reuse boundaries, and reconcile allocation accounting before repairing auto-fit and verifying reserve through long requests. CUDA runtime qualification remains separate.

The harness saves results but does not automatically compare cross-arm token streams (`one_queue_serving.py:101–122`); equality here comes from inspecting these artifacts.

No edits, shell commands, tests, builds or GPU execution. This review covers the named harness, evidence and source seams—not unrelated accumulated changes or a committed range. The complete review was also sent through the supervisor progress channel for recovery.