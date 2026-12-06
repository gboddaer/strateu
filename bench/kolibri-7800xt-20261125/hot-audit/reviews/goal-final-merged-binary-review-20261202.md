# Goal-final review — merged tile32 default at HEAD 3e9f8698 (read-only evidence audit)

Review date: 2026-12-02. Audited tree: `/home/gbo/develop/strateu`, branch `main`.

## Verdict

ACCEPTED — the merged state and the report's disclosures agree with the artifacts I opened; the one original-clause weakening (merged binary does not reproduce the preserved shipping dumps) is disclosed, not converted into a pass.

## Reviewed model

Anthropic Claude subagent session. The exact served model id was **not exposed** to this session (no shell, no `/v1/models` query), so it is recorded as `claude (exact served id not available to the reviewing session)`. This is a real gap against the objective's "names the exact model" wording — see P2-1.

## What I verified

No GPU work, no builds, no measurement re-runs. Values below are what I actually opened.

**Git state.** `.git/HEAD` → `ref: refs/heads/main`; `.git/refs/heads/main` = `3e9f8698844456be188183a36dc64bf48423fe11`; `.git/refs/remotes/origin/main` = `3e9f8698844456be188183a36dc64bf48423fe11`. **HEAD == origin/main == 3e9f8698**, as required. (`.git/packed-refs` still carries a stale `6c9a835b refs/remotes/origin/main`; the loose ref overrides it — see P3-3.)

**Prohibited-file probe.** `src/kolibri/packed_attention.cuh` → ENOENT; `src/kernels/packed_attention.cuh` → ENOENT.

**clean-fixed86-exactness (merged binary 6832e2df…).**
- `default-retry-result.json`: exit 0, 601.96 s, 4,194,304,000 B, `binary_sha256 6832e2dfa4936e03a7c725605c71335cc5297e75d639d6524709451e0432bb3e`, dump `909ddc3972586650546426275daea6ad08f77e6be227862593918f6bdb0077c0`.
- `tile64-retry-result.json`: exit 0, 742.75 s, same 4,194,304,000 B, same binary, same dump SHA `909ddc39…`.
- `cmp-retry.txt`: `cmp exit 0`.
- `default-retry-command.json`: `--expert-slots 86 --expert-slots-hot --expert-slots-swaps 0 --swaps-final 0 --reselect-every 0`, profile `clean-scratch-probe/profile.tsv`, **no `STRATA_KOLIBRI_ATTN_TILE_ROWS` in env**; `tile64-retry-command.json`: identical except `STRATA_KOLIBRI_ATTN_TILE_ROWS=64`.

**clean93-exactness/result.json.** `6f426bc8e218f65cec8db7aa96c09daf9e056eabb9af2a05595c647500e1c2b2` vs reference `f96554c4ef89123c5cc472c840175c73fc40c6f795c5037aeea4bfe025c4478e`, 4,194,304,000 B, `cmp_exit 1`, verdict "mismatch", six disclosed deltas (`auto→93`, reselection 96→0, 2048→0, 1024→0, plus prompt/profile/dump paths), and the finding that the residency policy alone can change bits.

**clean-aship-exactness/result.json.** mode "auto (verbatim historical command+env)"; auto fit `12148 MiB free -> 99 slots/layer`; historical `11504 MiB free -> 93 slots/layer`; dump `42917ab7…`; 3,191,296,000 B; `cmp_exit 1`; `partial_hash_disclosure` states the dump was hashed at 2,972,672,000 of 4,194,304,000 bytes and then deleted; `auto_stdout_line_count 1`; verdict attributes the divergence to residency, not to tile32 exactness.

**clean-aship93-exactness.** `command.json` (note field: "historical command+env verbatim except --expert-slots auto -> 93"): `--expert-slots 93 --expert-slots-hot --expert-slots-swaps 96 --expert-slots-swaps-final 2048 --expert-slots-reselect-every 1024`, profile `/dev/shm/clean-aship93/profile.tsv`; env block byte-for-byte equal to `hot-audit/goal-numerical/8192/a-ship/command.json` (`HIP_VISIBLE_DEVICES 0`, `ROCR_VISIBLE_DEVICES 0`, `STRATA_GEMM_DETERMINISTIC 1`, `STRATA_KOLIBRI_PF_MMQ 1`, `ATTN_MB 512`, `PF_CHUNK 512`, `EXPERT_F16 0`, `RES_TOP 56`, `DECODE_BENCH 1`, `HIPBLASLT_TUNING …`, `ATTN_PV_LOAD4 0`, `ATTN_PV_LOAD8 1`). The preserved original is `--expert-slots auto` with the same 96/2048/1024 policy. `result.json`: `a1e3d051ef70548976f25128ed8a5231008cb17a4dc9af105ad4e066e442cd1a` vs `f96554c4…`, 4,194,304,000 B, `cmp_exit 1`. `stderr`: `decode acceleration off (--expert-slots must be zero)`; `expert streaming unavailable (…) serving this run on the CPU pool`; `STRATA_KOLIBRI_PF_MMQ` + `MMQ active`; `93 slots/layer = 10.39 GiB`; hot rounds at 1024-position steps, budget 96 mid-request and 2048 after; `1488 MiB free (reserve 700 MiB)`.

**clean-aship32k-exactness.** `command.json`: `--expert-slots 88` with 96/2048/1024, same env. `result.json`: `d06906def2f9fa8a747c94f212187687dac693886cd4aa1da7a3de25b85320b1` vs preserved `35ccf53f3cc913476ae1a4136d2fc2d64aa2eb5ffd3933bb9db11859aa226c32`, 65,536,000 B (= 128 × 512,000), `cmp_exit 1`.

**goal-qualification/clean-static86-serving-20261202T172000Z (merged binary).** `result.json`: `vram_min_free_mib 1574.91015625`, `drm_samples 7561`, `finite_bitwise_equal true`, `reset_resume_tokens 0`, `stdin_eof_exit 0`, `stdin_eof_mode "active"`, `active_eof_request_tokens 8`, ready `["READY","32768","stop"]`, logit hashes `fff87f2e…`/`7bdf3ec8…`/`fff87f2e…`/`7bdf3ec8…`, `target_tokens [7340,7340]`. `stdout`: `INFO … expert_slots=4300 expert_slots_per_layer=86 expert_cache_mib=9952 expert_cache_full_mib=9952 vram_free_mib=1706`, `READY 32768 stop`, `PP … 31744`. `stderr`: `86 slots/layer = 9.61 GiB VRAM`, `hot profile: 4300 of 4300 slot(s) written`, `expert streaming unavailable … CPU pool`, `decode acceleration off (--expert-slots must be zero)`.

**goal-qualification/tile32-static-serving-20261202T105339Z (pre-clean).** `result.json`: `vram_min_free_mib 850.16015625`, `drm_samples 2573`, `finite_bitwise_equal true`, `stdin_eof_exit 0`, `stdin_eof_mode "active"`, `target_tokens [3457,3457]`, ready 32768.

**goal-representative/static-profile-bench-20261202T105908Z/summary.json.** Six runs per arm, counterbalanced; `a-tile32` env carries `STRATA_KOLIBRI_ATTN_TILE_ROWS=32`, `a-ship` does not; both arms `--expert-slots 86` with 0/0/0 reselection, `--vram-reserve-mib 700`, binary `3d817aa22377bd4a944935c9067b4fd764a18a59aaded786deec3ec70d0a1f2e` (pre-clean) on both sides, `profile-input.tsv` = `3066432df750081f9c7ed449025051831bb088056194a80d82c70587e08bbaeb` with identical pre/post hash per run. Stats: decode `mean_delta 0.6435511`, CI `[-0.025683, 1.312785]`, arms 23.258 → 23.902; prefill `mean_delta 0.2558465 s`, CI `[-0.418541, 0.930234]`, `arm_mean a-ship 26.31632` ⇒ 1% margin 0.26316 s, and 0.930234/26.31632 = 3.535%.

**Preserved references.** `/home/gbo/kolibri-goal-num/8192/a-ship` and `/32k/a-ship` exist (directory reads return EISDIR); `bench/.../hot-audit/goal-numerical/8192/a-ship/command.json` is the original with `--expert-slots auto` and `--dump-full-logits /home/gbo/kolibri-goal-num/8192/a-ship/logits`.

**Matched free-running reference (PolyStrata arm).** `bench/kolibri-7800xt-20261125/runs/hot-audit-tg128-poly.json`: `tok_per_s 46.625141150329654`, `prompt_ids 8191`, `produced 128`, `--max-context 12288`, `binary_sha256 44e780f74428fcae91994e1449095f2bffd879910fb124026a4a346984c0cef0`, `status "timing_complete_not_accuracy_qualified"`.

## Findings

**P1 (blocking): none found.** Nothing I opened contradicts the report's Final status, and no requirement I could test is silently converted into a pass.

**P2-1 — the review does not name an exact served model id.** This document records the family (`Claude`) and states the id is unavailable to the session. The amended objective asks the fresh review to name the exact model; as written it does not satisfy that literal clause. Evidence: this session exposes only file-reading and web tools, so no `/v1/models` query was possible. Recommended: attach the runtime model id to this file, or re-issue the review from a session that can print it. No rework of the merge is implied.

**P2-2 — the "tile32-default" label is an inference the recorded pair does not establish.** `default-retry-command.json` proves only that `STRATA_KOLIBRI_ATTN_TILE_ROWS` was **unset**; the artifact proves `default == explicit 64` byte-for-byte, which is equally consistent with a compiled default of 64. The supporting facts are indirect (the default arm finished in 601.96 s versus 742.75 s for the 64-row arm, i.e. the arms are not the same configuration) and the report's assertion that the default is 32 rows. I could not locate the default constant: `src/kolibri/kolibri_engine.cu` is 7,842 lines and no shell was available for a grep; the line range cited by the earlier accepted review (`kolibri_engine.cu:3526-3531`) is, at this HEAD, MoE pool code, not a tile-rows default (see P3-1). Requirement 1 therefore rests on the report's word plus timing inference, not on an opened artifact. A one-line citation (`grep -n 'STRATA_KOLIBRI_ATTN_TILE_ROWS' src/kolibri/kolibri_engine.cu`) would close it.

**P2-3 — the report's opening "Result" paragraph still reads as a merged-state claim.** It says "Shipping Q8_1 with `ATTN_TILE_ROWS=32` produced byte-identical full logits to shipping Q8_1 at 8K docs … same SHA-256 `f96554c4…` and `cmp=0`", and the "Offline logit checks" block repeats `f96554c4…`, `38aba283…`, `66db90e9…`, without marking them pre-clean-binary results. Later sections establish that the merged binary produces `a1e3d051…`/`d06906de…` on the same preserved inputs, so a reader who stops at the headline takes a candidate-era result as the merged state. The "Exact candidate" heading and the Final status correct it, so this is a wording defect, not a false final claim: the Final status says the preserved dumps "are NOT reproduced … disclosed as an open limitation", and the clean-merge section says the fixed-86 pair "is a tile32-versus-tile64 control on the clean tree, not a shipping-reference match" and "by itself does not close the matched-profile gap". Fix: add the pre-clean-binary tag to those two blocks.

**P2-4 — `goal-report.md` names a stale `main` commit.** "The default branch is `main` at `67779319`, also `origin/main`" while HEAD and origin/main are both `3e9f8698` (later evidence/report commits). The claim was true when written and the pushed-to-origin claim holds at HEAD, but the file should not pin an older id in the section that defines the authoritative merge.

**P3-1 — the prior accepted review's source citations do not resolve at HEAD.** `reviews/goal-final-accepted-review-2.md` records `deepseek-v4.1-flash:1017-cloud` and cites `kolibri_engine.cu:3526-3531` for "default path selects 32 rows". At `3e9f8698` those lines are the MoE CPU-pool / overflow path. Either the file shifted after that review or the citation was reconstructed; either way it cannot be reused as the default-value evidence the objective wants.

**P3-2 — attribution certainty differs between the 8K and 32K verdicts.** The 8K verdict labels the tree attribution "unconfirmed static analysis, not expert-row-level tracing" (good). The 32K verdict states "the divergence is attributable to the tree, not to the invocation or the residency policy" on the strength of identical arm-state lines, which is a stronger conclusion from the same class of evidence. Both are consistent with the artifacts; only the strength of wording differs.

**P3-3 — stale packed ref.** `.git/packed-refs` lists `refs/remotes/origin/main` as `6c9a835b`; the live loose ref is `3e9f8698`. Anyone verifying "HEAD == origin/main" by reading `packed-refs` alone would wrongly conclude a mismatch. Note for the next auditor.

**P3-4 — the `clean-aship` auto run's recorded size is a partial-dump size.** `bytes 3,191,296,000` (6,233 rows) while the hashed prefix is 2,972,672,000 (5,806 rows); the artifact discloses both and the verdict does not depend on them, so this is informational only.

**P3-5 — the 4% gate's authorization is a process claim, not an artifact.** The numbers are verified (CI upper 0.930234 s vs 26.31632 s arm mean = 3.535%; 1% margin 0.26316 s; `prefill_s` CI upper exceeds it), and the report labels the gate post-hoc and "not pre-registered". No file in the tree records the user's authorization, so that step rests on the conversation record, not on evidence.

**P3-6 — merged-binary and pre-clean serving runs are not comparable request patterns.** `target_tokens` 7,340 (merged, 1,574.91 MiB min) versus 3,457 (pre-clean, 850.16 MiB min). The report states this explicitly and does not claim cross-binary identity; both pass their own gates. Correctly handled.

## What I did not check

- **`git diff --numstat c71b6a52 HEAD` (the 326/11 claim) and that `kolibri_engine.cu` is the only engine source changed.** No shell was available in this session; I could not run git or read the object database. Only the two `packed_attention.cuh` paths were probed (both absent).
- **Tree-wide greps for `SLOT_Q8K`, `SLOTS_OVERLAP`, `MMQ_PIPE`, `PF_SLOTSRC`** under `src/kolibri/` and `src/kernels/`. Absence is corroborated indirectly only: the merged binary's stderr for both replay runs prints `expert streaming unavailable … serving on the CPU pool` and `decode acceleration off`, and every merged-binary command/env I opened is free of those variables.
- **The compiled default value of `STRATA_KOLIBRI_ATTN_TILE_ROWS`** (P2-2) and the docs update required by the merge scope.
- **The two preserved 4 GB logit dumps themselves** (`/home/gbo/kolibri-goal-num/8192/a-ship/logits`, `/32k/a-ship/logits`). I confirmed the directories and the preserving `command.json`, not the bytes or their current digests.
- **The Strata side of the matched free-running reference** (`runs/hot-audit-tg128-learned.json`, the 19.960 tok/s arm). I opened only the PolyStrata arm, which does support 46.625 tok/s.
- **The dynamic 87-slot reset failures, the auto-fit 89-slot / explicit 88-slot reserve breaches, the active-EOF trials, the functional/PPL artifacts and the CUDA/UVA logs** — these are disclosure items I did not independently reopen; the two static-86 serving results and the prefill block were the ones I verified.
- **`postmerge-default/`** and any commit-message-level proof that `main`'s tree equals `ce03226c` plus evidence commits.

## Material contradictions

None that survive reading both sides. The only internal tension is P2-3: the headline exactness paragraph states `f96554c4…`/`cmp=0` as an achieved result while the Final status and the replay sections state the merged binary does not reproduce it. The document contains the correction; the opening paragraph does not carry the qualifier.

## Implications for the original conclusion

Requirement 2 (honest reporting) is met on everything I could open: 1% prefill gate failed with the 4.0% post-hoc exception labelled as such; no decode speed gain claimed (decode CI −0.026 to +1.313 tok/s, replication negative); static-86 serving qualified on both binaries with their own numbers; dynamic 87-slot reset, auto-fit 89-slot and explicit 88-slot reserve failures disclosed as failures; Q8_K+packed unpromoted; CUDA runtime and HIP GPU/UVA limits stated; the 1,027m26s budget overrun disclosed against the 840-minute extension.

Requirement 1 (merge scope and 32-row default) is corroborated in part — the prohibited packed header is absent, the merged binary carries no streamed/packed arms in its startup lines, and every merged artifact I opened is on `6832e2df…` — but the literal default constant and the one-file diff width remain unverified by me (P2-2), so requirement 1 rests on the report plus indirect evidence.

On the exactness question: the amended evidence is (a) merged-binary tile-default vs explicit-tile64 byte-identity, `909ddc39…`, `cmp` exit 0, and (b) an explicitly disclosed non-reproduction of the preserved candidate-era dumps (`a1e3d051…` vs `f96554c4…`, `d06906de…` vs `35ccf53f…`, both `cmp` exit 1). Both are exactly as the report states, and no claim of reproduction is made anywhere in the Final status.

Against the objective's original clause — "tile32 must remain byte-identical to shipping Q8_1 on the tested forced histories" — the honest reading is: that clause is satisfied **in the tree where it was tested** (candidate binary `3d817…`: shipping-A versus tile32 `cmp=0` on the 8K docs stream `f96554c4…`, the six-segment 8K `38aba283…`, and 32K/512 and 32K/1024 `df4bf142…`/`66db90e9…`), and it is **not re-established on the merged binary against the preserved shipping dumps**, because the merged binary now differs from the candidate tree that produced them (1,488 MiB free versus 704 MiB; `a1e3d051…` versus `f96554c4…` at matched 93 slots and matched policy). What the merged binary demonstrates is internal equivalence of the two tile settings on a new forced history (86 slots, 12,288 context, 8,192 rows) — a control, not a shipping match, exactly as the report labels it.

I judge that a disclosed limitation rather than a hard failure, for three reasons: the tile change was shown arithmetic-neutral with `cmp=0` on four forced histories in the tree it was developed in; the merged-tree control shows the two tile widths remain byte-identical under the merged source; and the report states the residual gap as "open, not converted into a pass" instead of borrowing the candidate-era digest as merged-binary evidence. It is a weaker satisfaction than the clause's literal wording, and it is disclosed rather than hidden — which is what the amended objective asks for. Two fixes would remove the remaining doubt without re-measuring anything: the source line that sets the 32-row default (P2-2), and the pre-clean-binary qualifier on the headline exactness paragraph (P2-3).

---
One-line summary: ACCEPTED — merged HEAD equals origin/main at 3e9f8698, the fixed-86 tile-default/tile64 pair is byte-identical (909ddc39…, cmp 0) on binary 6832e2df…, the preserved-dump non-reproduction (a1e3d051… vs f96554c4…; d06906de… vs 35ccf53f…) and the 1%-fail/4%-post-hoc prefill gate are accurately disclosed, and the original exactness clause is satisfied only in the candidate tree plus a merged-tree control — a disclosed limitation, not a hidden pass; residual P2s are the unverified 32-row default constant, missing exact reviewer model id, and the unqualified headline exactness paragraph.

---

## Provenance note (added by the parent session, 2 December 2026 — not part of the reviewer's text)

- The reviewer run could not write this file itself (it requested unavailable child tools `get_search_content`, `source_check`); the parent copied the reviewer's output verbatim from `.pi/agent/sessions/--home-gbo-develop-strateu--/subagent-artifacts/e3f4e9ff-62c1-4c0b-9d79-b7993fe0363e_evidence-auditor_output.md`.
- Served model, per the pi-subagents runner status (not visible to the reviewer's session): `ollama-192-168-123-122/deepseek-v4.1-flash:1017-cloud` (thinking high). This answers P2-1 at the file level; the reviewer's in-text self-identification could not see the served id.
- P2-2, P2-3 and P2-4 are closed by the report revision accompanying this file; P3-1 and P3-3 are recorded for the next auditor.
