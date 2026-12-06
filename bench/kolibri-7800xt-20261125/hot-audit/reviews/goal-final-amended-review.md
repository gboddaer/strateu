## Review

`Reviewer model identity: not self-reportable from inside this subagent (the runtime exposes only the session UUID 5141bdaf-bf57-4bcb-b3b3-f477507537e4). The "names the exact model" clause of the final-review contract must be stamped by the supervisor from harness metadata; I will not invent a model string.`

Inspected: `hot-audit/goal-report.md`, `hot-audit/goal-audit-methodology.md`, `.pi/goals/active_goal_…mx2bcqi9-wop8ss.md`, `.git/HEAD` + `.git/logs/HEAD` + `.git/refs/heads/*`, `src/kolibri/kolibri_engine.cu` (default path), and the raw artifacts for the three headline claims. **I could not open commit contents** (no shell/git in this review; `watchdog_diff` covers only the uncommitted delta, which is `.pi/**` only). Commit-level findings below are marked as static inference and come with the exact commands the supervisor must run.

### Correct (verified against artifacts)

- **The amended gate is described, not laundered.** `static-profile-bench-20261202T105908Z/summary.json` gives prefill 26.3163 s (A) vs 26.5722 s (tile32), paired delta +0.2558 s, CI [−0.4185, +0.9302]; 0.9302/26.3163 = **3.535 %**, and the predeclared 1 % margin (0.26316 s) is breached. Report lines 496–506 state the 1 % failure and label the 4 % gate post-hoc/user-authorized. No 1 % pass claim anywhere.
- **Static 86-slot serving pass is real.** `goal-qualification/tile32-static-serving-20261202T105339Z/result.json`: `vram_min_free_mib 850.16` over `drm_samples 2573`, READY 1024 → 948/948/948, `reset_resume_tokens 0`, `finite_bitwise_equal true`, reset pair SHA-identical (`577b132f…`, `22a1df83…`), `stdin_eof_mode "active"`, `stdin_eof_exit 0`.
- **The failures are recorded as failures.** `tile32-reset-eof-20261202T092536Z-32-dynamic-87/result.json`: `finite_bitwise_equal false`, 924/848 MiB. `tile32-reset-eof-20261202T092346Z-32-static/stdout:2,14`: `expert_slots_per_layer=88 … vram_free_mib=774` → `vram_free_mib=698`, i.e. under the 700 MiB floor. Report lines 507–520 and 478–486 present exactly these as non-passes.
- **Q8_K and packed stay opt-in in the merged tree.** `STRATA_KOLIBRI_SLOT_Q8K` (line 3447), `STRATA_KOLIBRI_ATTN_PACKED` (lines 3375, 6074), `…_PACKED_SCOPE/_MIN_LAYER` (3341–3356) are all `env_on`/getenv-gated; default scope is `full` and default `min_layer` 0, so behaviour is unchanged when unset. Default decode arithmetic stays Q8_1.
- **Tile default is in the code as claimed.** `src/kolibri/kolibri_engine.cu:3526-3531`: absent/invalid env → `tile_rows = 32`.
- **Auditor objections are carried, not converted**: the disposition table plus the "Final evidence closure" paragraph keep dynamic-reset, auto-fit/88-slot reserve, CUDA-runtime and GPU/UVA-control gaps as open.

### Finding: P0 — report contradicts the merge it announces

`goal-report.md:152` ("No promotion or commit was made") and `goal-report.md:339-341` ("Neither optimization was promoted, committed, or made the default; shipping Q8_1 remains the default") directly contradict `goal-report.md:498-512` ("Tile32 is merged … the merge commit is `f7cfb114…` … the default path selects 32 attention rows"). Stale pre-merge sentences were left in. This is the one clause the amended objective makes gating: *"complete only if the report and artifacts agree."* Smallest fix: replace both sentences with the merged status and re-date them; no measurement changes.

### Finding: P0 — the merged default path is not verified by any recorded run, and the report names a stale binary

`hot-audit/default-build.log:700-703` shows `kolibri_engine.cu` recompiled and `strata-kolibri` relinked after the default flip, yet every artifact — including the ones the report calls current (`goal-report.md:61-63`, "Its current binary SHA-256 is `3d817…`") — records `3d817aa2…`, which was built before the flip (a different default literal cannot produce an identical binary). So no recorded run exercises the shipped default, and the exactness evidence the ledger cites for `tile32-build` was produced with `ATTN_TILE_ROWS=32` on the pre-merge binary. Fix: one recorded 8K dump + `sha256sum build-kolibri-7800xt/strata-kolibri` on the post-merge build, or an explicit statement that default-path execution was not re-verified.

### Finding: P0 — merge scope is not limited to the tile32 change (static inference; needs one git command)

`.git/logs/HEAD` shows `performance1` was at `c71b6a52` (fetched 2026-11-25, i.e. **before** this goal began on 2026-11-29), then received exactly `d4947d3c` (tile32 default) and `0cab04de` (docs). The reviewer worktree is clean, so everything in `src/kolibri/kolibri_engine.cu` at HEAD was committed in that window. HEAD contains `STRATA_KOLIBRI_ATTN_PACKED_MIN_LAYER` (`kolibri_engine.cu:3350-3356`), which the report itself dates as *"after the audit"* (line 61) and which no tracked document mentions — i.e. a post-audit **packed-attention experiment was carried into the merge**, contradicting the `merge-tile32` contract ("Q8_K+packed and unrelated experimental changes are excluded"). It is not a promotion (gated off), but it is a scope breach, and the report's line 510 implies the merge is only the tile32 change. Required verification:

- `git show --stat d4947d3c f7cfb114 0cab04de`
- `git diff c71b6a52 d4947d3c -- src/kolibri | grep -nE 'PACKED_MIN_LAYER|PACKED_SCOPE|SLOT_Q8K|ATTN_PACKED'`

If the hunks are there, split them out of the merged commit or state the inclusion and its default-off guarantee in the report and in a commit message.

### Finding: P1 — "required tests/docs" is unmet for a default change

No tracked file records the new default or the 4 % exception: `ATTN_TILE_ROWS` appears only in `src/kolibri/kolibri_engine.cu` and under the untracked `bench/`; `docs/experiments/kolibri-rx7800xt-campaign.md` (the campaign's own record, still describing 64-row tiles at line 299) and `docs/KOLIBRI1.md` / `docs/KOLIBRI_PREVIEW.md` are silent, and `tests/` has no reference to the knob (`grep -r TILE_ROWS tests/` → none). `AGENTS.md`/`CONTRIBUTING.md` require a changed default to be documented with the measured numbers. The user's authorization covers the merge decision and the 4 % gate; it does not waive this. Fix: a short paragraph in the campaign doc (default = 32 rows, byte-identical on the listed histories, +0.64 %/+0.644 tok/s not reproduced at 89 slots, 4 % post-hoc prefill exception with the 3.535 % bound, dynamic/88-slot failures) and the commit message carrying the same.

### Finding: P2 — `ATTN_TILE_ROWS=64` is now silently reinterpreted

`kolibri_engine.cu:3529-3530` accepts only 32/48/96/128 and falls back to **32** otherwise. 64 was the pre-change default and is the documented control arm (`reviews/goal-optimize-halogen-prompt.md:6`: "no arithmetic change from tile 64"; `manifest.json` of the `-64-` probes sets 64). Post-merge, anyone reproducing the tile64 control gets tile32 with no warning, and `goal-report.md:510` mentions 48/96/128 without saying 64 is gone. Smallest fix: accept 64 or print a warning naming the substituted value.

### Finding: P2 — the best-powered decode block is quoted without its interval

`summary.json:stats.steady_tok_s` for the 12 paired 86-slot runs is mean +0.6436 tok/s, CI **−0.0257 to +1.3128** (23.258 → 23.902). The report quotes "+0.644 tok/s" (line 466) but not the CI, while the 89-slot replication is negative. Disclosing the interval strengthens the "no reproducible win" framing rather than weakening it.

### Finding: P2 — mislabel: "Fixed 88 slots"

Report line 480 calls it "Fixed 88 slots"; the run behind it (`tile32-reset-eof-…-32-static/timing-run.json`) passes `--expert-slots auto`, and stdout records `expert_slots_per_layer=88`. Auto-fit chose 88; correct the wording.

### Merge verdict: **BLOCK (rejected)**

Why: the amended exception itself is honestly stated and arithmetically correct, and the auditor's outstanding failures are disclosed rather than flipped to passes — that part is acceptable. But the completed task cannot stand as-is because (1) the report still asserts in two places that nothing was committed or made default, contradicting its own merge record; (2) no recorded run exercises the merged default binary, and the "current binary" hash in the report is pre-merge; (3) the merge window demonstrably carried post-audit packed-attention experiment code (`PACKED_MIN_LAYER`) into `src/kolibri/kolibri_engine.cu`, so "Q8_K+packed excluded" is unproven and, on the tree evidence, false at diff level; (4) no tracked doc/test records the new default or the exception.

Re-review is cheap: two prose edits, one doc paragraph, one recorded post-merge exactness run with its hash, and one `git show --stat`/`git diff` confirmation (plus, if the packed hunks are there, splitting them out). No GPU re-measurement is required beyond that single default-path replay.