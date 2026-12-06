Warning: Extension package "/home/gbo/.pi/agent/npm/node_modules/pi-agent-web-access/package.json": Host-provided extension packages must be declared in peerDependencies with a "*" range, not dependencies: typebox. Installed copies can bypass the extension loader and create duplicate runtime modules.
**PASS for the opt-in milestone, based on the supplied evidence—not an independent source or log audit.** No default promotion.

1. **Reverse dependency:** A dedicated post-merge event is not required **if** `st == 0` really uses legacy-default-stream semantics and `g_st` remains blocking. The merge’s submission to the default stream orders the subsequently submitted slot graph on `g_st`. The host `pick_done` wait alone does **not** establish merge completion; implicit stream ordering closes that dependency. Check that per-thread-default-stream mode cannot invalidate this assumption.

2. **`g_q8_slots` lifetime:** Sufficient if allocation precedes every relevant capture, the pointer remains stable until all captured graphs and in-flight work are finished, and startup configuration cannot change afterward. The null fallback preserves the legacy path; do not free or replace either captured allocation while graphs remain usable.

3. **Performance:** Yes. The predeclared, alternating, no-exclusion pairs support the narrowly stated **+5.7% paired mean** on this configuration. The positive paired interval supports an average improvement—not a guaranteed per-run speedup. Retain and disclose the slow repeats. Reported prefill, residency, and byte-identical full-logit results support the other gates.

4. **Remaining blocker:** None apparent in the supplied account. This does not qualify speculative execution, non-default decode streams, other hardware, or CUDA.

**Minimum next action:** Confirm and document legacy-default-stream semantics for the qualification build, including absence of a per-thread-default-stream override. Then freeze this qualified baseline and proceed to compact resident batches as a separate opt-in change, repeating the accuracy, prefill, residency, and matched-performance gates.
