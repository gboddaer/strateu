# Kolibri follow-up review — `mx2bcqi9-wop8ss`

## Review

**OK with notes as a bounded negative research report. BLOCK for shipping-profile qualification, candidate merge, or promotion.** The guarded tile32 decode gain did not replicate. Both tile settings passed real-engine active stdin EOF at 87 dynamic slots, but both failed exact reset/replay there. The 31,744-ID replay passed at 86 static slots; it does not qualify dynamic placement. Keep shipping Q8_1 as the default and Q8_K/packed experimental.

This is a read-only follow-up to completed review `0a83d48c`. I compared `goal-report.md` with saved run manifests, stdin/stdout/stderr, DRM samples, probe results, and the original audit. I did not edit the worktree, use the GPU, rerun tests, or independently rehash the binary logit dumps. Artifact paths below are relative to `bench/kolibri-7800xt-20261125/hot-audit/`.

### Correct: the three new results match the artifacts

**Guarded 89-slot replication.** `goal-representative/shipping-tile32-headroom-replication-20261202T094448Z/` contains all 12 runs. Each raw `DECODE_BENCH` line reports 113 steady steps; the run records all show exit 0 and no guard stop. Stderr confirms MMQ and 89 slots/layer. The manifests preserve the forced history, commands, environment, hashes, and per-run profile copies. This is the same 8K-prompt, `ctx=12288`, 1,100 MiB fit-headroom experiment as the first guarded block, not a replication of the historical 93-slot profile.

| Adjacent pair | Run order | A steady ms | Tile32 steady ms | Tile32 − A tok/s |
|---|---|---:|---:|---:|
| 1 | A, T | 3335.441 | 3345.441 | −0.101 |
| 2 | T, A | 3385.444 | 3346.169 | +0.392 |
| 3 | A, T | 3385.597 | 3288.757 | +0.983 |
| 4 | T, A | 3391.445 | 3293.993 | +0.986 |
| 5 | A, T | 3382.083 | 3343.729 | +0.383 |
| 6 | T, A | 3329.378 | 3826.565 | −4.410 |

The replication averaged **33.551 A vs 33.256 tile32 tok/s**, paired delta **−0.295** (95% interval **−2.455 to +1.865**). Run `11-a-tile32` really ran at **29.530 tok/s**; it completed normally, was retained, and has no established cause. Its sampled VRAM minimum was about 982.1 MiB; the block minimum was **981.8 MiB**, above the sampled 700 MiB stop threshold. The first guarded block’s **+0.743 tok/s** paired estimate was positive, but the supplementary pooled estimate is **+0.224** (approximate 95% interval **−0.753 to +1.201**). This supports “the gain did not replicate,” not “tile32 is slower.” Replication prefill rounded to **26.220 s** in each arm; the paired interval **−0.145 to +0.145 s** does not establish non-regression.

**Matched dynamic active EOF, 87 slots.** In `goal-qualification/tile32-active-eof-20261202T095618Z-32-dynamic-87/` and `…T095702Z-64-dynamic-87/`, the engine ran at context 32,768 but replayed a **550-ID** target after an unrelated **63-ID** request. Both arms closed stdin after the first token of the final eight-token request, drained all eight and `DONE`, and exited 0. The recorded VRAM checkpoints were **924 → 848 MiB** in both arms. Corresponding full-vocabulary record hashes match **across** tile settings, but initial and replay hashes differ **within** both arms despite zero prefix reuse and the same generated token. Thus **active engine stdin EOF passed; dynamic reset exactness failed**. The mismatch is not an observed tile32-specific regression. This is not an HTTP shutdown test or a near-32K dynamic request test.

**Near-32K static reset/replay, 86 slots.** In `goal-qualification/tile32-long-reset-20261202T095848Z-32-static/` and `…T100331Z-64-static/`, the manifests match on model, binary, input profile, and prompt hash; both swap budgets are zero. Raw stdout shows **31,744 → 63 → 31,744** prompt IDs, zero prefix reuse, and **1,024 MiB** at READY followed by **948 MiB** at each of three post-request checkpoints. Both arms drained the final eight-token request and exited 0 on active EOF. The probe checks record count, vocabulary width, and finiteness; the saved hashes match for all four corresponding records across arms, and the initial and replay records match within each arm. This is a genuine near-32K **static** reset and sampled-reserve pass, not 31,744 measured logit positions, proof of continuous reserve, or a dynamic-profile pass.

### Prior audit `279bb4e5`: disposition of each objection

| Objection | Disposition |
|---|---|
| **Timing count and raw provenance** | **Substantively addressed for the claims now made.** The 93-slot headline correctly uses six runs total, not six per arm. The historical six-per-arm aggregation has 12 raw pairs, and both guarded blocks have contemporaneous provenance and raw traces. The old +0.90% aggregation’s lost raw block and the historical headline’s launch-time executable digest were not recovered. A guarded 89-slot benchmark does not fill the shipping-profile evidence gap. |
| **Budget contradictions** | **Addressed.** The contradictory remaining-time claims are gone. The parent transcript records the user explicitly lifting the cap on December 2 at 08:11 UTC. Elapsed active time is labeled a snapshot, with historical reconstruction uncertainty retained. The time instruction does not waive any technical gate. |
| **Prefill range** | **Addressed in reporting; gate not established.** The original raw lines confirm **28.477 s A** and **31.632 s tile32**. The **34.399 s A** run is in `shipping-tile32-bench-six/block2/01-a-ship/stdout`, not in the headline block. The report retains the slow observations and does not claim matched prefill non-regression. |
| **Representative 8K binary mismatch** | **Addressed as provenance, not converted to a same-binary test.** The report identifies baseline `35d570…` and tile32 `3d817…`. The earlier audit’s byte-equality result applies to that cross-binary comparison on the tested histories. |
| **Overstated reproducible speedup** | **Addressed.** The historical **+0.64%** is a point estimate, the first guarded **+2.23%** is a result for one block, and the same-profile replication did not reproduce it. No shipping-profile gain is established. |
| **Weak review, lifecycle, reserve and fresh tests** | **Substantively addressed as an evidence/reporting objection, not as a qualification pass.** Completed review `0a83d48c` supplies substantive review without authenticating the older unlabeled calls. Saved logs show **18/18** in the fresh HIP CTest selection, a separate explicit Q4_K_M load pass, and **405 Python tests / 526 subtests** in the selected venv rerun. These are not all-CTest, missing-fixture, or CUDA-runtime passes. Fake-engine 14/14 and real prefix/cancel 4/4 are correctly separate. The new real-engine evidence closes the active stdin EOF gap for the tested profiles, while dynamic reset still fails. Auto-fit stopped at **674 MiB**; the fixed-88 trial reached **698 MiB** after requests. Neither passes the reserve floor. |

### Findings

- **P2 — Clarify overlap in `goal-report.md`, “Exact candidate.”** “A separate six-per-arm historical set” can read as independent corroboration. Its `block1` reproduces all six raw timing rows in the three-per-arm headline block. Call it a **12-run historical aggregation that includes the six headline runs**, not an independent replication.
- **P2 — Scope the HTML-free report headings and final status to the evidence.** In `goal-report.md`, “Qualification gates” puts older reserve snapshots and fake-engine results above the live failures documented later. Label those entries as scoped results, and carry the new **dynamic active-EOF pass / dynamic reset fail / static near-32K pass** distinction into the final status so readers do not have to infer it from the detail section.

**Merge verdict: BLOCK for either candidate.** The named offline exact-logit checks pass for tile32 on the sampled histories. Dynamic serving reset exactness fails; intended-profile 32K reserve and matched prefill non-regression are not established; and a reproducible decode benefit is not demonstrated. Q8_K/packed still fails the representative numerical gates, with no material-drift approval recorded. The goal permits an honest negative outcome and does not require beating PolyStrata. Closing the diagnosis as such is warranted; marking the qualification gates passed is not.