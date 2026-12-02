# Kolibri Q4_K_M on RX 7800 XT: findings and performance repair plan

Measured 25–27 November 2026. This is a local source-build experiment, not a release qualification. Engine changes and defaults are recorded below.

## Latest status (27 November 2026)

On the same RX 7800 XT, model and greedy prompts, with MMQ prefill, the tuned gfx1101 table and learned slot profiles:

| Workload | strateu, current defaults | PolyStrata | strateu difference |
|---|---:|---:|---:|
| 8K prefill | **305.8 / 305.6 tok/s** | 231.9 tok/s | **+31.9%** |
| 8K time to first token | **26.85 / 26.87 s** | 35.32 s | **−8.5 s** |
| 8K engine-reported decode | 22.12 / 21.86 tok/s | 47.23 tok/s | −25.1 tok/s |
| 8K full request, 128 tokens | 44.78 / 44.96 s | **43.83 s** | +0.95 / +1.13 s |
| 32K prefill, served | **128.88 s** | 148.6 s | **−19.7 s (−13.3%)** |
| 32K prompt rate, served | **254.3 tok/s** | 220.5 tok/s | **+15.3%** |

The 8K full-request wall still includes cold process loading and setup in both rows; prefill itself now completes 8.5 s earlier. PolyStrata remains about twice as fast at steady decode. The 32K PolyStrata figure is a historical same-card run, not an alternating pair.

The exact current configuration passed the fixed paired task gate: **32/33 vs 32/33, 33 ties**. At fixed 64 slots, 32- and 192-entry pair caches produced **byte-identical full logits** on three forced steps. Details and raw artifacts follow.

## Hardware, builds and model

- AMD Radeon RX 7800 XT, gfx1101, 16 GiB. The integrated gfx90c device was excluded with `HIP_VISIBLE_DEVICES=0` and `ROCR_VISIBLE_DEVICES=0`.
- Ryzen 7 5700G, eight physical cores / 16 logical CPUs; 93 GiB RAM. ROCm 7.2.2; hipBLASLt 100202.
- strateu `c71b6a522ea467535fa4008bc4cee989ad84d9b8`, engine 0.1.58.
- PolyStrata `36e654b1b7eb4cb462202445be296ba012c75edf`, engine 0.1.66. This is newer than the version discussed in the original gap document; its current CPU pool and GPU prompt kernels must not be described as the old implementation without checking.
- Both engines were built natively for gfx1101 in separate build directories. Both builds completed with exit 0.
- Both read `/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf`, SHA256 `c2ac1301424441ef210b6de50ce25e8ccf69f86494df53d6ba52ed558456062e`.

## Method

The operator stopped `strata.service` and held its watchdog. The card had no KFD processes before the campaign. Build and model-hash work completed before scored measurements. No deliberate competing workload ran during measurements; other desktop activity was not controlled.

Controls: the identical 4-bit model and prompt IDs, eight CPU expert threads, FP16 KV, 512-token prompt chunks, 128 generated tokens, no speculative guesses and a fresh process for each cold request. PolyStrata explicitly used `--window 1 --lookup 0 --no-draft --kv fp16 --kv-whole --vram-reserve-mib 1024 --ram-experts-mib -1`. Both processes received `STRATA_GEMM_DETERMINISTIC=1`; this does not imply the engines interpret every environment variable identically.

The short and 32K prompts were tokenized from `docs/DETAILS.md`, not tiled. The 8K prompt was the existing `tools/kolibri/decode_ids8191.txt`. Context allocations were 8192, 12288 and 33024 respectively. Commands, prompt hashes, binary hashes, before/after load and GPU telemetry are recorded per run.

The engines intentionally retain different expert placement: strateu uses CPU experts, with its default decode graphs active; PolyStrata uses its GPU expert cache and CPU complement. This compares the engines' working paths, not identical arithmetic or placement. No tuned shared-GEMM table was supplied for these baseline rows.

Engine-reported prompt time excludes model loading. Decode below comes independently from flushed token-line intervals, excluding the first interval. Engine-reported decode times are retained beside these figures in the raw records. Three alternating pairs were run at 512 and 8191 tokens; two pairs, in opposite orders, were run at 32768.

The existing bounded timing runner was reused. A campaign-only adapter handles PolyStrata's different `DONE` expert counters; raw lines are preserved. Those counters are not claimed comparable across engines or phases. All 56 adapter and existing timing-harness tests passed after the adapter's eight tests first failed without implementation.

## Matched baseline results

Values are median tokens/s. Ranges retain every scored run.

| Prompt / pairs | strateu prompt | PolyStrata prompt | strateu steady decode | PolyStrata steady decode |
|---|---:|---:|---:|---:|
| 512 / 3 | 92.0 (86.4–116.6) | 239.5 (239.4–242.6) | 23.94 (23.92–24.08) | 44.54 (43.93–45.30) |
| 8191 / 3 | 113.1 (99.6–114.2) | 232.0 (232.0–232.1) | 18.05 (18.04–18.09) | 45.67 (45.63–45.68) |
| 32768 / 2 | 107.1 (103.5–110.8) | 220.5 (220.4–220.5) | 15.89 (15.88–15.90) | 37.50 (37.49–37.50) |

On this box and these prompts, PolyStrata is about 2.1–2.6 times faster at prompt reading and 1.9–2.5 times faster at steady decode. These figures are not evidence of equivalent task quality. Generated histories differ between engines, so their decode expert traffic need not be identical.

The pool-prefill range is substantial. Its cause has not been established. Do not hide it or treat a single favorable run as an improvement.

### Task 1 fresh controls (26 November 2026)

Five alternating pairs at 512 and 8191 prompt tokens and three alternating pairs at 32768 were rerun with the new bounded driver, same model file, eight threads, FP16 KV, no reuse and no speculation. Medians and full ranges:

| Prompt / pairs | strateu prompt | PolyStrata prompt | strateu steady decode | PolyStrata steady decode |
|---|---:|---:|---:|---:|
| 512 / 5 | 84.7 (84.5–125.9) | 244.4 (243.2–246.6) | 23.84 (23.80–23.99) | 45.39 (44.43–45.62) |
| 8191 / 5 | 110.9 (102.3–112.3) | 231.9 (231.8–232.1) | 18.01 (17.99–18.15) | 45.54 (45.44–45.63) |
| 32768 / 3 | 90.8 (90.7–91.8) | 220.3 (220.3–220.4) | 15.88 (15.87–15.90) | 37.40 (37.39–37.46) |

PolyStrata was stable within every batch. Strateu decode was stable, but strateu prefill was not stable across batches: the earlier 32K rows were 103.5–110.8 tok/s against 90.7–91.8 in this batch, with the same prompt and controls; the short median moved from 92.0 to 84.7 tok/s while one short run reached 125.9. The 8K median moved only 113.1 to 110.9. Within a batch the three 32K strateu runs agreed within 1.2%, so the variation is between batches rather than run-to-run noise. A cause has not been established. **No small CPU-side gain can be claimed until this batch-level spread is explained.**

Paired latency ratios (strateu / PolyStrata, prompt and decode) were 2.26–2.90 and 1.90–1.94 at 512, 2.06–2.27 and 2.54–2.56 at 8K, and 2.40–2.43 and 2.38 at 32K. The direction and approximate size of the gap are repeatable; the exact strateu prefill rate is not.

### Task 1 diagnostic evidence

The pool prefill was sampled on separate 512- and 8192-token runs. On this host, the engine pinned the caller/host lane to core 0 and seven prefill workers to cores 1–7; the library expert workers were likewise on cores 1–7, while one `strata-pool-7` thread remained unpinned (`0-15`). All sampled mappings were on NUMA node 0; `/proc/.../numa_maps` showed `N0` pages only.

- Peak process RSS was about 89.7 GiB (short run) and 89.4 GiB (8K run) on a 93 GiB host: the 45 GB model mapping plus the 42.9 GiB pinned expert repack both reside at once. This leaves very little RAM headroom and is a plausible contributor to batch-level variability; it has not been isolated.
- The 8K diagnostic reached a 1-minute load of 5.45, Tctl 75.2 °C, zero major faults and about 11.7 million cumulative minor faults. The 512-token diagnostic sampled CPU clocks between 2.39 and 4.63 GHz (median 3.7 GHz).
- During pool prefill the GPU was essentially idle: 0–1% use and sclk mostly 0–43 MHz, with brief activity at load. That confirms the measured prefill bottleneck is the CPU pool, not the card.
- No governor, thread count or chunk size was changed. The first sampler revisions had misaligned columns; those files are retained but no numeric claim above uses them. The corrected sampler is `diagnose_prefill.sh`.

The earlier `bench/.../diag-pool-8k-r0` and `diag-pool-512-r1` samples are retained as failed instrumentation evidence and are excluded from the figures above.

## Diagnostic controls

### GPU expert execution is a major contributor

PolyStrata with `--no-gpu-experts` held zero experts in VRAM:

- 512-token prompt, three runs: prompt 59.9–60.7 tok/s; steady decode 23.05–23.06 tok/s.
- 8191-token prompt, one diagnostic run: prompt 57.48 tok/s; steady decode 22.29 tok/s.
- A fresh mixed-placement 8191-token control read at 231.99 tok/s and decoded at 45.57 tok/s.

Its CPU-only short decode is close to strateu's 23.94 tok/s. The mixed path is much faster. This supports prioritizing GPU routed-expert execution and placement, rather than assuming another graph replay will close the gap. The switch changes both prompt and decode expert paths, and the generated histories can change; it is not an isolated proof of every component's contribution.

Both engines already used FP16 KV in these comparisons. A KV precision difference is therefore not required to produce the observed long-context gap. There is still a residual CPU-only long-context difference that this control does not explain.

### CPU multi-token kernel: inconclusive

`STRATA_KQ256=1` matched the default's full logits and generated history bit for bit for the 512-token / eight-step screen. Two fresh alternating 8K pairs gave:

| Pair | Pool prompt tok/s | KQ256 prompt tok/s |
|---|---:|---:|
| 0 | 114.83 | 130.97 |
| 1, reverse order | 113.72 | 101.69 |

There is no consistent gain here. Decode stayed near 18.0 tok/s. No default change is justified.

### Seven versus eight workers: inconclusive

Seven workers also matched the eight-worker full logits and generated history on the short screen. Two alternating short pairs gave steady decode 24.04 versus 23.80 tok/s, then 23.72 versus 23.93. Prompt times varied widely. The engine's worker-count warning is not a measured reason to change the default on this host.

## Experimental GPU prefill on gfx1101

The existing `tune_hipblaslt` utility produced a campaign-local direct shared-GEMM table for FP16 shapes `T=510,511,512; N=512; K=2560; ldy=512`, architecture gfx1101 and library version 100202. The utility's synthetic checks reported finite results, no padding writes and relative L2 near 8e-6 against hipBLAS. These checks are not a model-accuracy qualification.

With that table and `STRATA_KOLIBRI_PF_MMQ=1`, the existing MMQ prefill path activated on gfx1101 without engine changes. The activation marker was checked; this was not a silent pool fallback. Two independent runs produced finite, bit-identical same-arm full logits and generated IDs on the short screen, with decode graph replay active.

For performance, both the pool control and MMQ candidate used the same direct shared-GEMM table. Only the MMQ switch differed:

| Alternating 8K pair | Pool prompt tok/s | MMQ prompt tok/s |
|---|---:|---:|
| 0 | 105.82 | 166.94 |
| 1, reverse order | 120.08 | 166.75 |

Median prompt time fell from about 72.8 s to 49.1 s: about 32.6% less time, or 1.48 times the throughput. Decode remained near 18 tok/s. This closes part, not all, of the baseline prompt gap.

**Do not promote this arm.** It changes arithmetic and is not numerically qualified. The Task 2 matrix below supersedes the earlier eight-step screen: the table alone changes logits, and the MMQ candidate adds a further difference. No numerical acceptance threshold or task-regression margin was approved, and no task-quality evaluation was run. The pool is a regression reference, not a trusted higher-precision oracle. These observations neither establish safety nor quantify task-quality loss.

### Task 2 numerical diagnosis

The three-arm comparison separated the dense shared-GEMM table from the routed-expert path. Every arm was deterministic: two independent runs of each arm at 512 prompt tokens produced bit-identical full logits. Missing or wrong-architecture tables correctly fell back to the pool, with no `MMQ active` marker.

At 512 prompt tokens (five or nine forced steps, identical histories):

| Comparison | Mean KL (reference → candidate) | Max KL | Max abs logit | Top-1 agreement |
|---|---:|---:|---:|---:|
| pool without table vs pool with table | 0.0255 | 0.156 | 9.57 | 100% |
| pool with table vs MMQ with table | 0.0556 | 0.457 | 8.29 | 100% |
| pool without table vs MMQ with table | 0.0271 | 0.159 | 5.62 | 100% |

**The tuning table is itself a numerical change.** It selects a different hipBLASLt algorithm for the shared expert's dense projections, so it cannot be treated as an unchanged-arithmetic accelerator. The earlier 0.0304 mean-KL screen compared MMQ-plus-table against the untuned pool and therefore conflated the two changes.

The wider forced-history matrix used four forced continuation tokens per prompt. `pool-table vs mmq-table` is the cleanest same-table comparison of the routed-expert path:

| Prompt | pool without table vs pool with table (mean KL) | pool with table vs MMQ (mean KL) | Top-1 disagreements (table vs MMQ) |
|---|---:|---:|---:|
| 16 | 0.00137 | 0.00129 | 0 / 5 |
| 511 | 1.938 | 2.317 | 2 / 5 |
| 512 | 0.0453 | 0.0997 | 0 / 5 |
| 513 | 0.0149 | 0.00569 | 0 / 5 |
| 8191 | 0.0284 | 0.281 | 1 / 5 |
| 32768 | 0.0511 | 0.0265 | 0 / 5 |

The 511-token prompt is an outlier: the table changes the first-token top-1 from 3190 to 262 and the mean KL to 1.94, while the adjacent 512- and 513-token prompts stay near 0.015–0.05. A solution tuned at T=510 is being applied to the engine's actual chunk calls at T=254/256 because the table lookup deliberately snaps to the closest calibrated T. A second table calibrated on those actual 254/255/256 shapes (solution 2509 instead of 2510) still changed logits substantially (511 mean KL 1.97; 512 0.259), so the snap is not the sole cause. The likely mechanism is expert-routing flips amplified by tiny dense-GEMM differences; this is consistent with the 0.6 top-1 agreement at 511, but a router-pick trace was not added, so it remains an inference rather than a measured layer-by-layer attribution.

Lifecycle checks: the focused CTest targets `kolibri_expert_stream_plan_test`, `kolibri_hot_policy_test`, `kolibri_expert_transfer_test` and `kolibri_decode_wait_test` all passed (4/4). Same-arm full-logit repeats passed for both the actual-chunk MMQ arm and its same-table pool control. No first-use/reuse/cancellation fault appeared in those runs, but the full long-context and prefix-reuse gates were not run.

No definite stale-buffer or indexing bug was found, so no engine code was changed. The candidate now passes the operator's strict 33-case accuracy gate (below), but that does not establish general quality. The layer-by-layer attribution remains open.

### Accuracy gate: strict non-inferiority

The operator replaced the earlier 25% allowance with a strict rule: on the same Q4_K_M model, identical prompts and chat template, and greedy decoding, **strateu accuracy must be at least PolyStrata accuracy**.

`tools/kolibri/accuracy_gate.py` renders the GGUF's own chat template, encodes the same IDs for both engines, runs each in a fresh process, scores answers, and applies the strict count comparison. The fixed suite has 33 cases: 16 arithmetic, 8 factual, 4 compiled C++ coding tasks and 5 needle-retrieval cases (three at 8K, two at 32K). This is a campaign screen, not a general benchmark. The suite and scoring rules were fixed before the candidate accuracy run.

Baseline result (default pool, no MMQ table):

| Category | strateu | PolyStrata |
|---|---:|---:|
| Arithmetic | 16/16 | 16/16 |
| Factual | 8/8 | 8/8 |
| Coding | 3/4 | 3/4 |
| Needle, 8K/32K | 5/5 | 5/5 |
| **Total** | **32/33** | **32/33** |

The one coding failure was the same case for both engines: `code-line-edit` compiled but aborted at run time (exit -6). Paired outcomes were **33 ties, 0 strateu wins, 0 PolyStrata wins**, so the baseline passes the strict gate.

Caveats: 33 cases give coarse resolution; this does not establish general quality. The 32K strateu runs took about 6–7 minutes each against about 2 minutes for PolyStrata, but accuracy was equal. The earlier 25% wording is superseded and must not be used in future reports.

MMQ candidate result (same suite, `STRATA_KOLIBRI_PF_MMQ=1`, actual-chunk gfx1101 table):

| Category | strateu MMQ | PolyStrata |
|---|---:|---:|
| Arithmetic | 16/16 | 16/16 |
| Factual | 8/8 | 8/8 |
| Coding | 3/4 | 3/4 |
| Needle, 8K/32K | 5/5 | 5/5 |
| **Total** | **32/33** | **32/33** |

The same `code-line-edit` case failed for both engines. Paired outcomes were **33 ties**, so the MMQ arm passes the strict gate on this suite. Its 32K needle runs took about 5 minutes against about 7 minutes for the default pool, but that is a single-case timing, not a benchmark. The MMQ arm remains opt-in; the 33-case suite is a campaign screen, not a general task-quality proof.

### Task 3 profiling (partial)

The isolated `kolibri_transfer_probe` was extended to include the 2.21 MB expert-blob size and a 128 MiB staging copy. On this RX 7800 XT, with every byte verified:

| Copy | Size | H2D throughput |
|---|---:|---:|
| pinned | 2.21 MB | 11.76 GB/s |
| pinned | 128 MiB | 13.37 GB/s |
| pageable | 2.21 MB | 10.65 GB/s |
| pageable | 128 MiB | 13.34 GB/s |

This host's copy ceiling is about 13 GB/s, not the T4-era 5.7–6.1 GB/s assumption. A layer-shaped 128 MiB copy takes about 10 ms, while the experimental 8K MMQ prefill took about 49 s and the same-table pool about 73 s. Transfer alone therefore cannot account for the remaining prefill gap; the missing attribution is in dense/shared/routed kernel time and synchronization.

`rocprofv3 --kernel-trace` produced no trace files for this engine (only tool-initialization output), and the existing `--counters` path reports pool-branch counters, not the MMQ leg: an MMQ 8K run printed `MMQ active` while its pool/expert phase counters were zero. No per-phase MMQ attribution was obtained. No benchmark-driven engine remedy was implemented, because the plan requires implementing only a measured bottleneck. The diagnostic probe change is limited to sizes and allocation cap; no production default or arithmetic changed. Transfer edge-case tests and the remaining profiling steps are still open.

### Task 4: existing GPU decode paths, the partition helper and the ported mixed-path ideas

Measured at 512 prompt tokens / 128 generated tokens. Every GPU-slot/grouped path disables the current decode graph path:

| Arm | Prefill tok/s | Steady decode tok/s | Note |
|---|---:|---:|---|
| Default CPU pool | 84.7 | 23.84 | graph replay active |
| `--grouped` | 84.0 | 13.21 | decode acceleration off |
| `--expert-slots auto --expert-slots-hot` before the port | 115.2 | 16.05 | 101 slots/layer, 5,050 total, 11.67 GiB |
| Slots + CPU/GPU overlap + batched selected MMVQ | 115.3 | 23.86 | bitwise to the prior slot path; graph still off |
| Slots + overlap + per-layer expert graph + device ids | 114.8 | 24.19 | bitwise; expert kernels only, whole-layer graph still off |
| Slots + graph + one reused pick/activation handoff | 113.4–113.9 | 25.26 | two runs, 25.09–25.10 engine; bitwise after fix |
| Slots + resident-only direct-row GPU submission | 78.9–100.5 | 25.04–25.09 | bitwise after fix; rejected and removed |
| Slots + graph + event-only pick/result waits | 87.2–113.8 | 25.00–25.54 | bitwise; no consistent gain over 25.26 |
| Slots + coalesced attention | 85.3–93.1 | 27.59–28.36 | +12% short; 8K 18.84–19.15; strict gate 32/33 tie |
| Slots + compact hits-only | 110.5 | 22.41 | rejected: scatter/memset cost exceeded the saved picks |

Two PolyStrata ideas were ported and measured:

1. **CPU/GPU overlap.** The slot path copies the activation and original picks to the host before the resident launches and drains the CPU pool while those launches run. This is opt-in `STRATA_KOLIBRI_SLOTS_OVERLAP=1`.
2. **Batched selected MMVQ.** Strateu already had a bit-identical `native_mmvq_selected` kernel for up to eight picks, gated to the no-pin path. It now serves the slot table too, replacing the per-pick launch loop with one selected launch per matrix. The selected API has an existing bitwise-vs-per-selection test.

Full-logit checks passed: the overlap arm is bit-identical to the prior slot arm, the selected arm is bit-identical to the prior slot arm, and the default path is bit-identical to the pre-change default. The hits-only arm was removed after it measured slower. The slot hit rate was 27,049/38,400 (70.4%). Neither port beats the CPU pool on decode; the slot path still loses graph replay, which the engine reports as `decode acceleration off`.

The host partition layer is implemented in `include/strata/kernels/kolibri_expert_partition.hpp` with `tests/kolibri/expert_partition_test.cpp`. It preserves original selection indices, rejects invalid IDs, handles duplicates and empty/all-CPU/all-GPU splits, and passes its new CTest target. No engine execution path uses it yet.

#### Initial graph hypothesis (superseded by the A/B below)

Shared Q4_K/Q6_K trait code prompted an investigation of differences in execution. The following source observations were not proof of what caused the gap:

- PolyStrata records layer work as CUDA graphs: `Engine::record()` and `record_step()` in `engine/src/poly/engine.cpp` (`record()` at ≈6790, `graphs_.push_back` at ≈6816, pass recordings at ≈7175, `step_replay()` at ≈6825). `Engine` keeps `graphs_`, `passes_` and `step_passes_` (`engine/src/poly/engine.hpp` ≈956). A decode pass is replayed with one graph launch instead of re-enqueuing the per-layer sequence.
- PolyStrata has two slot kernels: `native_mmvq_slots` with host-written pointers, and `native_mmvq_ids` with a **device table and device ids**. The header states the latter's purpose directly: "with the matrices the card picked, so that the launch needs nothing of the host (a decode step's routed experts when every one of them is in VRAM)" (`include/strata/kernels/native_mmvq.hpp` ≈172–190). That is the graph-replayable form.
- Strateu has neither `native_mmvq_ids` nor a graph-recorded slot path. Its slot decode is explicitly refused by the graph arm: `dec_why = "--expert-slots must be zero"` (`src/kolibri/kolibri_engine.cu` ≈6974), and the slot path launches gate/up/down directly each token.
- The ported `native_mmvq_slots` wide kernel does not help Kolibri's shapes: for Q4_K gate/up, `n_in=2560`, `F::DIV=256`, `F::T=16`, so `n_in/F::DIV*F::T = 160 > WARP`; the wide warp kernel is only taken when that value is at most 32. The standard slots kernel is equivalent to the selected kernel already used, which matches the measured absence of a decode gain.

The remaining implementation is therefore concrete: port `MmvqIds`/`native_mmvq_ids` and record the mixed layer's GPU launches as a replayable graph, with the CPU misses still running between replays. That is the difference to close, not another CPU/pool micro-optimization.

#### Ported device-id kernel and slot graph (result)

`MmvqIds` and `native_mmvq_ids` are now ported for Q4_K/Q6_K. The slot path copies the stable host slot list into a device id buffer and launches a per-layer graph containing the id copy, gate, up, SwiGLU and down kernels. The graph is bitwise to the eager slot path (`STRATA_KOLIBRI_SLOTS_GRAPH=1` vs `0` full logits identical), and the default path remains bitwise to pre-change.

It did **not** close the gap: decode moved only from 23.86 to **24.19 tok/s** in two single runs on different builds. That is not a clean graph A/B. Strateu's slot branch still runs dense/attention work eagerly and `--expert-slots` disqualifies the existing `DEC_TOKEN_GRAPH` path.

#### Reused pick/activation handoff (26 November 2026)

Tracing exposed a concrete duplicate: the slot path copied the router picks at the layer boundary, then the overlap arm copied the same picks and the activation again with a second stream synchronization. The activation is now copied in the same wait as the picks, the original expert ids are preserved separately, and the CPU misses reuse them. This removes one device-to-host copy and one stream-wide synchronization per layer.

The first attempt was **not bitwise** and was rejected: the early pick buffer was later overwritten with slot indices, so the CPU leg received slot ids instead of expert ids. Full-logit comparison caught it. After keeping the original ids in a separate vector, the arm is bitwise to the prior slot path, and the default path remains bitwise to pre-change.

Two runs with the corrected arm: steady decode **25.26 tok/s** both times (engine-reported 25.090 and 25.100), prefill 113.4–113.9 tok/s. That is +1.07 tok/s over the 24.19 single run, but it is still far below PolyStrata's 44.7 tok/s. The remaining traces still show roughly two stream-wide synchronizations per layer and more GPU kernel time in strateu, so the next experiment remains the router-ready event handoff and resident-only GPU work, not another copy removal.

The event-only version of the same handoff was then measured: it is bitwise, but two runs gave **25.54 and 25.00 tok/s**, no consistent gain over 25.26. **Host synchronization is therefore not the leading remaining cost.** The trace's dominant difference is GPU kernel time, 20.71 vs 10.90 ms/token. The next target is the expert submission itself: fuse gate/up into one launch and quantize the activation once. More host-sync removal is not supported by these measurements.

#### Attention coalescing A/B (26 November 2026)

The saved traces showed the attention body as the largest single gap: `k_attn` cost **8.63 ms/token** in strateu against **1.25 ms/token** for PolyStrata's split score/softmax/value kernels at 512 context. The sliding-window layers alone were 7.65 ms/token.

The existing `STRATA_KOLIBRI_ATTN_COALESCED=1` switch was measured on the mixed-slot path with the same binary and settings, changing only that switch:

| Workload | Coalescing off | Coalescing on |
|---|---:|---:|
| 512, three alternating pairs | 25.16–25.55 (median 25.51) | 27.59–28.36 (median 28.33) |
| 8K, two pairs | 17.83–18.10 | 18.84–19.15 |

The observed greedy throughput gain was about 11% at 512 and 6% at 8K by arm medians. **This does not isolate the attention speedup.** Across 38,400 expert picks per run, slot hits changed from 27,049 to 29,641 at 512 and from 22,287 to 27,614 at 8K (`runs/attn-coal-*.json`). Coalescing changes the score dot's summation order. On five forced steps the coalesced arm had mean KL 0.0536 against the plain arm (max KL 0.172) and 100% top-1 agreement. This short check does not show equal expert routing or residency in the timed runs.

The fixed task suite scored **strateu 32/33 vs PolyStrata 32/33, 33 ties** (`accuracy-coal-1/summary.json`). That run enabled coalescing but the accuracy runner did not pass slot flags, so it qualifies the non-slot configuration on this suite, not the timed mixed-slot arm. On the operator's explicit instruction, coalescing is now **ON by default** for Kolibri; `STRATA_KOLIBRI_ATTN_COALESCED=0` is the A/B arm. This is not a general quality proof. The best observed mixed-slot median at 512 is **30.07 tok/s**, still below PolyStrata's **44.67–50.07 tok/s**.

### Aligned three-way trace (26 November 2026, revised)

Three traces were taken at 512 prompt tokens on the same binary and the same eight forced token steps: strateu coalescing off, strateu coalescing on, and PolyStrata with graphs off. PolyStrata has no force flag, so its eight greedy ids (`14186,40796,46,36379,45,13482,46,47648`) were recorded first and forced through both strateu arms. The same eight decisions were reproduced. Both strateu runs executed **12,208 kernels** in the traced window, so routing counts matched; this does not prove identical routing, only the same launch count.

Per-token GPU sums, clipped to the seven complete token intervals between logits projections (µs converted to ms). These are diagnostic profiled numbers, not unprofiled throughput:

| Stage | strateu off | strateu coalesced | PolyStrata |
|---|---:|---:|---:|
| Attention body (`k_attn` / score+softmax+value) | 8.63 | 6.10 | 1.31 |
| Attention prep / rope / KV mirror | 0.62 | 0.62 | 0.46 |
| Expert matvecs and combine | 6.55 | 6.54 | 6.82 |
| Norms | 2.64 | 2.64 | 1.39 |
| Input quantization | 1.08 | 1.06 | 0.57 |
| Copy/fill kernels | 0.55 | 0.55 | 0.002 |
| Route/pick | 0.33 | 0.32 | n/a (in other) |
| Kernel union per token | 20.84 | 18.26 | 12.23 |

The conclusion is specific: **expert compute is already level**, while attention plus prep is **6.72 ms against 1.77 ms**. PolyStrata's attention is split into `attn_score_reg_kernel` (0.60 ms), `attn_value_t_kernel` (0.47 ms), `attn_softmax_kernel` (0.24 ms) and `head_norm_rope_kernel` (0.46 ms). Its score kernel groups four queries per block so one K load serves four dots; its value kernel spreads value dimensions and queries over many blocks. Strateu still runs one 48-block `k_attn` launch per layer (50 launches/token), with the score loop and a per-dimension value chain in the same block.

Host-side counts also differ in the profiled window: strateu issued 50 H2D copies and 100 event synchronizations per token; PolyStrata issued about 20 H2D copies, four stream synchronizations and about 70 event synchronizations. Those are profiler-window counts and include tracing overhead.

### Grouped score port (implemented, 26 November 2026)

`STRATA_KOLIBRI_ATTN_GROUPED` (default on) adds `k_attn_scores_grouped` and `k_attn_from_scores`. The first runs one 256-thread block per (KV head, 64-row tile); each block loads a K row once and evaluates all **12 query heads** of its KV group with the same four-halves-per-lane expression and shuffle tree as the coalesced path. The second runs the existing softmax/value body from that buffer. The single-kernel `k_attn` remains the fallback, and the path is restricted to eager decode, `D=128`, `H/HKV <= 16`, single-pass context and coalescing on.

**Correctness.** On nine forced full-logit steps at 512 through the slot path, grouped versus coalesced had `max |a-b| = 0.0`, mean KL 0.0 and identical greedy ids (`final-logit.json`). A second gate at an 8192-token context, three forced steps, also measured `max |a-b| = 0.0` and identical ids (`final8k-logit.json`). This is a scheduling change, not a numerical one, and it passes the bitwise requirement at both contexts.

**Speed** (same binary, coalescing fixed, alternating pairs):

| Workload | Grouped off | Grouped on |
|---|---:|---:|
| 512, four pairs | 27.83–28.66 (median 28.27) | 29.87–30.07 (median 29.92) |
| 8K, two pairs | 19.18–19.20 | 23.16–23.16 |

The 512 gain is about 6%; the 8K gain is about 21%.

**Trace.** In the 512 profiled window, grouped attention costs **1.01 ms** for the grouped score plus **3.14 ms** for softmax/value and **0.28 ms** for prep: **4.43 ms**, against 6.56 ms before. PolyStrata's split attention is 1.77 ms, of which score is 0.60, softmax 0.24 and value 0.47. The score port therefore removed about 2.1 ms/token; the remaining attention gap is concentrated in the **softmax/value body** (3.14 ms against about 0.71 ms).

### What the waits actually measure

The slot arm does disable the accelerated decode pipeline, but that is not where the time goes. A timing event from pick completion to the first expert submission measures **2.08 ms/token**, while the pick-copy-and-wait timer is **12.6 ms/token**. The difference is GPU pre-expert work that the host is waiting for, not host idle after the router.

| Per token | Measured |
|---|---:|
| Pick-copy and event wait (includes GPU pre-expert work) | 12.6 ms |
| Pick complete → expert submission | **2.08 ms** |
| Slot-result wait | 2.1 ms |
| CPU pool drain | 5.7 ms |
| Kernel union | ~16 ms |

So the post-router host handoff is worth at most about **2 ms**, not 12 ms. The earlier claim that joining the handoff would recover ~12 ms was wrong: it compared a strateu timer that spans GPU work with a narrower PolyStrata timer.

The dominant measured gap is instead the **GPU pre-expert chain**: attention, norms, quantization and the shared expert before the router. The 512 trace measured attention 4.43 ms (PolyStrata 1.77), norms 2.64 (1.39), quantization 0.97 (0.57) and shared-expert work about 0.8. That is roughly **8 ms against 4 ms**, and it sits directly inside the 12.6 ms pick wait.

The CPU pool is the next largest term at 5.7 ms, against PolyStrata's 4.2 ms CPU experts, followed by the 2.1 ms slot-result wait. The GPU clock is 2.74 GHz, CPU load is about 124% of one core, and PCIe is not saturated.

### Per-layer event probe and trace reassessment

A `--counters` probe recorded four GPU intervals per layer on the default slot path: pre-expert, dispatch, expert and post. At 512 with 32 decode tokens:

| Interval | ms/token |
|---|---:|
| Pre-expert (attention, norms, quantization, router) | **16.92** |
| Dispatch (payload ready → expert submission) | 3.32 |
| Expert (slot graph + CPU pool wait) | 9.63 |
| Post (merge, residual, shared work) | 5.16 |
| Sum | 35.03 |

Subtracting kernel durations from a different run does not establish 8 ms of recoverable launch overhead. The probe synchronizes after each layer. Its expert-end marker is submitted after the CPU pool and slot-result wait, so the expert interval is not GPU-only.

Reanalysis of `split-value-ab-512/trace-0` covers first attention RMS start to router completion for 350 layers across seven tokens. Mean per token: **21.75 ms elapsed, 10.07 ms of kernel activity, 11.68 ms between kernels**. Correlation with HIP calls shows that only **0.99 ms** of those gaps elapsed before the next launch call started; the rest overlaps or follows the call. This does not distinguish runtime costs from stream dependencies. Transitions between Q4 matvecs and activation quantization cover **4.08 ms/token** of the profiled gaps; this includes more than QKV and is not a projected saving.

#### Split-value arm

`STRATA_KOLIBRI_ATTN_SPLIT_VALUE=1` is opt-in and not a default candidate. It was byte-identical on nine forced steps, but two alternating 512 pairs measured **29.07 / 28.42 tok/s fused** against **26.32 / 28.35 split**. Split softmax took 0.19 ms and split value 3.69 ms; kernel union rose from 15.86 to 16.78 ms. Softmax is not the cost; value accumulation is, and this tiling did not improve it. Trace and gate: `split-value-ab-512/`, `split_value_gate.sh`.

### Defaults

On the operator's explicit instruction the measured gains are now on by default for Kolibri: `STRATA_KOLIBRI_ATTN_COALESCED`, `STRATA_KOLIBRI_ATTN_GROUPED`, `STRATA_KOLIBRI_SLOTS_OVERLAP` and `STRATA_KOLIBRI_SLOTS_GRAPH`. The operator also overruled the bitwise-only condition for adaptive expert feeding and two-subchunk prefill: **`STRATA_KOLIBRI_PF_HOT_FEED` and `STRATA_KOLIBRI_PF_LAYER_PAIR` are now default-on** when slots and prefill are active, with `STRATA_KOLIBRI_PF_HOT_FEED=0` restoring post-prompt-only learning. This changes expert placement and therefore arithmetic; its qualification is the paired task result below, not bitwise logits. Each can be disabled with `=0`. Coalescing is numerical and passed the 33-case gate; grouped score and the slot arms are bitwise. MMQ stays opt-in because its logits change and it has not had the full qualification. A default run with no extra environment now measures **30.06 tok/s** at 512 with `--expert-slots auto --expert-slots-hot`.

### QKV activation reuse: bitwise, no gain

A trial reused one Q8_1 quantization for the three Q/K/V matvecs (two fewer launches per layer, 100 fewer per token). Trace verification counted **4610 → 3710** quantization launches, and nine forced steps were byte-identical. Two same-binary pairs at 512 with 100 slots/layer and no mid-decode swaps measured **29.14 / 29.26 tok/s off** against **29.72 / 29.32 on**. The change was reverted. The two deltas were approximately +2.0% and +0.2%; this does not establish a repeatable gain of useful size, nor does it rule out other launch costs.

### Architecture conclusion

Seven targeted changes now have measured outcomes: slot/CPU overlap (kept), per-layer expert graph (kept), expert-only graph (small), resident-only submission (slower), split value (slower), event-wait spin (no gain) and QKV quantization reuse (no gain). The remaining gap is not one kernel or one launch. At 512 the measured budget is roughly: value attention 2.7 ms, norms 1.25, quantization 0.4, CPU pool 1.5–5.7 depending on overlap, post-router host work ~2, and launch/dependency gaps. PolyStrata spreads the same work across a mixed layer with compact device-side expert submission, one activation quantization, and CPU misses summed into one weighted result.

### Combined gate/up: bitwise, no gain

The combined slot launch put both contiguous weight regions behind one Q8_1 input and one selected matvec, with a combined SwiGLU reader. It was confirmed dispatched, and nine forced steps were byte-identical. Two same-binary pairs at 512 with 100 slots/layer and no swaps measured **29.20 / 29.27 tok/s separate** against **29.23 / 29.17 combined**. The code was reverted.

### Where this leaves the campaign

Seven targeted changes now have measured outcomes: slot/CPU overlap and per-layer expert graph (kept), expert-only graph (small), resident-only submission (slower), split value (slower), event wait spin (no gain), QKV quantization reuse (no gain) and combined gate/up (no gain). None moved decode beyond ~30 tok/s. The remaining gap is distributed across value attention (~2.7 ms), norms (~1.25), quantization (~0.4), CPU pool (~1.5–5.7), post-router handoff (~2) and launch/dependency gaps. No single change has a credible path to PolyStrata's ~45–50 tok/s.

### Decision

Pause short-context decode experiments at **~30 tok/s on the tested configurations**, not an established engine ceiling. Combined gate/up lost less than 0.2% in both pairs, with identical hit counts. That rejects this variant as a speed win, not the mixed-layer design. Defer the rewrite: no matched trace shows enough exposed CPU-result and merge time to justify it yet. Weighted CPU aggregation would also change reduction order.

**Resume Task 3: attribute the 8K prefill gap.** The earlier same-table alternating pairs measured ~167 tok/s for MMQ against 106–120 for pool; PolyStrata's separate baseline was ~232 tok/s. At 8,191 prompt tokens that's roughly 49 vs 35 seconds, an orientation figure to refresh rather than a same-day comparison. Capture fresh unprofiled prefill controls for both strateu arms and PolyStrata on the same card and input. Trace separately: host gather/pack, transfer submission and GPU copies, routed GEMMs, dense/shared work, attention, scatter and merge. Count actual bytes and measure overlap on the timeline; the old MMQ counter run reported zero phase timings and does not attribute this gap. Test double-buffered readahead only if staging is exposed on the critical path. Otherwise target the largest measured stage. MMQ remains opt-in; unchanged arithmetic still requires finite bit-identical forced-history logits.

#### Fresh 8K prefill evidence: expert staging dominates MMQ

One fresh unprofiled cold request per arm on the RX 7800 XT used the same 8,191 prompt IDs, Q4_K_M, eight threads, 512-token prompt chunks, 12,288 context and five output tokens. Both strateu arms used the same gfx1101 table; only MMQ differed. PolyStrata used FP16 KV with graphs and speculation off. Prompt time (not model load): **77.04 s pool (106.33 tok/s), 49.16 s MMQ (166.61 tok/s), 35.28 s PolyStrata (232.15 tok/s)**. This confirms the earlier scale, not run-to-run variance. Cold-request manifests: `runs/proof-8k-five-*.json`.

Separate ROCm traces reproduced the ordering (100.37 / 49.79 / 38.47 s). In the MMQ trace, the first-to-last `copy16_group_kernel` window spans 49.55 s. The 12,221 gather dispatches occupy **36.82 s** of that window, versus **10.27 s** in all other kernel activity. Gather overlap with other kernels or recorded copy activity is under **0.01 ms**. HIP stream-sync intervals overlap the gather by **34.57 s**; do not add those waits to GPU time. This isn't an idle GPU: it is executing weight transfers from the pinned host expert table on the same stream as MMQ. The memory-copy CSV does not capture this traffic because it is issued by a kernel.

The gather grids contain 96,610 Q4_K-down and 93,111 Q6_K-down expert instances. Multiplying by the source payloads (2,211,840 and 2,549,760 bytes per expert, respectively: two Q4_K gate/up matrices and one Q4_K or Q6_K down) estimates about **451 GB** of useful expert reads at **~12.3 GB/s** during gather; these are logical payload bytes, not hardware bus counters. Raw traces and request records: `proof-prefill-traces/{pool,mmq,poly}/`; reproduction: `trace_prefill_proof.py`.

**Transport A/B (same table, same groups):** replacing the GPU gather with pinned-host DMA into the identical staging layout, two copies per expert, was byte-identical on two forced 512 steps. At 8K, two alternating pairs measured **169.43 / 169.43 tok/s with DMA** against **166.91 / 166.60 with the gather**; first-token time fell from 49.16–49.25 s to 48.43 s. The DMA arm remains opt-in (`STRATA_KOLIBRI_MMQ_DMA=1`); no default changed. Transport alone recovers only about **1.5%**.

**Double-buffered staging:** the DMA arm stages the next expert group on a copy stream while the current group runs, with per-buffer ready/consumed events. Two alternating 8K pairs measured **176.55 / 176.49 tok/s pipelined** against **168.80 / 170.34 tok/s DMA-only**; first-token time fell from 48.17–48.61 s to 46.48–46.49 s. Full logits were byte-identical at 512 and 8K. DMA and pipeline are now default-on for the opt-in MMQ path (`=0` disables either); MMQ itself remains numerically unqualified. Larger prompt chunks were flat: 176.1 at 1024 and 176.9 at 2048 against 176.5 at 512, because the chunk is capped at 512 by the 513-row sliding ring.

### Root cause confirmed: prefill ignored the resident expert cache

PolyStrata's prompt path sorts each layer's experts with the **VRAM-resident ones first** (`moe_rows`: "the experts of the VRAM cache first; the other experts pass through the staging buffer"). Strateu's prefill MMQ path instead read every selected expert from the pinned host table, even when the same expert was resident.

Wiring resident slots into MMQ staging (`STRATA_KOLIBRI_PF_SLOTSRC`, default on when `--expert-slots` is used) produced the largest measured gain of the campaign. Two alternating 8K pairs, same slots, same MMQ table, slot moves disabled:

| 8K prompt | Table source | Resident source |
|---|---:|---:|
| Pair 0 | 175.04 tok/s | **215.80** |
| Pair 1, reverse | 176.43 | **216.69** |
| First token | 46.87 / 46.50 s | **38.03 / 37.87 s** |

The two sources are byte-identical under the same slot decode (finite full logits, `max |a-b| = 0.0` on forced 512 steps). The earlier slot/no-slot comparison was not bitwise because the slot path itself changes expert arithmetic between GPU-resident and CPU misses; that is not a defect in this change.

The gain is about **23%** and removes ~8.5 s from the 8K prompt. The remaining gap to PolyStrata is ~7% (216.7 vs 232.2 tok/s; 37.9 vs 35.3 s). Slots cover only 100 of 384 experts per layer, and they are seeded by id rather than by learned prefill frequency; a saved hot profile is the next measured lever.

#### Follow-up: learned residency and staging clears

The existing hot-profile loader was tested with a fixed profile trained on `tools/kolibri/reuse_ids3k.txt`, not on either timed 8K prompt. Each run starts cold, copies the same saved profile, and disables slot moves. Explicit D2D copy kinds now describe resident sources and H2D kinds describe misses. On this ROCm build D2D appears as `__amd_rocclr_copyBuffer` kernels, not in the memory-copy CSV. Across the typed 8K traces, resident staging events rose from **99,760 to 123,256 of 379,442** with the trained profile (two copies per expert); H2D fell from **279,682 to 256,186** and its summed duration from **26.08 to 23.86 s**. Source-on/off with the same slot state produced finite byte-identical full logits for three forced steps at 8K. A learned profile is operator-supplied, not an automatic default: changing the resident set also changes CPU/GPU expert placement in decode.

For pipelined DMA, the two full staging clears per group are redundant: DMA overwrites both live ranges. The 4 KiB zero tail after each live range is still written. In the learned 8K trace the fill count dropped **48,884 → 24,442**, and summed fill time **0.78 → 0.054 s**. At fixed residency the tail-only optimization passed byte comparisons on three forced steps each on two 8K prompts and at 32K with 64 slots. Enabled by default in the pipelined MMQ path on Linux gfx1101 only; `STRATA_KOLIBRI_MMQ_TAIL_ONLY=0` restores full clears. MMQ remains opt-in. CUDA not runtime-qualified.

| Cold prompt, RX 7800 XT | strateu prompt tok/s | PolyStrata prompt tok/s |
|---|---:|---:|
| 8K, ID seed, full clear (two runs) | 214.47 / 216.04 | — |
| 8K, learned seed, full clear (alternating tail-clear controls) | 227.18 / 228.91 | — |
| 8K, learned seed, tail clear (alternating pairs) | 234.60 / 234.86 | — |
| 8K, learned seed, current defaults; 128 generated tokens | **234.50** | **231.77** |
| Second 8K prompt, learned seed, tail clear | **234.58** | **231.81** |
| 32K, learned seed, 64 slots | 186.60 | 220.47 |
| 32K, auto 94 slots, ID / learned seed | 190.91 / **200.78** | 220.47 |

The 8K prompt stage is at parity in these samples, not the whole request: with 128 generated tokens, steady decode was **20.03 vs 46.46 tok/s**, and process/request wall time **52.35 vs 43.51 s**. At 32K with auto sizing, learned residency still leaves a **14.6 s prompt-time gap**. A separate 32K trace reports **97.80 s** summed host DMA on the staging stream (1,050,380 copies); fill kernels are down to **0.22 s**. The chunk-touch experiment is now complete. Train on the same separate 3K input and rank by number of chunks needing each expert rather than number of picks. At 8K it changed prefill by less than 0.1%; at 32K with 94 slots, two alternating pairs gave **200.89 / 200.93 tok/s** versus **200.44 / 200.88** for the pick-count profile. Do not replace the ranking. At 32K, disabling the pipeline gave **188.79 tok/s** in one run (this also restores full buffer clears). In a separate 32K trace from first to last staged H2D, the **195.02 s** span contained **97.80 s** of H2D and **61.31 s** of compute-stream kernel activity with **6.69 s** of overlap. The remaining **42.60 s** contains neither of those selected activity classes; other transfers, staging kernels, CPU work and profiler overhead are not excluded. PolyStrata's separate 32K trace uses much more BLAS kernel time (~115 s vs ~42 s summed) and far less *recorded* non-startup H2D (~5 s vs ~98 s); these are different execution paths, and neither profiler's copy table accounts for kernel-issued host reads. Next compare actual host-traffic paths and measure exposure at layer boundaries; do not interpret the copy-table difference as a bandwidth ratio. The exact mixed configuration has its own paired accuracy run, separate from the earlier non-slot screen. An explicit 100-slot 32K run OOMed before inference; use auto fitting for timing and fixed 64 slots for parity checks.

The exact mixed configuration passed the fixed 33-case task screen: **32/33 strateu vs 31/33 PolyStrata, 32 ties and one strateu win** (`hot-audit/accuracy/summary.json`). This is a task screen, not bitwise parity with PolyStrata or a general quality guarantee. Additional source-only 32K parity at auto slot count and tail-only parity at group size 7 both passed three full-logit byte comparisons. Focused validation: 77 Python tests and 2 CTests passed.

#### PolyStrata ablation: layer-wise prefill and staging reuse

With graphs, speculation and CPU prompt expert share off in both arms, disabling `--stage-ahead` on the same PolyStrata binary cut 8K throughput from **231.67 / 231.67 to 116.41 / 116.16 tok/s** in alternating pairs, and 32K from **220.56 to 107.69 / 107.83 tok/s**. At 32K, disabling CPU share alone had no material effect (~220.5 tok/s either way). `Engine::read` couples the stage-ahead policy to layer-wise prompt scheduling; the option is not an isolated switch for DMA overlap. In the 32K diagnostic traces, default vs no-ahead retained the same BLAS and dequant dispatch counts, while recorded H2D rose from **5.04 to 102.78 s** summed. This is evidence for the combined scheduling/staging design, not a physical bus-byte measurement or proof of the contribution of each subfeature.

To size the port, replayed the observed 32K routed expert sets offline at 94 resident slots/layer. The model counts **524,953** staged misses if every 512-token call uploads independently, **303,072** if adjacent calls on the same layer can share each staged weight (**42.3% fewer uploads**), and **168,565** for packs of four. These are upload-count estimates, not throughput predictions. A full two-call union reaches 255 misses for one layer (~650 MB at the largest blob size). Even a 64-blob buffer could avoid at most **98,880 uploads (18.8%)** with perfect selection, before accounting for VRAM it takes away from permanent slots. Size the bounded working set explicitly. Next: prototype **two adjacent calls per layer, preserving each call's order and MMQ grouping**, with reuse of overlapping staged experts and KV wrap checks; test 32K against the current path with a full-logit gate before timing. Do not enlarge the 513-row sliding KV ring or assume that grouping the arithmetic is bitwise. Decode still needs separate work.

Reproduction and artifacts: `bench/kolibri-7800xt-20261125/run_hot_audit.sh`, `hot_audit_logits.sh`, `trace_hot_audit.py`, `estimate_layer_reuse.py`, `runs/hot-audit-*.json`, `hot-audit/`. All throughput results are unprofiled; traces are diagnostic.

#### Prefill reassessment after default pairing

The latest 8K alternating runs (`runs/cmp8k-*.json`) show **249.82–249.98 tok/s** with explicitly enabled MMQ, tuned shared GEMM and learned slots, vs **231.28–231.50** for PolyStrata. This is not a pool-default result. The 32K comparisons remain historical across separate runs; refresh that baseline before assigning the remaining gap.

Two review findings: (1) `pf_pipe_on()` now inherits the default-on pair switch even without MMQ; this allocates a second activation set and trips the `PF_PARTIAL` incompatibility even on a one-chunk prompt. Scope automatic pairing to its qualified MMQ configuration; preserve explicit opt-in and add a regression for the pool/partial path. (2) The equal-reserve CLI pair log reports **47,801 reuses and 113.62 GB of logical host payload avoided per 32K prompt**; 3.65 GB was one pair of chunks, not the request total. This is gross reuse, not net PCIe savings after losing three permanent slots and accounting for promotions.

Next performance test after the scope fix: alternate the existing **32- vs 64-blob pair cache** at 32K on one binary, with the same learned seed, VRAM reserve and 1,024-position refresh policy. Measure actual fitted slots, host staging and promotion bytes, D2D retention copies, and unprofiled prompt wall time. Check finite bit-identical logits at fixed residency before comparing auto-fit arms. Defer larger attention tiles and more subchunks. PolyStrata's `Engine::layer_pack` keeps per-call layer heads but runs the MoE leg across packed rows; that is the next larger batching experiment if cache sizing runs out of gains, not a reason to widen the sliding attention tile.

#### Equal-VRAM and served two-subchunk A/B (27 November)

Auto-fit provides the equal-VRAM comparison: `init_scratch` allocates the second activation set and pair cache before `alloc_slots`, so the pair arm receives fewer permanent slots. Both arms used copies of the same learned seed, 32K context, adaptive prefill feed, matched 1,024-position refresh cadence, MMQ, and the same gfx1101 table.

| 32K prompt, CLI | Control | Pair plus 32-blob cache |
|---|---:|---:|
| Permanent slots/layer | 94 | 91 |
| Free VRAM after fit | 672 MiB | 768 MiB |
| Run 1 `PFchunk` wall | 157.48 s | **151.37 s** |
| Run 2, reverse order | 157.48 s | **151.59 s** |
| Gross host payload avoided, summed across 32 chunk pairs | — | 113.62 GB |

The pair schedule was then enabled in `serve` with the same paired activation sets. A persistent server ran the 32K prompt, a 3K topic change and an extension, with auto-fit slots and the same refresh cadence:

| One served process, 32K | Control | Pair |
|---|---:|---:|
| Long prompt, pair 1 | 157.46 s | **151.25 s** |
| Long prompt, reverse | 157.58 s | **151.33 s** |
| Topic, 3K | 8.99 / 9.21 s | **8.42 / 8.42 s** |
| Extension, 3.59K | 9.82 s | **9.25 s** |

The served pair arm is **3.9–4.0%** faster on the long prompt. The exact auto-fit pair configuration passed the paired task gate: **strateu 32/33 vs PolyStrata 32/33, 33 ties**, `passes: true` (`hot-audit/accuracy-pair/summary.json`). This is a fixed-screen qualification, not a general quality guarantee. The pair path changes expert placement and is not bitwise against the auto-fit control; it was bitwise against the fixed-64-slot schedule/cache arm. On the operator's instruction it is now **default-on** (`STRATA_KOLIBRI_PF_LAYER_PAIR=0` disables), with the pair cache defaulting to 192 blobs (`STRATA_KOLIBRI_MMQ_PAIR_CACHE=0` disables). Automatic pairing is scoped to an explicit `STRATA_KOLIBRI_PF_MMQ=1`, so pool and partial prefill keep their old allocation. Serving is supported. The cache still keeps first eligible misses in traversal order.

#### Pair-cache sizing: 32 to 384 entries (27 November)

Same seed, 36,864-token context, auto-fit slots, 1,024-position refresh, MMQ and adaptive feed. The binary was rebuilt to raise the clamp from 64 to 384 before the larger arms. Some points were repeated in reverse order; single measurements are shown as such:

| Cache entries | Fitted slots/layer | Free after fit | 32K `PFchunk` | 8K `PFchunk` |
|---:|---:|---:|---:|---:|
| 32 | 91 | 94 MiB | 150.99 / 151.05 s | 32.69 s |
| 64 | 91 | 16 MiB | 144.07 / 144.12 s | 30.92 s |
| 96 | 90 | 52 MiB | 138.04 / 138.03 s | — |
| 128 | 89 | 88 MiB | 133.11 / 133.03 s | 28.00 s |
| 192 | 88 | 45 MiB | **128.62 s** | **26.78 s** |
| 256 | 87 | 3 MiB | 128.56 / 128.63 s | 26.77 s |
| 384 | 84 | 32 MiB | 129.43 s | — |

The curve flattens between 192 and 256; 384 regresses as permanent slots fall to 84. **192 is the default** because it matches 256 within noise and leaves 45 MiB rather than 3 MiB above the 700 MiB runtime reserve. The 32K CLI logs report **113.62 / 220.75 / 482.13 / 491.15 / 500.14 GB** of gross logical host payload avoided at 32 / 64 / 192 / 256 / 384 entries. These sum per-pair hits, not measured bus traffic. Permanent placement varies across some sizes, so the extra hits at larger sizes are not a controlled estimate of cache-selection headroom.

At fixed 64 slots, 32 vs 192 entries produced finite, **byte-identical full logits** on three forced steps (`hot-audit/logits-cache32-192-64/compare.json`). The auto-fit timing arms differ in placement, so that timing comparison is not bitwise. The exact 192-entry auto-fit configuration passed the paired task gate **32/33 vs 32/33, 33 ties** (`hot-audit/accuracy-pair192/summary.json`).

Served 32K with the default 192-entry cache and 88 slots took **128.88 s** for the long prompt, **7.24 s** for the 3K topic and **8.71 s** for the 3.59K extension. An earlier serving run with pairing and cache disabled by the runner took 157.25 s, 8.97 s and 9.80 s.

#### Staging and packing leads measured (27 November)

These tests used a fixed 88-slot map, the learned seed at 192 cache entries, and the same MMQ/attention settings, so routing and placement stayed fixed. They ask where the remaining prefill time goes; they are not new default proposals.

Phase accounting at 32K (`--counters` with `STRATA_KOLIBRI_ATTN_PHASES=1`, one run) reports per layer: dense **2.7 ms**, attention **10.5 ms**, the expert host/setup mark **4.6 ms**, and the post-expert segment **22.8 ms** (which contains the synchronous MMQ product/staging leg), plus shared expert **0.6 ms**. The expert leg is still the largest term, but the labels do not split product from copy.

| Lead | Measurement | Result |
|---|---|---|
| Skip cache writes never read by the second subchunk | 263,290 writes, 225,126 hits, 38,164 dead (14.5%); exact trace-derived mask, same placement | 131.03 → **130.36 s**, a 0.67 s (0.5%) gain; generated id unchanged (3711) |
| Remove cache-hit D2D restaging | diagnostic run with hit copies omitted (output invalid by construction) | 130.96 → **126.64 s**, but recorded hits changed from 225,126 to 211,237. Invalid routing makes the 4.32 s delta neither a controlled copy measurement nor an upper bound. |
| Pack MoE rows across both subchunks | 376,921 + 381,258 expert touches; union 430,351; overlap 327,828 (**86.0%** of the second subchunk); 16-expert groups **48,866 → 27,646 (−43.4%)** | sized, not implemented; group 1 / 8 / 16 at 32K took 155.2 / 131.1 / 131.0 s, so launch count is not material at 8+ |
| Reduce the 8-row MMQ padding minimum | 8K, min rows 8 / 4 / 2 / 1 | 27.342 / 27.341 / 27.340 / 27.338 s; no gain |
| Re-screen DMA and pipelining with the 192 cache | 8K, defaults vs DMA off vs pipe off | **27.3 s** vs 38.9 s vs 38.7 s; defaults remain necessary |
| Fused flash attention | 8K, `STRATA_KOLIBRI_ATTN_FLASH=1` vs default | 32.0 s vs **27.3 s**; slower |

The HIP build lacks a Q4_K pointer-table MMQ product. Defer that kernel work pending a valid measurement. Packing still has a reuse case: a replay of the current fixed-slot touch trace with a reconstructed 88-slot seed map projects **313,946 → 310,817 host uploads (~1% fewer)** at 192 entries, but packing could also eliminate temporary cache copies, repeated device staging and repeated expert work. The flat 8-vs-16 group-size test does not measure those benefits. The replay approximates the slot map and does not predict wall time.

**Next A/B: defer CPU fallback input preparation until it is needed.** `layer_post` currently copies `A.h_m` to pinned host memory, waits, and quantizes on the CPU before trying MMQ. The successful MMQ branch quantizes from `A.h_m` on the GPU and does not consume the CPU activation buffer. At 32K the unconditional copy represents roughly **16.8 GB of logical D2H payload and 3,200 host waits** if all layer-chunks enter that branch; this is a source estimate, not a measured saving. Keep the existing preparation for any fallback or capture that consumes it, including partial tails. Test an opt-in deferral at fixed slots: verify copy/wait counts and identical MMQ coverage, finite byte-identical logits, and fallback parity. Score alternating unprofiled 8K and 32K prefill against current strateu. Keep the existing PolyStrata reference and defaults. If the A/B is flat, profile the valid MMQ compute/copy timeline before choosing a larger redesign.

#### MMQ: defer CPU fallback preparation (27 November)

Default on Linux HIP gfx1101 when MMQ prefill succeeds. Set `STRATA_KOLIBRI_MMQ_DEFER_CPU_PREP=0` to opt out; other backends and architectures keep the old default. The MMQ path skips the host activation copy, wait, and CPU quantization if GPU MMQ succeeds. Otherwise it prepares the same inputs before the fallback. MMQ enablement itself is unchanged.

Unprofiled same-binary `PFchunk` wall time on gfx1101, at fixed 88 slots and 192 cache entries, with fresh copies of the learned seed, promotions off, and both orders tested:

| Prompt | Original | Defer | Lower mean prefill time |
|---|---:|---:|---:|
| 8K | 27.360 / 27.603 s | 26.709 / 26.707 s | **2.8%** |
| 32K | 130.994 / 131.489 s | 128.224 / 128.266 s | **2.3%** |

Both timing lengths produced finite byte-identical full logits on three aligned steps; all four dumps matched at each length. A 1,025-ID counter check kept 100 successful MMQ layer-chunks while removing 100 CPU-prep calls and 524,288,000 logical D2H bytes. Disabling K-quant MMQ with `STRATA_MMQ_KQ=0` forced fallback: both arms performed 100 preparations (281,088,000 bytes) and returned finite byte-identical full logits. PolyStrata was not rerun. Runner: `bench/kolibri-7800xt-20261125/mmq_defer_prep.sh`; logs and logits under `hot-audit/defer-*`.

**Auto-fit serving promotion:** four fresh server processes, in `0,1,1,0` order, used the same prompt IDs, seed, 192-entry cache, adaptive feed, and 1,024-position refresh cadence. All fitted 88 slots/layer. The 32K `DONE` prefill times were **128.751 / 129.290 s** with original prep and **126.335 / 126.527 s** with deferral (2.0% lower mean). All generated IDs matched for the long, topic and extension requests; none of these requests demonstrated prefix reuse. Separately, the adaptive 8K auto-fit CLI gate produced finite byte-identical full logits on three aligned steps; GPU MMQ coverage stayed at 800 layer-chunks while CPU prep fell from 800 calls (4.193 GB) to zero. After promotion, a fresh short auto-fit comparison with the variable unset versus `=0` produced finite byte-identical full logits; the counter confirmed zero versus 100 preparations. A final server run with the flag unset took **125.981 s** at 32K and matched the opt-out control's generated IDs on all three requests (`defer-serve-default-final`). This promotion is scoped to the measured Linux gfx1101 path, not a CUDA qualification. Raw data: `defer-serve-*` and `hot-audit/defer-auto-*`, `hot-audit/defer-default-final-*`.

#### Two-subchunk layer-wise prototype (RX 7800 XT)

`STRATA_KOLIBRI_PF_LAYER_PAIR=1` processes two adjacent subchunks at each layer, in chronological order. Attention still sees at most 512 new tokens at a time. `STRATA_KOLIBRI_MMQ_PAIR_CACHE=32` retains up to 32 nonresident expert blobs from the first subchunk for the second. The temporary cache resets per layer, and each subchunk keeps its own routing, MMQ grouping and reduction order. No serving or default change: this is a direct-CLI prototype with a second activation set and an extra staging allocation.

Direct-CLI `PFchunk` wall time (fixed 64 resident slots/layer, no moves, same MMQ table, model load excluded):

| Prompt | Original order | Layer pair |
|---|---:|---:|
| 8K, schedule only, no extra weight cache | 40.22 s | 40.15 s |
| 8K, 32-blob cache | 40.34 s | **38.06 s** |
| 32K, 32-blob cache, first pair | 181.89 s | **173.85 s** |
| 32K, 32-blob cache, reverse order | 182.01 s | **174.11 s** |

Source accounting measured **30.18 GB** of host payload avoided at 8K and **120.11 GB** at 32K, not physical bus counters. All four comparisons produced finite byte-identical full logits on three forced steps each. Gate and raw logs: `bench/kolibri-7800xt-20261125/paired_prefill_gate.sh` and `hot-audit/pair-*`. These results isolate reuse at fixed resident coverage; they do not show a win at equal total VRAM against the 94-slot auto-fit baseline, or parity with PolyStrata. Next compare permanent slots versus temporary cache at equal VRAM before expanding to four subchunks or supporting serving and prefix reuse.

#### Dynamic adaptive cache: measured

The first “dynamic” run was not adaptive during prefill: `hot_cnt` was updated only by `hot_absorb_prompt()` after the prompt, so every `slots_tick("chunk")` saw no new picks and prefill used the initial profile for all chunks. The only observed round was the post-prompt 2,048-expert swap.

Feeding prefill routing into `hot_cnt`/`hot_score` at each layer (`STRATA_KOLIBRI_PF_HOT_FEED=1`, opt-in) makes rounds fire between chunks. It produced 16 rounds at 8K and 64 at 32K, each moving 96 experts (~220 MB).

| 32K / 8K prefill, RX 7800 XT | Static learned slots | Adaptive feed |
|---|---:|---:|
| 8K prompt | 234.5–235.3 tok/s | **237.2** |
| 32K prompt, first run | 200.8 | **208.8 / 157.0 s** |
| 32K prompt, reverse run | — | **209.0** |

The two 32K feed runs repeat at **208.81 / 208.96 tok/s** with 94 slots. The preceding static runs were **200.82 / 200.73**, also with 94 slots, but on a different binary with both swap budgets disabled. The second feed run is a repeat, not a reverse-order A/B. Each feed run logs **13,985 MiB** of chunk promotions taking **~1.14 s**. The closer 8K comparison is **231.05 → 237.19 tok/s** at 98 slots with the same swap settings, also cross-build. These are promising differences, not isolated wins. Dynamic placement still needs its own task gate.

#### Reassessment: what is and is not a win

The 8K prefill sample reaches **234.5–237.2 tok/s**, versus the same-day PolyStrata **231.8–234.6**, only with a manually supplied learned profile, tail-only clears, pipelined staging and 94–107 resident slots. ID-seeded slots measured 221–223. This is prompt-stage evidence, not wall-clock parity: with 128 generated tokens PolyStrata still finishes much sooner because decode is faster.

The two-subchunk prototype at fixed 64 slots improved 8K 40.34→38.06 s and 32K 181.9→173.8 s by reusing 30–120 GB of host payload. It was slower than the separately measured auto-fit 94-slot path (32K 163.2 s), but those runs do not hold VRAM or seed policy constant. They cannot settle the equal-VRAM comparison.

#### Decision

**First isolate the adaptive policy on the same binary, using unpaired serving.** Alternate feed off/on at 32K with the same fresh profile and slot count, identical mid-request and final budgets, and then repeat on a held-out prompt or an identical multi-request sequence per arm. Measure prompt time, decode, promotion bytes/time, staged-miss bytes and realized refresh positions. Require the paired task screen on the exact adaptive configuration before promotion.

Code review found that the feed in `layer_pre` uses a blocking router-ID copy before the existing pinned asynchronous readback (`kolibri_engine.cu:4200–4227`). That copy predates the feed; move the histogram accounting after the existing publication wait as a separate, bitwise-gated change. The opt-in feed also updates lifetime scores before cancellation, while the cancel path only clears the prompt histogram (6944); document whether processed prefixes should train the cache and test that policy with prefix reuse. The current MMQ path drains at `forward_multi` completion before promotion, and promotion drains its copies before the next chunk; this is source-level ordering evidence, not a race test.

Two default-slot issues block broad qualification: `enqueue_slots` ignores `gemv_ids` failures (3418–3421), and `slot_done` is allocated in the CPU-thread branch (5505–5600) although its use is gated only on the slot graph (3484–3487). Add regressions for unsupported dispatch and graph use without CPU threads, then preserve the old fallback or reject unsupported combinations explicitly. Neither was reproduced in the scored eight-thread Q4_K_M runs.

#### Slot fixes, persistent serving, and adaptive qualification

The no-CPU slot-graph regression initially failed with `invalid resource handle`. Moving the completion event into slot scratch exposed a graph/eager logit mismatch: the serial overflow path waited on `g_st` instead of the resident graph stream before reusing `g_q8`. Waiting on `slot_st` resolved it. Unsupported device-ID MMVQ dispatch now terminates with a layer-specific error instead of consuming unwritten output. That rejection was code-reviewed, not exercised on this GGUF. Prefill histogram accounting now consumes the existing pinned ID publication. Three finite forced full-logit steps matched byte-for-byte in each of the no-CPU graph/eager and pre/post-readback-fix gates (`hot-audit/slot-review-final`, `hot-audit/readback-gate`). HIP build, 77 focused Python tests and three focused CTests passed.

A persistent `--serve` runner (`serve_sequence.py`) then ran one long prompt, an unrelated 3K topic change, and an extension of that topic prompt in a single process per arm. Each process used a fresh copy of the learned seed. The environment matched the cold benchmark (`EXPERT_F16=0`, `ATTN_MB=512`, `RES_TOP=56`, `PF_CHUNK=512`, MMQ, the gfx1101 table), with 94 slots/layer and identical move budgets. Only `STRATA_KOLIBRI_PF_HOT_FEED` changed. Repeated arms produced identical DONE counters.

| One served process, RX 7800 XT | Feed off | Feed on |
|---|---:|---:|
| 8K long prompt | 36.79 / 36.78 s | **35.50 / 35.50 s** |
| 8K topic, 3K | 8.64 / 8.64 s | **7.88 / 7.88 s** |
| 32K long prompt, first pair | 163.64 s | **156.83 s** |
| 32K long prompt, reverse pair | 163.69 s | **156.86 s** |
| 32K topic, 3K | 8.29 / 8.29 s | 8.61 / 8.61 s |

The 32K long prompt gains about **4.2%**; 8K gains 3.5% on the long prompt and 8.8% on the short topic change. Promotion logs rose from **7–8 rounds per process with feed off to 81 with feed on** at 32K. Prefix reuse was not exercised: every DONE reported `reuse=0`, and the extension changed length/stop behaviour between arms, as expected when expert placement changes. The extension is therefore not a reuse comparison.

The exact adaptive configuration then passed the fixed paired task gate: **strateu 32/33 vs PolyStrata 32/33, 33 ties**, `passes: true` (`hot-audit/accuracy-adaptive/summary.json`). This is a fixed-screen qualification, not a general quality guarantee. The feed remains opt-in; no default changed. Raw per-request records and server logs: `hot-audit-serve-*-*/`. Decode remains much slower than PolyStrata, so this is a prefill/serving gain, not wall-clock parity.

The handoff's remaining item is a true warm-prefix reuse sequence. It requires a request that extends the live prompt without crossing a generated-token mismatch; the current extension did not qualify. Do not treat these runs as reuse evidence.

#### Resident-only GPU submission (rejected)#### Resident-only GPU submission (rejected)#### Resident-only GPU submission (rejected)

A resident-only arm computed just the cached picks, wrote each result directly to its original row, and zeroed only the miss rows; it needed no scatter. It is bitwise to the all-pick slot path after fixing a down-quantization bug, but two runs gave **25.04 and 25.09 tok/s**, slower than the 25.26 all-pick arm. The per-hit activation quantization and extra zeroing cost more than the skipped zero-slot work saves. The arm was removed. This does not validate PolyStrata's compact submission as a win on its own; PolyStrata also fuses gate/up into one launch and quantizes the activation once, which this arm did not.

#### Controlled graph A/B and decode traces (26 November 2026)

**Disabling PolyStrata graphs did not slow this workload.** The old claim that whole-pass replay explained the gap was wrong. On gfx1101, PolyStrata's `bell_on()` is disabled; the whole-pass graph in `Engine::run()` requires the on-card expert path, which is not the partially resident configuration benchmarked here. The mixed path may replay layer heads/tails, but it still waits for router publication on the host and runs host-orchestrated experts. A device-ID kernel is not required for that path.

The alternating A/B used the same PolyStrata binary (`44e780f74428…` SHA256), Q4_K_M file, prompt IDs, FP16 KV, eight threads and no speculation or prompt reuse. Every request generated 128 tokens. The only A/B switch was `--no-graphs`. At 512 prompt tokens the three unprofiled runs per arm gave median steady decode **44.67 tok/s with graphs** (44.62–44.94) and **47.04 without** (45.12–47.66). At 8191 prompt tokens the two alternating pairs confirmed the result: **44.91 tok/s with graphs** (44.85–44.98) and **46.40 without** (46.24–46.55). The fresh strateu mixed-slot reference at 512 was **24.34 tok/s**, with engine-reported decode latency 41.33 ms/token versus 22.29 ms/token for PolyStrata's graph-on median. Different generated histories and cache decisions can affect the rates; the observed difference between the PolyStrata arms is not a general recommendation to disable graphs.

For separate 512-token diagnostics, ROCm tracing worked when the engine inherited the profiler's injected environment (no inner `env -i`). The table covers the last seven intervals between vocabulary projections of each eight-generated-token run, excluding initial capture. These are profiler-perturbed views, not speed scores or an additive attribution of the unprofiled gap.

| Trace quantity per token | PolyStrata graphs on | strateu mixed slot graph |
|---|---:|---:|
| Kernel dispatches | 1,482 | 1,794 |
| Union of GPU kernel intervals | 10.90 ms | 20.71 ms |
| Union of GPU kernels and recorded copies | 13.44 ms | 21.06 ms |
| HIP stream-wide synchronizations | ~3 | 150 |
| Synchronous `hipMemcpy` calls | 0 | 51 |
| HIP event synchronizations | ~69 | 0 |

The trace shows **both** extra GPU work and a different host/GPU handoff. It does not establish how many milliseconds a single replacement would save: waits can cover useful GPU work, and some transfers are implemented as kernels or do not appear in the memory-copy CSV. The source explains the first targeted experiment: strateu copies router picks at the layer boundary, rereads them in the opt-in overlap path, then synchronizes streams. PolyStrata waits for a router-ready event, handles only the resident picks on the GPU, and combines CPU misses before returning one weighted result vector. The previous compact-hit port used an extra scatter and should not be assumed equivalent to PolyStrata's compact submission.

**Outcome of the handoff experiment:** the reused pick/activation handoff is bitwise and saved about 1.1 tok/s; event-only waits on top added no consistent gain, and a resident-only direct-row submission was slower. Remaining work is **GPU expert submission**: fuse gate/up and quantize the activation once, with the same slots kernel and reduction order. That change is arithmetic-preserving and must pass bit-identical full logits; any change to CPU sum order would need the strict paired task-accuracy gate. No default changed in this investigation.

Reproduction and raw artifacts: `bench/kolibri-7800xt-20261125/reassess_decode.py`, `summarize_decode_traces.py`, and `reassess-decode/` (per-run JSON, raw logs, profiler CSV and `trace-summary.json`).

#### Decode reassessment and next step (27 November)

The current serving configuration uses expert slots, so the `decode acceleration off (--expert-slots must be zero)` line refers to the handoff/token graph arms, not to the slot graph: `STRATA_KOLIBRI_SLOTS_GRAPH` is separate and default-on. Graph launch is therefore not the first suspect.

The tuned 8K comparison remains about **22 tok/s** for strateu versus **45–47 tok/s** for PolyStrata without speculation. The often-quoted **24 ms/token** host time came from an older **no-slot R9700** path, not the current RX 7800 XT mixed-slot path. It is not a floor or a diagnosis of the current gap. The relevant historical gfx1101 slot diagnostic at 512 IDs put the GPU pre-expert interval at **16.92 ms/token** and the mixed-expert interval at **9.63 ms/token**; those intervals came from a synchronized probe, not an unprofiled speed score or an 8K attribution.

**Do not repeat gate/up fusion first.** The archived 512-ID, 100-slot `SLOTS_GU_FUSED` A/B (`runs/gu-fused-*.json`) tied in practice: **29.27 / 29.20 tok/s** split versus **29.23 / 29.17** fused, with identical hit counts and nine zero-error full-logit records (`gu-fused-gate/logit.json`). The current code still makes the two calls, but their duplication alone is not evidence of a speed win. The proposed single `2*FF` output would also interleave gate/up per pick, not put all gates in one half and all ups in the other.

**Measured slot path.** The served 128-token runs had matching aggregate hit counts across the reported repeats at each length, but were not teacher-forced: `--serve` returns before the direct CLI parses `--force`. Fixed 88 slots, 192 cache, defaults otherwise:

| | 512 IDs | 8,191 IDs |
|---|---:|---:|
| Steady decode | **30.0 tok/s** | **22.2 tok/s** |
| GPU pre-expert stage | 17.28 ms/token | 25.99 ms/token |
| Dispatch | 3.03 | 3.13 |
| Expert interval | 9.32 | 11.40 |
| Post | 5.36 | 5.16 |
| `k_attn_from_scores` (softmax + PV), all layers | 3.21 | **11.55** |
| ↳ 10 full-attention layers | 0.61 | **8.94** |
| ↳ 40 sliding layers | 2.60 | **2.61** |
| `k_attn_scores_grouped` | 1.0 | 1.6 |

The context-dependent increase in `k_attn_from_scores` is concentrated in the 10 full layers. The trace counts 50 full and 200 sliding calls over five steady intervals at each length, classified by the preceding sliding-mirror update. The kernel includes softmax, so its time is not a PV-only timer. Raw: `runs/dec-force-*`, `runs/dec-phase-*`, `hot-audit/trace-dec-*`. The device-position attention switch was slower (**27.83 / 18.67 tok/s**). The earlier position-split PV arm (**29.24 / 19.97**) did not activate its split on the traced 128-thread launch, or on full layers without a V mirror; the slowdown does not test parallel PV.

#### PolyStrata decode PV: the design to borrow

PolyStrata does **not** use one block per query head. Its value kernel is built around position shares (`engine/src/poly/kernels.cu`):

- `VALUE_DIMS = 32`, `VALUE_SHARES = 32`, `VALUE_QUERIES = 8`; the launch block is **1024 threads** (32 value dimensions × 32 position shares) plus a tile of up to eight queries.
- Each thread owns one value dimension and one position share, walks the span with `j += 32`, loads each V value **once**, and multiplies it into eight query accumulators held in registers (`attn_value_t_body`, around line 2078).
- Each KV group has 12 query heads, split into two tiles (8 + 4 live). Four dimension tiles × four KV groups × two query tiles gives 32 blocks per token per layer.
- V is stored **row-major**: 32 lanes read 32 contiguous dimensions of one key row. Weights are packed **key-major within a query tile** (eight adjacent weights for each key), so one thread reads two `float4`s. The 32 shares are reduced through shared memory.
- The fallback value kernel uses the same 32×32 tiling when the transposed-weight buffer does not fit.

The stored PolyStrata 512-ID trace confirms `attn_value_t_kernel<1, false>` (FP16 V, one query tile per block; 1,024 threads). Summed kernel time over the last seven token intervals is **0.45 ms/token for values**, **0.23 for softmax** and **0.58 for scores**. This is trace evidence for the branch, not an 8K estimate or a controlled estimate of the benefit of query sharing alone.

Strateu's current grouped-score path launches `k_attn_from_scores` with **128 threads per query head**, serial over positions per output dimension. Only sliding layers allocate a transposed V mirror. Full layers already have contiguous value dimensions within each key row, indexed `[kv_head][position][dim]`; PolyStrata uses a different row stride. Do not add a V mirror or start with half2 loads across positions.

**Measured port, corrected:** the opt-in grouped kernel matched the reference value kernel to **~1e-6 per layer** in the local same-input check. The first enabled 8K served run reached **24.84 tok/s**, but had a different hit count (25,951 vs 25,687 on the control) and was not teacher-forced. The purported enabled repeats (`dec-gv2-g1/g2`, `dec-gv-logit*-1`) inherited the flag from the shell; `campaign.py` strips that environment, and the saved metadata shows it was absent. They measured the baseline, not the grouped kernel. Neither a repeatable win nor a negative result can be inferred, and the separate costs of split softmax and grouped value were not measured. The genuinely enabled direct-CLI forced runs did change logits: 512 mean KL **0.036**, max error **8.3**; 8K mean KL **0.182**, max error **11.4**. The 33-case task screen tied (**32/33 vs 32/33**), but does not resolve the numerical differences. The removed port stays out of defaults.

**Next decode experiment: verify the harness, then try ordered PV load unrolling.** First require a candidate marker at the actual dispatch, reject it in the control, record the effective engine environment, and use direct CLI for forced histories and full-logit dumps. Add regression tests that catch a stripped candidate flag and a purported teacher-forced run that never consumes the forced IDs. Establish same-arm repeatability before attributing logit drift to a new reduction. Then prototype a full-layer-only branch for the existing fused softmax/PV kernel: load several consecutive FP16 rows ahead within each lane, but feed the products through the original single accumulator in the same position order. This tests load-level parallelism without buying it with a new reduction tree. `PV4` does not apply here (it requires the sliding V mirror); the ordinary full FP16 cache already uses `cudaMalloc` through `halloc`, despite the stale pinned-host comment near `KV_DEV`. Do not move the KV cache or change its format for this A/B.

Use a same-input GPU value test including odd tails, then finite byte-identical full logits at 512 and 8K on aligned forced histories. Only score a gain with alternating unprofiled decode runs, and confirm unchanged auto-fit residency and prefill latency against the current MMQ configuration. No PolyStrata rerun or default change is needed for this experiment.

#### Ordered full-attention PV loads: verified decode A/B

`STRATA_KOLIBRI_ATTN_PV_LOAD4=1` is opt-in. It loads four consecutive FP16 value rows ahead but adds the products through the original accumulator in position order. Only the grouped-score, full-attention single-pass decode path can take it. Sliding attention, long-context fallback, prefill settings, scratch allocations, and defaults are unchanged.

`bench/kolibri-7800xt-20261125/decode_forced.py` records the executed command and filtered child environment, requires a marker from the actual candidate dispatch (and forbids it in the control), and checks the token IDs recorded immediately before each direct-CLI decode forward. The old campaign serving runner now rejects `--force` and `--dump-full-logits`. For correctness, the same-input GPU probe compared old/new attention output on every full layer across 12 positions at each length, covering all tails modulo four. Four repeated full-logit dumps at each length were finite and byte-identical. A separate 8K auto-fit comparison of **128 aligned full-logit records** was also finite and byte-identical, max absolute error and KL both zero.

Unprofiled timing excluded value probes, logit dumps, loading, prefill, and the first eight decode forwards; each arm scored 120 steady forwards. The order was control/candidate/candidate/control at fixed slots and reversed at auto-fit. Rates in tok/s:

| Prompt and slots | Control | Ordered loads | Mean rate change |
|---|---:|---:|---:|
| 512, fixed 88 | 29.35 / 28.67 | 28.90 / 28.83 | No clear gain |
| 8K, fixed 88 | 23.46 / 23.43 | 24.68 / 24.87 | **+5.7%** |
| 8K, auto-fit 93 | 21.55 / 21.39 | 22.50 / 22.45 | **+4.7%** |

All auto-fit arms kept **93 slots/layer** and the same reported VRAM headroom. Unprofiled 8K auto-fit prefill was **26.242 / 26.317 s** control versus **25.963 / 25.962 s** candidate: no measured regression; no prefill gain is attributed to the decode kernel. This is direct CLI qualification on Linux gfx1101, not a serving, 32K, or CUDA qualification. PolyStrata was not rerun. Raw runs: `bench/kolibri-7800xt-20261125/hot-audit/pv-load4-*`. Leave opt-in; the next promotion check is a context-gated serving A/B with the same prefill and residency controls.

#### Decode parity roadmap

The [decode parity plan](../superpowers/plans/2026-11-27-kolibri-decode-parity.md) uses the archived 47.23 tok/s non-speculative PolyStrata 8K reference. From the verified 22.45–22.50 tok/s auto-fit result, reaching 45–50 requires removing roughly 22–24 ms/token. The architectural target is PolyStrata's one-router-rendezvous mixed layer: queue shared work immediately after router publication, batch resident GPU picks, overlap CPU misses, and let the GPU join before merge. Match this critical path and batch the attention work across query heads that share K/V, not across future tokens. First isolate the scheduling change with unchanged per-pick rows and sum order at fixed residency; then measure compact execution/weighted merge separately. This is a source-backed design, not a measured latency attribution. Ordered-load serving qualification stays separate and prefill remains a hard gate. No new timing or default change in this source review; the running service was left alone.

#### Mixed-layer executor: milestone 1 (28 November)

Opt-in `STRATA_KOLIBRI_DEC_MIXED_EXEC=1`. The slot graph now has its own Q8_1 workspace (`g_q8_slots`), so the shared expert can run on the compute stream while the slot graph and CPU misses progress. In the CPU-miss branch the shared expert is enqueued before `pool_experts`; the resident graph is joined with `cudaStreamWaitEvent` before the merge instead of a host-side event wait. Per-pick rows and sum order are unchanged; default behavior is untouched.

Fixed 88 slots, forced 128-token history, 120 scored forwards, prefill and loading excluded:

| 8K, fixed 88 | Control | Mixed executor |
|---|---:|---:|
| Steady tok/s | 23.02 / 22.95 | **24.29 / 24.37** |
| Prefill | 26.187 / 26.188 s | 26.201 / 26.105 s |

Auto-fit 93 slots, same forced history, reversed order:

| 8K, auto-fit | Control | Mixed executor |
|---|---:|---:|
| Steady tok/s | 21.45 / 21.10 | **22.05 / 21.71** |
| Prefill | 25.998 / 26.106 s | 25.970 / 26.168 s |
| Fitted slots | 93 / 93 | 93 / 93 |

Full-logit parity at 512 and 8K was byte-identical with the marker present only in the candidate; the earlier page fault was traced to shared and slot-graph quantization sharing `g_q8`, fixed by the separate slot buffer. External review required longer ordering and lifetime coverage; revision added CPU-copy completion events, a host-buffer reuse wait, conditional `g_q8_slots` allocation, and a marker only on actual early-shared entry. After revision, a 520-token forced run crossed the 1,024-position reselection boundary: control **22.11** vs mixed **22.82 tok/s**, 521 full-logit records byte-identical. A normal generation smoke test served 16 tokens at **22.97 tok/s** (steady 23.42). Ten predeclared matched auto-fit pairs, alternating order, all retained: control mean **20.28**, mixed **21.43 tok/s**; mean paired gain **+1.15 tok/s (+5.7%)**, 95% interval **+0.75 to +1.55**, 9/10 pairs faster. Every arm fitted 93 slots; prefill 25.82–26.08 s control and 25.82–26.05 s mixed. Post-qualification repeat runs showed occasional slow mixed samples (20.4, 18.3), so the distribution is not tight. Focused tests (41 Python, 3 CTests) passed. Mixed execution is explicitly restricted to the legacy decode stream (`st == 0`); `STRATA_KOLIBRI_DEC_STREAM` with it is a named error. It remains opt-in, not a default. Review: `hot-audit/reviews/`.


**Milestone review disposition:** pass as opt-in, not a default. Reviewer required confirming legacy-default-stream semantics; the build contains no `--default-stream per-thread` or `CUDA_API_PER_THREAD_DEFAULT_STREAM` setting, so `st == 0` is the legacy default stream and `g_st` is created blocking. `STRATA_KOLIBRI_DEC_STREAM` with mixed execution is a named error. The reviewer accepted the 10-pair +5.7% paired mean with the disclosed slow repeats and did not require a post-merge event under this restriction. Reviews: `hot-audit/reviews/milestone1{,b,c}-*`.

#### Compact resident batches: milestone 2 (28 November)

Opt-in `STRATA_KOLIBRI_DEC_COMPACT_RES=1`. It builds a resident-only `MmvqSlots` batch with direct output rows, one activation quantization, no zero-slot work and no scatter; the merge still consumes the original K rows after zeroing miss rows. `native_mmvq_slots` is used because the graph's count is dynamic. Default and graph paths are untouched.

| 8K, auto-fit 93 | Steady tok/s | Prefill |
|---|---:|---:|
| Control (10-pair mean) | 20.28 | 25.82–26.08 s |
| Compact only | 18.96 / 20.54 | 25.826 / 26.034 s |
| Compact + mixed executor | 21.69 | 25.999 s |

Full logits at 8K were byte-identical after zeroing resident-miss rows. The compact arm does not beat the mixed executor; its direct submission saves zero-slot work but loses the captured slot graph and adds a separate FF quantization. External review disposition: **keep experimental, off by default, do not promote**; it required miss-intermediate initialization checks and at least ten paired mixed-vs-mixed+compact runs before any gain claim. The miss intermediates are now zeroed, but the performance arm is shelved rather than graph-engineered. Review: `hot-audit/reviews/milestone2-*`.

#### Ordered full-attention V prefetch, depth 8 (28 November)

Opt-in `STRATA_KOLIBRI_ATTN_PV_LOAD8=1` (it implies the ordered-load arm). The full-attention PV loop issues eight independent V loads, then adds the products through the original single accumulator in position order. No reduction or summation order changes. Full-logit parity was byte-identical at 512 and 8K, and the per-full-layer same-input probe passed at 4090/4090 compared positions in the 512 run and 40/40 in the 8K auto-fit run.

| 8K, fixed 88 | Steady | Tok/s |
|---|---:|---:|
| Ordered load 4 | 5.132 s / 120 | 23.38 |
| Ordered load 8 | **4.688 / 4.693 s** | **25.57** |
| Fused baseline | 5.448 s | 22.03 |

| 8K, auto-fit 93, 10 alternating pairs | Mean |
|---|---:|
| Ordered load 4 | 5,441.6 ms / 120 = 22.05 tok/s |
| Ordered load 8 | **5,244.1 ms / 120 = 22.88 tok/s** |
| Paired gain | **+197.5 ms, +3.63%**, 95% CI +117.7…+277.3 ms, 9/10 faster |
| Prefill | 25.831 s vs 25.837 s (paired +6.7 ms, no regression) |

A separate five-pair randomized-order confirmation against the **current executable default** (not load-4), same auto-fit 93 slots, was stronger: default **5,919.4 ms / 120 = 20.27 tok/s** versus load-8 **5,274.1 ms / 120 = 22.75 tok/s**, paired **+645.2 ms (+10.9%)**, 95% CI **+531.0…+759.5 ms**, **5/5 faster**. Prefill was 25.851 s default versus 25.817 s load-8 (paired −34.7 ms). The device flag is mirrored at startup; the arm is restricted to `!sliding && vtc == nullptr`, so transposed V and sliding attention cannot enter it. Generated ISA was not disassembled (no `roc-objdump`/`llvm-objdump` on this host); parity is empirical on the tested binary.

All auto-fit arms retained 93 slots. Deeper depth 16 measured 4.711 s, so it is not kept. The separate Poly-shaped 32-share value launch reached 4.63–4.78 s but changed the PV reduction and caused expert-selection drift (`top1_agreement` 0.973, mean KL 0.056 at 512); its one-share exact form was 9.62 s. That arm was rejected. The shared-Q8 quantization arm was also rejected: its output was not bitwise. Neither failed arm is part of the kept diff.

#### Load-8 plus the mixed executor (28 November)

Opt-in `STRATA_KOLIBRI_ATTN_PV_LOAD8=1 STRATA_KOLIBRI_DEC_MIXED_EXEC=1`. The two arms are independent and unchanged in arithmetic; the mixed executor was already reviewed as opt-in. Eight-thousand-token auto-fit, 93 slots, 120 steady forwards, five alternating-order pairs:

| Pair | Load-8 ms/120 | Load-8 + mixed ms/120 | Difference |
|---:|---:|---:|---:|
| 1 | 5,386.190 | 4,846.708 | +539.482 |
| 2 | 5,273.910 | 4,885.341 | +388.569 |
| 3 | 5,340.078 | 4,841.823 | +498.255 |
| 4 | 5,337.179 | 4,888.939 | +448.240 |
| 5 | 5,274.087 | 4,843.435 | +430.652 |

Means: load-8 **5,322.3 ms = 22.55 tok/s**, load-8 + mixed **4,861.2 ms = 24.69 tok/s**; paired **+461.0 ms (+8.66%)**, 95% CI **+387.9…+534.2 ms**, 5/5 faster. Prefill 25.874 s versus 25.831 s (paired −42.9 ms; no regression claim beyond this set). Against the current default’s five-pair mean of 20.27 tok/s, the combined opt-in path is **+21.8%**. Raw logs: `hot-audit/pv8-mix-pair-*`.

#### Slot-count and slow-tail check (28 November)

With load-8 + mixed, the 93-slot **fixed** layout was measured separately from auto-fit. Fixed 93 ran **4,316.860 / 4,334.276 ms per 120** (27.8 tok/s) in two runs. Auto-fit 93, including runs with swaps and reselection disabled, ranged **4,315.386–5,028.895 ms**; fixed 93 also showed slow samples of **4,947.642 and 5,045.457 ms** in five alternating pairs. The slow tail therefore follows the process/run, not auto-fit alone; the five auto-vs-fixed pairs do not establish a layout difference. CPU 7 versus 8 workers was also inconclusive (CPU 7: 4,298.005–5,037.472 ms; CPU 8: 4,317.623–4,943.775 ms). Prefill stayed ~25.6–25.8 s. The best observed fixed-93 path is **~27.8 tok/s**, not a stable claim; auto-fit remains the serving gate and the slow tail is still open. Raw: `hot-audit/slots-*`, `slotpair-*`, `cpu*-*`.

#### Source and trace audit of the PolyStrata decoder

See the [PolyStrata decode recipe](kolibri-polystrata-decode-recipe.md). The archived 47.23 tok/s run had graphs and drafting off, and fresh runs retained 46.53–46.57 tok/s with expert lookahead off. The largest named kernel-duration difference was the complete FP16 attention pipeline (2.54 vs 7.72 ms/token in short diagnostic windows). The first port should reproduce the score, packed softmax, and tiled PV together, then the one-queue mixed layer with mapped CPU results. These traces are not a causal decomposition of the unprofiled gap. External review and raw evidence are linked from the recipe.

#### Packed FP16 decode attention prototype

`STRATA_KOLIBRI_ATTN_PACKED=1` selects a gfx1101 decode-only pipeline with register-grouped QK, packed normalized softmax weights, and tiled PV. It uses the existing FP16 cache and does not change prefill kernels. The standalone synthetic FP64 oracle covered ring wrap, 8K and 32K, with worst absolute attention error below 4.5e-8. HIP and CUDA 13.1 built; CUDA was not runtime tested.

Two counterbalanced 8K pairs with the mixed executor held fixed, ordered PV8 versus packed (120 scored forwards): 5,270.900→4,227.226 and 4,901.677→5,270.182 ms. Both arms kept 93 slots; the candidate used about 4 MiB more and one candidate prefill sample was 26.69 s versus its control's 25.84 s. Neither decode speed nor the prefill gate is established. Two candidate full-logit dumps were byte-identical to one another, but against the same forced control the mean KL was 0.220, max KL 2.339, and top-1 matched 9/12 steps. This is **not qualified**. Next diagnostic: compare both pipelines on identical live Q/K/V layer inputs and locate the first routing divergence before scoring more speed runs. Raw: `hot-audit/packed-8k-*`. The [independent review](../../bench/kolibri-7800xt-20261125/hot-audit/reviews/packed-attention-reply.md) found no demonstrated indexing or stream fault by inspection, but confirmed that the live-input replay is missing. It supports keeping the prototype experimental only and blocks numerical acceptance and default promotion. The review was recovered from the supervisor channel after the extension returned an empty final response.

#### Packed attention: live same-input replay and routing divergence

On gfx1101, the diagnostic ran both paths on the same normalized Q and live post-write FP16 K/V, then compared both outputs with a host FP64 oracle. Packed max absolute error ranged from **1.34e-7 to 4.00e-7** across six snapshots: first 8K full/sliding layers, sliding ring positions 8207/8208, and first 32K full/sliding layers. The 8K full-layer PV8 error was 3.68e-6; the packed error was 2.49e-7. The 32K full-layer control was the ordinary long-context fallback, not PV8. This found no large attention error in the sampled layers; it does not prove every layer correct.

At position 8190, before any changed expert membership, the max difference in bias-adjusted router scores was 4.20e-5 at layer 0 and 1.63e-2 by layer 40. Layer 40 first reordered the same six picks; layer 42 first changed membership (128 → 64 in the sixth slot; control sixth–seventh margin 0.00271). That supports downstream amplification of small differences, not an initial missing expert or gross KV indexing error in the sampled states. Which quantization/residual step dominates the amplification is still unmeasured. Both probed 8K arms reproduced their respective earlier 12 full-logit records byte-for-byte, so the shadow replay did not change those outputs. The packed path remains opt-in and not numerically qualified. No probe timings were scored.

Raw: `hot-audit/packed-live-{8k,router,32k}/` (snapshots, metadata, logs and reductions); `packed_probe.py` is the independent FP64 reducer. HIP and CUDA 13.1 compiled; 90 focused Python tests passed. CUDA runtime was not tested.

The [independent review](../../bench/kolibri-7800xt-20261125/hot-audit/reviews/packed-live-reply.md) supports retaining the diagnostic only. At 32K, auto-fit left **666 MiB free against the 700 MiB reserve** (context allocation 36,864). The reserve gate is unmet. There is no matched 32K control, so the shortfall cannot be attributed to packed attention. Keep the reserve unchanged. Shelve packed attention as an opt-in numerical experiment and prioritize the arithmetic-preserving one-queue mixed executor.

#### One-queue mixed experts, mapped unweighted rows

`STRATA_KOLIBRI_DEC_ONE_QUEUE=1` is an opt-in legacy-eager scheduling arm. It runs existing fixed-width resident MMVQ, shared expert, the unchanged `k_moe_sum2`, and the residual on `g_st`, without a separate slot graph. CPU misses write unweighted per-pick rows to a separate mapped host buffer; no result DMA or copy-complete wait is needed. The next router event on `g_st` fences reuse, and scratch teardown drains the queue before unpinning. This does not yet move attention off the legacy stream, offload GPU submission to a worker, or change Q8 preparation, residency policy or arithmetic.

Three same-session, counterbalanced, unprofiled 8K pairs with PV8 and mixed held on: control→candidate **23.11→26.79, 20.81→26.77, 22.11→26.79 tok/s**; all 93 slots/layer, 706 MiB reported free against 700 MiB reserve. Prefill was 25.793–25.833 s control vs 25.862–25.999 s candidate (mean +119.5 ms); no prefill kernels changed, but a no-regression gate is not established by this small set. No new default.

Bit-identical full logits: 32 records at 512, 128 at 8K (finite, KL zero), 521 across the position-1024 reselection, and 9 at 32K. At 32K both arms fitted 88 slots and reported **676 MiB free against 700 MiB**; this reproduces a reserve shortfall with packed attention off, independent of one-queue. That gate remains unmet; no reserve reduction. The logit-dump timings are not performance evidence. HIP and CUDA 13.1 compile, 90 Python tests and 4 CTests pass. No CUDA runtime, cancellation or persistent serving qualification. Raw logs: `hot-audit/one-queue-*`. The [independent review](../../bench/kolibri-7800xt-20261125/hot-audit/reviews/one-queue-reply.md) found no blocking issue in the supported legacy-eager path and accepted it as opt-in only. It did not clear the prefill or 32K reserve gates. Persistent serving reset, reuse, cancellation and final-layer teardown still need runtime checks.

#### One-queue serving and reserve follow-up

On gfx1101, two counterbalanced pairs of persistent server processes ran the same five-request sequence. Both arms returned identical token streams across cold 8K, an unrelated request (reset), extension with a cold replay, cancellation via `STOP` after the first streamed token, and the request after cancellation. All four processes exited cleanly on stdin EOF. A separate append-only pair within the unwrapped sliding ring reused **487 of 504 IDs**, with matching output and 17 fresh IDs; that diagnostic disabled reuse alignment in both arms. These comparisons cover protocol output, not full serving logits or arbitrary cancellation points.

For cold 8K at auto-fit 93 slots, the 64-token engine rate was **27.20–27.46 tok/s** control versus **29.91–30.00 tok/s** one-queue. Median streamed intervals were **36.01–36.43 ms** versus **33.13–33.40 ms**; the maximum was 39.93 versus 36.36 ms. First-token time was **25.882–25.967 s** control versus **25.976–26.150 s** one-queue. Candidate prefill was **25.941–26.113 s** versus **25.823–25.909 s** control: two pairs do not clear the hard prefill/first-token gate.

At context 36,864, the prior matched auto-fit run quoted **745 MiB predicted free** after slot fit (700 + 45) but measured **676 MiB** after allocations and cache initialization. That 69 MiB discrepancy is an observed accounting gap, not an attribution to a specific allocator or runtime workspace. Explicit **87 slots/layer** left **826 MiB at READY** in each arm, versus 88 slots at auto-fit; this is a startup-only workaround, not a fix to auto-fit or a verified long-request floor. The reserve and all engine defaults are unchanged. Raw evidence: `hot-audit/one-queue-serve-{ab,reuse}/`, `hot-audit/one-queue-32k-fixed87/`; harness `one_queue_serving.py`. The [independent review](../../bench/kolibri-7800xt-20261125/hot-audit/reviews/one-queue-serving-reply.md) accepted the bounded experimental evidence only. Prefill and first-token time were slower in both pairs; the runs do not establish causation or clear the non-regression gate. Observed token intervals are not a population tail, and fixed 87 slots is verified only at startup.

#### Packed FP16 revisit: exact full-layer pairs and resident Q8 reuse

Instead of the original numerical packed path, `STRATA_KOLIBRI_ATTN_PACKED_ORDERED=1` keeps the existing grouped scores, 128-thread softmax reduction, position-ordered PV sum per head, and final divide. It packs unnormalized weights for pairs of query heads so they can share V loads. Only eligible full-attention layers within the single-pass limit dispatch it; sliding and long-context paths are unchanged. `STRATA_KOLIBRI_DEC_SLOT_REUSE_Q8=1` is a separate experiment: on the one-queue resident path, the up projection consumes the same still-live Q8_1 bytes as gate, without another quantization. The shared expert and QKV are untouched.

Both dispatch gates first failed against the old executable, then passed against the new build. Each arm matched its own one-queue + PV8 control on 16 and 128 finite full-logit records at 8K (byte-identical, KL zero). Two unprofiled counterbalanced pairs per arm, 120 scored steps each:

| Candidate | Control tok/s | Candidate tok/s | Mean prefill delta |
|---|---:|---:|---:|
| Packed ordered FP16 | 26.67 / 26.78 | 27.15 / 27.21 | −5.8 ms |
| Resident gate/up Q8 reuse | 26.70 / 26.51 | 26.33 / 26.29 | −0.4 ms |

All arms kept 93 slots/layer. Packed scratch reduced fitted headroom by ~4 MiB (53→49 MiB); Q8 reuse added no scratch. Packed ordered is about +1.7% in this set. The earlier +0.5% Q8 result was a false positive: the shared image did not exist unless the separate shared-Q8 flag was set, while the old marker still reported reuse. With a real resident-only image, reuse is bitwise but slower in both pairs, so it is rejected. Timing and parity arms are separate; no stacked gain, serving, 32K, or default promotion is established. The original packed numerical prototype remains unqualified. HIP and CUDA 13.1 built; 90 Python tests passed. No CUDA runtime test. Raw logs: `hot-audit/exact-{pv,q8}-*` and `exact-q8-real-*`.

#### Exact full-layer packing and numerical packed attention

The exact full-layer variant (`ATTN_PACKED_ORDERED`, full layers only) is bitwise on 128 aligned records and improves 8K one-queue from about 26.7 to 27.1 tok/s in two pairs; extending pairs to sliding layers was slower and is not dispatched. The [independent review](../../bench/kolibri-7800xt-20261125/hot-audit/reviews/exact-pv-q8-reply.md) accepts the full-layer and resident-Q8 arms only as opt-in experiments. Shared FFN Q8 reuse was bitwise but slower in both pairs, so it is rejected.

The earlier numerical packed kernel was rerun with one-queue held on for both arms: auto-fit 26.53/27.11 control versus **30.80/31.33 tok/s** candidate, and fixed 93 slots 29.71/29.70 versus **35.00/35.54**. The scope split shows full-only packing at 26.70/27.09 control versus **28.77/28.42** (dispatch 160/160 expected full layers) and sliding-only at 26.68/26.56 versus **24.92/24.92** (dispatch 640/640 expected sliding layers). The fixed-93 candidate is the fastest observed decode, about 35.5 tok/s; exact full-layer is about 27.1 tok/s auto-fit and 29.0–29.3 with fixed 93, below its fixed-93 control. The numerical arm passed the fixed 33-case task screen (**32/33 vs 32/33, 33 ties**), but its 128-record logit comparison is not acceptable for unchanged arithmetic: all-packed mean/worst KL **0.250/8.46**, max absolute error **12.95**, 9 top-1 disagreements; full-only is better but still **0.123/6.23** and 8 disagreements. It remains a separate opt-in numerical experiment, not a default; a task-screen tie does not erase the logit drift. Prefill remained at 25.67–25.77 s on the candidate pair and is not a proven non-regression.

#### Decode reassessment and next experiment

Compare wall time rather than combining experiments across configurations. With one-queue and FP16 KV held fixed, the 8K numerical packed arm saved about **5.1 ms/token** in the two auto-fit pairs (about 37.3→32.2 ms/token); exact full-only packing saved **0.62 ms/token** (37.4→36.8). Fixed 93 gave ~28.4 ms/token packed, but also disabled swaps and changed placement policy; it is not the auto-fit target. PolyStrata's archived 47.23 tok/s is 21.18 ms/token. The packed task-screen tie is evidence, not numerical acceptance: 128 aligned logits had mean/worst KL 0.250/8.46 and worst reference winner rank 440.

Two measurement gaps must be closed first. The earlier `DEC_SLOT_REUSE_Q8` false positive is now corrected: a real resident-only image was tested and rejected as slower. The shared-image experiment only populates `hq8` after FFN norm, so QKV reuse remains unpriced. Also, `accuracy_gate.py` receives but does not retain per-case engine stderr or assert actual dispatch. The 33-case result must not be treated as independently verified per-case activation. The 20.36 ms/token `pre` counter is elapsed between GPU events and includes launch gaps and instrumentation effects, not an isolated compute budget. Dispatch tracing is now implemented and confirmed 160 full / 640 sliding expected calls in the short scope runs.

Recommended next experiment: decompose numerical packed attention *in this engine* with one-queue and placement fixed. Compare baseline, numerical packed full layers only, numerical packed sliding layers only, and all-packed. On the winning layer class, retain exact grouped scores and the existing softmax denominator; change only PV scheduling/reduction to localize its contribution. First use identical live Q/K/V, cover ring wrap and the single/two-pass seam, then measure aligned logits, earliest router divergence, residency hits and unprofiled decode in separate runs. Add actual dispatch counts by layer class and preserve quality-run stderr. Advance only if this identifies a substantial measurable gain with bounded drift or a bitwise design. If neither passes, investigate GPU idle gaps at router publication and expert submission on one-queue before attempting another launch/quantizer tweak. Do not lower reserve; no runtime/default changes from this reassessment. Fresh host suite: 90 Python tests and four named CTests passed; no new GPU performance run.

#### Explicit decode stream: the largest safe gain found

With one-queue held on, setting `STRATA_KOLIBRI_DEC_STREAM=1` moves the entire decode—pre-stage, router publication, resident experts, pool handoff and merge—to one explicit nonblocking stream instead of the legacy default stream. `STRATA_KOLIBRI_DEC_ONE_QUEUE=1` now selects that stream automatically; handoff and graph segments are disabled for this path.

Three unprofiled, alternating 8K auto-fit pairs, 93 slots, 120 scored forwards each: legacy **27.11 / 26.72 / 26.45 tok/s** versus explicit stream **32.87 / 32.41 / 33.03**. Mean **26.76 → 32.77 tok/s (+22.5%)**. Prefill means were 26.068 s legacy and 26.034 s stream, so no regression was observed. The stream arm matched **128/128** full-logit records byte-for-byte; the exact full-layer packed arm under the stream also matched 128/128. No arithmetic changed.

| Same stream, 8K auto-fit | Tok/s |
|---|---:|
| One-queue + stream, PV8 | **32.8** |
| + exact packed full layers | 31.7 |
| + numerical packed, full layers only | 35.2 |
| + numerical packed, all layers | 39.0 |
| + numerical packed, all layers, fixed 93 | 39.1 |

The numerical packed arm remains an unqualified numerical experiment: its 128-record drift is unchanged, and the 33-case task tie is not a substitute for the missing per-case dispatch and accuracy evidence. It is not a default. The safe stream path is opt-in through `STRATA_KOLIBRI_DEC_ONE_QUEUE=1`; the legacy path remains available with `STRATA_KOLIBRI_DEC_STREAM=0`. HIP and CUDA 13.1 builds, 90 focused Python tests and 4 CTests pass; no CUDA runtime test. Raw: `hot-audit/one-stream-*`.

#### Default explicit-stream gate and PV-only drift isolation

With operator approval the explicit stream now defaults on for eligible Linux gfx1101 one-queue auto-fit runs with up to 12,288 allocated context. All expert layers must support the CPU pool; incompatible expert modes, graph capture and legacy mixed/compact experiments stay outside the new default. `STRATA_KOLIBRI_DEC_STREAM=0` retains legacy one-queue. The mapped buffer now drains its actual consumer stream before unpinning. No prefill kernel or reserve change.

Unset vs explicit `0` matched finite full logits at 512 (16 records) and 8K (128 records); dispatch was verified. Two counterbalanced unprofiled 8K pairs with PV8 held on: 26.69/26.68 → **32.50/32.94 tok/s**, all 93 slots; startup free 706→704 MiB vs 700 required. Prefill pairs were 25.834→25.853 s and 25.979→25.868 s. Persistent checks covered reset, STOP/recovery, EOF and 487-ID append reuse (alignment disabled for reuse check), with matching token streams. Serving generation of 64 tokens rose from ~29.8 to ~37.1 tok/s. Cold prompt timing was noisy: 25.864→29.703 s, then 25.864→25.824 s in reverse order. The first excess was already in PP chunks; post-prompt promotion matched. Do not claim formal prefill equivalence or promote to 32K, where the reserve shortfall remains unresolved.

A new opt-in diagnostic `STRATA_KOLIBRI_ATTN_PACKED_PARTIAL=1` holds grouped QK and the original softmax denominator fixed and changes only full-layer PV to 16 parallel position shares. It reached **34.55/35.02 tok/s** vs 32.62/32.50 in two unprofiled pairs. It still caused substantial drift in 128 aligned records: mean/worst KL **0.093/3.764**, max absolute error **10.82**, 10 top-1 disagreements, worst reference winner rank **1778**. This shows that changed PV accumulation alone is sufficient to cause material model drift on this workload; it neither establishes the original packed path's sole cause nor rules out other numerical designs. Do not promote it. The tested exact PV fallback did not retain that throughput; prioritize a scheduling experiment rather than retune numerical tolerances.

Next candidate: replace the eager layer's two D2H publications (IDs and activation) with one combined mapped write and one existing completion event, inspired by PolyStrata's `copy2` router handoff. Keep the original GPU router, CPU/GPU placement, row outputs and merge order. First price the publication-to-host-start interval on the explicit stream, then require bit-identical full logits; this is a hypothesis, not measured speedup. Evidence: `hot-audit/stream-default-*` and `hot-audit/pvpart-*`. HIP and CUDA 13.1 compiled, 90 Python tests and 4 CTests passed. No CUDA runtime test.

#### Trading prefill cache for decode headroom

Operator direction: a small prefill slowdown is acceptable if it buys decode speed or required headroom, but prefill must still beat PolyStrata. Keep the 700 MiB reserve and accuracy policy. Following independent review, automatic explicit-stream selection is restricted to the measured 12,288-token allocation: the broader gate failed at 4,096 (698 MiB). The corrected 4K fallback kept 700 MiB in both arms and matched 16 full-logit records. At 12,288, two fresh pairs confirmed 26.67→32.48–33.04 tok/s with the reserve met. No 32K promotion.

32K prompt, 36,864 allocated context, Linux gfx1101, explicit stream, one-queue, 15 forced IDs and eight timed steady steps (logit-dump runs; the decode rate is diagnostic, not scored):

| MMQ pair cache | Slots/layer | Startup free | Prefill | Output comparison |
|---:|---:|---:|---:|---|
| 192 | 88 | 674 MiB | 125.557 s | Reference; below reserve |
| 176 | 88 | 714 MiB | 125.701 s | 16/16 full-logit records byte-identical |
| 128 | 89 | 732 MiB | 129.388 s | Placement changes; mean KL 0.033, 1/16 top-1 differences |

176 recovers 40 MiB with +144 ms prefill in this single comparison and no lost resident slots. Both smaller-cache prefill times beat the historical same-card PolyStrata ~148.6 s, not a fresh matched comparison. At 8K, two unprofiled 192/128 pairs added one slot (93→94) and 58 MiB measured free (704→762); decode was mixed: 32.85→32.35 and 32.53→32.89 tok/s. Candidate prefill was stable around 26.71 s, versus 25.82 s in the clean control and 33.03 s in the slow control. The extra slot is not a demonstrated speed win; unused headroom is not decode acceleration.

Prefer 176 as a 32K reserve experiment. A higher-precision PV diagnostic was also tested: 16 position shares with double accumulators produced **30.2–30.6 tok/s** (down from 34.5–35.0) and still had mean/worst KL **0.173/8.885**, 9 top-1 disagreements and worst reference rank **3044**. More precision in the split accumulator did not fix the drift, so it was rejected. The next memory candidate remains borrowing drained prefill-only scratch for decode, but a real consumer and drain/reclaim boundary must be built and qualified; a slot-only expansion showed no reliable decode gain. Raw: `hot-audit/pvpart-double*`.

### Reassessment: handoff and static residency

The original pick-sync count includes upstream GPU work and publication; it cannot attribute 14.87 ms/token to pre-work alone. The corrected counter measures the same-stream interval from the pre-work completion marker through the two copies to the publication marker: **0.607 ms/token** at 8K (6,400 samples). It does not measure host wakeup. This is a small target relative to the ~9 ms/token gap, so mapped publication remains deferred. The ordinary counters no longer divide by the sample count of the separate, serializing phase probe.

The expert leg is material. With the default periodic swaps, 8K measured **60.1% slot hits**, **285.6 MB/token** streamed by the CPU pool, and **9.22 ms/token** of pool work at 30.7 GB/s. A static learned placement (swaps, final swaps and reselection set to zero) measured **79.2% hits**, **149.1 MB/token**, and **4.94 ms/token** of pool work. Four unprofiled 8K arms on one binary: dynamic **3696.6 / 3699.8 ms** versus static **3251.5 / 3209.7 ms**, or about **32.5 → 37.4 tok/s (+15%)**; prefill was 25.80/25.63 s. The static set reached a higher hit rate than the archived PolyStrata trace's 74.55%.

This is **not a bitwise placement change** and is not promoted. Static versus dynamic produced mean/worst KL **0.0362/0.167**, maximum absolute error **1.88**, and **5/16** top-1 differences. A no-slot arm also differed from static (mean KL **0.0464**, 2/16 top-1). A targeted activation probe then found the first concrete mismatch: the CPU pool's gate/up activation is **Q8_K (ggml type 15, 2,920 bytes for 2,560 values)**, while the resident GPU path quantizes the same f32 activation to **Q8_1**. The CPU pool and GPU slots therefore do not start from the same activation bytes. An attempted CPU-Q8 upload was unavailable on this model (the CPU image is Q8_K, not Q8_1) and was removed rather than left as a no-op. The resident/pool divergence is a format difference, not only a swap schedule. Those short/ad hoc runs are superseded by `decode_residency.py`, which gives each arm a fresh copy of the same seed, saves commands and hashes, verifies forced inputs, dispatch and reserve, and separates timing from logit dumps. In a counterbalanced unprofiled 8K run, static reached **37.05–37.07 tok/s** versus **32.58–32.64** dynamic at 93 slots and 704 MiB free at startup. Full-history comparison was materially worse than the 16-record screen: **mean/worst KL 0.257/9.797**, **13/128** top-1 changes, worst reference-winner rank **1588**. The two same-build dynamic repeats were byte-identical. The older archived stream dump from a different binary was not byte-identical to today's dynamic dump and is not a clean cross-build reference. Prefill ranged from 25.62 to 29.28 s in the timing arms; there was no fresh PolyStrata comparison. No placement policy changed by default.

A partial policy split on the first instrumented build gave ~33.0–33.5 tok/s for final-only promotion and ~34.9 for the policy omitting final promotion but retaining chunk/decode refresh, versus ~33.4 for dynamic. Both lagged the completed static arm (~37.5); the second static arm was interrupted by the timeout and is not scored. This does not prove the cost of a periodic swap or generalize to other prompts. Raw: `hot-audit/publication-*`, `hot-audit/residency-{controlled,final}-*`, and earlier `hot-audit/swaps-*`.

Next: decide whether residency is a numerical project or a parity project. A same-input replay cannot fix it by copying Q8 bytes: the pool needs Q8_K, while the existing GPU MMVQ path consumes Q8_1. Either qualify static placement end to end (aligned full logits, repeatability, 33-case task gate, 32K and serving) and keep it opt-in, or build and qualify a GPU Q8_K activation/dot path before calling placement a scheduling change. In parallel, an explicit-stream trace at fixed dynamic placement should locate the next unchanged-arithmetic GPU pre-work target. The corrected counter and the arm-isolated `decode_residency.py` are the measurement baseline; no default changed.

### GPU Q8_K path: assessment

The Q8_K/Q8_1 split is real, but a GPU Q8_K decode path does **not** need new arithmetic. The repository already contains exact kernels:

- `src/kolibri/kq_a1.cuh` has Q4_K × Q8_K and Q6_K × Q8_K dots that reproduce the CPU AVX2 summation order, including the Q6_K pair-scale subtraction.
- `src/kolibri/expert_stream_kernels.cuh` has tiled `es_q4k_gu_rows`/`es_q6k_rows`, and `es_swiglu_quant`, which reproduces the CPU SwiGLU expression and the CPU Q8_K bytes on device.
- `tests/kolibri/expert_stream_kernel_test.cu` compares those kernels with the CPU oracle bit for bit, including the end-to-end expert hidden bytes; it also checks the device SwiGLU+Q8_K against the host bridge.

The GGUF inspection confirms the needed coverage: all 50 layers use Q4_K gate/up; 25 use Q6_K down and 25 use Q4_K down.

**Scope of a bounded prototype:** add an opt-in `STRATA_KOLIBRI_SLOT_Q8K` resident path. Upload the existing CPU Q8_K activation once per layer, then for each resident selection run gate/up (`es_q4k_gu_rows`), device SwiGLU+Q8_K (`es_swiglu_quant`), and down (`es_q6k_rows` or `es_q4k_rows`) into `s.ey2`; misses stay on the CPU pool with the same Q8_K activation. No host round trip per expert is required.

**Main risk is launch cost and occupancy, not correctness.** The per-selection form is three kernels per resident pick, roughly 475 launches/token at the static 79% hit rate, versus about 150 now. A first prototype must measure whether that is cheaper than the current MMVQ-Q8_1 slot path. If it is not, a multi-selection A1/`es` kernel should follow before any promotion. Also required: zero-fill `s.ey2` for misses, keep the existing slot graph/compact paths disabled under the flag, and test the CPU pool's row-split path explicitly. Acceptance is byte-identical full logits for static versus dynamic placement, then speed and 32K/serving gates. This remains opt-in; no default is justified by the Q8_K analysis alone.

### Resident Q8_K decode prototype

`STRATA_KOLIBRI_SLOT_Q8K=1` uses the pool's gate/up activation, the existing Q4_K/Q6_K dot kernels and device SwiGLU + Q8_K hidden quantization. It reuses decode scratch, preserves merge order, leaves misses on the pool and requires eager one-queue explicit-stream decode. The first HIP run trapped in the tiled gate/up shuffle: the CUDA compatibility shim rejects partial masks. Native width-8 HIP shuffles fixed the fault without changing the row reduction. CUDA retains its masked shuffles.

The first HIP run trapped in the tiled gate/up shuffle: the CUDA compatibility shim rejects partial masks. Native width-8 HIP shuffles fixed the fault without changing the row reduction. CUDA retains its masked shuffles.

The remaining drift was a quantization-rounding defect, not the dots. At a resident pick whose gate/up outputs and host SwiGLU floats matched the CPU exactly, the device Q8_K differed in **2 of 584 bytes**. The recorded max, signed max, `iscale` and product matched; the product was exactly **35.5**, so `p + 12582912.f` was a tie. The CPU's magic-number add rounds ties to even (36); HIP with `--use_fast_math` rounded the same tie down (35). Both the standalone device quantizer and the device SwiGLU quantizer now use an explicit nearest-even conversion. Same-float bytes then matched **0/584**, and the resident replay's hidden and row checks passed.

With that fix, two counterbalanced 8K pairs at 93 slots and **704 MiB** reported free were **byte-identical static versus dynamic in both orders**, all 128 full-logit records, no KL or top-1 differences. Unprofiled speed was **30.54–30.59 tok/s dynamic** and **32.13–32.14 static**. The path is exact, but the per-selection form is still slower than the Q8_1 slot default because it launches three kernels per resident pick.

The opt-in `STRATA_KOLIBRI_SLOT_Q8K_BATCH=1` (with `STRATA_KOLIBRI_SLOT_Q8K=1`) now runs one gate/up, one SwiGLU+Q8_K and one down kernel per layer. The pick indexes its weight slot and output row independently; misses leave zero GPU rows for the existing merge. On RX 7800 XT, 93 slots and 704 MiB reported free at startup, the 512-prompt check matched 16 full-logit records against both per-pick Q8_K and batched dynamic placement. At 8K, batched dynamic, batched static, and the archived per-pick Q8_K output matched all 128 full-logit records byte for byte; outputs were finite. The batched static timing arms scored **36.61/36.62 tok/s**, versus **32.68/32.11** batched dynamic and **32.55/32.51** in two same-build, same-day dynamic Q8_1 controls run separately. Static prefill was 25.63 s in both timing arms; Q8_1 prefill was 25.82/25.84 s. No fresh PolyStrata prefill comparison. Raw: `hot-audit/q8k-batch-*`, `hot-audit/slot-q8k-*`.

The bitwise result is within the Q8_K path, not qualification against the current Q8_1 default. Keep opt-in. Next: verify serving lifecycle, 32K reserve and full logits, and qualify the Q8_K change relative to the shipping arithmetic before proposing promotion. Profile the batched static path before selecting another kernel optimization; it is still about 6.1 ms/token behind the archived 47.23 tok/s PolyStrata score. CUDA compile passed; CUDA runtime is untested.

### Separate Q8_K arithmetic screen, placement, then batching

On the same build, 8K prompt and 128 forced-logit records, the Q8_K versus Q8_1 arithmetic change was material: with frozen seeded residency in both arms, mean/worst KL was **0.276/8.640**, with **8/128** top-1 changes and worst reference rank **270**. With the same dynamic policy in both arms (which can react to routing), mean/worst KL was **0.174/8.493**, with **8/128** top-1 changes. The six-case task screen tied **6/6** (two math, two factual, one compilation-only code case, one 8K retrieval); this is not a task-quality qualification or a waiver for the logit drift. Within Q8_K, dynamic → static and per-pick static → batched static were independently byte-identical. No promotion. Raw: `hot-audit/q8k-qualification-8k` and `hot-audit/q8k-qualification-task-screen`.

The batched-static trace (`hot-audit/q8k-qualification-profile`) covers eight trailing decode intervals and 400 layer merges. Attention score plus softmax/value kernels summed to **7.81 ms/token**; the three resident expert kernels summed to **2.54 ms/token**. The last recorded GPU completion before each merge to merge-start gap summed to **7.54 ms/token** under tracing; it includes CPU work and dispatch/profiler overhead and is not an estimate of recoverable time. A separate counters run (`hot-audit/q8k-qualification-counters`) saw **79.1% hits**, **5.01 ms/token** CPU-pool work and **0.625 ms/token** GPU router publication. A direct pool-versus-merge probe (`hot-audit/q8k-qualification-merge`) measured **5.0 ms/token** in the CPU pool and only **1.0 ms/token** of GPU work still outstanding after the pool returned: the pool and the resident/shared GPU work are close, with the GPU carrying the later tail. Two attention controls were rejected: the existing single-pass `DEC_ATTN_DP` path and ordered loads for the sliding window were bitwise candidates but ran at **23.8–23.9 tok/s**, far below the 36.6 baseline. No default changed.

Next: full task-quality qualification for Q8_K versus Q8_1, then 32K reserve and serving lifecycle on the exact batched-static path. For speed, profile one layer’s merge and attention spans with the pool probe in place; the measured 7.8 ms attention block is the largest single target, but the existing alternate paths do not improve it. A fresh matched PolyStrata prefill comparison is still required. CUDA compile passed; CUDA runtime is untested.

## Passed, failed and not run

Passed:

- Both native gfx1101 builds and both serve-protocol smoke tests.
- 56 focused timing-runner/adapter tests.
- Two independent short default runs: finite, bit-identical full logits and IDs.
- Default graph versus explicit-off plain decode: bit-identical full logits and IDs on the same short history.
- Short KQ256/default and seven/eight-worker full-logit and history comparisons.
- Two short MMQ runs: finite, bit-identical same-arm full logits and IDs, with MMQ and decode graph markers required.
- 16 baseline timing runs; the diagnostic and experimental rows above.

Failed or rejected:

- Initial CMake configure without `/opt/rocm` in `CMAKE_PREFIX_PATH` could not find HIP. The explicit-prefix configurations passed.
- Initial test invocation used system Python, which lacks pytest. The repository virtual environment passed the focused tests.
- An initial in-process model hash exceeded its 180-second deadline. A later independent SHA256 completed.
- The original short chat fixture ended naturally after 42 tokens. The runner rejected that attempted 128-token timing. It was retained, not scored. The prose fixture then completed all baseline requests at 128 tokens.
- Bare full-project pytest was attempted twice and exited 3 during collection, not during a green test run. It reported 70 collection errors before `tools/kolibri/test_unpinned.py` parsed pytest's arguments at import and raised `SystemExit: 2`. The JUnit artifact records 71 collection/internal-error entries. Causes included 62 `tests.terminal` import failures, two `tests.tuning` import failures, missing `appium`, `filelock` and `torch`, two scripts treating `-q` as a filename, and one treating it as a URL. Every reported error is named in the local `project-pytest-errors.txt` inventory, with full traces in `project-pytest.xml`. No unrelated test or dependency was changed; the full project suite is not claimed green.

Not run:

- CUDA or SYCL qualification; API/server-path or desktop tests.
- A broad forced-history numerical campaign, higher-precision reference campaign or paired task-quality evaluation for MMQ or PolyStrata.
- Long-context full-logit/lifecycle qualification, graph capture-cost accounting, a third 32K pair, profile-based placement, or a new mixed-expert implementation in strateu.

## Evidence and next work

Local evidence is in `bench/kolibri-7800xt-20261125/` (currently untracked benchmark data, not a published artifact):

- `README.md`, `machine-and-model.json`, `model.sha256`, `build-status.txt`, configure/build logs and both CMake caches.
- `campaign.py`, `test_campaign.py`, test logs and generated prompt IDs.
- `runs/*.json`, `runs/*.log`, `measurements.csv`, `summary.json`.
- `project-pytest*.log`, `project-pytest.xml`, `project-pytest-errors.txt` for the full-suite collection failure.
- `repeat-strateu/`, `repeat-mmq-strateu/`, plain/KQ256/worker full-logit artifacts.
- `tune-shared.log`, the experimental gfx1101 tuning table and `mmq-exploratory-logit-screen.json`.
- `task2-512/`, `task2-matrix/`, `tune-actual-chunks.log`, `gfx1101-hipblaslt-actual-chunks.txt`, `repeat-mmq-actual/`, `repeat-pool-table-actual/`, `task2-ctest.log`, and the missing/wrong-table fallback logs.
- `task3-transfer-probe.csv`, `task3-build-probe*.log`, `task3-mmq-counters.*`, and `task3-trace/` for the unsuccessful profiler attempt.
- `accuracy-suite.json`, `accuracy-full-1/`, `accuracy-recheck-1/`, `accuracy-long-1/`, `accuracy-combined-1.json`, `accuracy-mmq-1/` and the accuracy logs; `kolibri-tokenizer/` holds the extracted GGUF tokenizer and chat template.
- `slots-auto-short-1.*`, `grouped-short-1.*` and their logs for the rejected existing GPU decode paths.
- `task1-short/`, `task1-8k/`, `task1-32k/` (five, five and three alternating pairs), `task1-*-console.log`, `task1-batches-status.txt`; `diag-pool-*/` sampler evidence; `task1-short-failed-recursion/` for the rejected first attempt.

The original server remains stopped and the watchdog held; this campaign did not restart it.

## Strateu performance repair implementation plan

> **For agentic workers:** use `superpowers:executing-plans` to execute these tasks sequentially. This document does not authorize delegation or default changes. Task 1, the diagnostic part of Task 2, the copy-ceiling part of Task 3 and both baseline/MMQ accuracy gates were executed on 26 November 2026; their evidence is recorded below. MMQ layer-by-layer attribution, the remaining Task 3 work and Tasks 4–6 remain pending. Checkboxes reflect execution state.

**Goal:** close the measured RX 7800 XT prompt and decode gaps while preserving model fidelity and the unchanged release path.

**Architecture:** keep the current CPU-pool and decode-graph path as the regression control. Develop GPU prefill and mixed GPU/CPU experts as separate opt-in arms. Separate arithmetic changes from scheduling changes, and qualify each against its own declared reference before considering promotion.

**Tech stack:** C++20, HIP/ROCm 7.2.2, existing CUDA-shaped kernels and HIP compatibility layer, hipBLASLt, Python benchmark and accuracy tools, CMake/CTest.

**Spec:** the measurements above, [Kolibri accuracy policy](../KOLIBRI_ACCURACY_POLICY.md), [decode gates](../KOLIBRI_DECODE.md), and [preview status](../KOLIBRI_PREVIEW.md). The older [gap analysis](../KOLIBRI_PERF_GAP_POLYSTRATA.md) is background, not a same-hardware baseline.

### Decisions and priorities

| Priority | Work | Why it comes here | Exit evidence |
|---|---|---|---|
| P0 | Reproducible controls and forced-history comparison | Pool prompt timing varies; the MMQ screen is not qualified | Repeatable controls, aligned full distributions and declared timing conventions |
| P1 | Explain MMQ numerical differences | A measured 1.48x prefill candidate already exists, but cannot be promoted | First differing boundary identified; bug fixed or numerical qualification kept separate |
| P1 | Mixed GPU/CPU routed experts for decode | PolyStrata falls from about 44.5 to 23.1 tok/s without GPU experts | Opt-in prototype with correct partitioning, overlap and separately qualified arithmetic |
| P2 | GPU prefill staging and transfer efficiency | MMQ still reads 8K at about 167 tok/s against PolyStrata's 232 | Profile-backed change with fresh controls and the appropriate accuracy gate |
| P2 | Remaining FP16 long-context cost | CPU-only paths still differ at 8K; KV precision was already matched | Measured phase attribution and a gated fix, not an assumed KV bottleneck |
| Deferred | KQ256 default, worker default, Q2_K, q8 KV, prompt lookup | CPU trials were inconclusive; the others change this campaign's model or semantics | Separate evidence and scope before reconsideration |

The recommended approach is to improve GPU expert execution, not to replace working decode graphs or chase small CPU changes first. CPU-only tuning is a lower-risk alternative but showed no consistent gain here. Lower precision and speculation may be useful separate projects, but would stop being the matched Q4_K_M / FP16-KV / no-speculation comparison.

Observed PolyStrata rates are comparison targets, not promised strateu outcomes. Do not add the estimated gains of independent arms or promise that an optimization will reach those rates.

### Global constraints

- Preserve the Q4_K_M file, hashes, prompt IDs and context allocations for the main campaign.
- An unchanged-arithmetic arm requires finite, bit-identical full logits on identical forced histories. Matching greedy IDs is insufficient.
- Moving an expert between CPU and GPU is a numerical change unless full equivalence is actually demonstrated. Placement that changes the computing unit is not scheduling-only.
- Numerical changes remain experimental and opt-in. Agree fidelity criteria, task-regression margins, sample sizes and decision rules before qualification runs. Default promotion needs explicit approval.
- Preserve existing pool and MMQ gate expectations. Never overwrite golden results to make a candidate pass.
- Separate diagnostics from unprofiled speed runs; separate load, prefill, graph capture and steady decode.
- Build every affected backend before review. A successful compile is not runtime qualification; unavailable hardware is reported as not tested.
- Agree the scope in an issue before a large mixed-expert feature or refactor. Keep each change independently reviewable; no automatic commits or publication are part of this plan.

### Review focus

1. Unsupported tuning table, backend or library version must not masquerade as active MMQ (Tasks 1–2).
2. Non-finite logits, divergent forced histories or early EOS must not become a scored fixed-length run (Tasks 1–2).
3. Zero, partial and full GPU residency must compute every routed pick exactly once, retaining router weighting order (Task 4).
4. Eviction, reset, reuse, cancellation and teardown must not race an in-flight copy, kernel or CPU worker (Tasks 4–5).
5. Context-window wrap, chunk tails and the actual 40-window/10-full pattern must be tested rather than inferred from stale documentation (Tasks 2 and 6).

### Task 1: make the comparison reusable and quantify control noise

**Files:** promote the campaign driver into new `tools/kolibri/compare_engines.py` with new `tools/kolibri/test_compare_engines.py`; reuse `tools/kolibri/decode_bench.py`. Keep original raw records immutable. Update this report with subsequent batches.

**Interface:** the driver accepts both binary paths, one model path, one token-ID file, generation count, context, thread count, per-arm environment and output directory. It writes per-run commands, hashes, path markers, raw logs, timings and a summary; it never changes an engine default.

- [x] Write failing tests for the two documented `DONE` layouts, incorrect fresh-token counts, non-finite durations, early EOS, missing activation markers and output-directory collisions. Reuse the existing runner's bounded process cleanup rather than building another protocol reader.
- [x] Generalize the tested campaign adapter without hard-coded machine/model paths. Preserve PolyStrata's raw counters; do not equate them with strateu's phase accounting.
- [x] Run `.venv/bin/python -m pytest tools/kolibri/test_compare_engines.py tools/kolibri/test_decode_bench.py -q`; require all focused tests to pass. Report broader suite failures separately.
- [x] On separate diagnostic runs, record per-thread affinity, CPU clocks, temperatures, host load, major faults, memory placement and GPU clocks while reproducing the variable pool prefill. Use this to test one concrete cause at a time; do not change the governor, thread count and chunk size together.
- [x] Re-run at least five alternating short and 8K pairs and three 32K pairs for the final comparison. Include all ranges and paired latency changes. If the control is still noisy, report its spread and do not claim small gains. Retain both engine-reported timings and token-pipe intervals.

**Task 1 result:** `tools/kolibri/compare_engines.py` and its tests are in place; the fresh controls are recorded under “Task 1 fresh controls” below. The first batch attempt exposed a parser-recursion defect in the new driver; a regression test was added, the parser reference fixed, and all focused tests passed before the successful batches ran. The failed output directory is retained as `task1-short-failed-recursion/`.

**Deliverable:** a portable, tested comparison command and a fresh control ledger. Fixing unrelated pytest collection is a separate problem, not an engine-performance patch.

### Task 2: diagnose and qualify the GPU-prefill numerical path

**Files:** `src/kolibri/kolibri_engine.cu`, `tools/hip/tune_hipblaslt.cpp`, existing `tools/kolibri/parity.py`, `kl.py`, `klcmp.py`, `check_repeat.py`, `pf_gate.sh`, and `tests/kolibri/expert_stream_kernel_test.cu`. Add a focused regression test at the boundary actually found to be wrong; do not invent a fix before locating it.

**Inputs:** identical prompt IDs and explicit `--force` continuation IDs; complete logits from the pool, MMQ candidate and a documented trusted reference where available. Never compare KL on divergent generated histories.

- [x] Compare three safe arms: pool without tuning, pool with the local direct shared-GEMM table, and MMQ with that same table. This separates shared-GEMM effects from routed-expert effects. A missing/mismatched table must be detected as an inactive arm, not bypassed.
- [x] Start with the existing eight-step fixture that showed the discrepancy, then add mixed Q4_K/Q6_K layers, prompt lengths 16/511/512/513, chunk-tail shapes 510/511/512 and 8K/32K histories. Record logit error percentiles, worst cases, KL and ranking changes versus the reference margin.
- [ ] On diagnostic-only runs, compare aligned shared gate/up outputs, routed outputs, weighted MoE output, residuals and KV state layer by layer. Reuse existing capture/parity facilities only where their supported path matches; the current CPU stream-capture hook explicitly rejects MMQ and must not be treated as an MMQ oracle. **Not run:** no supported prefill router-pick trace exists in this path, so this remains the main attribution gap.
- [x] If a stale-buffer, indexing, synchronization or library-dispatch bug is found, first add a reproducer that fails, make the smallest opt-in fix, then require the reproducer and original pool gates to pass. If the difference is expected arithmetic, retain a numerical qualification project instead of pretending it is bitwise.
- [x] Run same-arm repeatability plus first-use/replay/reset/reuse/cancellation tests. Synthetic tuner parity is necessary evidence for its operation, not a substitute for model fidelity.
- [x] Before any qualification pass/fail decision, obtain approval for fidelity and paired task-quality criteria. Evaluate coding, reasoning, factual answers and long-context retrieval on held-out prompts. Do not choose limits from the observed 0.0304255 KL sample. **Criterion approved: strict `strateu_accuracy >= polystrata_accuracy`; baseline passed 32/33 vs 32/33 and MMQ passed 32/33 vs 32/33 on the fixed 33-case suite.**

**Task 2 result:** the table and the MMQ expert path are both numerical changes; all tested arms are deterministic and missing tables fall back correctly. No definite correctness defect was proven, so no engine fix was made. The MMQ arm passes the operator's strict 33-case accuracy gate, but the suite is a screen rather than a general quality proof, and the layer-by-layer attribution is still open.

**Deliverable:** an explained discrepancy and either a regression-tested correctness repair or an explicitly unqualified numerical candidate. A passing speed arm alone does not complete this task or permit a default flip.

### Task 3: profile and improve GPU-prefill staging

**Files:** `src/kolibri/kolibri_engine.cu`, `src/kolibri/expert_transfer.cu`, `src/kolibri/expert_stream.cu`; existing `tools/kolibri/transfer_probe.cu`, `expert_stream_kbench.cu`, and `tests/kolibri/expert_transfer_test.cu`.

**Reference:** keep a fixed MMQ arithmetic implementation while testing scheduling changes. Such a scheduling arm can be bit-identical to MMQ while still inheriting MMQ's unqualified status relative to the pool.

- [ ] Profile dense products, shared expert, routed gate/up, routed down, transfer, scatter and synchronization separately. Establish whether the remaining 8K cost is transfer, kernel occupancy, arithmetic or serialization before changing it. **Not completed:** no working kernel trace for this engine; copy ceiling measured, phase attribution still missing.
- [ ] Measure actual pinned-copy throughput on this RX 7800 XT: individual expert blobs versus contiguous 128 MiB staging, then copy/compute overlap. Do not reuse the T4's 5.7–6.1 GB/s number as this machine's link bandwidth. **Copy ceiling measured; overlap not measured.**
- [ ] Write failing transfer tests for partial final groups, mixed formats, non-divisible row counts and reuse of an in-flight staging buffer. Extend `kolibri_expert_transfer_test` rather than relaxing it.
- [ ] Implement only the measured bottleneck's remedy, behind an opt-in switch: for example bounded double-buffering if copy serialization is established. Preserve buffer ownership until its completion event; do not assume a successful enqueue means a copy is finished.
- [ ] Build and run `kolibri_expert_transfer_test`; require finite, bit-identical forced-history logits against the fixed arithmetic arm for scheduling-only changes. Any different accumulation, quantization or tensor kernel returns to Task 2's numerical track.
- [ ] Run fresh alternating controls with both the same arithmetic and the same tuning table. Publish prefill, capture and decode separately, including any regression. No throughput estimate is accepted in place of a run.

**Deliverable:** one profile-backed prefill improvement, or an explicit rejected hypothesis with its measurements. Do not widen the gfx1101 default merely because its table loads.

### Task 4: prototype mixed GPU/CPU experts for decode

**Files:** proposed new `include/strata/kernels/kolibri_expert_partition.hpp`, `tests/kolibri/expert_partition_test.cpp`, and `tools/kolibri/mixed_expert_probe.cu`; register host/probe targets in `CMakeLists.txt`. Subsequent opt-in integration touches `src/kolibri/kolibri_engine.cu`, `src/kolibri/expert_transfer.cu` and existing slot storage. Inspect PolyStrata at `~/develop/PolyStrata/engine/src/poly/engine.cpp` as a reference, not an assumed drop-in implementation.

**Proposed interface:** a pure partition helper consumes a layer's ordered picked expert IDs and residency mask, and returns disjoint CPU/GPU lists of original selection indices. Weighting/scatter uses those original indices. The first prototype uses an immutable placement map; adaptive swapping is a later task.

- [ ] Agree the feature scope and graph/worker ownership design before modifying the engine. Define which thread owns the GPU stream, which events publish completion, and which allocation lifetimes extend through teardown. **Open: existing slot/grouped paths were measured and rejected because they lose graph replay.**
- [x] Write failing host tests for all-CPU, all-GPU, mixed, empty, invalid-ID and nonresident picks. Assert exact coverage with no duplicates or dropped picks and original reduction order. Implement the partition helper, then run its new `kolibri_expert_partition_test` CTest target.
- [x] Build a bounded probe that uses the existing CPU and GPU expert arithmetic on the same selections. Measure CPU-only, GPU-only, serialized split and overlapped split at identical residency. Report the real cache-hit distribution rather than assuming table residency equals routed-pick residency. **Measured with pool, grouped and slot arms; slot hit rate 27,049/38,400 (70.4%).**
- [x] Add an explicit experimental mixed mode only if the probe supports it. Start with a fixed map and no eviction. Keep the existing no-pin/CPU refusal intact for incompatible configurations; merely deleting that refusal does not implement safe mixing. **Opt-in slot overlap and batched selected MMVQ; default remains the CPU pool.**
- [ ] Preserve default pool/graph behavior when the mode is unset. Mixed mode must either integrate correctly with graph replay or explicitly report its own supported replay path; silently losing the graph can erase the gain. **Open blocker: mixed mode still reports `decode acceleration off`.**
- [ ] Test first-use, replay, zero/full residency, mixed Q4_K/Q6_K, cancellation, reset and teardown. GPU launches issued by a worker must select the correct device and obey explicit stream dependencies.
- [ ] Treat CPU/GPU expert arithmetic as numerical unless bitwise equivalence is demonstrated. Run aligned full-distribution and task-quality qualification separately from speed. Measure three fixed residency budgets before adding an adaptive policy.

**Deliverable:** a correctly partitioned, bounded, opt-in mixed-expert prototype with measured overlap and honest qualification status. This is the main decode-development track, not a promise of 45 tok/s.

### Task 5: add placement learning and prefetch only after the fixed split works

**Files:** `include/strata/kernels/kolibri_hot_policy.hpp`, `src/kolibri/expert_transfer.cu`, `src/kolibri/kolibri_engine.cu`, `tests/kolibri/hot_policy_test.cpp` and transfer/lifecycle tests.

- [ ] Extend tests first for a cold profile, deterministic ties, budget boundaries, stale profile entries and an expert still in use when eviction is requested. Build/run `kolibri_hot_policy_test` and `kolibri_expert_transfer_test`.
- [ ] Add a versioned profile seed and bounded lookahead copies, retaining a fixed-map arm for attribution. Copying an expert ahead does not justify changing router picks; next-layer selections must not be claimed known before that layer routes.
- [ ] Defer eviction until outstanding CPU/GPU uses complete. Bound staging/cache memory and preserve cancellation/reset ownership rules.
- [ ] Compare learned placement against the same mixed implementation with a cold fixed map on held-out conversations. Record hit rate, transferred bytes, stalls and wall time rather than hit rate alone.
- [ ] For a fixed computing unit and arithmetic, require bit-identical forced-history logits. If the new residency policy moves work between CPU and GPU, qualify it as numerical too; do not label that placement-only.

**Deliverable:** measured transfer hiding or better placement on top of an already working mixed path, with no unsupported safety exemption.

### Task 6: address residual long-context cost and make the promotion decision

**Files:** `src/kolibri/kolibri_engine.cu`, `include/strata/core/geometry.hpp`, `include/strata/core/family_layout.hpp`, `tests/kolibri/decode_rollover.cu`, existing reuse/gate tools, and `docs/KOLIBRI1.md`.

- [ ] Add/extend a metadata regression asserting 40 sliding and 10 full layers for the validated 50-layer four-to-one pattern. Correct the stale 39/11 documentation and derived KV-size statements from the actual geometry; do not change a correct runtime to match prose.
- [ ] With FP16 KV unchanged, profile attention, KV reads/mirrors, shared expert, routed expert and host wait at 512, 8K and 32K. Use fixed histories and placement to separate attention growth from different expert traffic. Measure capture warmup separately from steady replay.
- [ ] If a scheduling/layout bottleneck is found, add a failing wrap/reuse test before a minimal opt-in fix. Verify full logits at 511/512/513 boundaries, long window wrap, real prefix reuse, reset and cancellation. No approximate attention or q8 KV belongs in this arithmetic-preserving task.
- [ ] Re-run the complete same-day comparison from Task 1, the appropriate prefill/decode/reuse gates and the agreed numerical/task-quality campaign for any numerical arms. Explicitly list unavailable backends and failed tests; the current broad pytest collection failure cannot be called a pass.
- [ ] Promote only an arm that passes its correctness and qualification requirements, is measured faster on this hardware, has no unaccepted regressions and receives explicit default-change approval. Otherwise ship it opt-in or reject it. Update this report with measured results, not projections.

**Deliverable:** a release decision backed by measurements and accuracy evidence. Retain the existing default whenever the evidence is incomplete.

### Recommended execution order and stopping rules

1. Task 1, then the diagnostic portion of Task 2. This establishes reliable comparisons and prevents optimizing an unexplained numerical defect.
2. Task 3 for the existing GPU-prefill arm and Task 4 for the larger decode gap, as separate reviewable work items. Neither may promote unqualified arithmetic.
3. Task 5 only after fixed mixed execution is correct and useful; Task 6's profiling can inform earlier work, but promotion is last.

Stop a candidate immediately on non-finite values, races, stale output, dropped experts or unexplained same-arm variability. If a numerical path cannot meet the agreed quality criteria, keep the pool and pursue a different implementation; speed is not permission to accept accuracy loss. Do not change CPU defaults on the inconclusive measurements already recorded.

This is the next-work plan, not a claim that these changes have been implemented or that their performance gains are known.

### Default attention tile (2 December 2026)

The default `STRATA_KOLIBRI_ATTN_TILE_ROWS` is now **32** (48, 64, 96 and 128 remain explicit controls). The change is byte-identical to shipping Q8_1 on the tested forced histories: 8K docs, the six-segment 8K matrix (8,196 rows), 32K/512 and 32K/1024. The best-powered 12 runs in six pairs 86-slot decode block measured +0.644 tok/s (95% CI −0.026 to +1.313; 23.258 → 23.902); the 89-slot replication was −0.88%, so no reproducible decode gain is claimed. Static prefill was 26.572 versus 26.316 s. The original 1% prefill gate failed; the merge uses the user-authorized post-hoc 4.0% gate, whose measured upper bound is 3.535%. This is not a 1% pass. Static 86-slot serving passed 850.2 MiB continuous reserve, reset/replay and active EOF; dynamic 87-slot reset exactness and auto-fit/88-slot reserve (674/698 MiB) failed. Q8_K+packed is not merged and remains unqualified. The report is `bench/kolibri-7800xt-20261125/hot-audit/goal-report.md`; source commit `ce03226c`, merge `c2c6ea64`.
