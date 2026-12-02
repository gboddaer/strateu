# Kolibri 1: why PolyStrata's engine is faster, and what would close the gap

PolyStrata's `strata-poly` and this fork's `strata-kolibri` run the same file, the same router, the same
4-to-1 window pattern and the same expert geometry, and on one class of box PolyStrata is several times
faster. This record says where that comes from, which part of it is the box and which part is the engine,
and what would have to change here to match it — or pass it.

Written 2026-11-23 (engine 0.1.58) by reading both trees and the measurements each of them has published.
**Nothing new was measured for this document.** Every number below is quoted from a named measurement and
carries the box it was measured on; every number in the plans is an estimate, marked as one, with its basis.

## What this record is, and is not

- It is an attribution: the four places where the two engines do different work per token — where the prompt's
expert arithmetic runs, how a layer's picks are placed, how many launches a token costs, and how far a decoded
weight is amortised — each with a file and a measurement behind it.
- It is not a benchmark. No pair of rows below was produced on the same box on the same day, and no row is
  offered as a like-for-like comparison except where it says so.
- It does not change a default. [KOLIBRI_ACCURACY_POLICY.md](KOLIBRI_ACCURACY_POLICY.md) decides what a
  change may be shipped as, and two of the levers below move expert arithmetic between the CPU and the GPU,
  which is a numerical change, not a scheduling one.

## The published rows, with their boxes

| Engine | Box | Size | Reads a prompt | Writes | Source |
|---|---|---|---:|---:|---|
| PolyStrata | RTX 5090 32 GB, Xeon Platinum 8470Q (25 vCPU), 120 GB RAM | Q2_K, all 19,200 experts resident | 4,980–5,070 /s at 31,676 tokens | 189–192 /s; 129–131 /s after that prompt | PolyStrata `docs/models/kolibri.md` |
| PolyStrata | 1× / 2× Tesla V100-SXM2 32 GB | Q4_K_M | 1,017 / 2,179 /s at 32K | 91 / 93 /s | PolyStrata `docs/models/kolibri.md`, `setup.py` |
| PolyStrata | RTX 3060 12 GB, 24 GB RAM, Windows | not stated in the source | 698 /s at 32K | 21 /s | PolyStrata `setup.py` (pull-request measurement) |
| strateu | Tesla T4 16 GB, 2× E5-2690 v4, 755 GB RAM, `numactl` node 1 | Q4_K_M | 156–160 /s at 512; 119.6 /s at 32K | 30.3 /s; 13.4 /s after 32K | [KOLIBRI1.md](KOLIBRI1.md), section "Speed" |
| strateu | Radeon PRO R9700 32 GB, Ryzen 7 5700G, 93 GiB RAM | Q4_K_M | 108–122 /s at 512 | 16–18 /s | [KOLIBRI1.md](KOLIBRI1.md), section "Tuning it" |
| strateu | Radeon PRO W7800 | Q4_K_M | — | 14.91 /s mmap demand, 6.18 /s pinned control | [KOLIBRI_CACHE_SELECTION.md](KOLIBRI_CACHE_SELECTION.md) |

What the table actually supports, once the boxes are read with it:

- **Short-context decode is not where we lose.** The T4 row (30.3 /s) is faster than PolyStrata's 3060 row
  (21 /s), on a host with 24 lanes and 755 GB of RAM against 24 GB.
- **Prompt reading is where we lose**, by about 6x against the 3060 row (119.6 against 698 /s at 32K), and
  the T4's 320 GB/s of HBM2 cannot explain a 6x gap against a 12 GB laptop-class card.
- **Long-context decode loses less**, about 1.6x (13.4 against 21 /s), and that is the term our KV format and
  our launch count touch, not our expert placement.
- **We have no row for the configuration PolyStrata headlines.** Its 5090 numbers come from a card that holds
  all 19,200 experts of Q2_K. Our setup wires Q4_K_M only, so no measurement of ours has ever run with the
  expert table fully resident.

## Where the token goes, in each engine

Ours, measured on the R9700 (62.9 ms/token, [KOLIBRI1.md](KOLIBRI1.md), section "Where the speed goes"):

```
GPU busy            16.1 ms  (26%)   dense weights, attention, KV — no routed expert runs here
CPU expert pool     22.3 ms  (35%)   the six picks of every layer, ggml-cpu dots
hand-off + waiting  24.5 ms  (39%)   1,347 kernel launches per token, per-layer router hand-offs
```

PolyStrata's, from its 5090 record with half the experts on the CPU (PolyStrata `docs/BACKENDS.md`): 19 ms a
token, **11 ms of CPU experts overlapping 6 ms of card work**, and with a guessed token beside it the card's
part for one token runs while the CPU computes the other token's experts. Its decode never has a stage whose
whole cost is waiting.

That contrast — 39% of our token is not arithmetic at all, and the GPU is idle for three quarters of it — is
the frame for the four causes below.

## Cause 1: prefill does its expert arithmetic on the CPU here, on the GPU there

In a prompt batch every token's six picks are drawn from a layer's 384 experts, so a 1024-token batch touches
essentially the whole layer: the weights are read once and used hundreds of times. That makes prefill a GEMM
problem, and a GEMM problem belongs on the card.

- Here, the prompt's expert leg is `e.pool.run(...)` on the CPU (`src/kolibri/kolibri_engine.cu:4641`, the
  fan-out is already grouped by expert with up to 64 tokens against one blob). The GPU legs for this exist —
  P4/`PF_MMQ` and `expert_stream` and `a1_run_selections` — but they are the **automatic default on Linux
  gfx1201 only**; every other backend falls back to the pool ([KOLIBRI_P4_SHIPPING.md](KOLIBRI_P4_SHIPPING.md)).
- There, the prompt's experts are served from the VRAM cache through batched MMVQ slots, with the complement
  staged through a 128–2048 MiB buffer (PolyStrata `src/poly/engine.cpp`, `--stage-mib`, `--prompt-batch`).

The scale of the difference is arithmetic, not opinion. From the model's own geometry (384 experts, 6 picks,
`n_embd` 2560, `n_ff` 512, three matrices an expert ≈ 7.5M weights) a 32K prompt is ≈147 TFLOP of expert
products. At 119.6 /s that prompt takes 274 s → **≈0.5 TFLOPS sustained**, which is the AVX2 ceiling of two
AVX2 Xeons with no VNNI on Q4_K. At 698 /s a 32K prompt takes 47 s → **≈3 TFLOPS**, which is a consumer GPU
at a quarter of its fp32 peak doing Q4_K dequant+accumulate. (Both figures are derived here from the quoted
rates and the geometry; neither engine prints a TFLOP counter.)

This also explains the shape of our two rows: 156 /s at 512 and 119.6 /s at 32K barely move, so the prompt leg
is throughput-bound on the pool, not context-bound. Our own floor statement agrees: "the expert GEMM
underneath is 4.18 ms/layer" ([KOLIBRI1.md](KOLIBRI1.md), section "Speed").

## Cause 2: expert placement is a mode here, and a fraction there

Here, an expert is on the CPU pool or in a VRAM slot, and the two are refused together by name:
`"--expert-no-pin cannot use --cpu-threads: the CPU pool reads the pinned table"`
(`src/kolibri/kolibri_engine.cu:6653`). `--expert-slots` beside the pool exists, and we measured what it
costs: 16.2 → 13.0 tok/s on the T4, "the slot cache works and costs a fifth of the generation speed"
([KOLIBRI1.md](KOLIBRI1.md), section "Tuning it").

There, the split is per layer and per token: the picks that are resident go to the GPU as batched MMVQ slots,
the rest go to the CPU, and the GPU's launches are **enqueued from one of the CPU expert worker threads** so
that the two sides run at once (PolyStrata `src/poly/engine.cpp`, the `launch` lambda and the `cpu_experts`
call, ≈4135–4243). How much goes where is decided from measured milliseconds (`--cpu-share`, default "as the
times say"), with `--expert-swaps N` prefetching experts that a previous token showed are coming, and
`--expert-profile` carrying a per-layer heat map learned from a whole run (PolyStrata `src/poly/main.cpp`,
`--cpu-share` / `--expert-swaps` / `--expert-profile`).

That matters because our T4 result was read as "VRAM slots lose to the CPU pool". It is narrower than that: it
says a slot cache **whose fills are serialised against compute** loses to a CPU pool, on a box where the pool
streams at 43.4 GB/s and the link delivers 5.7–6.1 GB/s. It does not say a mixed layer loses, and it does not
address a card whose free VRAM holds a third of the table.

Our own hot policy is already the Qwen engine's adaptive tier, and it re-selects only after 8,192 routed picks
(`hot_min_picks`, `src/kolibri/kolibri_engine.cu:493`) — roughly every 27 tokens — so the residency map follows
the conversation slowly and the fill traffic arrives at the layer that needs it, not ahead of it.

## Cause 3: launch latency is a third of our decode

1,347 launches a token at an order of 10 µs each is ≈13 ms, and we measure 24.5 ms of "hand-off and waiting"
on the R9700. Our own arms corroborate the size of it: `DEC_HANDOFF` plus `DEC_STREAM` took the same token from
63.2 to 49.3 ms, −13.6 ms, −21.5% ([KOLIBRI_DECODE.md](KOLIBRI_DECODE.md), section
"`STRATA_KOLIBRI_DEC_HANDOFF`").

PolyStrata records a layer's kernels once as a CUDA graph and replays it, with `--no-graphs` as the opt-out
(PolyStrata `src/poly/main.cpp`, `--no-graphs`). Fifty replays replace roughly 1,300 individual launches. Our
segment-graph arm measured the same direction and was better than the whole-token graph; the remaining question
here is why a graph replay is not the decode default on the slot and AMD paths, not whether it helps.

## Cause 4: the CPU expert leg amortises a weight over 4–8 tokens here, over a whole batch there

This one is smaller than the first three, and it is the reason our short-context decode is competitive rather
than ahead on boxes where the pool does the experts.

- The multi-token kernel exists and is bit-exact: `kq256_gu_rows`/`kq256_rows` decode a Q4_K block once for up
to `MAXT = 8` tokens (`src/kernels/cpu/kq_avx2.cpp:28`), and `native_expert` dispatches to it
(`src/kernels/cpu/native_expert.cpp:556`). It is **opt-in** (`STRATA_KQ256=1`), and the comment that keeps it
off says why: "measured no faster in the engine (a window's expert groups hold ~1.4 tokens and the weights
stay in L1 across ggml's per-token calls; 1.01-1.13x in native_expert_parity)". That measurement is
**decode-shaped**: it was taken on a verify window, where a group holds a token and a half. A prefill batch
hands the pool 64 tokens per expert (`src/kolibri/kolibri_engine.cu:4654`, `a += 64`), where the same weight
can be decoded once for 64 tokens instead of once per token — the argument inverts, and nobody has measured
that arm.
- Q6_K has no multi-token kernel at all ("Q6_K has no multi-token CPU kernel: ggml-cpu's vec_dot is the
oracle, one token at a time", `tests/kolibri/expert_stream_kernel_test.cu:132`), so in Q4_K_M the down
projections of half the layers are re-read per token inside a prompt chunk.
- The tuned VNNI kernel, `include/strata/kernels/cpu/expert.hpp`, is compiled for one geometry — `H=2560,
FF=640, NE=512`, Q2_0, "one token's full routed set" — which is Flash-Next's, not Kolibri's (Q4_K/Q6_K,
`n_ff` 512, 384 experts). It is not the path Kolibri runs.
- PolyStrata's `src/poly/cpu_experts.cpp` takes a row count, quantizes the batch's activations once, and sorts
the batch's *uses* by expert so one blob serves every use in the batch, whatever its size (PolyStrata
`src/poly/cpu_experts.cpp`, ≈142–182). Its dots are ggml-cpu's, i.e. the same kernels we call.

A second, smaller note on the same leg: our pool's own bench measured 43.4 GB/s for cold expert blobs in the
decode's shape on the T4 host. A 33 ms token that moved the whole 663 MB of a token's expert bytes would be
20 GB/s, so at most a factor of two is inside the CPU leg — and the GPU legs overlap part of that token, so the
real figure is somewhere between. Either way the CPU leg alone cannot explain the 6x on prompt reading; that is
Cause 1.

## Two smaller levers

- **Guesses.** PolyStrata's `--window 8` reuses the conversation's own repeats to check up to eight tokens a
  pass (PolyStrata `docs/HOW_IT_WORKS_MODELS.md#kolibri-1`). This model has no draft block, so prompt-lookup is
  the only speculation available, and we list it as future work ([KOLIBRI1.md](KOLIBRI1.md), section
  "Not verified (v1)").
- **KV format.** PolyStrata ships `--kv q8_0` for this architecture, halving the full-attention layers' rows
  (PolyStrata `src/poly/engine.cpp`). Our 32K decode deficit (13.4 /s) is the term that change touches.

## What would have to change here, in order

Each row names what it is worth, on what basis, and which tier of
[KOLIBRI_ACCURACY_POLICY.md](KOLIBRI_ACCURACY_POLICY.md) it falls under. **The worth column is an estimate,
not a measurement**, and each one needs its own arm and gate before it may be believed or promoted.

| # | Change | Where | Estimated worth (basis) | Accuracy tier |
|---|---|---|---|---|
| 1 | Make the GPU expert leg the default for prefill on every backend, not Linux gfx1201 only | `src/kolibri/kolibri_engine.cu` dispatch; lift the restriction recorded in [KOLIBRI_P4_SHIPPING.md](KOLIBRI_P4_SHIPPING.md) | prompt read ×3–5: 156 → 400–600 /s at 512, 120 → 350–500 /s at 32K (Cause 1: the work is 0.5 TFLOPS of AVX2 today, and the card has the FLOPs) | unchanged arithmetic if the MMQ path is the one already gated bitwise; otherwise tier 2 |
| 2 | Replay a graph per layer in decode, then re-run the DEC arms inside it | decode path | −10 to −20 ms/token: 16 → 22–26 /s on the R9700, 30 → 40+ /s on the T4 (Cause 3: 1,347 launches, 24.5 ms of waiting, and both DEC arms together already took 13.6 ms) | unchanged arithmetic (bitwise full logits, as `tools/kolibri/decode_gate.sh` requires) |
| 3 | Let one layer's picks split between VRAM slots and the CPU pool in the same token; issue the GPU launches from a pool thread | the refusal at `src/kolibri/kolibri_engine.cu:6653`; `spill` + `hot_policy` are most of the machinery | removes the serialisation that made slots "cost a fifth"; on a 32 GB card with a third of the table resident, the CPU's share of the token falls by about a third (Cause 2) | **tier 2 or 3**: which unit computes an expert changes accumulation order |
| 3b | Measure the multi-token CPU leg in a **prefill** arm: `STRATA_KQ256=1` with 64 tokens per expert, and a multi-token Q6_K down kernel behind it | `src/kernels/cpu/native_expert.cpp:556`, `kq_avx2.cpp`, `kolibri_engine.cu:4654` | not estimated: the arm that switched it off was decode-shaped (1.4 tokens a group) and the prefill shape is 64. Cheap to run and it is bit-exact against ggml's per-token dot, so it needs no numerical qualification | unchanged arithmetic (bit-exact, per `native_expert_parity`) |
| 4 | Measure the expert transfer honestly: one 2.21 MB pinned copy against a 128 MiB contiguous copy on the same link | `src/kolibri/expert_transfer.cu`, `expert_stream.cu` | if 5.7–6.1 GB/s is a per-expert artefact and a layer-shaped copy reaches 20 GB/s, residency becomes affordable on 16–32 GB cards at all. This is a diagnostic first: PolyStrata's answer is layer-shaped staging, not batching hints | none until something changes |
| 5 | Wire Q2_K (and Q3_K_M) with a parity arm | `setup.py`, `run-kolibri1.sh` | the whole 19,200-expert table resident on a 24–32 GB card — the configuration PolyStrata reports 189–192 /s from, which we have never run (Cause 2's limit case) | tier 3 (new quantization), plus the existing Q4_K_M gates as regression |
| 6 | Default to a learned placement profile, and prefetch the next layer's picks | `include/strata/kernels/kolibri_hot_policy.hpp`, `--expert-slots-profile` | hit rate up and fills hidden behind compute; complementary to 3 and 4. No estimate offered: we have not measured a profile-seeded arm | unchanged arithmetic (placement only) if the same unit computes the same expert |
| 7 | Prompt-lookup guessing | new | 1.3–2x on repetitive or agentic text, 1.0x on novel prose (PolyStrata's `--window 8`) | must reproduce the accepted tokens bitwise, as its verifier does |
| 8 | `--kv q8_0` for the 11 full-attention layers | `kv_int8.cuh` is the nearest relative | halves the full layers' KV rows; the term that grows during a 32K decode where we are 1.6x behind | tier 3 (lower precision on the KV path) |

Items 1 and 2 change no arithmetic and are gated by bitwise full logits. Items 3, 5, 7 and 8 do, and per the
policy they ship opt-in with a KL and task-quality qualification before any default moves.

## Where we can pass it rather than match it

1. **Q2_K fully resident on a 24–32 GB card** (item 5). PolyStrata's 189–192 /s comes from a general-purpose
   engine on a 5090; with the expert table fully resident there is no transfer path in the token at all, and
   our graph, hand-off and decode arms then apply to a token where the card does everything. We have never
   measured this configuration, on any card.
2. **32K decode after items 2 and 8.** PolyStrata's long-context figure (21 /s) was reached on a 12 GB card
   with guesses and a q8 KV cache; a T4 or R9700 with a graph-replayed step and halved full-layer KV should
   clear it, and our numbers are wall-clock from `tools/kolibri/bench.py`, not counter-derived.
3. **Prefill with no accuracy cost** (item 1): the arm already exists and is already bitwise-gated on one
   backend. Extending it is engineering, not research, and it is the largest single number on the table.
4. **Provability.** PolyStrata's correctness claim for this model is greedy agreement with a patched llama.cpp
   at 120 and 126 of 128 steps. Ours is bitwise full logits, a KL figure, and a repeatability gate. A win here
   can be stated with evidence; that is worth keeping, and it is the reason items 3 and 5 stay opt-in until
   they are qualified rather than switched on to win a table.

## What must be settled before item 8

The two engines disagree about how many layers keep their whole past. We state 39 window / **11** full
(`docs/KOLIBRI1.md`, 22.5 KB a token); PolyStrata states 40 / **10** (PolyStrata `setup.py`, `row_bytes:
20480`, i.e. 10 × 2,048 B). Both read the same `attention.sliding_window_pattern` from the same file. The KV
budget, the 32K attention cost and item 8 all key off that count, and one of the two is off by one. Settle it
against the GGUF before tuning the KV path.

## Limits of this record

- No pair of rows here was measured on the same box, the same day, the same size or the same build. The
  hardware confounds are large and named above: a V100's 900 GB/s HBM2 against an R9700's GDDR6, a 25-vCPU
  Xeon against a Ryzen 5700G, 755 GB of RAM against 24 GB, Q2_K against Q4_K_M, and a file cache that was warm
  for one run and not for the other.
- The FLOPS figures in Cause 1 and the millisecond figures in the plan are **derived** from the quoted rates
  and the model geometry. Neither engine prints them.
- Nothing here says PolyStrata's engine would be faster on *our* boxes. Its CPU-expert share is memory-bound
  and needs lanes and NUMA placement, which is exactly the reason our T4 row beats its 3060 row on short
  decode.
- Its 3060 row does not state the quant, and 28.6 GB does not fit in 24 GB of RAM, so at least some of that
  run's expert traffic came from the page cache or the disk. Its 698 /s at 32K is therefore not a pure VRAM
  result either.
- No server or API path, no task-quality evaluation, and no arm of any item above was run for this document.

## Reproduce

Nothing in this document needs a GPU to check; the two code facts do:

```sh
# our side: the placement refusal and the re-selection period
grep -n "cannot use --cpu-threads" src/kolibri/kolibri_engine.cu
grep -n "hot_min_picks" src/kolibri/kolibri_engine.cu

# our side: the CPU expert kernel is compiled for Flash-Next's geometry
sed -n 36,40p include/strata/kernels/cpu/expert.hpp

# the two published rows that carry the comparison
python3 tools/kolibri/bench.py --bin build/strata-kolibri --model /path/Kolibri-1-Q4_K_M.gguf \
  --prompt 512 --n 128 --arm --runs 2 --out /tmp/gap
python3 tools/kolibri/bench_unpinned.py --bin build/strata-kolibri \
  --model /path/Kolibri-1-Q4_K_M.gguf --out /tmp/gap --label demand --prompt 512 --n 128 \
  --env STRATA_KOLIBRI_NOPIN_PROFILE=demand
```

The PolyStrata numbers are quoted from that tree's `docs/models/kolibri.md`, `setup.py` and
`docs/BACKENDS.md`; its 3060 row names no harness, so it cannot be re-run from here.

## Where the evidence lives

| Path | Contents |
|---|---|
| [KOLIBRI1.md](KOLIBRI1.md) | our rows, the 62.9 ms breakdown, the slot-cache and fp16-cache arms |
| [KOLIBRI_DECODE.md](KOLIBRI_DECODE.md) | the launch and hand-off arms, with the graph measurements |
| [KOLIBRI_CACHE_SELECTION.md](KOLIBRI_CACHE_SELECTION.md) | the placement rule and the 43.4 GB/s against 5.7–6.1 GB/s ratio |
| [KOLIBRI_ACCURACY_POLICY.md](KOLIBRI_ACCURACY_POLICY.md) | which gate each item above must pass |
| `src/kolibri/`, `include/strata/kernels/cpu/` | the code cited in Causes 1–4 |
| `tools/kolibri/` | the harnesses that produced every strateu row quoted here |
