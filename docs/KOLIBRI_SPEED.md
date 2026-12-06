# Kolibri decode speed and what setup writes

Setup offers two decode settings for Kolibri 1 (`--kolibri-speed fast|default`) and leaves the prefill on the CPU pool in
both. This page records what was measured, on what, and what the numbers do not cover.

Everything below is one box: Radeon RX 7800 XT 16 GB (gfx1101), Ryzen 7 5700G (8 cores), 93 GiB RAM, Linux, ROCm 7.2.2,
hipBLASLt 100202, `Kolibri-1-Q4_K_M` (47.54 GB). Engine: the one `./setup.sh --family kolibri` builds
(`build-kolibri-hip/strata-kolibri`, PR #18 lineage). The engine's own `DECODE_BENCH` line is the instrument for decode
(steady window, 256 forced ids after an 8,190-token prompt, context 12288), and its cumulative `PFchunk` time for prefill.

## Decode: the slot accelerations are worth about 2.5x here

Same engine, same seed profile, same forced ids, one run each, then the pair repeated:

| Arm | Environment | Decode |
|---|---|---:|
| plain (setup's old config) | `ATTN_MB=48 RES_TOP=56 ATTN_PV_LOAD8=1`, residency map (reselect every 1024, swaps 96/2048) | **14.6 tok/s** (68.5 ms/token) |
| fast (setup's new default) | the same **+ `DEC_SLOT_REUSE_Q8=1` + `DEC_ONE_QUEUE=1`** | **36.5 tok/s** (27.4 ms/token) |

Short 128-id windows were too noisy to separate the two (81.7–89.9 ms/token in both arms); the 256-id window above is the
one quoted. The arms are the slot-decode Q8 reuse and the one-queue scheduling ported in PR #18 — both are off in the
engine's default path because they change the numbers.

**The two arms do not change the arithmetic.** With everything else identical, 8,192 forced rows (context 12288) of full
logits are **byte-identical** (`cmp` 0; teacher-forced top-1 100% of 4,096 sampled rows, mean KL 0.0). That is the
unchanged-arithmetic test of [the accuracy policy](KOLIBRI_ACCURACY_POLICY.md), so the arms themselves are a tier-1
optimisation. What the policy's certificate still covers is the *residency* configuration around them: the per-layer
residency map with its swaps decides which experts are resident between runs, and two runs of the same command can
differ because the map (the `--expert-slots-profile` file) carries state from the previous run. That is the campaign's
"config-divergent residency" disclosure, not a property of the arms. An earlier 256-id pair of dumps in this session did
differ from byte 1; the cause was not established and is not claimed, and the 8,192-row pair above is the evidence for
the arms.

## Prefill: the pool is the faster path on every card measured, and the "+300" number is another box

| Arm | Tokens | Time | Rate | Where |
|---|---:|---:|---:|---|
| CPU pool (what setup uses) | 8,190 | 25.8 s | **317 tok/s** | 16-core campaign box (Ryzen 9 7950X3D-class) |
| CPU pool | 8,190 | 68.0 s | **120 tok/s** | this 8-core box |
| Tensor units, `PF_MMQ=1 MMQ_KQ=1` (marker: `MMQ active (direct shared-expert tuning verified)`) | 8,190 | 50.6 s | **162 tok/s** | this 8-core box |
| Tensor units, campaign runs without `MMQ_KQ=1` | 8,190 | 49.1 s | 167 tok/s | this box — silently the pool (the erratum in [the P4 record](KOLIBRI_P4_SHIPPING.md)) |

So the ~300 tok/s prefill figure is the CPU pool on the 16-core campaign host. On this 8-core host the same path measures
120 tok/s, and the tensor units measure 162 tok/s there — that is why setup keeps the pool as the prefill path and does
not offer MMQ: 162 tok/s is not a gain worth changing the arithmetic for, and on the 16-core host the pool wins by ~2x.

## What setup writes

`--kolibri-speed fast` (the default for a PC whose RAM holds the expert table) writes, in the run config's `env`:

```
STRATA_GEMM_DETERMINISTIC=1  STRATA_KOLIBRI_EXPERT_F16=0  STRATA_KOLIBRI_ATTN_MB=48
STRATA_KOLIBRI_PF_CHUNK=512  STRATA_KOLIBRI_RES_TOP=56  STRATA_KOLIBRI_ATTN_PV_LOAD8=1
STRATA_KOLIBRI_DEC_SLOT_REUSE_Q8=1  STRATA_KOLIBRI_DEC_ONE_QUEUE=1
```

and adds `--expert-slots-swaps 96 --expert-slots-swaps-final 2048 --expert-slots-reselect-every 1024` to the engine
arguments, beside the residency arguments setup already wrote. The config records `"kolibri_speed": "fast"`.
`--kolibri-speed default` writes none of it and runs the plain decode path. `STRATA_KOLIBRI_ATTN_MB=512` was measured to
hang this card with the arms on (the allocation fails); 48 MiB is the workspace the qualification runs used.
## Limits

- One card, one model, one host. The 16-core prefill figure is quoted from the campaign record
  (`bench/kolibri-7800xt-20261125/hot-audit/exact-q8-8k/1-1`: prefill 25,806 ms, 27.9 tok/s decode), not re-measured.
- The arms are bit-identical over 8,192 rows on one card and one host. The wider gates (free-run chase, divergence
  character, held-out perplexity, the functional suites) were not run for them alone; the packed arm that also carried the
  Q8_K resident path and packed attention failed gate 1 at 74.58% and stays unpromoted. `--kolibri-speed default` writes the
  plain path and is always one flag away.
- No CUDA measurements: the CUDA path writes its own streamed-prefill profile in setup and is unchanged by this page.
