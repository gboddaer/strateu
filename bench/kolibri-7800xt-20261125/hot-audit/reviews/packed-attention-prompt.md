# Read-only independent review: packed FP16 Kolibri decode

Reviewer: `openai-codex/gpt-6.1-sol`, Pi subagent `bf92c734-a3f3-4e24-86a0-dfb0fc897755`.

Objective: RX 7800 XT ~47 tok/s, no speculation, prefill and auto-fit hard gates, no default promotion. Read `docs/experiments/kolibri-polystrata-decode-recipe.md` and `docs/KOLIBRI_ACCURACY_POLICY.md`, exact `src/kolibri/packed_attention.cuh` and dispatch/allocation in `src/kolibri/kolibri_engine.cu`, `tests/kolibri/packed_attention.cu`, and `bench/kolibri-7800xt-20261125/decode_packed.py`. Inspect all `run.json` and raw stdout/stderr under `bench/kolibri-7800xt-20261125/hot-audit/packed-8k-speed` and `packed-8k-logits`; see `compare.json`.

Both HIP and CUDA 13.1 compiled. Synthetic FP64 oracle max abs <4.5e-8 at ring and 8K/32K. Repeated candidate end-to-end logits byte-identical but against PV8 control mean KL .220, max KL 2.34, 9/12 top1. Two timing pairs with mixed held constant (5270.9→4227.2 and 4901.7→5270.2 ms/120); 93 slots both, first candidate prefill 26.69 vs 25.84 s. No numerical qualification claimed. Audit likely integration faults versus accumulation/routing amplification, measurements, and highest-information next action. Do not run GPU or edit code.
