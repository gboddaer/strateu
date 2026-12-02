Warning: Extension package "/home/gbo/.pi/agent/npm/node_modules/pi-agent-web-access/package.json": Host-provided extension packages must be declared in peerDependencies with a "*" range, not dependencies: typebox. Installed copies can bypass the extension loader and create duplicate runtime modules.
## Verdict

The recipe is plausible and appropriately cautious about speed claims. The attention dispatch and packed softmax→PV layout are supported by the supplied excerpts and kernel reductions. **The evidence does not yet explain the unprofiled 47.23 tok/s result causally.**

Review scope: supplied material only; I could not independently inspect files, rerun reductions, or load review skills because no tools are available.

## Findings

1. **The diagnostic Poly run has a substantially different residency profile.**  
   `recipe-poly-8k/request.json` reports **440/1,500 hits = 29.33%**, versus **74.55%** for the 128-token reference. Its five generated tokens sample the beginning of a request, not the full placement trajectory. This matters for CPU work, uploads and overlap. Add this prominently beside the trace table; do not use those scheduling spans as representative of the complete 47 tok/s run.

2. **`recipe_trace.py` does not actually prove rejection of prompt-crossing windows.**  
   It selects the last matching vocabulary kernels and rejects adjacent gaps exceeding 250 ms. That is a useful sanity check, not a phase check: a prompt/decode boundary under that threshold would pass. Validate selected boundaries against request/decode markers or explicitly established projection counts and timestamps. Otherwise soften the documentation’s “rejects prompt-crossing windows” claim.

3. **The ~5.2 ms attention difference is a kernel-duration difference, not an isolated critical-path saving.**  
   The reductions support **7.724 − 2.537 = 5.187 ms** for the named attention kernels. They do not establish equivalent inputs, equal effective attention spans, or recoverable wall time. Replace “largest clearly isolated device span” with “largest identified difference in summed kernel duration.” The existing warning against additive speedups is correct.

4. **Some central source claims remain unverified by the embedded excerpts.**  
   Missing supporting bodies include:
   - `lin_raw` consuming supplied Q8 rather than requantizing;
   - actual top-k/placement and router event synchronization;
   - worker scheduling and weighted CPU-vector reduction;
   - mapped allocation/visibility and final-token teardown fencing;
   - the register-score kernel’s detailed reduction.

   The shown code supports the proposed architecture, but comments and call sites alone do not prove every implementation or lifetime claim. In particular, the **next-router fence explains ordinary inter-layer reuse, not final-layer/request teardown**.

5. **Keep throughput denominators explicit.**  
   The traced Poly request reports 30.38 tok/s using five produced tokens, while its four observed inter-token intervals yield 24.31 tok/s. The trace’s 41.160 ms/token agrees with the latter. This is not necessarily a timer bug, but the archived **128-token score and interval-based steady score are different metrics**; use one consistently for acceptance comparisons.

## First architecture milestone

**After adding matched-history timing instrumentation, port the complete FP16 attention producer/consumer unit—not PV alone:** cache addressing/view, register-grouped QK, normalized packed-weight production, and tiled PV.

Accept that milestone only with captured-Q/K/V replay at ring wrap and long context, charging KV writes, packing and any layout conversion, followed by the required numerical qualification. Keep it opt-in. The one-queue mixed-layer executor is the next milestone; lookahead remains last.

No runtime changes are warranted by this review alone.
