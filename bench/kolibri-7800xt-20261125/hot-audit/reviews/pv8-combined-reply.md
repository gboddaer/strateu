Warning: Extension package "/home/gbo/.pi/agent/npm/node_modules/pi-agent-web-access/package.json": Host-provided extension packages must be declared in peerDependencies with a "*" range, not dependencies: typebox. Installed copies can bypass the extension loader and create duplicate runtime modules.
## Disposition: approve as a separately qualified opt-in combination; not ready for default promotion.

This assessment is based on the supplied evidence, not an independent inspection of the code or raw results.

### 1. Accuracy gate
**No new numerical-accuracy qualification is needed if arithmetic is genuinely unchanged.** Byte-identical full logits are the appropriate acceptance criterion under that premise.

However, `COMBINED_BITWISE` establishes equivalence only for the tested configuration. The forced-n=3 run does not establish equivalence across all contexts, routing patterns, or execution modes. Keep those limits explicit.

### 2. Distinct recommendation
**Yes—recommend it as an experimental opt-in for the measured hardware and configuration.** Five alternating-order pairs, all faster, support that bounded recommendation. More pairs are not necessary merely to advertise an opt-in.

Describe the result precisely:
- **8.66% lower steady-forward time** versus load-8 alone.
- Approximately **9.5% higher throughput** versus load-8 alone.
- The **21.8% versus default** figure is a cross-set comparison, not a controlled combined-versus-default result.

Retain the historical slow-sample caveat.

### 3. Remaining interaction risk
No arithmetic interaction is evident from the description, but unchanged accumulation order does **not** rule out scheduling or memory-lifetime bugs.

The important checks are:
- Early shared-expert enqueue has correct dependencies on its inputs.
- Scratch buffers and per-pick rows cannot be reused before their consumers finish.
- Added overlap does not introduce resource contention or amplify latency tails.

Treat unsupported `DEC_STREAM` and slot-disabled graph execution as **outside the qualified scope**, not as passed interactions. A successful CUDA build is likewise not CUDA runtime qualification.

### 4. Minimum next action for a gated default
Run a **direct, same-day default-versus-combined qualification** on the intended target hardware:

1. Randomize or counterbalance order; include independent restarts and enough repeated runs to investigate the historical slow samples.
2. Compare full logits byte-for-byte against default across representative prompts, decode lengths, routing patterns, and supported configurations affected by the proposed gate.
3. Measure prefill, steady decode, and latency tails—not just aggregate means.
4. Define a narrow hardware/configuration gate and retain the existing fallback.

CUDA must remain outside that gate until runtime-qualified.

**Bottom line:** advertise the combination now as a measured, experimental opt-in. Require direct default comparison and broader bitwise coverage before proposing a narrowly gated default.
