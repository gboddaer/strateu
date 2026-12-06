Warning: Extension package "/home/gbo/.pi/agent/npm/node_modules/pi-agent-web-access/package.json": Host-provided extension packages must be declared in peerDependencies with a "*" range, not dependencies: typebox. Installed copies can bypass the extension loader and create duplicate runtime modules.
**Disposition: credible benchmark-local win; conditional candidate for a gated default, not blanket approval.**

1. **Performance:** Yes. Five independently restarted pairs, all faster, with the paired CI entirely above zero support a real win under these settings. Alternating order is balanced, **not randomized**, so the original randomized-order request remains technically unmet. Also, **10.90% is decode-time reduction**; throughput increases approximately **12.23%**. Prefill shows no observed regression, rather than proven equivalence.

2. **Correctness:** Your source checks address the obvious dispatch and bounds risks. They do not alone establish:
   - Successful flag initialization **on every executing device, before capture or launch**.
   - No later flag mutation affecting graph replay.
   - Bit-identical **full logits**, rather than matching tokens, on both graph and `DEC_STREAM` paths.

   Missing ISA inspection is not itself a blocker. Timing results and passing tests do not substitute for full-logit parity.

3. **Approval boundary:** A default gated to the **measured gfx1101 configuration and validated workload/context range** is defensible after accuracy qualification and explicit approval. These results do not justify all gfx1101 contexts, other residency levels, sliding/transposed-V paths, other GPUs, or CUDA. Keep an explicit disable override.

**Smallest next action:** Keep it opt-in while producing—or pointing to existing—bit-identical full-logit comparisons against the executable default for **graph replay and `DEC_STREAM`**, including independently restarted flag-off/flag-on processes. Verify startup initialization ordering and error handling alongside that check.

If that evidence already exists, the remaining process gap is the requested **fresh randomized-order confirmation**; obtain it, then request explicit approval for the narrowly gated default.
