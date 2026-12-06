# gpt-6.2-sol review: matched isolation

Review id `82628583-ca0e-4d16-91de-5cebecefdcac`. Numbers-only review; no file access.

- **Attribution is sound for the tested contrasts.** A2→B isolates the Q8_K path; C→D isolates packed attention on batched Q8_K. Both materially change outputs, but KL is directional and non-additive: these runs don’t establish root cause, interactions, or which path is more accurate. B→C shows no measured difference; verify bit-identical full logits before calling batching exact.
- **Diagnose packed attention first.** Replay the rank-25,308 outlier and the three high-margin flips. Feed packed and unpacked kernels identical Q/K/V and cache metadata; compare scores, masks, softmax, and outputs to find the first divergence. Check layout, strides, positions, and tail handling at that point.
- **Trace Q8_K on device.** Find the first divergent layer, then compare its quantized operands, scales, and dot products against a higher-precision oracle. Host arithmetic and byte-identical quantization don’t validate device consumers or distinguish expected quantization drift from a bug.
- **Separate placement from scheduling.** Repeat baseline runs to check determinism, then cross dynamic/static placement with default/one-queue scheduling while holding Q8_1 fixed. If supported, also test packed on/off under Q8_1 to check for a quantization interaction.
- **Merge verdict: BLOCK default promotion** of static/one-queue, Q8_K, packed attention, and D. Qualify batching separately with bit-identical full logits across representative cases; numerical changes need separate accuracy qualification and explicit approval.

Raw reply also exists in the session transcript; matched pair JSON is
`bench/kolibri-7800xt-20261125/hot-audit/goal-isolate/pair-summary.json`.
