# External review: ordered full-attention V prefetch depth 8

## Objective and constraints
Kolibri-1 Q4_K_M on RX 7800 XT (gfx1101), single-stream non-speculative decode. Prefill speed and auto-fit residency are hard gates. The current target is PolyStrata's ~47 tok/s plain decode. Unchanged-arithmetic changes must be finite and byte-identical on forced full logits. New work stays opt-in unless explicitly promoted. No commits are made.

## Candidate
`STRATA_KOLIBRI_ATTN_PV_LOAD8=1` implies the existing ordered-load arm (`STRATA_KOLIBRI_ATTN_PV_LOAD4`) and changes only the full-attention PV inner loop. It issues eight independent V loads, then performs the eight products through the same single accumulator in p order. No reduction tree or summation order changes. Sliding attention and the two-pass long-context fallback are untouched.

Relevant current code:
```
const bool load4 = env_on("STRATA_KOLIBRI_ATTN_PV_LOAD4") || env_on("STRATA_KOLIBRI_ATTN_PV_LOAD8");
...
} else if constexpr (OrderedLoads) {
  const __half* v = vc + (size_t) kvh * rows * D + i;
  int p = 0;
  if (attn_pv8_on()) {
    for (; p + 7 < n_pos; p += 8) {
      const float v0 = __half2float(v[(size_t) p * D]); ... v7;
      acc += sc[p] * v0; ... acc += sc[p + 7] * v7;
    }
  }
  for (; p + 3 < n_pos; p += 4) { ... }
  for (; p < n_pos; ++p) acc += sc[p] * __half2float(v[(size_t) p * D]);
}
```
The device flag is mirrored at startup exactly like the existing `g_attn_pv4` flag. The source snippets are in `pv8-context.txt`.

## Correctness evidence
- 512 forced full-logit run: byte-identical to the control; per-full-layer same-input probe passed 4090/4090 compared positions (409 forced records x 10 full layers).
- 8K auto-fit forced run: 40/40 per-layer comparisons passed, full logits byte-identical to the load-4 control.
- 8K auto-fit used 93 slots/layer. Prefill was 25.831 s load-4 vs 25.837 s load-8 in ten alternating pairs (paired +6.65 ms; no regression claimed).
- 89 focused Python tests and 4 focused CTests pass.
- The candidate is not default-on.

## Performance evidence
8K, fixed 88 slots, 120 steady forwards:
- load-4: 5.132 s => 23.38 tok/s.
- load-8: 4.688 / 4.693 s => 25.57 tok/s.
- fused baseline: 5.448 s => 22.03 tok/s.
- depth 16: 4.711 s; no gain.

8K, auto-fit 93 slots, 10 predeclared alternating pairs:
- load-4 mean 5,441.6 ms/120 = 22.05 tok/s.
- load-8 mean 5,244.1 ms/120 = 22.88 tok/s.
- paired gain +197.5 ms, +3.63%; 95% CI +117.7..+277.3 ms; 9/10 faster.
- one pair (pair 4) was -8.3 ms (load-8 slightly slower).

Commands used direct CLI with forced histories, deterministic GEMM, MMQ, 512-token prefill chunks, 8 CPU threads, fixed/auto hot profiles, `--n` default (8 warm-up excluded), and `STRATA_KOLIBRI_DECODE_BENCH=1`. Raw logs are in `bench/kolibri-7800xt-20261125/hot-audit/pv8-*` and `pv8-pair-*`.

## Failed arms in this investigation
- Poly-shaped value kernel with 32 position shares: 4.63–4.78 s at 8K, but reduction-order change caused expert-selection drift at 512 (top1 agreement 0.973, mean KL 0.056, max abs 9.98). One-share exact form was 9.62 s. Rejected and removed.
- Shared-Q8 dense-input quantization: output was not bitwise; rejected and removed.
- Fused pre-router residual+norm: bitwise, but 5.296 s vs 5.448 s baseline and 4.743 s with load-8 vs 4.688–4.693 s load-8; no repeatable gain, left opt-in only.
- Depth 16: 4.711 s, no gain.

## Questions
1. Is the depth-8 loop actually order-preserving under the compiler's load/FMA scheduling, given the byte-identical results? Any aliasing/alignment risk from reading `v[p*D]` eight steps ahead near the end of the cache?
2. Is the 10-pair auto-fit result sufficient to call this a real ~3.6% win despite the pair-4 regression and the larger fixed-88 gain? What is the smallest additional measurement you require?
3. Should this remain opt-in, or is it eligible for a context-gated gfx1101 default given bitwise parity and no prefill regression? State the approval boundary.
4. Are there hidden interactions with `DEC_STREAM`, graph capture, `vtc`/transposed V, or the mixed executor that the current tests do not cover?

Return a clear disposition and the minimum next action. Do not accept the performance claim without addressing the measurement caveats.
