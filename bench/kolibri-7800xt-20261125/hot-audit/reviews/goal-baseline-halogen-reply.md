model: halogen-qwen3.8-flash-next

1. **Baseline/target gap is directionally established but not promotion-grade.**  
   The archived target `47.2255 tok/s` and fresh PolyStrata control `46.734/46.556 tok/s` are close enough that the claimed gap is real, but the current candidate is not yet measured against the exact same-day control under identical conditions. The Q8_K batched static result `36.687/36.600 tok/s` is far below target, so the performance gap is not a measurement-error artifact. However, the prefill comparison is non-counterbalanced: PolyStrata prefill is `35.290/35.364 s`, current Q8_K prefill is `30.278/25.787 s` with an outlier, and no fresh matched prefill comparison under the exact candidate was completed. Do not treat “no prefill regression” as established.

2. **Q8_K numerical drift is not defensible for promotion, but may be defensible only as a qualified experimental path.**  
   `8/128` top-1 disagreements and worst KL `8.64` are material logit drift, especially with worst reference rank `270`. The six-case task screen is too small and not a full qualification. Under the stated goal, material logit drift requires explicit user approval before proceeding. For promotion, Q8_K must be rejected unless the user explicitly approves the numerical change and the full paired 33-case suite shows at least PolyStrata accuracy.

3. **Best next exact experiment: run the full paired 33-case accuracy suite for the exact Q8_K batched static candidate against fresh same-day PolyStrata, with matched prefill and decode timing.**  
   Use the same binary SHA256 `533441e5...`, same prompt, same forced-token decode, same VRAM reserve check, and same-day PolyStrata control. Record: decode tok/s, prefill time, top-1/KL drift, full 33-case paired accuracy, and startup free VRAM. This directly tests the blocking promotion criteria.

   **Explicitly not pursue now:** further bitwise-only attention variants, ordered sliding-window loads, single-pass exact attention, or additional micro-optimizations that do not close the ~10.5 tok/s gap. Also do not pursue Q8_K promotion based on the six-case screen or trace-only merge-gap proxy.

4. **Milestone verdict: NOT MET.**  
   Current Q8_K batched static is ~`36.6 tok/s`, below the `47.23 tok/s` target and below fresh PolyStrata. Numerical drift is material and unqualified. Prefill non-regression is not yet matched.

**Minimum evidence before promotion:** fresh same-day PolyStrata control; exact candidate decode ≥ `47.23 tok/s` and ≥ PolyStrata; full paired 33-case suite showing no accuracy regression; matched prefill showing no regression; confirmed ≥ `700 MiB` VRAM reserve; and explicit user approval for Q8_K logit drift if retained.
