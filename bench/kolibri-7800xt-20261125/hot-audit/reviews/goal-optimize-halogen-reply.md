model: halogen-qwen3.8-flash-next

1. **Tile 32 is not yet a defensible milestone win.**  
   The evidence shows an exact arithmetic change only in attention tile row count, with byte-identical logits versus tile 64, which is good for correctness. However, the decode gain is small and noisy: tile 32 gives 37.152/37.678 tok/s versus tile 64’s 37.152/36.605 tok/s. The apparent improvement is dominated by one arm and is within a plausible noise band for 128 forced records. It does not move the result close to the 47.23 tok/s target, and it does not establish a robust performance win. It may be worth retaining as a candidate tuning knob, but not as a promoted milestone optimization.

2. **Next highest-value experiment: move to numerical packed attention plus full 33-case accuracy, not further exact-attention micro-optimization.**  
   Exact attention has already been rejected at 23.8 tok/s and tile tuning only reaches ~37 tok/s, still far below the 47.23 target. The gap is too large for tile-row tuning alone to close. The next experiment should test whether packed/numerical attention can recover the missing throughput while preserving PolyStrata accuracy. The full 33-case accuracy suite is the right gate because Q8_K versus Q8_1 already shows nontrivial top-1 and KL divergence: 8/128 top-1 changes, mean KL 0.276, worst KL 8.640. Any packed attention change must be evaluated against the full accuracy requirement, not just byte-identical logits for one exact path.

3. **Milestone verdict: no promotion.**  
   Minimum evidence required for promotion:
   - A fresh PolyStrata run at or above 47.23 tok/s on RX 7800 XT under the stated 8K decode configuration.
   - At least 700 MiB reserve maintained during the run.
   - No prefill regression versus the accepted baseline.
   - Full PolyStrata accuracy pass, including the 33-case suite, with no unacceptable divergence versus the accepted accuracy baseline.
   - For Q8_K or packed attention changes, explicit accuracy evidence beyond the current 128-record top-1/KL sample, especially worst-case KL and top-1 stability.
   - Repeated decode arms showing the performance gain is stable, not a single-arm outlier.

**Verdict:** Do not record tile 32 as a milestone win.  
**Next step:** Run packed/numerical attention with full 33-case PolyStrata accuracy validation and repeated 8K decode arms; only promote if it reaches ≥47.23 tok/s with reserve, prefill, and accuracy gates satisfied.
