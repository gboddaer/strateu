model: halogen-qwen3.8-flash-next

1. **The profile is sufficient to rank attention as the next target, but only with a caveat.**  
   The trace shows attention kernels at **7.81 ms/token**, which is larger than resident Q8_K expert kernels at **2.54 ms/token** and larger than the CPU pool at **5.01 ms/token**. The pool-vs-merge probe further supports this: pool is **5.0 ms/token**, while the post-pool GPU tail is only **1.0 ms/token**, so the remaining GPU-side work after pooling is not the dominant bottleneck. The trace-only merge gap of **7.54 ms/token** is inflated by CPU/dispatch/profiler overhead and should not be treated as pure GPU attention cost.

   The measurement flaw is that the **trace-only merge gap conflates CPU, dispatch, and profiler overhead with GPU attention time**. The correct ranking should use the pool-vs-merge probe plus kernel timings, not the raw merge gap.

2. **Single exact experiment to follow:**  
   Run a **batched static Q8_K attention-only optimization experiment at 8K**, keeping placement, batching, expert kernels, and CPU pool behavior byte-identical to the current baseline. Compare end-to-end tok/s and attention kernel time/token against the current **36.687/36.600 tok/s** baseline.

   **Explicitly exclude:**  
   - Further exact attention variants already rejected, especially **single-pass DEC_ATTN_DP** and **ordered sliding loads**.  
   - Any change to Q8_K placement or batching.  
   - Any change to expert quantization or expert kernel behavior.  
   - Any promotion based on Q8_K vs Q8_1 quality, since Q8_K is **not qualified** due to **8/128 top-1 disagreements** and **mean/worst KL 0.276/8.640**.

3. **Milestone verdict:**  
   **Conditional pass for attention as the next optimization target; no promotion.**  
   Minimum promotion evidence: a batched static Q8_K attention change that improves end-to-end throughput beyond the current **36.687/36.600 tok/s** baseline while preserving byte-identical placement/batching and without worsening the already-unqualified Q8_K quality metrics.

**Next-step recommendation:**  
Proceed with a focused batched static Q8_K attention optimization experiment, using the pool-vs-merge probe as the authoritative timing signal and excluding rejected exact attention variants and Q8_K promotion.
