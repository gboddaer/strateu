# External review: compact resident batches, milestone 2

Same project/constraints: Kolibri-1 Q4_K_M, RX 7800 XT gfx1101, single-stream non-speculative decode; prefill and auto-fit residency hard gates. Mixed executor milestone 1 passed as opt-in. Compact resident batches are a separate opt-in arm.

## Implementation
`STRATA_KOLIBRI_DEC_COMPACT_RES=1` in `src/kolibri/kolibri_engine.cu`, slot decode branch:
- Build `rp` (original pick indices) and `rs` (slot indices) for resident picks only; misses keep CPU rows.
- Zero all K rows of `s.ey2`.
- Quantize `s.h` once into `g_q8_slots`.
- Fill `MmvqSlots` gate/up with `w = b.dev + slot*stride`, `x = g_q8_slots`, `y = s.eg2/s.eu2 + pick*FF`; call `native_mmvq_slots` for gate and up.
- Run `k_swiglu` over K rows.
- Allocate `s.dec_q8_ff` (K rows of FF Q8), quantize `s.eh2` with `native_quantize_q8_1(..., FF, K)`, set down `x = dec_q8_ff + pick*qrow`, `y = s.ey2 + pick*N`, call `native_mmvq_slots` for down.
- CPU pool still fills miss rows in `s.ey_h`; `s.ey_cpu` copy and `k_moe_sum2` unchanged. Compact mode bypasses the captured slot graph because resident count is dynamic.
- `g_q8_slots`/`dec_q8_ff` allocated when compact is enabled. Mixed executor remains independent; both can be enabled.
- Empty-resident case zeros `ey2` and runs only CPU misses.

## Results
8K, auto-fit 93, forced 128-token histories, 120 steady forwards, 88/auto placements as noted:
- Control 10-pair mean: 20.28 tok/s; prefill 25.82–26.08 s.
- Compact only: 18.96 and 20.54 tok/s; prefill 25.826/26.034 s.
- Compact + mixed: 21.69 tok/s; prefill 25.999 s.
- Mixed only from milestone 1: 21.43 tok/s mean (10 pairs).
- Full logits at 8K byte-identical after zeroing miss rows.
- Compact marker and dispatch present; 41 Python tests + 3 CTests pass.

## Questions
1. Is the compact path correct given the zeroing, dynamic `MmvqSlots`, FF quantization, and unchanged `k_moe_sum2` ordering? Any hidden issue with `native_mmvq_slots` output pointers or CPU-miss rows?
2. Does bypassing the captured slot graph explain the lower compact-only result? Is there a way to keep dynamic count without losing graph replay (e.g. fixed max slots and zero pointers) that is worth testing?
3. Compact+mixed is 21.69 vs mixed 21.43, inside likely noise. Should this arm be rejected, or is there a minimal repeat/measurement needed?
4. If rejected, should we proceed directly to the single weighted CPU result as the next numerical candidate, or first fix a structural issue in the mixed path?

Return clear disposition and minimum next action.
