# gpt-6.2-sol review: qualification

Review id `e94c759c-080c-4e14-9be1-81dba0daac29`. Numbers-only review; no file access.

- **Verdict: BLOCK.** Qualification cannot be certified for `35d5705` on the final packed/Q8K path. Keep it opt-in and leave the shipping default unchanged.
- **Numerical qualification:** Fix the 8K and 32K gate failures and rerun both on the final binary. The 32/33 ties do not override those failures, and packed perplexity rose 0.217% and 0.349%. Any remaining material drift requires explicit approval before promotion; none is recorded.
- **Test qualification:** Resolve and rerun the three CTest failures (missing Kolibri model fixture, `res_top_zero` CUDA invalid-kernel error, and Q6_K dequant mismatches) and the two Python failures (`.venv` Jinja2 import and missing SYCL backend). Verify any claimed environment-only failure against shipping. A clean CUDA build is not CUDA runtime qualification.
- **What passed:** Packed had 764 MiB free at 32K against a 700 MiB reserve, lifecycle passed 14/14, and HIP/CUDA built cleanly. Packed prefill beat PolyStrata but was effectively tied with shipping (25.859 s vs. 25.870 s); show a repeatable shipping-baseline speedup before changing the default.

Raw logs: `bench/kolibri-7800xt-20261125/hot-audit/goal-qualification/`.
