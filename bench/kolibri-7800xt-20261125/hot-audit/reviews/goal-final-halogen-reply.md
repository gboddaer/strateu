# Final external review

served model: halogen-qwen3.8-flash-next

not complete

## Satisfied items

- **Clear negative result recorded.** The report states that no quality-qualified speedup was established and that the shipping Q8_1 path remains the only qualified default.
- **Numerical gates were defined and applied.** The report lists the pre-registered gates and reports representative 8K, representative 32K, original 8K, and selective-hybrid results against them.
- **Candidate failure was not hidden.** The Q8_K + full-only packed attention path is reported as faster, but its numerical gate failures are explicitly stated.
- **Shipping reference was preserved.** The shipping Q8_1 dynamic reference is separated from the matched static A/D counterbalanced block, and the report explicitly says the static block is not a replacement for the shipping reference.
- **Performance evidence is present.** Decode and prefill measurements are reported for A, B, C, D, and PolyStrata, including a counterbalanced A/D block and a discounted tile-row-32 result.
- **Binary/configuration hashes are recorded.** The main candidate binary SHA-256 and the later selective-hybrid binary SHA-256 are listed, with the default selective-hybrid behavior stated as unchanged.
- **Functional breadth evidence is present.** The report includes a 33-case suite, executable code checks, structured JSON checks, tool-execution checks, long-context retrieval, held-out PPL, and uncertainty intervals.
- **Qualification gates are addressed.** Memory reserve, prefill, lifecycle tests, serve tests, prefix/cancel gaps, and Q6_K dequant selftest results are reported.
- **Review provenance is partially documented.** Existing review IDs and BLOCK statuses are listed, and the report states that a final external review reply and served model were stored.
- **Budget discipline is documented.** Active time is recorded, the original allowance is stated, and the report says the remaining time was not used and no silent extension occurred.
- **No promotion occurred.** The report states that nothing was promoted, committed, made a default, or sent for material-drift approval.

## Missing or weak items

- **No gate-passing candidate was produced.** The central quality-first objective was not met: the experimental path fails the numerical gates, and the selective-hybrid variants also fail.
- **CUDA runtime qualification is missing.** The CUDA preview build compiles, but runtime testing was not possible on the host, so CUDA runtime behavior is not qualified.
- **Python test failures remain unresolved.** The report attributes them to environment/hardware assumptions, but the test environment is not clean and the failures are not fully resolved.
- **External review provenance is incomplete in the report.** Existing review files did not record reviewer model IDs, and the final external review is only described as stored; its outcome is not summarized in the report itself.
- **Budget timing has uncertainty.** The report states that early active-time reconstruction came from goal snapshots and command timestamps rather than one clock.
- **Functional evidence is small.** The functional samples are explicitly limited, with intervals reported for 7–33 cases and code/tool samples of only 4 cases each.
- **Representative 32K evidence is limited.** The 32K mixed sample has 512 dump rows and is not a full corpus; the report acknowledges this limitation.
- **One-model/one-host limitation remains.** The numerical and performance evidence is from this host and model only.
- **Hybrid speed/quality tradeoff is incomplete.** The selective-hybrid variants are reported as failing quality gates, but the min-layer-20 hybrid was not separately benchmarked.
- **PPL wording is inconsistent.** The report says Q8_K held-out PPL is +0.688% but also says it fails the 1% limit; this needs clarification.
- **Artifact paths are listed but not independently verified here.** The report provides paths for logs, metrics, dumps, and reviews, but this audit cannot independently inspect them from the report text alone.
- **Remaining budget was not used.** The report says further work needs user decision, but if the evidence program required either a qualified result or an explicit authorized closure, that closure is not fully evidenced in the report.

## Promotion discipline

**Respected.** The report states that the candidate fails its numerical gates and that nothing was promoted, committed, made a default, or sent for material-drift approval. The shipping Q8_1 path remains the qualified default, so the approval-before-promotion condition was not bypassed.
