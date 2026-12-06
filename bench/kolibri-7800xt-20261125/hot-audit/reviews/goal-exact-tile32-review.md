# Exact tile32 milestone review

served model: halogen-qwen3.8-flash-next

complete

Genuine remaining gaps:
- The “byte-identical” logits claim is supported by zero KL/RMSE/cosine metrics, but the report does not show a direct raw-logit byte/hash comparison proving byte identity rather than probability-level equivalence.
- The tile32 reserve claim is inferred from A/C/D reserve measurements and unchanged arithmetic; direct tile32 reserve measurements are not shown.
- The exact-candidate timing block uses a different absolute A baseline/prefill than the earlier shipping-A reference; the report acknowledges this but does not fully reconcile the differing prompt/configuration.
- Older review provenance is incomplete: the listed gpt-6.2-sol review IDs did not record reviewer model IDs.
- CUDA runtime remains untested on this driver.
- Python test-environment failures remain unresolved.
- Evidence remains single-host/single-model, with limited 32K sampling.
