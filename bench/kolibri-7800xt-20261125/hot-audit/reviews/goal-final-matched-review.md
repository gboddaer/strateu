# Final matched milestone review

served model: halogen-qwen3.8-flash-next

not complete

- Budget accounting is inconsistent: the report states ~32m37s remaining, but later says ~102 active minutes remain.
- The tile32 speedup is reported inconsistently: +1.17% in the main result/table, but +1.55% in unresolved risks.
- The exact tile32 candidate’s binary provenance is not cleanly tied to the final timing/exactness runs: the report lists both `35d570…` and `3d817…`, but does not explicitly state which binary produced the final matched shipping-config tile32 timing and byte-identical logits.
- The timing claim is weakly supported: three runs per arm with overlapping distributions and one tile32 run below the shipping mean; “reproducible speedup” is not strongly established without more repetitions or uncertainty bounds.
- Earlier review provenance is incomplete: the existing `gpt-6.2-sol` review IDs did not record reviewer model IDs.
- The 32K exactness evidence is representative only: 512 rows, not full 32K-position exactness.
- CUDA runtime qualification remains untested on this driver.
- Python test failures remain unresolved in the current environment, even if attributed to test setup rather than candidate behavior.
