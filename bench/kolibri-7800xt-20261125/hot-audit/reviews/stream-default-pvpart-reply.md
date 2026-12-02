## Review

Evidence paths abbreviated `hot-audit/` are under `bench/kolibri-7800xt-20261125/`.

### Correct

- **Scoped selection and opt-out.** Automatic stream enablement is limited to Linux HIP gfx1101, auto-fit and allocated context ≤12,288, with eager pinned CPU-supported slots and incompatible modes excluded. `DEC_STREAM=0` retains legacy one-queue execution (`src/kolibri/kolibri_engine.cu:3332–3346,8244–8258`). CUDA runtime support is not implied.

- **Supported-path ordering and ownership.** Publication, resident/shared work and merge use the selected queue. Waiting on the next pick event retires the preceding mapped-row consumer before host reuse (`kolibri_engine.cu:3640–3665,3786–3787,3897–3902`). Full prefill and completed forwards device-synchronize (`:5751,5823`); slot promotions join `g_st` before returning (`:6971–6976`). The mapping now records and drains its actual consumer before unpinning, retaining the mapping if synchronization fails (`:2352–2363,5847–5849`). No additional defect was demonstrated in these seams.

- **Controlled full-logit comparison.** The default harness compares unset against explicit zero, requires one-queue in both arms and holds PV8 fixed (`decode_stream_default.py:8–24`). Stored short/8K comparisons report finite, equal-valued complete logits over 16/128 records, with zero maximum error and KL (`hot-audit/stream-default-short/compare.json:2–30`; `stream-default-8k/compare.json:2–7,138–143`). I did not independently recompute hashes or byte comparisons.

- **Decode performance is supported at the measured allocation.** Two counterbalanced, unprofiled pairs report **26.69/26.68 → 32.50/32.94 tok/s**, each over 120 steady forwards, retaining 93 slots (`stream-default-speed/*/run.json:42–46`). At allocated context 12,288, startup headroom is 706 versus 704 MiB against a 700 MiB reserve. That does **not** establish compliance at every smaller allocation; see finding below.

- **Lifecycle evidence is useful but bounded.** The serving harness checks EOF exit and compares token streams, including a common cancellation prefix (`one_queue_serving.py:54–105,123–131`). Raw protocol shows STOP after the first token, cancellation after two tokens, and successful recovery (`stream-default-serving/1-1/protocol.log:104–118`). Separate append runs report **487 reused IDs, 17 fresh**, with reuse alignment disabled (`stream-default-reuse/{0-1,1-0}/result.json:31`). The ordinary 584-ID extension is cold replay, not demonstrated reuse. These checks do not qualify full serving logits, arbitrary mid-layer/prefill cancellation or exception teardown.

- **Prefill uncertainty is reported honestly.** Serving decode rises from approximately 29.8 to 37.1 tok/s. Prompt timing changes **25.8644 → 29.7034 s** in the first order, but **25.8636 → 25.8241 s** in reverse (`stream-default-serving/{0-0,1-1}/result.json:7`; `stream-default-serving-reverse/{1-0,0-1}/result.json:7`). The first excess already appears in PP: final PP is 25.700 versus 29.539 s, while subsequent prompt work remains approximately 164 ms (`stream-default-serving/{0-0,1-1}/protocol.log:14`). This is not a formal prefill-equivalence pass.

- **PV-only isolation is credible, not qualification.** The diagnostic retains grouped QK and the original softmax reduction/denominator, changing full-layer PV to 16 disjoint position shares (`kolibri_engine.cu:1790–1807,2031–2057,3482–3499,5870–5878`). Matched metadata fixes histories, placement and stream while changing the partial-PV flag (`pvpart-8k-logits/{0-0,1-1}/run.json:2–55`).

  Its **32.62/32.50 → 34.55/35.02 tok/s** does not offset the numerical result: mean/worst forward KL **0.092998/3.764013**, maximum absolute error **10.822**, **10 top-1 disagreements**, and worst reference-winner rank **1778** (`pvpart-8k-logits/compare.json:4–7,138–143,274`). Changed PV arithmetic alone is sufficient to produce material drift on this workload. This neither identifies the original packed path’s sole cause nor establishes task-quality loss. Lower mean KL is not acceptance. Keeping this opt-in and unpromoted follows `docs/KOLIBRI_ACCURACY_POLICY.md:9–18,22–38`.

- **Mapped publication is a reasonable next hypothesis.** It targets the existing two D2H publications and completion fence (`kolibri_engine.cu:3660–3665`). Measure publication-to-host-start first. Preserve router values, placement, per-pick outputs, merge order, completion visibility and buffer ownership. No speedup is yet established (`docs/experiments/kolibri-rx7800xt-campaign.md:835`).

### Fixed

None; read-only review.

### Finding

**P1 — The promoted default includes a measured short-context reserve failure.**

**Location:** `src/kolibri/kolibri_engine.cu:3332–3337,8256–8258`; related accounting at `:6803–6807,6911–6916`.

The guard admits allocated context 4096. In the supplied matched short gate:

- Legacy reports **700 MiB free** (`hot-audit/stream-default-short/0-0/stderr:15`).
- The new unset-stream default reports **698 MiB**, explicitly warning that it is below the unchanged **700 MiB reserve** (`stream-default-short/1-1/stderr:16–17`).
- Both allocate **95 slots**. The candidate already uses `--expert-slots auto` and contains no stream override (`1-1/run.json:9–17,32–43`).

Thus the new default makes a reserve violation reachable without opting in. This is **not merely the deferred 32K shortfall**. Current accounting warns after allocation rather than repairing the shortfall.

**Smallest correction:** keep automatic enablement restricted to qualified allocation configurations until measured fit/accounting is repaired and requalified. Do not infer headroom from a passing upper context bound, and do not lower the reserve. Record the 4K failure in the campaign. A refit that changes residency requires matched-placement numerical revalidation.

### Validation and limits

No edits, shell commands, tests, builds or GPU execution. The fresh 90 Python tests, four CTests and HIP/CUDA 13.1 builds are supplied campaign results, not rerun validation. No CUDA runtime qualification is inferred.

The working-tree delta combines earlier experiments and its full engine output was context-truncated. This review covers the named current-source seams and supplied evidence—not unrelated changes or a committed range.

After correction, repeat the short reserve/dispatch/full-logit gate and paired 8K controls with the reserve unchanged. Portable CPU checks include:

```text
.venv/bin/python -m pytest tools/kolibri/test_logit_compare.py tools/kolibri/test_compare_engines.py tools/kolibri/test_decode_bench.py -q
```

### Merge verdict

**BLOCK the default promotion as currently scoped.** The explicit-stream experiment and separate unqualified PV diagnostic can remain opt-in. Passing 12K-allocation measurements do not clear the demonstrated 4K reserve failure.

Full review also transmitted through the supervisor progress channel for artifact recovery.