Warning: Extension package "/home/gbo/.pi/agent/npm/node_modules/pi-agent-web-access/package.json": Host-provided extension packages must be declared in peerDependencies with a "*" range, not dependencies: typebox. Installed copies can bypass the extension loader and create duplicate runtime modules.
**Disposition: promising opt-in optimization; not yet approved as a default.** The reported auto-fit result supports a roughly 3.6% improvement in this benchmark, not a general decode-speed claim.

I cannot load the review skill or inspect source/logs with the tools available here. This assessment is based on your supplied evidence, not an independent audit.

### 1. Arithmetic order and memory safety

The shown code preserves the accumulator dependency chain and source-level `p` order. Scheduling independent V loads earlier does not itself change arithmetic. FMA contraction or reassociation could change results, however; source order alone is not a compiler guarantee.

Your byte-identical full-logit and same-input layer results are strong evidence **for the tested binary and configurations**. Inspect the generated gfx1101 code once to confirm the intended dependent accumulation chain survives compilation.

The eight-load loop is bounded correctly **provided**:
- `n_pos <= rows`;
- `i < D`, and `kvh` selects a valid allocation;
- this branch receives the expected non-transposed V layout.

`p + 7 < n_pos` protects every displayed load. These are scalar half accesses, so eight-way prefetching introduces no inherent wider-alignment requirement or new aliasing violation. Cache-update concurrency and allocation/layout validity still require source inspection.

### 2. Performance claim and minimum measurement

The auto-fit result is credible evidence of a benchmark-local win:
- Pair 4 losing by 8.3 ms does not invalidate a positive paired mean.
- The confidence interval supports a positive mean **if its independence/statistical assumptions hold**.
- Alternation reduces drift but does not eliminate thermal effects, serial correlation, or run-order bias.
- The larger fixed-88 gain must remain a separate result. Different residency can materially change the bottleneck.

**Smallest additional measurement I request:** one fresh confirmation block of five independently restarted, randomized-order pairs at auto-fit 93 slots, with the intended production settings and benchmark instrumentation disabled where possible. Record actual residency, clocks/temperature, prefill and decode separately. Preserve the declared sample count; do not stop early on a favorable result.

That is a confirmation check, not a guaranteed precision target. If results are noisy or inconsistent, extend measurement rather than pool away the discrepancy.

### 3. Default eligibility and approval boundary

**Keep it opt-in now.** Bitwise parity is necessary but does not establish performance safety across contexts.

A narrowly gated default could become eligible after:
- confirmation against the **current executable default**, not only load-4;
- validation at the proposed gate’s context boundaries and representative residency states;
- a stated acceptable prefill-regression margin, checked against paired uncertainty—not merely a small observed mean;
- verification of the execution paths below;
- explicit approval under `docs/KOLIBRI_ACCURACY_POLICY.md` and the project’s default-change policy.

Approval would cover only the measured gfx1101 configuration/context range. It would not establish other GPUs, CUDA qualification, or general model/backend behavior.

### 4. Uncovered interaction risks

The supplied tests do not establish coverage of:

| Path | Minimum check |
|---|---|
| `DEC_STREAM` | Device-flag initialization completes before first use; V producers and attention consumers remain correctly ordered. |
| Graph capture | Flag setup is outside capture where required; replay selects the intended mode, including any supported configuration changes. |
| `vtc` / transposed V | Dispatch cannot send transposed storage into this row-strided arm; test the actual selection/fallback. |
| Mixed executor | Both executors observe consistent flag state and select the intended kernel; no stale state across initialization or switching. |

Also verify the device flag’s declaration/access does not introduce an unintended per-iteration flag load.

**Minimum next action:** retain opt-in status, inspect dispatch/initialization and generated ISA, then run the five-pair production-path confirmation. Report the existing result as **“+3.63% mean steady-forward throughput at 8K auto-fit on the tested RX 7800 XT configuration.”** No broader promotion yet.
