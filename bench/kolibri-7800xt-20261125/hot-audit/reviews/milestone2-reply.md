Warning: Extension package "/home/gbo/.pi/agent/npm/node_modules/pi-agent-web-access/package.json": Host-provided extension packages must be declared in peerDependencies with a "*" range, not dependencies: typebox. Installed copies can bypass the extension loader and create duplicate runtime modules.
**Disposition: keep compact experimental and off by default; do not promote it.** Its speed benefit over mixed-only is unproven. This is a review of the supplied description, not a source inspection or independent validation; file/skill-reading tools are unavailable here.

### 1. Correctness

The layout is **conditionally correct**: resident outputs retain their original pick indices, miss GPU rows are zero, and `k_moe_sum2` retains its ordering. Your byte-identical logits support that tested configuration.

The remaining source-level checks are:

- `native_mmvq_slots` must honor each descriptor’s exact `y` pointer, without adding another slot/batch offset. Down must likewise honor each per-pick `x`.
- Descriptor storage must remain valid until consumed, with no unsafe reuse while device work is pending.
- Zeroing, quantization, gate/up, SwiGLU, down, CPU upload, and reduction must have the required stream/event ordering.
- `qrow` must use the quantizer’s actual padded Q8 row size; the allocation must accommodate all K rows.
- **Miss intermediates:** zeroing `ey2` does not initialize miss rows in `eg2/eu2/eh2`. Running SwiGLU and quantization across all K rows can therefore read stale or uninitialized miss data. Those results may be unused, but this deserves fixing or a demonstrated initialization guarantee—not dismissal because final logits match.
- Empty-resident dispatch must avoid an unsupported zero-count native launch.

Also exercise all-resident, all-miss, and alternating resident/miss layouts. Unchanged reduction ordering alone does not prove these cases safe.

### 2. Graph bypass

Losing replay is a **plausible explanation**, not an established cause. Descriptor setup, launch overhead, K-row FF quantization, and synchronization may also contribute.

Do **not** use null pointers as inactive slots unless the kernel explicitly guards them before every access. A possible graph-compatible design is fixed maximum descriptors with a device-side active count and guarded inactive work. Dummy buffers require care to avoid overlapping output writes.

That is another implementation experiment; first establish where compact spends its time.

### 3. Minimum performance decision

21.69 versus 21.43 tok/s is approximately **1.2%**, and the measurements are not a paired comparison. It proves no gain.

Minimum next action:

1. Resolve the miss-intermediate initialization question.
2. Run **10 same-session paired comparisons of mixed-only versus mixed+compact**, alternating order.
3. Hold placement/resident count, token histories, context, and build constant; report paired differences and variability.
4. Recheck full logits and retain prefill/auto-fit gates.

If that does not show a reproducible benefit beyond variability, **shelve compact** rather than pursue graph engineering immediately.

### 4. Next candidate

There is **no demonstrated mixed-path structural defect** in the supplied evidence that must be fixed first.

After closing this small compact evaluation, proceeding to a **separate, opt-in single weighted CPU-result candidate** is reasonable. Treat it as a numerical change: separate accuracy qualification and explicit approval before any default promotion. Keep mixed-only as the unchanged-arithmetic baseline.
