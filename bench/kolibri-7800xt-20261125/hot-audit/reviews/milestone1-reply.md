Warning: Extension package "/home/gbo/.pi/agent/npm/node_modules/pi-agent-web-access/package.json": Host-provided extension packages must be declared in peerDependencies with a "*" range, not dependencies: typebox. Installed copies can bypass the extension loader and create duplicate runtime modules.
## Verdict: **revise before promotion; keep as an opt-in milestone**

The reported results justify continuing this path. They do not yet close the stream-ordering and workspace-lifetime questions.

**Review limit:** I have no file-reading, execution, or skill-loading tools in this session. This is an **unconfirmed static review of your description**, not an inspection of `src/kolibri/kolibri_engine.cu` or the archived runs.

## 1. Event ordering: sufficient at the merge, not necessarily everywhere

`cudaStreamWaitEvent(st, s.slot_done, 0)` is sufficient **if**:

- `s.slot_done` is recorded on `slot_st` after every slot-graph write needed by the merge.
- Every consumer of those writes executes on `st` after the wait, or has its own transitive dependency.
- No host consumer or other stream relied on the removed host synchronization.
- Slot inputs and workspace cannot be overwritten before the slot graph finishes.

It orders subsequent work on `st`; it does not order unrelated streams or host accesses.

**Event reuse itself is normally safe:** an already-enqueued wait refers to the record current when that wait was submitted. Re-recording the event next layer does not retarget that wait. However, this does **not** protect slot buffers from premature reuse by the next layer. That protection must come from the surrounding stream dependencies.

### Highest-priority unresolved risk: CPU-result H2D

If `s.ey_cpu` is populated asynchronously on `g_st` and consumed by `k_moe_sum2` on another stream, the slot event does not establish that dependency unless the copy is explicitly upstream of that event.

Concrete fix, **if the dependency is currently absent**:

```cpp
// After the CPU-result H2D copy on g_st:
cudaEventRecord(s.cpu_copy_done, g_st);

// Before consuming that result on st:
cudaStreamWaitEvent(st, s.cpu_copy_done, 0);
```

Use a dedicated completion event, and verify the pinned source remains unchanged until the copy completes. Alternatively, enqueue the copy on the consuming stream if that fits the existing design.

For `s.yc`, trace its actual producer and every consumer separately; its ordering cannot be established from the sequence provided.

## 2. Early shared expert: plausible, but the Q8 split is not a complete proof

Separating `g_q8_slots` addresses the described overlap hazard. It does not establish that no other workspace overlaps.

Required ownership audit:

| Resource | Required invariant |
|---|---|
| `g_q8` | All remaining producers and consumers are serialized, including later layers. |
| `g_q8_slots` | Every relevant slot-graph node uses the new allocation, including captured node arguments. |
| `s.h` | Both paths only read it during overlap; its producer completes before both, and its next writer waits for both. |
| `s.dec_h16` | Its preparation precedes shared-expert consumption; no concurrent writer or hidden slot dependency. |
| `s.sg/su/sh/sy` | Shared-expert scratch is not reused before queued consumers complete. |
| `s.act` / `s.ey_h` | CPU workers and asynchronous copies complete before host reuse. |

A removed host synchronization can expose a **host-side lifetime bug** even when the final GPU merge is correctly ordered. In particular, returning from `pool_experts()` must mean all CPU writers are finished, and recycling pinned output must respect H2D completion.

Also audit `run_shexp()` for launches or copies hard-coded to `g_st`. Shared-expert work on `g_st` followed by a merge on `st` needs an explicit dependency when those streams differ.

## 3. Branch coverage needs verification

The described insertion is appropriately narrow **if it is inside the existing decode-only CPU-pool slot branch** and reliably marks the shared expert as already run.

Check these cases explicitly:

- CPU experts + resident slots + graph: intended overlap.
- No CPU picks: no accidental early execution or stale event wait.
- No resident picks: no wait on an unrecorded or stale slot event.
- Graph disabled/fallback: completion ordering still valid.
- Counters enabled: existing timing synchronization remains correct.
- First decode token and graph creation/recapture: correct buffers and valid event records.
- Prefill: flag cannot alter its execution path.
- Shared expert: executed exactly once, with the existing sum order.

Make the active marker indicate actual entry into the mixed path, not merely that the environment variable was set.

## 4. Performance evidence is encouraging, with bounded claims

**From your reported measurements**, fixed-88 improves by approximately **5.5–6.2%**, and auto-93 by approximately **2.8–2.9%**. Reversed order and consistent direction strengthen the result.

Forced history is appropriate here: it controls token inputs and isolates executor scheduling. Identical placement/hits strengthen that comparison. It does not establish an equivalent end-to-end generation gain.

Before promotion, I would require:

1. **Longer full-logit parity:** multiple histories spanning graph initialization, slot promotion/reselection, and repeated buffer/event reuse. Three forced steps are useful smoke coverage, not sufficient concurrency qualification.
2. **Repeated auto-fit A/B:** alternating control/candidate order, identical histories and placement, enough scored forwards to cross reselect boundaries. Preserve per-run results.
3. **Explicit stream-dependency coverage:** exercise `st != g_st` where supported; otherwise document/assert the invariant that makes it impossible.
4. **A normal-generation smoke test:** verify first-token and sustained execution outside the teacher-forced harness.

Do not rerun unrelated fusion experiments as part of this milestone.

## 5. Defaults, prefill and residency

Keeping the flag opt-in is correct. The supplied prefill times show no obvious regression, and the reported auto-fit slot count remains 93.

One additional check matters: **`g_q8_slots` allocation is a separate default-path change if unconditional.** Even with mixed execution disabled, it could affect memory headroom, allocation ordering or auto-fit. Prefer conditional allocation if safely compatible with graph setup, or document and test the unchanged default path’s memory behavior. Include allocation cleanup and failure handling.

## Minimum changes to close the review

- Document the producer → completion event → consumer edges for slot output, CPU H2D output and shared-expert output.
- Add any missing cross-stream dependency; do not replace it with a broad device synchronization.
- Audit host/pinned-buffer reuse after removal of the host wait.
- Extend parity through placement/reselection boundaries and test the branch matrix above.
- Verify the flag-off path’s allocation, prefill and residency behavior.

**Disposition:** promising opt-in prototype, **revise pending ordering proof and longer parity**. Nothing supplied warrants rejection, but short parity runs and a healthy GPU check do not by themselves qualify the asynchronous path.
