Warning: Extension package "/home/gbo/.pi/agent/npm/node_modules/pi-agent-web-access/package.json": Host-provided extension packages must be declared in peerDependencies with a "*" range, not dependencies: typebox. Installed copies can bypass the extension loader and create duplicate runtime modules.
**Disposition: revise, not reject.** The reported fixes address the original failures, and the 521-record byte-identical run is strong evidence. But the ordering proof still needs one reverse dependency and a shared-scratch audit.

This is a review of your description and reported results, not an independent code or test review; file and skill-reading tools are unavailable in this session.

## 1. Ordering and lifetime

### High: `s.ey_cpu` needs consumer → next-producer ordering

Your new event establishes:

```text
H2D writes ey_cpu → merge reads ey_cpu
```

It does **not alone** establish:

```text
merge finishes reading ey_cpu → next H2D overwrites ey_cpu
```

When `st == g_st`, stream ordering supplies that edge. When they differ, you need either:
- an event after the last consumer on `st`, waited on by `g_st` before the next overwrite; or
- a demonstrated existing dependency that provides the same ordering.

A host wait on `cpu_copy_done` protects **`ey_h` reuse**, not **`ey_cpu` reuse**. Whether this is an actual bug depends on buffer ownership and intervening synchronization.

### `s.ey_h`: described fix is sufficient, conditionally

Synchronizing the event recorded after its previous H2D protects the pinned source from overwrite. This requires every reuse/free path to obey that rule and every relevant H2D to be covered by the event.

### `s.slot_done`: reuse is not inherently unsafe

CUDA-style event reuse is valid when each consumer wait is submitted after its intended record and before a subsequent re-record. An already-submitted wait binds to the event’s then-current recording.

However, **event reuse safety is not slot-buffer reuse safety**. Verify that the next slot graph cannot overwrite outputs or scratch still consumed by the previous merge. Show that reverse edge separately.

### `s.dec_h16`: unresolved

The separate Q8 buffer does not prove all shared scratch is independent. Enumerate every reader and writer of `s.dec_h16` in:
- slot graph execution;
- early shared-expert execution;
- next-layer preparation.

Concurrent reads are fine. Any overlapping write needs ordering or separate storage. “Merge follows on `st`” does not order a conflicting operation on `slot_st`.

The missing event cleanup is secondary, but wire it into the existing lifecycle before merge, particularly if engine initialization can repeat.

## 2. Conditional `g_q8_slots`

**Correct in principle, subject to capture lifecycle.**

A captured graph retains its captured pointer; it does not reevaluate the global pointer at replay. Therefore require:

- Allocate the separate buffer **before any mixed-mode slot graph capture**.
- Keep it alive through all graph executions.
- Invalidate/recapture graphs if mode or backing allocation changes.
- Establish mode selection before initialization, or explicitly reject runtime changes.

Fallback to `g_q8` is correct only if non-mixed execution preserves the original serialization. A graph captured against `g_q8` cannot safely become a mixed graph merely because `g_q8_slots` was allocated later.

## 3. The outlier changes the claim

Using all supplied post-fix auto runs:

| Arm | Mean |
|---|---:|
| Control | 21.275 tok/s |
| Mixed | 21.4825 tok/s |

That is **about +0.98%, not +2.5%**. Excluding 20.42 gives approximately +2.64%, but exclusion needs an independently documented cause—not merely a slow result.

The outlier does not invalidate the experiment; it prevents a confident win claim.

**Minimal practical rule:** predeclare at least 10 matched control/mixed pairs, balance execution order, and hold prompt, residency, thermal preparation, and scoring window constant. Retain all valid runs. Report paired percentage differences and a 95% confidence interval. Call throughput a win only if its lower bound exceeds zero; assess prefill and auto-fit residency separately as hard gates.

Do not use the pre-lifetime-fix fixed-88 results to qualify the current revision.

## 4. Untested `st != g_st`

**Yes, it blocks qualification of that supported path**, especially because the reverse `ey_cpu` dependency remains unproven. It need not block a deliberately restricted experiment that explicitly requires `st == g_st`.

Required test:

1. Exercise the actual executor with a distinct nonblocking `st`.
2. Assert/log that the alternate-stream branch really executes.
3. Force repeated reuse of the same CPU-result buffers across consecutive layers and tokens.
4. Add controlled delay before the merge on `st` to expose premature next-copy overwrite; separately delay the H2D to stress host-source lifetime.
5. Compare full logits byte-for-byte against control, including a run across reselection.
6. Observe completion, device errors, and hangs—not merely successful submission.

A generic allocation/copy probe does not test these dependencies.

## 5. Milestone decision

**Remain “revise,” with a narrow route to acceptance:**

- Prove or fix last-consumer → next-writer ordering for device and slot buffers.
- Resolve `s.dec_h16` overlap.
- Establish allocation/capture lifetime invariants.
- Test the alternate-stream path, or explicitly prohibit it for this experiment.

After that, **pass as an opt-in experimental executor**, with the reported parity evidence clearly attributed and no established speedup claim yet. The current numbers support “promising, variable throughput,” not a demonstrated 2.5% win.
