Independent source/timing review of this decode recipe. No runtime code changes. Find wrong attribution or missing evidence, and state the first architecture milestone. Raw trace CSVs preserved; the exact per-kernel reductions, raw run logs, source excerpts and request metadata are embedded below.

### docs/experiments/kolibri-polystrata-decode-recipe.md 
 # What PolyStrata actually does at 47 tok/s

## Reference and scope

The reference is `bench/kolibri-7800xt-20261125/runs/final8k-0-p.json`: 8,191 prompt IDs, 128 newly generated tokens in 2,710.4 ms, **47.23 tok/s** (pipe steady 47.06). PolyStrata commit `36e654b1b7eb4cb462202445be296ba012c75edf`; the local binary matches the archived SHA-256 `44e780f74428fcae91994e1449095f2bffd879910fb124026a4a346984c0cef0`. RX 7800 XT, gfx1101, eight CPU threads, context 12,288, FP16 KV, `--kv-whole`, `--window 1 --lookup 0 --no-draft --no-graphs`. No prefix reuse. Five other archived 8K runs with graph support enabled land at 45.61–45.79 tok/s; graph replay is not necessary for the result, and those cross-run numbers do not prove graphs are slower. Prefill in the reference was 35.314 s; do not port that path over strateu's faster MMQ prefill.

## Single-token path, in dependency order

1. **Prepare reusable activations.** `Kolibri1::layer_head` (`engine/src/poly/kolibri1.cpp:499`) produces both normalized FP32 and Q8_1 at attention input, and again after adding the attention residual at FFN input. The same Q8_1 row feeds Q/K/V and, separately, shared gate/up plus resident gate/up. These are two different activations, not one reused across the residual. `lin_raw` consumes the supplied quantized row (`engine.cpp:4589` onward). Shared down and routed down quantize their own SwiGLU outputs. The existing strateu residual + two-norm experiment did not implement this dataflow. A prior shared-Q8 experiment incorrectly let the FFN shared projections consume the attention-input Q8 row; its non-bitwise result does not disprove correctly scoped reuse. Poly's fused RMS uses its own reduction; a straight copy is a numerical change until proven otherwise.
2. **Run FP16 grouped attention as a three-kernel pipeline.** `Kolibri1::attn` calls `attend` (`kernels.cu:4119`), not the Q8-only HIP split-attention arm. FP16 K/V is position-major, KV-head then dimension; no transposed sliding V mirror. The actual trace shows `attn_score_reg_kernel<4,1,false>` (four query heads' coefficients in registers, eight positions per wave's tile, packed shuffle reduction); `attn_softmax_kernel` (256 threads, emits *normalized* weights in `[group/query tile][position][eight queries]` order in the same launch); `attn_value_t_kernel<1,false>` (eight queries, 32 position shares, 32 value lanes, sharing V across queries and joining the shares). This runs for all 50 layers, including the ring. The optional HIP split-value kernel is not the measured dispatch. The prior strateu 32-share experiment retained head-major weights and loaded them separately for each query; it did **not** reproduce this producer/consumer layout, score kernel, or normalization order.
3. **Use one required host rendezvous per mixed MoE layer.** `Engine::eval`'s `up` records a router-ready event before queueing the shared expert (`engine.cpp:7005–7016`). `moe_router` publishes scores and normalized activations with a mapped-host `copy2`/`copy3` GPU kernel (`engine.cpp:4646–4676`); `Engine::moe` waits on the event and the host does top-k/weights and placement. This is not “GPU top-k then copy IDs” as in strateu. Host top-k itself is not demonstrated to be essential: a route-and-publish kernel producing identical picks would be a valid alternative, but measure the whole handoff. The trace includes extra event waits (notably placement/upload paths); one *required router rendezvous* does not mean exactly 50 HIP synchronization calls overall.
4. **Keep the GPU expert leg on the compute queue and feed it during CPU work.** `Engine::moe` partitions the actual picks into cached, arrived staged, and CPU (`engine.cpp:5256–5285`); `cpu_experts` starts a worker task for GPU submission while other workers calculate misses (`engine.cpp:5361–5443`, `cpu_experts.cpp:370–372`). Cached picks are grouped for gate/up by format and availability, activation and Q8 packing, down, then weighted `add_scaled` into the token output. This is not a fixed K-row sentinel graph and there is no slot-stream completion join for the ordinary resident leg. Any upload wait belongs at the first consumer of that upload. Do not infer a speed win from compact batching alone: the earlier compact experiment did not reproduce this queue, input-sharing, or merge.
5. **Return one weighted CPU vector, read it from mapped memory, and continue.** `cpu_experts.cpp:446–452` groups each token's host picks into one weighted result. `Engine::moe_add` (`engine.cpp:5523`) enqueues `axpy(h_cpu_, …, fo_)` after the resident additions; the next layer's router wait is the lifetime fence for reusing `h_cpu_` (`engine.cpp:5446`). There is no per-layer K×N return DMA and no separate host wait on its completion. This is the scheduling reason to revisit the single-vector design; pricing only MB over PCIe missed the synchronization cost. Resident→CPU grouped addition and CPU dot behavior need numerical qualification. To test the scheduling hypothesis first, map the existing per-pick rows and retain `k_moe_sum2` order, with the equivalent lifetime proof.
6. **Use pooled placement and bounded weight lookahead.** Poly's reference reports 5,186 slots / 11,775 MiB and 74.55% hits (28,626/38,400), vs strateu's 93 per layer (4,650 logical slots, 10.50 GiB in the new trace). Entries are not directly exchangeable; models share quantization but layouts and budgets differ. Poly trades resident entries and can score the next layer's router on the current activation, stage likely misses on its copy queue and opportunistically upload a current miss. The true router still chooses all six experts. `STRATA_POLY_AHEAD=0` disables that lookahead/staging family; it is not token speculation. A larger cache is not a sufficient explanation (the archived 8K CPU-only Poly run was 22.46 tok/s, but also changed other placement conditions). Don't borrow prefill scratch or lower the prefill cache/reserve to reproduce Poly's extra capacity.

## Lookahead is not required on this workload

Four fresh unprofiled requests in ON/OFF/OFF/ON order varied only `STRATA_POLY_AHEAD`. Decode times were **2,774.0 / 2,748.7 / 2,751.0 / 2,750.2 ms** for 128 tokens (46.14–46.57 tok/s); every run reported 28,626/38,400 hits. Disabling the feature did not hurt this workload. This is a switch-level result, not proof about how often lookahead dispatched when enabled or about other workloads. Port it last. Raw commands and logs: `hot-audit/recipe-ahead-ab/`.

## Fresh diagnostic traces, not scored timings

`recipe_trace.py` uses consecutive vocabulary projection ends to delimit four decode windows, rejects prompt-crossing windows, clips all intervals, and reports a device union rather than adding concurrent intervals. See `hot-audit/recipe-poly-8k/` and `hot-audit/recipe-strateu-8k/` for commands, trace CSVs and decode summaries. Both ran the same 8K prompt; Poly used natural generation and strateu forced IDs, so these are mechanism measurements, not an identical-history performance A/B. HIP tracing itself adds overhead; Poly's traced request was only five new tokens. Do not apply the trace deltas as additive speedups or subtract them from an unprofiled score.

| Per measured token | Poly no graphs | strateu load-8 + mixed |
|---|---:|---:|
| Attention score + softmax + value kernel sum | 2.537 ms | 7.724 ms |
| RMS kernels, including Poly fused output-Q8 normalization | 1.242 ms | 2.688 ms |
| Standalone activation quantizer launches | 145.8 | 501 |
| Standalone activation quantizer kernel sum | 0.538 ms | 1.223 ms |
| HIP event synchronize calls | 64 | 100 |
| Async memcpy API calls | 15 | 150 |
| Kernel + copy interval union | 15.061 ms | 20.444 ms |
| Vocab-to-vocab elapsed | 41.160 ms | 53.132 ms |

Strateu's 150 memcpy API calls include mapped-copy implementations reported as device kernels, so DMA counts alone hide the handoff difference; Poly's actual H2D DMA time was *higher* (2.675 vs 0.439 ms/token). It uploads weights while other work proceeds, not one activation-result DMA for every layer. Poly also issued more host `hipLaunchKernel` calls in this trace (1,479 vs 1,294, excluding strateu's 50 graph launches). “Fewer host launches” is not the explanation. The measured attention pipeline explains the largest clearly isolated device span, ~5.2 ms/token in these traces. The rest is a mix of norms/quantization, placement/CPU and scheduling exposure; `wall − device union` includes profiler overhead and is **not** a measure of CPU compute or savings.

## Port the decode path as two coherent units

- **First fill the missing timing evidence:** add a decode-only matched-history diagnostic with per-layer spans at router publication, CPU begin/end, resident begin/end, merge and next publication; capture CPU dispatched/staged/resident picks, bytes and GPU interval union. Preserve the original traces. Establish 20–22 ms/token as the *whole-token target*, not the predicted sum of optimizations. At the prior 24.69 tok/s combined measurement the residual is 19.35 ms/token relative to the archived 47.23 result; the compared runs are not a same-day matched pair.
- **Priority 1 — full attention port:** position-major FP16 decode-cache view, register-grouped QK, softmax→packed weight producer, and tiled PV consumer together. Start with same-captured-Q/K/V replays at ring wrap and 8K/32K with packing and KV writes charged. Reuse existing cache storage where possible; if prefill-layout conversion is needed, time and gate it separately, including first token and reserve. Target the whole block near the traced Poly budget, not an isolated PV speedup. Keep numerical order changes opt-in and qualify them with aligned logits, repeatability and the paired 33-case gate.
- **Priority 2 — one-queue mixed layer:** produce two immutable Q8 images at their actual norm boundaries; use the same explicit stream for publication, shared work, resident work and merge; route once, submit resident work from a CPU worker while the pool runs; test mapped unweighted rows before the weighted single-vector arm. Instrument buffer ownership at the next router fence and teardown. Only after matching the static partition, price adaptive placement/lookahead separately and account for any copies, not just increased hit rate. Bitwise full logits for unchanged arithmetic; any changed summation or device selection must use the numerical track.
- **Joint acceptance:** same-day direct default/candidate/Poly comparison with the same model/prompt, same forced histories wherever feasible, no speculation, steady 512/8K/32K and serving first-token/tails, stable auto-fit residency and no prefill regression. Do not promote or forecast 45–50 tok/s without that measurement. No engine runtime/default changes in this analysis.


### bench/kolibri-7800xt-20261125/recipe_trace.py 
 """Report decode-only wall/device spans between consecutive vocabulary projections (ns → ms)."""
import collections
import csv
import statistics
import sys
from pathlib import Path


def read(path, kind):
    with (path / f'trace_{kind}_trace.csv').open() as f:
        yield from csv.DictReader(f)


def bounds(row):
    return int(row['Start_Timestamp']), int(row['End_Timestamp'])


def name(row):
    return row['Kernel_Name'].split('(')[0] if 'namespace' not in row['Kernel_Name'] else row['Kernel_Name'].replace('(anonymous namespace)::', '').split('(')[0].split('::')[-1]


def union(spans):
    end = total = 0
    for a, b in sorted(spans):
        total += max(0, b - max(a, end))
        end = max(b, end)
    return total


def report(path, count):
    ends = sorted(bounds(r)[1] for r in read(path, 'kernel') if r['Grid_Size_X'] == '4096000' and 'native_q6_k_mmvq_kernel<false>' in r['Kernel_Name'])[-count:]
    if len(ends) != count or count < 2 or max(b-a for a,b in zip(ends, ends[1:])) > 250_000_000:
        raise ValueError(f'{path}: invalid steady decode window: {ends}')
    print(path, 'windows', count-1, 'wall ms', round(statistics.mean(b-a for a,b in zip(ends,ends[1:]))/1e6, 3))
    device = []
    for stream in ('kernel', 'memory_copy', 'hip_api'):
        groups = collections.defaultdict(lambda: [0,0])
        for row in read(path,stream):
            x,y = bounds(row)
            a,b = max(x,ends[0]),min(y,ends[-1])
            if a >= b:
                continue
            label = name(row) if stream == 'kernel' else row.get('Direction',row.get('Function'))
            groups[label][0] += 1
            groups[label][1] += b-a
            if stream != 'hip_api':
                device.append((a,b))
        print(stream, 'count/token', round(sum(c for c,t in groups.values())/(count-1),2))
        for key,(c,t) in sorted(groups.items(),key=lambda k:-k[1][1]):
            print(f'  {t/(count-1)/1e6:7.3f} ms {c/(count-1):6.1f} {key}')
    print('device union ms/token',round(union(device)/(count-1)/1e6,3))


if __name__ == '__main__':
    report(Path(sys.argv[1]), int(sys.argv[2]))


### bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k/request.json 
 {
  "done": {
    "produced": 5,
    "prompt_ids": 8191,
    "prompt_ms": 38401.0,
    "decode_ms": 164.6,
    "finish": "length",
    "reused": 0,
    "fresh": 8191,
    "hits": 440,
    "lookups": 1500,
    "misses": 1060,
    "tok_per_s": 30.376670716889432,
    "poly_ram_blobs": 0,
    "poly_file_blobs": 0,
    "poly_file_mb": 0.0
  },
  "intervals": {
    "intervals": 4,
    "mean_ms": 41.130917749999995,
    "median_ms": 41.0357745,
    "window_ms": 164.523671,
    "tok_per_s": 24.31261091906951,
    "first_ms": 0.0,
    "first_interval_ms": 39.686414,
    "steady_tok_per_s": 24.03128739043025
  },
  "token_times_ns": [
    0,
    39686414,
    79683698,
    122449406,
    164523671
  ],
  "gen_to_first_t_ms": 38402.159432,
  "info": {
    "context": 12288,
    "expert_slots": 5186,
    "expert_cache_mib": 11775,
    "pool_workers": 8,
    "conversation_cache_mib": 0,
    "conversation_cache_slots": 4,
    "conversation_cache_min_free_mib": 2560,
    "vram_free_mib": 1018,
    "vram_elastic": 1,
    "batch_slots": 0,
    "co_read": 0,
    "sessions": 1,
    "pinned_tokens": 0,
    "engine": "0.1.66"
  },
  "marker_seen": false,
  "wall_s": 51.415763517987216,
  "load_before": [
    "0.20",
    "0.07",
    "0.29"
  ],
  "load_after": [
    "1.50",
    "0.47",
    "0.42"
  ],
  "command": [
    "/usr/bin/rocprofv3",
    "--hip-runtime-trace",
    "--kernel-trace",
    "--memory-copy-trace",
    "-f",
    "csv",
    "-d",
    "/home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k",
    "-o",
    "trace",
    "--",
    "/home/gbo/develop/PolyStrata/engine/build-kolibri-7800xt/strata-poly",
    "--model",
    "/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf",
    "--serve",
    "--max-context",
    "12288",
    "--threads",
    "8",
    "--window",
    "1",
    "--lookup",
    "0",
    "--no-draft",
    "--kv",
    "fp16",
    "--kv-whole",
    "--prompt-batch",
    "512",
    "--vram-reserve-mib",
    "1024",
    "--ram-experts-mib",
    "-1",
    "--no-graphs"
  ],
  "environment": {
    "HIP_VISIBLE_DEVICES": "0",
    "ROCR_VISIBLE_DEVICES": "0",
    "STRATA_GEMM_DETERMINISTIC": "1"
  }
}


### bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k/profiled.log 
 # stdout
INFO context=12288 expert_slots=5186 expert_cache_mib=11775 pool_workers=8 conversation_cache_mib=0 conversation_cache_slots=4 conversation_cache_min_free_mib=2560 vram_free_mib=1018 vram_elastic=1 batch_slots=0 co_read=0 sessions=1 pinned_tokens=0 engine=0.1.66
READY 12288 stop
RESUME 0
PP 163 8191 503 323.8
PP 491 8191 1521 322.9
PP 655 8191 2421 270.6
PP 819 8191 3285 249.3
PP 982 8191 4176 235.2
PP 1146 8191 4996 229.4
PP 1310 8191 5823 225.0
PP 1474 8191 6634 222.2
PP 1638 8191 7515 218.0
PP 1801 8191 8226 218.9
PP 1965 8191 8903 220.7
PP 2129 8191 9575 222.4
PP 2293 8191 10272 223.2
PP 2457 8191 11171 219.9
PP 2620 8191 11934 219.5
PP 2784 8191 12649 220.1
PP 2948 8191 13438 219.4
PP 3112 8191 14156 219.8
PP 3276 8191 14980 218.7
PP 3439 8191 15745 218.4
PP 3603 8191 16470 218.8
PP 3767 8191 17217 218.8
PP 3931 8191 17957 218.9
PP 4095 8191 18780 218.0
PP 4258 8191 19483 218.5
PP 4422 8191 20218 218.7
PP 4586 8191 20944 219.0
PP 4750 8191 21707 218.8
PP 4914 8191 22575 217.7
PP 5077 8191 23268 218.2
PP 5241 8191 23998 218.4
PP 5405 8191 24765 218.3
PP 5569 8191 25534 218.1
PP 5733 8191 26364 217.5
PP 5896 8191 27095 217.6
PP 6060 8191 27857 217.5
PP 6224 8191 28626 217.4
PP 6388 8191 29418 217.1
PP 6552 8191 30326 216.0
PP 6715 8191 31100 215.9
PP 6879 8191 31853 216.0
PP 7043 8191 32635 215.8
PP 7207 8191 33419 215.7
PP 7371 8191 34344 214.6
PP 7534 8191 35149 214.3
PP 7698 8191 35928 214.3
PP 7862 8191 36708 214.2
PP 8026 8191 37484 214.1
PP 8190 8191 38347 213.6
PP 8191 8191 38401 213.3
T 44
T 2398
T 32
T 53
T 49
DONE 5 8191 38401.0 164.6 length 0 0 0 440 1500 0 0 0.0 8191 0
# stderr
W20261128 12:34:51.920981 139906707673920 simple_timer.cpp:55] [rocprofv3] tool initialization ::     0.004098 sec
W20261128 12:34:51.938846 139906707673920 simple_timer.cpp:55] [rocprofv3] '/home/gbo/develop/PolyStrata/engine/build-kolibri-7800xt/strata-poly --model /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf --serve --max-context 12288 --threads 8 --window 1 --lookup 0 --no-draft --kv fp16 --kv-whole --prompt-batch 512 --vram-reserve-mib 1024 --ram-experts-mib -1 --no-graphs' ::     0.000001 sec
W20261128 12:34:51.963814 139906707673920 tool.cpp:2422] HIP (runtime) version 7.2.0 initialized (instance=0)
W20261128 12:34:51.995707 139906707673920 tool.cpp:2422] HSA version 8.20.2 initialized (instance=0)
strata-poly: loaded in 5.2 s; 5186 of 19200 routed experts in VRAM (11.5 GiB), 8 CPU threads
strata-poly: ready for requests (context 12288); an engine that waits for one uses no CPU
strata serve: prompt 8191 tokens = 0 reused + 8191 read in 38401 ms (213.3 tok/s), 5 generated in 165 ms (30.4 tok/s)
strata-poly: the engine's input closed without a QUIT (the server ended, or was ended); the engine ends
strata-poly: 0 of 8191 prompt tokens were not read again (0.0%); 0 conversations parked in 0 MiB, 0 pushed out; 1006 MiB of VRAM free at the end
strata-poly: the engine ends (exit code 0)
W20261128 12:35:36.877944 139906707673920 simple_timer.cpp:55] [rocprofv3] '/home/gbo/develop/PolyStrata/engine/build-kolibri-7800xt/strata-poly --model /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf --serve --max-context 12288 --threads 8 --window 1 --lookup 0 --no-draft --kv fp16 --kv-whole --prompt-batch 512 --vram-reserve-mib 1024 --ram-experts-mib -1 --no-graphs' ::    44.939099 sec
E20261128 12:35:36.923896 139906707673920 output_stream.cpp:111] Opened result file: /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k/trace_kernel_trace.csv
E20261128 12:35:39.332245 139906707673920 output_stream.cpp:111] Opened result file: /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k/trace_hip_api_trace.csv
E20261128 12:35:42.886021 139906707673920 output_stream.cpp:111] Opened result file: /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k/trace_memory_copy_trace.csv
E20261128 12:35:42.920909 139906707673920 output_stream.cpp:111] Opened result file: /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k/trace_agent_info.csv
W20261128 12:35:42.946922 139906707673920 simple_timer.cpp:55] [rocprofv3] output generation ::     6.027984 sec
W20261128 12:35:42.947483 139906707673920 simple_timer.cpp:55] [rocprofv3] tool finalization ::     6.028689 sec


### bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k/decode-summary.txt 
 bench/kolibri-7800xt-20261125/hot-audit/recipe-poly-8k windows 4 wall ms 41.16
kernel count/token 1479.25
    3.216 ms  290.2 native_q4_k_mmvq_kernel<false>
    1.181 ms   50.0 attn_value_t_kernel<1, false>
    1.023 ms   44.8 add_scaled_kernel
    0.935 ms   50.0 attn_score_reg_kernel<4, 1, false>
    0.824 ms   50.0 gemv_kernel<float>
    0.636 ms   26.0 native_q6_k_mmvq_kernel<false>
    0.623 ms  100.0 native_add_rms_norm_q8_1_kernel<1024>
    0.619 ms  101.0 rms_norm_kernel
    0.606 ms   45.8 MmvqSlots>
    0.538 ms  145.8 native_quantize_q8_1_kernel
    0.448 ms  100.0 head_norm_rope_kernel<false>
    0.421 ms   50.0 attn_softmax_kernel
    0.374 ms   33.5 native_q4_k_mmvq_kernel<true>
    0.354 ms   31.8 native_q6_k_mmvq_kernel<true>
    0.332 ms  100.0 axpy_kernel
    0.307 ms  100.0 store_f16_kernel
    0.269 ms   44.8 swiglu_clamp_rows_kernel
    0.247 ms   13.2 MmvqSlots, 1>
    0.170 ms   50.0 swiglu_clamp_kernel
    0.134 ms   51.0 copy2_kernel
    0.016 ms    0.8 likeliest_kernel
    0.002 ms    0.8 __amd_rocclr_copyBuffer
memory_copy count/token 14.25
    2.675 ms   14.0 MEMORY_COPY_HOST_TO_DEVICE
    0.011 ms    0.2 MEMORY_COPY_DEVICE_TO_HOST
hip_api count/token 2487.0
   11.533 ms 1478.8 hipLaunchKernel
    1.965 ms   64.0 hipEventSynchronize
    1.226 ms  838.2 hipGetLastError
    0.652 ms   78.0 hipEventRecord
    0.543 ms    3.2 hipStreamSynchronize
    0.220 ms   15.0 hipMemcpyAsync
    0.019 ms    9.8 hipEventQuery
device union ms/token 15.061


### bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/run.log 
 STRATA_HIPBLASLT_TUNING=/home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/gfx1101-hipblaslt-shared-experimental.txt
ROCR_VISIBLE_DEVICES=0
STRATA_KOLIBRI_ATTN_PV_LOAD8=1
STRATA_KOLIBRI_PF_CHUNK=512
STRATA_KOLIBRI_EXPERT_F16=0
STRATA_KOLIBRI_ATTN_MB=512
STRATA_GEMM_DETERMINISTIC=1
STRATA_KOLIBRI_DEC_MIXED_EXEC=1
STRATA_KOLIBRI_DECODE_BENCH=1
STRATA_KOLIBRI_PF_MMQ=1
HIP_VISIBLE_DEVICES=0
STRATA_KOLIBRI_RES_TOP=56
+ rocprofv3 --hip-runtime-trace --kernel-trace --memory-copy-trace -f csv -d /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k -o trace -- ./build-kolibri-7800xt/strata-kolibri --model /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf --tokens-file tools/kolibri/decode_ids8191.txt --ctx 12288 --cpu-threads 8 --prefill --force 286,3515,310,262,14292,1343,1444,46,17156,32,51,48 --expert-slots auto --expert-slots-hot --expert-slots-profile /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/profile.tsv --expert-slots-swaps 96 --expert-slots-swaps-final 2048 --expert-slots-reselect-every 1024
W20261128 12:36:16.681708 140263297113600 simple_timer.cpp:55] [rocprofv3] tool initialization ::     0.003326 sec
W20261128 12:36:16.698208 140263297113600 simple_timer.cpp:55] [rocprofv3] './build-kolibri-7800xt/strata-kolibri --model /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf --tokens-file tools/kolibri/decode_ids8191.txt --ctx 12288 --cpu-threads 8 --prefill --force 286,3515,310,262,14292,1343,1444,46,17156,32,51,48 --expert-slots auto --expert-slots-hot --expert-slots-profile /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/profile.tsv --expert-slots-swaps 96 --expert-slots-swaps-final 2048 --expert-slots-reselect-every 1024' ::     0.000001 sec
kolibri: decode acceleration off (--expert-slots must be zero); running the plain decode path
W20261128 12:36:16.698765 140263297113600 tool.cpp:2422] HIP (runtime) version 7.2.0 initialized (instance=0)
W20261128 12:36:16.722957 140263297113600 tool.cpp:2422] HSA version 8.20.2 initialized (instance=0)
strata-kolibri: /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf: 903 tensors (layout checked); experts 50 x 384 blobs repacked, 42.90 GiB pinned; dense 1.62 GiB on the GPU; native expert kernels for 25 / 50 layers; 10.7 s
prefill gemm: hipBLASLt tuning enabled (3 rows, gfx1101, version 100202)
strata-kolibri: expert cache: PER-LAYER residency map (50 layers x 384 experts), not one global set (default; --no-expert-slots-per-layer for a single set)
strata-kolibri: expert cache: a round every 1024 position(s), at most 96 move(s) mid-request and 2048 after a request, min gain 1.50, decay 0.70
strata-kolibri: prefill pool: 8 lane(s) = the host + 7 thread(s), 7 pinnable physical core(s), pinned
strata cpu pool: warning: 8 CPU expert workers are configured, but this CPU has 8 physical cores. Two workers on one core share its memory bandwidth and slow each other down. Recommended: --pool-workers 7 (or leave it out: the engine picks that by itself). It still runs as configured.
kolibri: expert streaming unavailable (--expert-slots moves expert rows between legs); serving this run on the CPU pool
strata-kolibri: prefill pipeline: second activation set allocated (A2b step 1, unused)
strata-kolibri: STRATA_KOLIBRI_PF_MMQ: prompt experts on the int8 tensor units (gate/up 1474560 B, down 1095840 B per expert, 3072 selections a chunk)
strata-kolibri: MMQ requires direct shared-expert tuning; FP16-resident expert layers and unsupported configurations retain the pool.
strata-kolibri: expert cache fit: 11506 MiB free after dense+KV+scratch -> 93 slots/layer (10.50 GiB), 700 MiB kept for the runtime, 53 MiB left
strata-kolibri: hot profile: 85-93 resident expert(s) per layer seeded from /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/profile.tsv -- one set per layer (4642 layered line(s), 0 global line(s))
strata-kolibri: expert cache: 93 slots/layer = 10.39 GiB VRAM
strata-kolibri: (ctx, slots) draw on the same VRAM: 1 slot = 114 MiB = 5857 context tokens at 20.0 KB/token; ctx 12288 x 20480 = 0.23 GiB, 706 MiB free (reserve 700 MiB)
kolibri: MMQ layer-pair active (separate attention and products)
strata-kolibri: MMQ active (direct shared-expert tuning verified)
kolibri: MMQ pair cache: 5788 reuses, 13769256960 host bytes avoided
PFchunk 1024/8190 4081ms
strata-kolibri: hot slots [round: chunk at position 1024]: 96 expert(s) newly resident after 29919128 picks (mean gain 64.44+), 218 MiB over PCIe in 19.0 ms, budget 96 (per-layer map)
kolibri: MMQ pair cache: 5123 reuses, 12193628160 host bytes avoided
PFchunk 2048/8190 8357ms
strata-kolibri: hot slots [round: chunk at position 2048]: 96 expert(s) newly resident after 30226328 picks (mean gain 114.92+), 216 MiB over PCIe in 18.9 ms, budget 96 (per-layer map)
kolibri: MMQ pair cache: 6282 reuses, 14956185600 host bytes avoided
PFchunk 3072/8190 12185ms
strata-kolibri: hot slots [round: chunk at position 3072]: 96 expert(s) newly resident after 30533528 picks (mean gain 75.71+), 218 MiB over PCIe in 18.8 ms, budget 96 (per-layer map)
kolibri: MMQ pair cache: 6456 reuses, 15355914240 host bytes avoided
PFchunk 4096/8190 16199ms
strata-kolibri: hot slots [round: chunk at position 4096]: 96 expert(s) newly resident after 30840728 picks (mean gain 70.20+), 216 MiB over PCIe in 18.6 ms, budget 96 (per-layer map)
kolibri: MMQ pair cache: 6034 reuses, 14342430720 host bytes avoided
PFchunk 5120/8190 20020ms
strata-kolibri: hot slots [round: chunk at position 5120]: 96 expert(s) newly resident after 31147928 picks (mean gain 70.69+), 218 MiB over PCIe in 18.8 ms, budget 96 (per-layer map)
kolibri: MMQ pair cache: 6174 reuses, 14679797760 host bytes avoided
PFchunk 6144/8190 23907ms
strata-kolibri: hot slots [round: chunk at position 6144]: 96 expert(s) newly resident after 31455128 picks (mean gain 72.76+), 217 MiB over PCIe in 19.0 ms, budget 96 (per-layer map)
kolibri: MMQ pair cache: 6063 reuses, 14411304960 host bytes avoided
PFchunk 7168/8190 27831ms
strata-kolibri: hot slots [round: chunk at position 7168]: 96 expert(s) newly resident after 31762328 picks (mean gain 77.49+), 218 MiB over PCIe in 19.0 ms, budget 96 (per-layer map)
kolibri: MMQ pair cache: 6059 reuses, 14408202240 host bytes avoided
PFchunk 8190/8190 31926ms
strata-kolibri: hot slots [after prompt]: 887 expert(s) newly resident after 32068928 picks (mean gain 32.87+), 2020 MiB over PCIe in 205.3 ms, budget 2048 (per-layer map)
kolibri: mixed-layer executor active
kolibri: decode PV ordered-load active
DECODE_INPUTS 105270 286 3515 310 262 14292 1343 1444 46 17156 32 51 48
W20261128 12:37:02.540205 140263297113600 simple_timer.cpp:55] [rocprofv3] './build-kolibri-7800xt/strata-kolibri --model /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf --tokens-file tools/kolibri/decode_ids8191.txt --ctx 12288 --cpu-threads 8 --prefill --force 286,3515,310,262,14292,1343,1444,46,17156,32,51,48 --expert-slots auto --expert-slots-hot --expert-slots-profile /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/profile.tsv --expert-slots-swaps 96 --expert-slots-swaps-final 2048 --expert-slots-reselect-every 1024' ::    45.841998 sec
E20261128 12:37:02.583277 140263297113600 output_stream.cpp:111] Opened result file: /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/trace_kernel_trace.csv
E20261128 12:37:03.868432 140263297113600 output_stream.cpp:111] Opened result file: /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/trace_hip_api_trace.csv
E20261128 12:37:05.580986 140263297113600 output_stream.cpp:111] Opened result file: /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/trace_memory_copy_trace.csv
E20261128 12:37:05.856915 140263297113600 output_stream.cpp:111] Opened result file: /home/gbo/develop/strateu/bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/trace_agent_info.csv
W20261128 12:37:05.872576 140263297113600 simple_timer.cpp:55] [rocprofv3] output generation ::     3.298136 sec
W20261128 12:37:05.873585 140263297113600 simple_timer.cpp:55] [rocprofv3] tool finalization ::     3.299266 sec
gen: 44 125629 5274 12000 2376 589 622 44 543 32 13949 735 48
DECODE_BENCH prefill_ms=32132.015 steady_ms=263.066 steady_steps=5


### bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k/decode-summary.txt 
 bench/kolibri-7800xt-20261125/hot-audit/recipe-strateu-8k windows 4 wall ms 53.132
kernel count/token 1794.0
    3.476 ms   10.0 void k_attn_from_scores<true>
    2.937 ms  275.0 native_q4_k_mmvq_kernel<false>
    2.610 ms   40.0 void k_attn_from_scores<false>
    2.091 ms  125.0 MmvqIds>
    1.638 ms   50.0 k_attn_scores_grouped
    1.564 ms  100.0 k_rms_add
    1.223 ms  501.0 native_quantize_q8_1_kernel
    1.124 ms  101.0 k_rms
    0.599 ms   26.0 native_q6_k_mmvq_kernel<false>
    0.499 ms   50.0 k_attn_prep
    0.448 ms   50.0 k_gemv_f32_v4
    0.395 ms  150.0 __amd_rocclr_copyBuffer
    0.345 ms   25.0 MmvqIds, 1>
    0.331 ms   50.0 route_sigmoid_logit_add<384, 6>
    0.261 ms  100.0 k_swiglu
    0.246 ms   50.0 k_moe_sum2
    0.206 ms   25.0 native_q6_k_mmvq_kernel<true>
    0.201 ms   25.0 native_q4_k_mmvq_kernel<true>
    0.145 ms   40.0 k_kt_window
    0.007 ms    1.0 void k_row<12>
memory_copy count/token 51.0
    0.439 ms   50.0 MEMORY_COPY_HOST_TO_DEVICE
    0.046 ms    1.0 MEMORY_COPY_DEVICE_TO_HOST
hip_api count/token 3109.25
   14.921 ms 1294.0 hipLaunchKernel
    6.463 ms  100.0 hipEventSynchronize
    2.245 ms   50.0 hipGraphLaunch
    2.229 ms  200.0 hipEventRecord
    2.041 ms  150.0 hipMemcpyAsync
    1.829 ms 1213.0 hipGetLastError
    0.872 ms  100.0 hipStreamWaitEvent
    0.491 ms    1.2 hipDeviceSynchronize
    0.115 ms    1.0 hipMemcpy
device union ms/token 20.444


### bench/kolibri-7800xt-20261125/hot-audit/recipe-ahead-ab/0-on.json 
 {
  "done": {
    "produced": 128,
    "prompt_ids": 8191,
    "prompt_ms": 35338.1,
    "decode_ms": 2774.0,
    "finish": "length",
    "reused": 0,
    "fresh": 8191,
    "hits": 28626,
    "lookups": 38400,
    "misses": 9774,
    "tok_per_s": 46.142754145638065,
    "poly_ram_blobs": 0,
    "poly_file_blobs": 0,
    "poly_file_mb": 0.0
  },
  "intervals": {
    "intervals": 127,
    "mean_ms": 21.84204874015748,
    "median_ms": 19.162178,
    "window_ms": 2773.94019,
    "tok_per_s": 45.78325100801831,
    "first_ms": 0.0,
    "first_interval_ms": 34.441453,
    "steady_tok_per_s": 45.99381569271371
  },
  "token_times_ns": [
    0,
    34441453,
    67108062,
    103574394,
    136637221,
    173552780,
    203925896,
    231850258,
    261624822,
    293886274,
    326946937,
    356610451,
    386159633,
    416632903,
    446475912,
    474574112,
    505133638,
    534132320,
    562317683,
    591052499,
    620027923,
    648132479,
    675070033,
    705375471,
    734178034,
    758883836,
    787111244,
    820729950,
    849592159,
    878987966,
    906163195,
    932510159,
    960313623,
    987390862,
    1011479324,
    1039175020,
    1065630940,
    1091085105,
    1111926999,
    1134115461,
    1155460153,
    1179894545,
    1207245568,
    1229097248,
    1250893543,
    1274340779,
    1297199450,
    1322596764,
    1341344216,
    1360713058,
    1381914713,
    1401162937,
    1419262667,
    1437909825,
    1455797444,
    1473574572,
    1490890877,
    1508417130,
    1525984241,
    1543266742,
    1560051615,
    1577077305,
    1593976929,
    1612415048,
    1629247973,
    1646062179,
    1663160506,
    1686229613,
    1709827360,
    1732897585,
    1755954191,
    1779953114,
    1803816613,
    1825993550,
    1848027240,
    1867131029,
    1885241795,
    1902967588,
    1920939577,
    1938911356,
    1955170593,
    1971602760,
    1988143532,
    2005500766,
    2022649449,
    2039141820,
    2055302788,
    2074332125,
    2094446678,
    2113578125,
    2131744696,
    2149987814,
    2167483894,
    2186314319,
    2204070354,
    2223232532,
    2240043107,
    2256135699,
    2272716072,
    2288548710,
    2304415081,
    2320688636,
    2336831654,
    2353115056,
    2370274775,
    2389191036,
    2408541091,
    2427314315,
    2446076853,
    2468234234,
    2489248430,
    2509030811,
    2526283489,
    2543145957,
    2560789755,
    2577830461,
    2596058773,
    2612546255,
    2628630326,
    2644146437,
    2660707324,
    2677401051,
    2693510685,
    2709833618,
    2726082937,
    2741961810,
    2758168665,
    2773940190
  ],
  "gen_to_first_t_ms": 35339.13161,
  "info": {
    "context": 12288,
    "expert_slots": 5186,
    "expert_cache_mib": 11775,
    "pool_workers": 8,
    "conversation_cache_mib": 0,
    "conversation_cache_slots": 4,
    "conversation_cache_min_free_mib": 2560,
    "vram_free_mib": 1018,
    "vram_elastic": 1,
    "batch_slots": 0,
    "co_read": 0,
    "sessions": 1,
    "pinned_tokens": 0,
    "engine": "0.1.66"
  },
  "marker_seen": false,
  "wall_s": 44.339430419000564,
  "load_before": [
    "1.34",
    "0.74",
    "0.53"
  ],
  "load_after": [
    "1.90",
    "0.95",
    "0.61"
  ],
  "command": [
    "/home/gbo/develop/PolyStrata/engine/build-kolibri-7800xt/strata-poly",
    "--model",
    "/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf",
    "--serve",
    "--max-context",
    "12288",
    "--threads",
    "8",
    "--window",
    "1",
    "--lookup",
    "0",
    "--no-draft",
    "--kv",
    "fp16",
    "--kv-whole",
    "--prompt-batch",
    "512",
    "--vram-reserve-mib",
    "1024",
    "--ram-experts-mib",
    "-1",
    "--no-graphs"
  ],
  "environment": {
    "HIP_VISIBLE_DEVICES": "0",
    "ROCR_VISIBLE_DEVICES": "0",
    "STRATA_GEMM_DETERMINISTIC": "1",
    "STRATA_POLY_AHEAD": "1"
  }
}


### bench/kolibri-7800xt-20261125/hot-audit/recipe-ahead-ab/1-off.json 
 {
  "done": {
    "produced": 128,
    "prompt_ids": 8191,
    "prompt_ms": 35375.4,
    "decode_ms": 2748.7,
    "finish": "length",
    "reused": 0,
    "fresh": 8191,
    "hits": 28626,
    "lookups": 38400,
    "misses": 9774,
    "tok_per_s": 46.567468257721835,
    "poly_ram_blobs": 0,
    "poly_file_blobs": 0,
    "poly_file_mb": 0.0
  },
  "intervals": {
    "intervals": 127,
    "mean_ms": 21.64312996850394,
    "median_ms": 19.071798,
    "window_ms": 2748.677506,
    "tok_per_s": 46.20403802293131,
    "first_ms": 0.0,
    "first_interval_ms": 32.758586,
    "steady_tok_per_s": 46.39313753887763
  },
  "token_times_ns": [
    0,
    32758586,
    68759548,
    109320327,
    147872013,
    183000291,
    213138379,
    240789091,
    270737697,
    301614930,
    332390403,
    360887329,
    389449907,
    418774538,
    447930988,
    474730248,
    505831258,
    534089042,
    560907509,
    588860290,
    616965399,
    643841905,
    671377586,
    699229864,
    727239846,
    752658247,
    781043215,
    814220368,
    843680843,
    870923045,
    898830988,
    924892360,
    951154390,
    978896247,
    1002791868,
    1027960860,
    1052205066,
    1076013104,
    1096615643,
    1117965778,
    1139904407,
    1163908145,
    1189143208,
    1211820075,
    1233545754,
    1256195521,
    1278331805,
    1304653760,
    1323270882,
    1342322006,
    1362797780,
    1382380337,
    1400594536,
    1418825149,
    1436626787,
    1454957205,
    1472244313,
    1489756174,
    1507034132,
    1523816208,
    1540404330,
    1557399775,
    1574276627,
    1592542300,
    1609564215,
    1626525367,
    1643320224,
    1665474876,
    1688388370,
    1711592758,
    1733949954,
    1756937760,
    1781057925,
    1803142316,
    1823994263,
    1843275030,
    1861764269,
    1879462331,
    1897313628,
    1915063444,
    1931359623,
    1947908354,
    1964467492,
    1981956515,
    1999058609,
    2015611461,
    2031758946,
    2050268510,
    2070110043,
    2088668567,
    2107415805,
    2125782052,
    2143401750,
    2161724904,
    2179900969,
    2198412698,
    2215169351,
    2231210884,
    2248001341,
    2263847803,
    2279600398,
    2295959366,
    2312096933,
    2328222278,
    2345510084,
    2363867740,
    2382939538,
    2401805718,
    2421563859,
    2443613399,
    2464776704,
    2484203512,
    2501803585,
    2518730025,
    2536358034,
    2553459081,
    2571412348,
    2587893401,
    2603949532,
    2619597712,
    2635850659,
    2652519449,
    2668851598,
    2684970518,
    2701029651,
    2716830926,
    2732992310,
    2748677506
  ],
  "gen_to_first_t_ms": 35376.577984,
  "info": {
    "context": 12288,
    "expert_slots": 5186,
    "expert_cache_mib": 11775,
    "pool_workers": 8,
    "conversation_cache_mib": 0,
    "conversation_cache_slots": 4,
    "conversation_cache_min_free_mib": 2560,
    "vram_free_mib": 1018,
    "vram_elastic": 1,
    "batch_slots": 0,
    "co_read": 0,
    "sessions": 1,
    "pinned_tokens": 0,
    "engine": "0.1.66"
  },
  "marker_seen": false,
  "wall_s": 44.31195704601123,
  "load_before": [
    "1.90",
    "0.95",
    "0.61"
  ],
  "load_after": [
    "2.98",
    "1.38",
    "0.77"
  ],
  "command": [
    "/home/gbo/develop/PolyStrata/engine/build-kolibri-7800xt/strata-poly",
    "--model",
    "/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf",
    "--serve",
    "--max-context",
    "12288",
    "--threads",
    "8",
    "--window",
    "1",
    "--lookup",
    "0",
    "--no-draft",
    "--kv",
    "fp16",
    "--kv-whole",
    "--prompt-batch",
    "512",
    "--vram-reserve-mib",
    "1024",
    "--ram-experts-mib",
    "-1",
    "--no-graphs"
  ],
  "environment": {
    "HIP_VISIBLE_DEVICES": "0",
    "ROCR_VISIBLE_DEVICES": "0",
    "STRATA_GEMM_DETERMINISTIC": "1",
    "STRATA_POLY_AHEAD": "0"
  }
}


### bench/kolibri-7800xt-20261125/hot-audit/recipe-ahead-ab/2-off.json 
 {
  "done": {
    "produced": 128,
    "prompt_ids": 8191,
    "prompt_ms": 35377.3,
    "decode_ms": 2751.0,
    "finish": "length",
    "reused": 0,
    "fresh": 8191,
    "hits": 28626,
    "lookups": 38400,
    "misses": 9774,
    "tok_per_s": 46.528535078153396,
    "poly_ram_blobs": 0,
    "poly_file_blobs": 0,
    "poly_file_mb": 0.0
  },
  "intervals": {
    "intervals": 127,
    "mean_ms": 21.66146942519685,
    "median_ms": 19.000764,
    "window_ms": 2751.006617,
    "tok_per_s": 46.164919857043,
    "first_ms": 0.0,
    "first_interval_ms": 36.093286,
    "steady_tok_per_s": 46.41032130244455
  },
  "token_times_ns": [
    0,
    36093286,
    68270285,
    105369445,
    139199411,
    174415753,
    206182636,
    235187451,
    265786845,
    300777665,
    332159366,
    360838156,
    390924415,
    419669766,
    448989921,
    476723042,
    506963583,
    535942278,
    563126854,
    590071032,
    619061600,
    645715931,
    672172189,
    701379338,
    728616856,
    753194904,
    782921474,
    814646870,
    843393058,
    872366515,
    899375926,
    925383374,
    952425611,
    978482159,
    1002400543,
    1028568630,
    1052025425,
    1076109336,
    1096913856,
    1119255403,
    1140569495,
    1164637553,
    1190952728,
    1212907836,
    1234670876,
    1258218676,
    1280832749,
    1306347876,
    1325003477,
    1344541331,
    1364800869,
    1384000823,
    1402253293,
    1420968190,
    1439056599,
    1456934433,
    1474221118,
    1491639317,
    1509186585,
    1526042480,
    1542832445,
    1559938587,
    1576865442,
    1595170643,
    1612037504,
    1628936772,
    1645874942,
    1668694073,
    1691482334,
    1714571547,
    1737299603,
    1761121884,
    1784272279,
    1806375313,
    1828043857,
    1847137161,
    1865252320,
    1883135392,
    1901351473,
    1919072998,
    1935245134,
    1951722343,
    1968389594,
    1986082972,
    2002990272,
    2019385975,
    2035606721,
    2054476390,
    2074938611,
    2093108945,
    2110968270,
    2128942416,
    2146781487,
    2165177413,
    2182885599,
    2201323360,
    2218090067,
    2234109597,
    2250596374,
    2266453729,
    2282188231,
    2298499284,
    2314711091,
    2330685782,
    2347728297,
    2366023719,
    2385024483,
    2403769413,
    2422632377,
    2444576938,
    2465838438,
    2485398641,
    2502768649,
    2519538708,
    2537169507,
    2554279072,
    2572799597,
    2588960209,
    2605171666,
    2620826757,
    2637518173,
    2654159512,
    2670266206,
    2686380931,
    2702729839,
    2718705507,
    2734966483,
    2751006617
  ],
  "gen_to_first_t_ms": 35378.119599,
  "info": {
    "context": 12288,
    "expert_slots": 5186,
    "expert_cache_mib": 11775,
    "pool_workers": 8,
    "conversation_cache_mib": 0,
    "conversation_cache_slots": 4,
    "conversation_cache_min_free_mib": 2560,
    "vram_free_mib": 1018,
    "vram_elastic": 1,
    "batch_slots": 0,
    "co_read": 0,
    "sessions": 1,
    "pinned_tokens": 0,
    "engine": "0.1.66"
  },
  "marker_seen": false,
  "wall_s": 44.35912291400018,
  "load_before": [
    "2.98",
    "1.38",
    "0.77"
  ],
  "load_after": [
    "3.02",
    "1.59",
    "0.87"
  ],
  "command": [
    "/home/gbo/develop/PolyStrata/engine/build-kolibri-7800xt/strata-poly",
    "--model",
    "/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf",
    "--serve",
    "--max-context",
    "12288",
    "--threads",
    "8",
    "--window",
    "1",
    "--lookup",
    "0",
    "--no-draft",
    "--kv",
    "fp16",
    "--kv-whole",
    "--prompt-batch",
    "512",
    "--vram-reserve-mib",
    "1024",
    "--ram-experts-mib",
    "-1",
    "--no-graphs"
  ],
  "environment": {
    "HIP_VISIBLE_DEVICES": "0",
    "ROCR_VISIBLE_DEVICES": "0",
    "STRATA_GEMM_DETERMINISTIC": "1",
    "STRATA_POLY_AHEAD": "0"
  }
}


### bench/kolibri-7800xt-20261125/hot-audit/recipe-ahead-ab/3-on.json 
 {
  "done": {
    "produced": 128,
    "prompt_ids": 8191,
    "prompt_ms": 35370.2,
    "decode_ms": 2750.2,
    "finish": "length",
    "reused": 0,
    "fresh": 8191,
    "hits": 28626,
    "lookups": 38400,
    "misses": 9774,
    "tok_per_s": 46.542069667660535,
    "poly_ram_blobs": 0,
    "poly_file_blobs": 0,
    "poly_file_mb": 0.0
  },
  "intervals": {
    "intervals": 127,
    "mean_ms": 21.65496322047244,
    "median_ms": 19.089111,
    "window_ms": 2750.180329,
    "tok_per_s": 46.178790045443606,
    "first_ms": 0.0,
    "first_interval_ms": 32.712476,
    "steady_tok_per_s": 46.366693854685316
  },
  "token_times_ns": [
    0,
    32712476,
    65256702,
    101687949,
    134609395,
    169448231,
    199389770,
    227333042,
    257162624,
    288307063,
    321448723,
    350528614,
    380395212,
    410033215,
    439860911,
    467714924,
    498939333,
    527600727,
    555136816,
    582766005,
    610965320,
    638576420,
    665133246,
    692952686,
    721442267,
    747862969,
    776145886,
    811004417,
    839831757,
    867073110,
    894722833,
    921968027,
    948277680,
    976136582,
    1000675514,
    1027170877,
    1052800053,
    1077540760,
    1099553833,
    1122166645,
    1144088364,
    1168391856,
    1194106589,
    1216233854,
    1238466093,
    1261294579,
    1283676770,
    1309781435,
    1328500170,
    1347662546,
    1367978372,
    1387718905,
    1405801234,
    1424008791,
    1442014503,
    1460180783,
    1477438340,
    1494926099,
    1512357076,
    1529264372,
    1546184031,
    1563284512,
    1580208082,
    1598487227,
    1615385444,
    1632288131,
    1649207092,
    1671406016,
    1694038313,
    1718475275,
    1740671266,
    1763557441,
    1787185695,
    1809375539,
    1830254088,
    1849374558,
    1867851568,
    1885753354,
    1903586135,
    1921241726,
    1937481466,
    1953946869,
    1970538965,
    1987969523,
    2004953646,
    2021511730,
    2037749375,
    2056332825,
    2076109746,
    2094342306,
    2112512986,
    2130501796,
    2148133501,
    2166477181,
    2184321416,
    2202698900,
    2219551720,
    2235523195,
    2252124860,
    2267992409,
    2283883146,
    2300202926,
    2316263590,
    2332367347,
    2349952257,
    2368357608,
    2386829799,
    2405221181,
    2424310292,
    2446396909,
    2467038342,
    2486529048,
    2504134561,
    2521078245,
    2538610284,
    2555541188,
    2573266202,
    2589401877,
    2605413232,
    2620914526,
    2637160832,
    2653794345,
    2670031012,
    2686020227,
    2702328553,
    2718098462,
    2734309009,
    2750180329
  ],
  "gen_to_first_t_ms": 35371.289979,
  "info": {
    "context": 12288,
    "expert_slots": 5186,
    "expert_cache_mib": 11775,
    "pool_workers": 8,
    "conversation_cache_mib": 0,
    "conversation_cache_slots": 4,
    "conversation_cache_min_free_mib": 2560,
    "vram_free_mib": 1018,
    "vram_elastic": 1,
    "batch_slots": 0,
    "co_read": 0,
    "sessions": 1,
    "pinned_tokens": 0,
    "engine": "0.1.66"
  },
  "marker_seen": false,
  "wall_s": 44.321758739999495,
  "load_before": [
    "3.02",
    "1.59",
    "0.87"
  ],
  "load_after": [
    "2.55",
    "1.65",
    "0.93"
  ],
  "command": [
    "/home/gbo/develop/PolyStrata/engine/build-kolibri-7800xt/strata-poly",
    "--model",
    "/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf",
    "--serve",
    "--max-context",
    "12288",
    "--threads",
    "8",
    "--window",
    "1",
    "--lookup",
    "0",
    "--no-draft",
    "--kv",
    "fp16",
    "--kv-whole",
    "--prompt-batch",
    "512",
    "--vram-reserve-mib",
    "1024",
    "--ram-experts-mib",
    "-1",
    "--no-graphs"
  ],
  "environment": {
    "HIP_VISIBLE_DEVICES": "0",
    "ROCR_VISIBLE_DEVICES": "0",
    "STRATA_GEMM_DETERMINISTIC": "1",
    "STRATA_POLY_AHEAD": "1"
  }
}


### ../PolyStrata/engine/src/poly/kolibri1.cpp 405 448 
void Kolibri1::attn(Block& B, int64_t pos, int n) {
    if (rows_of_) return attn_rows(B, n);   // step(): every row in its own sequence
    const float scale = 1.f / std::sqrt((float) head_dim_);   // llama.cpp's kq_scale
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    const long long* rot = at ? at + 1 : nullptr;   // and the turn each of them is given, read there too
    lin(B.wq, xn_, qraw_, n, xq_);
    head_norm_rope(qraw_, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, B.n_rot, theta_scale_, pos, n, rms_eps_,
                   st_, nullptr, nullptr, 1, rot);
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, B.n_rot, theta_scale_, pos, n, rms_eps_, st_,
                   nullptr, nullptr, 1, rot);
    lin(B.wv, xn_, v_, n, xq_);   // the values are not normed: the full layers have no position, and their queries
                                   // and keys have no turn there either (n_rot is 0)
    const bool is_q8 = q8();
    if (is_q8) {
        store_q8(k_, B.k_codes, B.k_scales, B, pos, n);
        store_q8(v_, B.v_codes, B.v_scales, B, pos, n);
    } else {
        store(k_, B.keys, B, pos, n);
        store(v_, B.vals, B, pos, n);
    }
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const Kvq8 kq = is_q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{},
                vq = is_q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    // a prompt batch through cuBLAS; a few tokens with the kernels that give a token the same bits in any company
    if (is_q8 && q8c_) {
        attend_int8(q_, KvInt8{q8c_, q8d_}, KvInt8{B.k_codes, B.k_scales}, KvInt8{B.v_codes, B.v_scales}, pos, n,
                    score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_, window, ring, false, at,
                    !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n));
    } else if (n >= kStageRows) {
        // the fp16 path reads the caches where they lie; under q8 each block of K and V the products read is
        // dequantized into q8w_ (kwork then vwork)
        uint16_t* kw = is_q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = is_q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_,
                     (size_t) chunk_ * n_head_ * opt_.max_context, awork_, att_, head_dim_, n_head_, n_kv_, scale, st_,
                     window, ring, false, kq, vq, kw, vw, is_q8 ? work_halves_ : 0);
    } else {
        attend(q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, scale, st_, window, ring, false, at,
               !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n), /*score_floats*/ 0, kq, vq);
    }
    lin(B.wo, att_, ao_, n);
}

### ../PolyStrata/engine/src/poly/kolibri1.cpp 499 528 
void Kolibri1::layer_head(Layer& L, int il, int n) {
    const int threads = sum_threads(n_embd_);
    kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    dbg("attn_in", il, xn_, n_embd_);
    attn(blocks_[(size_t) il], pos_, n);
    rms_norm(ao_, fp(blocks_[(size_t) il].post_attn), cur_, n_embd_, n, rms_eps_, st_);
    dbg("attn", il, cur_, n_embd_);
    // the sandwich norm the attention's output has joined the residual under
    kernels::native_add_rms_norm_q8_1(r_, cur_, fp(L.ffn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
}

// The shared expert's output and the routed experts' sum, normed, go into the residual.
void Kolibri1::layer_tail(Layer&, int il, int n) {
    rms_norm(fo_, fp(blocks_[(size_t) il].post_ffn), cur_, n_embd_, n, rms_eps_, st_);
    axpy(cur_, 1.f, r_, n * n_embd_, true, st_);
}

void Kolibri1::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// The shared expert: ungated, beside the routed ones, and its output is where their sum starts.
void Kolibri1::moe_shared(const Layer& L, int il, int n) {
    lin(L.sh_gate, xn_, g_, n, xq_);
    lin(L.sh_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
}

### ../PolyStrata/engine/src/poly/kernels.cu 1713 1759 
// instead, in the order attn_value_t_kernel reads them: for each of the span's rows, the VALUE_QUERIES queries of
// a block of the group's queries side by side (per: the group's heads).
__device__ __forceinline__ void attn_softmax_body(float* score, int n_keys, long long pos, int first, int tokens,
                                                  int window, long long last, const long long* __restrict__ at,
                                                  float* __restrict__ wt, int per, const float* __restrict__ sinks, float* __restrict__ ml_out) {
    __shared__ float part[8];
    const long long p = (at ? *at : pos) + first;
    last = attn_last(p, tokens, last);
    long long lo, lo0;
    const int span = attn_span(p, tokens, window, last, &lo0);
    const int n = attn_rows(p + blockIdx.y, window, last, &lo), own = int(lo - lo0);
    float* all = score + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * n_keys;
    float* row = all + own;   // the token's rows of the span
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_max(mx, part);
    if (sinks) mx = fmaxf(mx, sinks[blockIdx.x]);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        row[j] = mx == -INFINITY ? 0.0f : expf(row[j] - mx);
        sum += row[j];
    }
    sum = block_sum(sum, part);
    if (sinks) sum += expf(sinks[blockIdx.x] - mx);
    if (ml_out && threadIdx.x == 0) {
        const size_t idx = (size_t(first + blockIdx.y) * gridDim.x + blockIdx.x) * 2;
        ml_out[idx + 0] = mx;
        ml_out[idx + 1] = sum;
    }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    if (!wt) {
        for (int j = threadIdx.x; j < n; j += blockDim.x) row[j] *= inv;
        for (int j = threadIdx.x; j < own; j += blockDim.x) all[j] = 0.0f;
        for (int j = own + n + threadIdx.x; j < span; j += blockDim.x) all[j] = 0.0f;
        return;
    }
    const int h = blockIdx.x, query = blockIdx.y * per + h % per;   // the query among its group's
    const int blocks = (tokens * per + VALUE_QUERIES - 1) / VALUE_QUERIES;
    float* o = wt + (size_t(h / per) * blocks + query / VALUE_QUERIES) * n_keys * VALUE_QUERIES + query % VALUE_QUERIES;
    for (int j = threadIdx.x; j < own; j += blockDim.x) o[size_t(j) * VALUE_QUERIES] = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) o[size_t(own + j) * VALUE_QUERIES] = row[j] * inv;
    for (int j = own + n + threadIdx.x; j < span; j += blockDim.x) o[size_t(j) * VALUE_QUERIES] = 0.0f;
}

__global__ void attn_softmax_kernel(float* score, int n_keys, long long pos, int first, int tokens, int window,
                                    long long last, const long long* __restrict__ at, float* __restrict__ wt,
                                    int per, const float* __restrict__ sinks, float* __restrict__ ml_out = nullptr) {

### ../PolyStrata/engine/src/poly/kernels.cu 2077 2153 
// the other kernel's to the bit.
template <int TILES, bool Q8>
__device__ __forceinline__ void
attn_value_t_body(const float* __restrict__ wt, const half* __restrict__ vcache, float* __restrict__ out, int n_keys,
                  int dim, int n_head, int kv_heads, long long pos, int first, int tokens, int window, int ring,
                  long long last, const long long* __restrict__ at, const int8_t* __restrict__ vcodes,
                  const uint16_t* __restrict__ vscales, size_t rs = 0) {
    static_assert(VALUE_DIMS == WARP && VALUE_QUERIES == 8, "a warp is a share, and a row's weights are two float4");
    __shared__ float share[VALUE_QUERIES][VALUE_SHARES][VALUE_DIMS];
    const int per = n_head / kv_heads, dims = (dim + VALUE_DIMS - 1) / VALUE_DIMS;
    const int blocks = (tokens * per + VALUE_QUERIES - 1) / VALUE_QUERIES;   // the group's blocks of queries
    const int g = blockIdx.x / dims, b0 = blockIdx.y * TILES;
    const int lane = threadIdx.x % VALUE_DIMS, s = threadIdx.x / VALUE_DIMS;
    const int d = (blockIdx.x % dims) * VALUE_DIMS + lane;
    const long long p = (at ? *at : pos) + first;
    last = attn_last(p, tokens, last);
    long long lo;
    const int span = attn_span(p, tokens, window, last, &lo);
    const size_t width = size_t(kv_heads) * dim, cw = rs ? rs : width;
    const half* v = vcache + size_t(g) * dim + min(d, dim - 1);   // a lane past the last value reads one all the same
    // the q8 read: the codes cw a row (Kvq8::rs), the scales a 32-value block (cw / 32 a row)
    const int8_t* vc = vcodes + size_t(g) * dim + min(d, dim - 1);
    const uint16_t* vs = vscales + size_t(g) * (dim / 32) + min(d, dim - 1) / 32;
    const float* w[TILES];   // a tile past the group's last reads the block's first again, for nothing
#pragma unroll
    for (int t = 0; t < TILES; ++t)
        w[t] = wt + (size_t(g) * blocks + (b0 + t < blocks ? b0 + t : b0)) * n_keys * VALUE_QUERIES;
    float acc[TILES][VALUE_QUERIES];
#pragma unroll
    for (int t = 0; t < TILES; ++t)
#pragma unroll
        for (int i = 0; i < VALUE_QUERIES; ++i) acc[t][i] = 0.0f;
    long long row = ring > 0 ? (lo + s) % ring : lo + s;
    for (int j = s; j < span; j += VALUE_SHARES) {
        float x;
        if constexpr (Q8)
            x = (float) vc[size_t(row) * cw] * __half2float(__ushort_as_half(vs[size_t(row) * (cw / 32)]));
        else
            x = __half2float(v[size_t(row) * width]);
#pragma unroll
        for (int t = 0; t < TILES; ++t) {
            const float4 a = *reinterpret_cast<const float4*>(w[t] + size_t(j) * VALUE_QUERIES);
            const float4 b = *reinterpret_cast<const float4*>(w[t] + size_t(j) * VALUE_QUERIES + 4);
            acc[t][0] += a.x * x;
            acc[t][1] += a.y * x;
            acc[t][2] += a.z * x;
            acc[t][3] += a.w * x;
            acc[t][4] += b.x * x;
            acc[t][5] += b.y * x;
            acc[t][6] += b.z * x;
            acc[t][7] += b.w * x;
        }
        row += VALUE_SHARES;
        if (ring > 0 && row >= ring) row -= ring;
    }
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
        const int q0 = (b0 + t) * VALUE_QUERIES, live = min(VALUE_QUERIES, tokens * per - q0);
        if (live <= 0) break;
        if (t > 0) __syncthreads();   // the tile before has its sums out of share
        for (int i = 0; i < live; ++i) {
            long long own;   // the first row of the query's token: the thread's rows are this share of the token's
            attn_rows(p + (q0 + i) / per, window, last, &own);
            share[i][(s + VALUE_SHARES - int((own - lo) % VALUE_SHARES)) % VALUE_SHARES][lane] = acc[t][i];
        }
        __syncthreads();
        if (s == 0 && d < dim)
            for (int i = 0; i < live; ++i) {
                float sum = share[i][0][lane];
                for (int k = 1; k < VALUE_SHARES; ++k) sum += share[i][k][lane];
                const int query = q0 + i;
                out[((size_t(first) + query / per) * n_head + g * per + query % per) * dim + d] = sum;
            }
    }
}

template <int TILES, bool Q8 = false>

### ../PolyStrata/engine/src/poly/kernels.cu 4174 4258 
    for (int first = 0; first < rows; first += chunk) {
        const int c = std::min(chunk, rows - first);
        // the launch's span: from the first row its first token attends to the last its last token does
        const long long p = pos + first, lo = window > 0 && p >= window ? p - window + 1 : 0;
        const int keys = at ? room : int((whole ? last : p + c - 1) - lo) + 1;
        const unsigned units = grid(size_t(keys), SCORE_KEYS) * kv_heads, threads = SCORE_WARPS * WARP;
        const auto reg = [&](auto kernel) {
            kernel<<<grid(units, SCORE_WARPS), threads, 0, cs(stream)>>>(q, (const half*) kcache, score, keys, n_head,
                                                                        kv_heads, (long long) pos, first, c, scale,
                                                                        window, ring, last, at, kq8.codes,
                                                                        kq8.scales, kq8.rs);
        };
        // The queries in registers where a head has 128, 256 or 512 values and a group 4 or 8 heads.  With fewer
        // heads a group the cache is the most of what is read and the other kernel is as fast.  A q8 key cache
        // takes the same kernel the fp16 cache does, which reads it as Q8_0.
        if (per % 4 == 0 && dim == 128) {
            if (kq) reg(attn_score_reg_kernel<4, 1, true>);
            else reg(attn_score_reg_kernel<4, 1, false>);
        } else if (per % 8 == 0 && dim == 256) {
            if (kq) reg(attn_score_reg_kernel<8, 2, true>);
            else reg(attn_score_reg_kernel<8, 2, false>);
        } else if (per % 4 == 0 && dim == 256) {
            if (kq) reg(attn_score_reg_kernel<4, 2, true>);
            else reg(attn_score_reg_kernel<4, 2, false>);
        } else if (per % 4 == 0 && dim == 512) {
            if (kq) reg(attn_score_reg_kernel<4, 4, true>);
            else reg(attn_score_reg_kernel<4, 4, false>);
        } else if (kq)
            attn_score_kernel<true><<<grid(size_t(keys) * kv_heads, SCORE_WARPS), threads, 0, cs(stream)>>>(
                q, (const half*) kcache, score, keys, dim, n_head, kv_heads, (long long) pos, first, c, scale,
                window, ring, last, at, kq8.codes, kq8.scales, kq8.rs);
        else
            attn_score_kernel<false><<<grid(size_t(keys) * kv_heads, SCORE_WARPS), threads, 0, cs(stream)>>>(
                q, (const half*) kcache, score, keys, dim, n_head, kv_heads, (long long) pos, first, c, scale,
                window, ring, last, at);
        // the weights as attn_value_t_kernel reads them, behind the scores where the buffer has room for them.
        // A q8 value cache takes the same value kernel the fp16 cache does, which reads it as Q8_0.
        const int blocks = grid(c * per, VALUE_QUERIES);
        float* wt = per >= 4 && size_t(kv_heads) * blocks * VALUE_QUERIES <= size_t(chunk - c) * n_head
                        ? score + size_t(c) * n_head * keys : nullptr;
        attn_softmax_kernel<<<dim3(n_head, c), 256, 0, cs(stream)>>>(score, keys, (long long) pos, first, c, window,
                                                                    last, at, wt, per, sinks, ml_out);
        // Two blocks of queries a launch block read the values half as often, where the launch still has
        // blocks for most of the card's 36 multiprocessors: for Qwen3.6's two tokens they are half as many and
        // slower, for three or four tokens and for Gemma 4's full layers faster.
        // The scores are dead after softmax. Reuse them for the partial sums,
        // leaving the transposed weights behind them intact. Off by default.
#if defined(STRATA_USE_HIP)
        if (wt && hip_value_split::requested(std::getenv("STRATA_HIP_VALUE_SPLIT")) &&
            hip_value_split::fits(dim, n_head, kv_heads, keys, c, window, ring, whole, size_t(wt - score))) {
            hip_value_split::run(wt, vcache, vq8.codes, vq8.scales, score, out, keys, n_head, kv_heads, first, c,
                                 (long long) pos, at, (hipStream_t) stream);
            continue;
        }
#endif
        const int dims = grid(dim, VALUE_DIMS);
        if (wt && blocks > 1 && kv_heads * dims * grid(blocks, 2) >= 32) {
            if (vq)
                attn_value_t_kernel<2, true><<<dim3(kv_heads * dims, grid(blocks, 2)), VALUE_DIMS * VALUE_SHARES,
                                               0, cs(stream)>>>(wt, (const half*) vcache, out, keys, dim, n_head,
                                                                kv_heads, (long long) pos, first, c, window, ring, last,
                                                                at, vq8.codes, vq8.scales, vq8.rs);
            else
                attn_value_t_kernel<2, false><<<dim3(kv_heads * dims, grid(blocks, 2)), VALUE_DIMS * VALUE_SHARES,
                                                0, cs(stream)>>>(wt, (const half*) vcache, out, keys, dim, n_head,
                                                                 kv_heads, (long long) pos, first, c, window, ring, last,
                                                                 at);
        } else if (wt) {
            if (vq)
                attn_value_t_kernel<1, true><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0,
                                               cs(stream)>>>(wt, (const half*) vcache, out, keys, dim, n_head,
                                                             kv_heads, (long long) pos, first, c, window, ring, last,
                                                             at, vq8.codes, vq8.scales, vq8.rs);
            else
                attn_value_t_kernel<1, false><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0,
                                                cs(stream)>>>(wt, (const half*) vcache, out, keys, dim, n_head,
                                                              kv_heads, (long long) pos, first, c, window, ring,
                                                              last, at);
        } else if (vq)
            attn_value_kernel<true><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0, cs(stream)>>>(
                score, (const half*) vcache, out, keys, dim, n_head, kv_heads, (long long) pos, first, c, window, ring,
                last, at, vq8.codes, vq8.scales, vq8.rs);
        else
            attn_value_kernel<false><<<dim3(kv_heads * dims, blocks), VALUE_DIMS * VALUE_SHARES, 0,
                                      cs(stream)>>>(score, (const half*) vcache, out, keys, dim, n_head, kv_heads,

### ../PolyStrata/engine/src/poly/engine.cpp 4646 4677 
void Engine::moe_router(const Layer& L, int n) {
    const size_t ne = (size_t) n_expert_;
    int j = (int) (&L - layers_.data()) + 1;   // the next MoE layer, whose router on this layer's input guesses ahead
    while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
    size_t part = 0;
    for (size_t q = 0; q < 8; ++q)
        if (ev_ == ev_row_[q]) part = q;
    const bool ahead = prefetch_k_ > 0 && !block_pass_ && n <= 16 && j < n_layer_;
#if !defined(STRATA_GPU_METAL)
    // vram_ahead(): both routers in one launch where the router reads xn_, and the guesses' scores go to the host in
    // the router's copy, a kernel's as the router's own: a copy engine's copy on st_ waits for the launches around it
    if (ahead && ahead_slots_ > 0) {
        float* d = ahead_dev_ + part * 16 * ne;
        if (plain_router()) {
            lin_pair(L.gate_inp, layers_[(size_t) j].gate_inp, xn_, rl_, d, n, xq_);
        } else {
            router_scores(L, n);
            lin(layers_[(size_t) j].gate_inp, xn_, d, n, xq_);
        }
        copy3(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, d, h_ahead_ + part * 16 * ne, n * n_expert_, st_);
        return;
    }
#endif
    router_scores(L, n);
    if (!ahead && !router_rows_to_host(n)) return;
    copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    if (!ahead) return;
    float* d = ahead_dev_ + part * 16 * ne;   // pool_ahead()
    lin(layers_[(size_t) j].gate_inp, xn_, d, n, xq_);
    ck(cudaMemcpyAsync(h_ahead_ + part * 16 * ne, d, (size_t) n * ne * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "read ahead");
}

### ../PolyStrata/engine/src/poly/engine.cpp 5360 5462 
        stats_.cpu_experts += n_host;
        // The launches cost this thread more than they cost the card, so each one less counts.  The cached experts
        // go kSlots at a time, a launch a stage for all of them: gate and up, the activation, its quantization,
        // down.  Then one launch adds up to kSumRows of them into their tokens' rows, in the order they came.  A
        // format without a kernel for several matrices gets the four launches an expert.
        // Nothing else goes to the stream until the CPU experts are done, so one of their threads hands these to
        // the card meanwhile: on this thread they held the CPU experts up.
        const std::function<void()> launch = [&] {
            if (split_) cudaSetDevice(device_);   // one of the experts' threads, which every card's engine shares
            if (first && at == 0) (*first)();
            if (own >= 0) {   // the miss this call took for the card, up before its experts run
                const Ahead& g = ahead_[kAheadGroups];
                ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) g.read, 0), "upload ahead");
                ck(cudaMemcpyAsync(stage_ + (size_t) kAheadGroups * ahead_slots_ * ahead_stride_, mirror(il, own),
                                   L.gu2() + L.d_bytes, cudaMemcpyHostToDevice, cs(up_)),
                   "upload ahead");
                ck(cudaEventRecord((cudaEvent_t) g.up, cs(up_)), "upload ahead");
                up_last_ = g.up;
            }
            // The upload's uses come last in cached: the experts before them go at once, and only the launches with
            // its uses wait for it.  When every launch waited for it, the card was still busy after the CPU's experts
            // in three calls of four at 6 GB, 43 us on average.  The sums are added in the same order either way.
            int own_at = n_cached;
            while (own >= 0 && own_at > 0 && cached[own_at - 1].e == own) --own_at;
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // the scratch holds rows_ experts' values, and a launch's down rows stay inside one add_scaled's kSumRows
            const int most = kernels::native_mmvq_slots_wide() ? kSlots : 8;
            const int per = rows_ >= most ? most : rows_ >= 8 ? 8 : 1;
            ScaledRows sum{};
            for (int i0 = 0, m; i0 < n_cached; i0 += m) {
                // nor past the end of add_scaled()'s rows: d_'s rows from the start are the ones not added yet
                m = std::min({per, (i0 < own_at ? own_at : n_cached) - i0, kSumRows - i0 % kSumRows});
                if (i0 == own_at)
                    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ahead_[kAheadGroups].up, 0), "upload ahead");
                kernels::MmvqSlots gate_up{}, up{}, down{};
                gate_up.lanes = up.lanes = down.lanes = lane_slots_;
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    gate_up.w[j] = c.slot;
                    gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                    gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                    up.w[j] = c.slot + L.gu_bytes;
                    up.x[j] = gate_up.x[j];
                    up.y[j] = gate_up.y[j] + ff;
                    down.w[j] = c.slot + L.gu2();
                    down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                    down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * e_row;
                }
                // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
                const int gu_rows = L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_;
                const bool one = m > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, n_embd_, gu_rows, st_);
                for (int j = 0; j < m && !one; ++j)
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_, gu_rows, 1,
                                         st_);
                if (L.mixed()) {
                    const bool one_u = m > 1 && kernels::native_mmvq_slots((int) L.u_type, up, m, n_embd_, n_ff_exp_, st_);
                    for (int j = 0; j < m && !one_u; ++j)
                        kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], n_embd_, n_ff_exp_, 1, st_);
                }
                ExpertScales es = expert_scales(L);
                for (int j = 0; j < m && (es.gate || es.up); ++j) es.e[j] = cached[i0 + j].e;
                if (situ_beta_ > 0) situ_rows(g_, h_, n_ff_exp_, m, situ_beta_, situ_lb_, st_, nullptr, &es);
                else if (gelu_) geglu_rows(g_, h_, n_ff_exp_, m, st_, &es);
                else swiglu_clamp_rows(g_, h_, n_ff_exp_, m, limit, st_, &es);
                kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);
                if (!(m > 1 && kernels::native_mmvq_slots((int) L.d_type, down, m, n_ff_exp_, n_embd_, st_)))
                    for (int j = 0; j < m; ++j)
                        kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1,
                                             st_);
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    const int k = (i0 + j) % kSumRows;
                    sum.x[k] = down.y[j];
                    sum.acc[k] = fo_ + (size_t) c.row * e_row;
                    sum.w[k] = c.w;
                    if (k == kSumRows - 1 || i0 + j == n_cached - 1) add_scaled(sum, k + 1, n_embd_, st_);
                }
            }
#if defined(STRATA_GPU_METAL)
            if (opt_.metal_optimize && n_host > 0)
                ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "submitting cached experts");
#endif
            // the next layer's guesses, up while the CPU computes this layer's experts
            if (ahead_j >= 0 && at == 0) vram_ahead(ahead_j, n, ahead_part);
        };

        // The next layer's router wait is what makes h_cpu_ free to write again.
        float* cpu = h_cpu_ + (size_t) at * e_row;
        if (n_host == 0) {
            launch();
            std::fill(cpu, cpu + (size_t) m * e_row, 0.f);
#if !defined(STRATA_GPU_METAL)
            if (n_far > 0) {   // the second card's sums take the CPU's place in moe_add()
                ecard_->finish_into(cpu);
                any_host = true;
            }
#endif
            continue;
        }
        any_host = true;
        t0 = Clock::now();
        const std::function<void()>* meanwhile =
            n_cached > 0 || (first && at == 0) || (ahead_j >= 0 && at == 0) ? &launch : nullptr;

### ../PolyStrata/engine/src/poly/engine.cpp 5498 5523 
        if (aside) aside_->start(*meanwhile);
        try {
            cpu_experts(*workers_, host, n_host, m, (int) L.gu_type, (int) L.u_type, (int) L.d_type, n_embd_, n_ff_exp_,
                        x, limit, gelu_, cpu, aside ? nullptr : meanwhile, any_late ? late : nullptr, &wait,
                        situ_beta_, situ_lb_);
        } catch (...) {
            if (aside) try {
                    aside_->finish();
                } catch (...) {
                }
            throw;
        }
        if (aside) aside_->finish();
#if !defined(STRATA_GPU_METAL)
        if (n_far > 0) ecard_->finish_into(cpu);
#endif
        pool_reads_.clear();
        stats_.cpu_ms += ms_since(t0);
    }
    for (int h = 0; read; ++h, read >>= 1)
        if (read & 1u) ck(cudaEventRecord((cudaEvent_t) ahead_[h].read, cs(st_)), "upload ahead");
    return any_host;
}

// The CPU's experts of n tokens into the routed experts' sum.
void Engine::moe_add(int n) { axpy(h_cpu_, 1.f, fo_, n * n_embd_, true, st_); }

### ../PolyStrata/engine/src/poly/engine.cpp 7002 7017 
    // A layer's launches around its routed experts.  up(): to its router's copy, with the shared expert behind it.
    // tail(): what the layer does with the experts' sum.  `rec` numbers the recording of m tokens' launches: a
    // call's tokens together are [0, window) by their number, and a half of a window comes after those, by the
    // window's tokens and which half it is.  Which tokens leave their state is the window's, so its halves' too.
    const size_t wn = (size_t) opt_.window, recs = 3 * wn + (size_t) opt_.batch + 1;   // step()'s rows after
    const auto up = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        prefetch_layer(il, m);
        const size_t head = (size_t) head_key(il, m) * recs + rec;
        if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, m); });
        else layer_head(L, il, m);
        if (!L.moe || batched(L, m)) return;
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        if (replay && shared_recorded()) replayed(L.shared, rec, [&] { moe_shared(L, il, m); });
        else moe_shared(L, il, m);
    };

### ../PolyStrata/engine/src/poly/engine.cpp 7201 7215 
    for (int il = lo_; il < hi_; il = next_layer(il)) {
        Layer& L = layers_[(size_t) il];
        up(il, n, (size_t) n - 1);
        if (!L.moe) continue;
        if (batched(L, n)) {
            moe_rows(L, il, n);
        } else if (!on_card(il, n, (size_t) n - 1)) {
            if (moe(L, il, n)) moe_add(n);
        } else if (bell_) {
            // Layer by layer (the first tokens, before the whole pass is recorded): the ring is answered here, since
            // what this thread does next (a recording, a moe() that waits for the router) may wait for the card.
            bell_serve();
        }
        tail(il, n, (size_t) n - 1);
    }
