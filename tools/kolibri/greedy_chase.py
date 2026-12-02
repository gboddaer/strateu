#!/usr/bin/env python3
"""Measure free-running greedy agreement between two Kolibri serve engines.

Both engines must speak the pipe protocol documented in src/kolibri/kolibri_engine.cu
(READY, then `GEN <max_new> <id,id,...>` per request, `T <id>` per token, `DONE`).
PolyStrata's strata-poly speaks the same GEN/DONE shape.

The result per prompt is the first step at which the two engines' greedy picks
differ (None = identical over the whole run), plus each pick's rank and logprob
gap when a probability-bearing third engine record is provided.  This is a
sensor, not a gate: near-tie coin flips are endemic (KOLIBRI_ACCURACY_POLICY.md,
two-tier track).  Run it against your own default binary to bound an arm's
deviation from that default.

    tools/kolibri/greedy_chase.py \
        --bin ./build-kolibri-7800xt/strata-kolibri --serve-args "--cpu-threads 8 --expert-slots 86" \
        --bin2 /path/strata-poly --serve-args2 "--threads 8 --kv fp16 --no-draft --window 1" \
        --ids p1-en=prompts/p1-en.ids:256 p2-de=prompts/p2-de.ids:256 \
        --ctx 12288 --out chase.json
"""
import argparse
import itertools
import json
import os
import queue
import statistics
import subprocess
import sys
import threading
import time


def parse_ids_spec(spec):
    name, _, rest = spec.partition("=")
    path, _, steps = rest.partition(":")
    if not name or not path:
        raise SystemExit(f"bad --ids spec {spec!r}, want name=path[:steps]")
    ids = [int(x) for x in open(path).read().strip().split(",") if x.strip()]
    return name, ids, int(steps) if steps else 256


def reader(pipe, q):
    for line in iter(pipe.readline, ""):
        q.put(line)
    q.put(None)


def run_engine(bin_path, serve_args, env_extra, ctx, cases, quiet=True):
    """Spawn `bin --serve --ctx N [extra]`, send each case, collect T ids."""
    cmd = [bin_path, "--serve", "--ctx", str(ctx)] + shlex.split(serve_args or "")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("STRATA_", "HIP_", "ROCR_"))}
    env.update(env_extra or {})
    res = {"engine": bin_path, "prompts": {}}
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
    q = queue.Queue()
    threading.Thread(target=reader, args=(p.stdout, q), daemon=True).start()
    ready = None
    t0 = time.time()
    while time.time() - t0 < 1800:
        line = q.get(timeout=1800)
        if line is None:
            break
        if line.startswith("READY"):
            ready = line.strip()
            break
    if ready is None:
        p.kill()
        raise SystemExit(f"no READY from {bin_path}: stderr tail: "
                         f"{p.stderr.read()[-400:] if p.stderr else ''}")
    for name, ids, steps in cases:
        p.stdin.write(f"GEN {steps} {','.join(map(str, ids))}\n")
        p.stdin.flush()
        toks, done, t0 = [], None, time.time()
        while time.time() - t0 < 3600 and done is None:
            line = q.get(timeout=3600)
            if line is None:
                break
            line = line.strip()
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith("DONE"):
                done = line
                break
        res["prompts"][name] = {"steps": steps, "tokens": toks, "done": done,
                                "wall_s": round(time.time() - t0, 2)}
        print(f"  {name}: {len(toks)} tokens, done={done is not None}", flush=True)
    try:
        p.stdin.write("STOP\n")
        p.stdin.flush()
    except Exception:
        pass
    try:
        p.stdin.close()
    except Exception:
        pass
    try:
        p.wait(timeout=60)
    except Exception:
        p.kill()
    return res


def first_divergence(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", required=True)
    ap.add_argument("--serve-args", default="")
    ap.add_argument("--env", action="append", default=[],
                    help="KEY=VAL passed to the first engine (repeatable)")
    ap.add_argument("--bin2", required=True)
    ap.add_argument("--serve-args2", default="")
    ap.add_argument("--env2", action="append", default=[])
    ap.add_argument("--ids", nargs="+", required=True, help="name=path[:steps]")
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cases = [parse_ids_spec(s) for s in a.ids]

    print(f"engine 1: {a.bin}")
    r1 = run_engine(a.bin, a.serve_args, dict(s.split("=", 1) for s in a.env), a.ctx, cases)
    print(f"engine 2: {a.bin2}")
    r2 = run_engine(a.bin2, a.serve_args2, dict(s.split("=", 1) for s in a.env2), a.ctx, cases)

    out = {"case": a.__dict__, "engines": [r1, r2], "pairs": {}}
    print(f"\nfirst-divergence steps (None = full agreement):")
    for name, ids, steps in cases:
        t1, t2 = r1["prompts"][name]["tokens"], r2["prompts"][name]["tokens"]
        fd = first_divergence(t1, t2)
        out["pairs"][name] = {"first_divergence": fd,
                              "n": min(len(t1), len(t2)),
                              "first_tokens_a": t1[:8], "first_tokens_b": t2[:8]}
        print(f"  {name}: {fd}  (of {out['pairs'][name]['n']} steps)")
    vals = [v["first_divergence"] for v in out["pairs"].values()]
    finite = sorted(v for v in vals if v is not None)
    out["median_first_divergence"] = (
        statistics.median(finite) if len(finite) == len(vals) and finite else None)
    out["any_step0"] = any(v == 0 for v in vals)
    print(f"median {out['median_first_divergence']}, step-0 divergence: {out['any_step0']}")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
        print("written:", a.out)


if __name__ == "__main__":
    sys.exit(main())
