#!/usr/bin/env python3
"""Produce the tier-2 behavioral certificate for an opt-in fast arm.

Policy: docs/KOLIBRI_ACCURACY_POLICY.md, "Opt-in fast arms: the two-tier track".
This runner measures what it can directly and marks everything else NOT RUN with
its recipe — a certificate is only as honest as its NOT RUN lines.

Measured directly:
  1. greedy chase, candidate arm vs the default binary
     (criterion 2: median first-divergence >= 12, no step-0 divergence)
  2. teacher-forced argmax/KL from a provided dump pair
     (criterion 1 metrics: top-1 agreement, KL percentiles, high-confidence flips)

NOT RUN unless provided/asked (recipes included):
  3. divergence character (--deep: dump-replay at each divergence context)
  4. held-out PPL with paired bootstrap (campaign held-out harness)
  5. functional suites (degeneration, needle, 33-case)
  6. cross-engine context chase (greedy_chase vs llama.cpp / strata-poly)

    .venv/bin/python tools/kolibri/fast_arm_certificate.py \
        --arm-name my-fast-arm \
        --bin ./build/strata-kolibri --serve-args "--cpu-threads 8" --env ARM=1 \
        --bin2 ./build/strata-kolibri --serve-args2 "--cpu-threads 8" \
        --ids p1-en=p1.ids:256 p2-de=p2.ids:256 p3-code=p3.ids:256 p5=p5.ids:256 \
        --ctx 12288 --out cert/ [--deep --model /fast/.../gguf]
"""
import argparse
import datetime
import json
import pathlib
import subprocess
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import greedy_chase  # noqa: E402


def kl_top_metrics(ref_path, cand_path, rows):
    """Full-logit dumps (rows x vocab float32, little-endian). Natural-log KL(ref||cand)."""
    ref = np.memmap(ref_path, dtype="<f4", mode="r")
    cand = np.memmap(cand_path, dtype="<f4", mode="r")
    vocab = ref.shape[0] // rows
    if cand.shape[0] != ref.shape[0]:
        raise SystemExit(f"dump size mismatch: {ref.shape[0]} vs {cand.shape[0]}")
    idx = np.linspace(0, rows - 1, min(rows, 4096)).astype(np.int64)
    kls, agree, hi, hi_flip, margins = [], 0, 0, 0, []
    for i in idx:
        r = np.asarray(ref[i * vocab:(i + 1) * vocab], dtype=np.float64)
        c = np.asarray(cand[i * vocab:(i + 1) * vocab], dtype=np.float64)
        r = r - r.max(); c = c - c.max()
        p = np.exp(r); p /= p.sum()
        q = np.exp(c); q /= q.sum()
        eps = 1e-30
        kls.append(float(np.sum(p * (np.log(np.maximum(p, eps)) - np.log(np.maximum(q, eps))))))
        rt, ct = int(r.argmax()), int(c.argmax())
        order = np.sort(r)[::-1]
        m = float(order[0] - order[1])
        margins.append(m)
        if rt == ct:
            agree += 1
            if m > 1.0:
                hi += 1
        elif m > 1.0:
            hi_flip += 1
    kls = sorted(kls)
    n = len(idx)
    pct = lambda q: kls[min(n - 1, int(q * n))]
    return {"rows_sampled": n, "vocab": vocab,
            "mean_kl": sum(kls) / n, "p95_kl": pct(0.95), "p99_kl": pct(0.99), "max_kl": kls[-1],
            "top1_agreement": agree / n,
            "high_conf_positions": hi + hi_flip,
            "high_conf_flips": hi_flip,
            "high_conf_top1_agreement": (hi / (hi + hi_flip)) if (hi + hi_flip) else None}


def divergence_deep(chase_out, args, work):
    """Criterion 3: dump-replay each divergence context with the default binary CLI."""
    out = {}
    for name, pair in chase_out["pairs"].items():
        fd = pair["first_divergence"]
        if fd is None:
            out[name] = {"status": "NO DIVERGENCE"}
            continue
        ids_name, ids, steps = next(c for c in chase_out["_cases"] if c[0] == name)
        t_def = chase_out["engines"][0]["prompts"][name]["tokens"]  # engine 1 = default? caller decides
        t_arm = chase_out["engines"][1]["prompts"][name]["tokens"]
        engine_def_is_1 = not args.arm_is_engine2
        pick_arm = (t_arm if engine_def_is_1 else t_def)[fd]
        pick_def = (t_def if engine_def_is_1 else t_arm)[fd]
        prefix = list(ids) + [t_def[i] for i in range(fd)]  # unused; history below is authoritative
        history = list(ids) + (t_def[:fd] if len(t_def) >= fd else t_arm[:fd])
        if t_def[:fd] != t_arm[:fd]:
            out[name] = {"status": "PREFIX MISMATCH (engine order inconsistent)"}
            continue
        history_plus_def = history + [pick_def]
        ids_file = work / f"{name}.force.ids"
        ids_file.write_text(",".join(map(str, history_plus_def)))
        dump = work / f"{name}.logits"
        cmd = [args.bin2, "--model", args.model, "--tokens-file", str(ids_file),
               "--ctx", args.ctx, "--force", ",".join(map(str, history_plus_def)),
               "--dump-full-logits", str(dump)]
        cmd += __import__("shlex").split(args.engine_args2)
        env = {k: v for k, v in __import__("os").environ.items()
               if not k.startswith(("STRATA_", "HIP_", "ROCR_"))}
        env.update(dict(s.split("=", 1) for s in args.env2))
        with (work / f"{name}.deeplog").open("w") as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                timeout=2400).returncode
        if rc or not dump.exists():
            out[name] = {"status": f"DUMP FAILED rc={rc}", "log": str(work / f"{name}.deeplog")}
            continue
        V = dump.stat().st_size // (4 * len(history_plus_def))
        row = np.asarray(np.memmap(dump, dtype="<f4", mode="r")[(fd + len(ids) - 1) * V:
                                                                (fd + len(ids)) * V], dtype=np.float64)
        row -= row.max()
        order = np.argsort(row)[::-1]
        rank = (int(np.where(order == pick_arm)[0][0]) + 1) if (pick_arm in order) else -1
        margin = float(row[pick_def] - row.max())   # default pick's own margin from the top (<= 0)
        arm_gap = float(row[pick_arm] - row.max())  # arm pick's distance from the top (<= 0, 0 if same)
        out[name] = {"status": "MEASURED", "step": fd,
                     "default_pick": pick_def, "arm_pick": pick_arm,
                     "arm_pick_rank_in_default": rank,
                     "default_pick_top1_margin": -margin,
                     "arm_pick_logit_gap": arm_gap,
                     "default_top5": [int(x) for x in order[:5]]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--bin", required=True, help="candidate arm binary (engine 1)")
    ap.add_argument("--serve-args", default="")
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL for candidate")
    ap.add_argument("--bin2", required=True, help="default binary (engine 2)")
    ap.add_argument("--serve-args2", default="")
    ap.add_argument("--env2", action="append", default=[])
    ap.add_argument("--arm-is-engine2", action="store_true",
                    help="set when the ARM is the second engine (default: arm is engine 1)")
    ap.add_argument("--ids", nargs="+", required=True, help="name=path[:steps] (>= 4 prompts)")
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", help="GGUF path; required with --deep")
    ap.add_argument("--engine-args2", default="--cpu-threads 8", help="extra CLI args for --deep runs")
    ap.add_argument("--deep", action="store_true", help="run criterion-3 dump replays")
    ap.add_argument("--dump-ref", help="default-binary full-logit dump for criterion 1 (rows via --dump-rows)")
    ap.add_argument("--dump-cand", help="candidate-arm full-logit dump for criterion 1")
    ap.add_argument("--dump-rows", type=int, default=8192, help="rows in each full-logit dump")
    ap.add_argument("--attach", action="append", default=[],
                    help="name=path.json of an externally produced criterion result to fold in")
    a = ap.parse_args()
    outdir = pathlib.Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    cases = [greedy_chase.parse_ids_spec(s) for s in a.ids]
    cert = {"arm": a.arm_name, "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "policy": "KOLIBRI_ACCURACY_POLICY.md two-tier track", "criteria": {}}

    # criterion 2: greedy chase
    print("== criterion 2: greedy chase", flush=True)
    import queue, os, threading, time
    r_arm = greedy_chase.run_engine(a.bin, a.serve_args, dict(s.split("=", 1) for s in a.env), a.ctx, cases)
    r_def = greedy_chase.run_engine(a.bin2, a.serve_args2, dict(s.split("=", 1) for s in a.env2), a.ctx, cases)
    chase = {"engines": [r_arm, r_def], "pairs": {}, "_cases": cases}
    armside = 0 if not a.arm_is_engine2 else 1
    defside = 1 - armside
    for name, ids, steps in cases:
        ta, td = r_arm["prompts"][name]["tokens"], r_def["prompts"][name]["tokens"]
        fd = greedy_chase.first_divergence(ta, td)
        chase["pairs"][name] = {"first_divergence": fd, "n": min(len(ta), len(td)),
                                "arm_pick_at_fd": (ta[fd] if fd is not None and len(ta) > fd else None),
                                "default_pick_at_fd": (td[fd] if fd is not None and len(td) > fd else None)}
    vals = [v["first_divergence"] for v in chase["pairs"].values()]
    finite = sorted(v for v in vals if v is not None)
    identical = all(v is None for v in vals)
    med = statistics.median(finite) if finite else (99 if identical else None)
    chase["median_first_divergence"] = med if not identical else "all-identical"
    chase["any_step0"] = any(v == 0 for v in vals)
    c2 = {"median_first_divergence": med if not identical else "all-identical",
          "per_prompt": {k: v["first_divergence"] for k, v in chase["pairs"].items()},
          "gate": "median >= 12 and no step-0"}
    c2["status"] = ("PASS" if (identical or (med is not None and med >= 12)) and not chase["any_step0"] else "FAIL")
    cert["criteria"]["2_greedy_chase"] = c2
    (outdir / "chase.json").write_text(json.dumps({k: v for k, v in chase.items() if k != "_cases"}, indent=1))

    # criterion 3 (--deep)
    if a.deep:
        if not a.model:
            raise SystemExit("--deep needs --model")
        print("== criterion 3: divergence character (deep)", flush=True)
        cert["criteria"]["3_divergence_character"] = divergence_deep(chase, a, outdir)

    # criterion 1: teacher-forced from provided dumps
    if a.dump_ref and a.dump_cand:
        print("== criterion 1: teacher-forced dumps", flush=True)
        m = kl_top_metrics(a.dump_ref, a.dump_cand, a.dump_rows)
        m["gates"] = "top-1 >= 98% (KL percentiles recorded)"
        m["status"] = "PASS" if m["top1_agreement"] >= 0.98 else "FAIL"
        cert["criteria"]["1_teacher_forced"] = m

    for att in a.attach:
        nm, _, pth = att.partition("=")
        cert["criteria"][f"external_{nm}"] = {"attached": pth,
                                              "data": json.loads(pathlib.Path(pth).read_text())}

    recipes = {
        "heldout_ppl": "campaign held-out corpus + tools/.../heldout_paired_ci.py; record point estimate and paired bootstrap interval; gate: point <= +0.35%",
        "functional": "degeneration_gate.py, needle and 33-case suites; 33-case score at least the recorded PolyStrata reference",
        "cross_engine": "tools/kolibri/greedy_chase.py candidate-vs-llama.cpp and candidate-vs-strata-poly; context only, not a pass condition"}
    for k, v in recipes.items():
        have = any(k[:4] in c for c in cert["criteria"])
        if not have:
            cert["criteria"][f"recipe_{k}"] = {"status": "NOT RUN", "recipe": v}
    (outdir / "certificate.json").write_text(json.dumps(cert, indent=1))
    lines = [f"# Tier-2 certificate: {a.arm_name}", f"Date: {cert['date']}", "",
             "| Criterion | Status | Numbers |", "|---|---|---|"]
    for k, v in cert["criteria"].items():
        if k.startswith("recipe_"):
            lines.append(f"| {k[7:]} | NOT RUN | see recipe in certificate.json |")
            continue
        keys = ("status" in v and [v["status"]] or [""])[0]
        nums = ", ".join(f"{kk}={vv}" for kk, vv in v.items()
                         if isinstance(vv, (int, float)) and kk != "rows_sampled")
        lines.append(f"| {k} | {v.get('status', 'RECORDED')} | {nums[:160]} |")
    (outdir / "certificate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwritten:", outdir / "certificate.json", outdir / "certificate.md")


if __name__ == "__main__":
    main()
