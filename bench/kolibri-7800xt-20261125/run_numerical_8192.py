#!/usr/bin/env python3
"""Run one 8,192-position numerical arm with a common forced history."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / 'bench' / 'kolibri-7800xt-20261125'
sys.path.insert(0, str(BENCH))
from decode_forced import engine_env  # noqa: E402

MODEL = '/fast/models/Kolibri-1_Q4_K_M/Kolibri-1_Q4_K_M.gguf'
if not Path(MODEL).exists():
    MODEL = '/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf'

def read_ids(path: Path) -> list[int]:
    return list(map(int, path.read_text().strip().split(',')))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('arm', choices=('a-ship', 'c-q8k', 'd-packed'))
    ap.add_argument('--ids', type=Path, default=ROOT / 'tools' / 'kolibri' / 'decode_ids8191.txt')
    ap.add_argument('--dump-layers', action='store_true')
    ap.add_argument('--q8_1', action='store_true')
    ap.add_argument('--probe-dir', type=Path)
    ap.add_argument('--probe-pos', type=int)
    ap.add_argument('--probe-only', action='store_true')
    ap.add_argument('--packed-min-layer', type=int, help='experimental: pack only layers >= this index')
    ap.add_argument('--attn-tile-rows', type=int, help='attention tile-row experiment; 32 or 64')
    ap.add_argument('--binary', default=str(ROOT / 'build-kolibri-7800xt' / 'strata-kolibri'),
                    help="engine binary to run (default: this checkout's build, as before)")
    ap.add_argument('--outroot', type=Path, default=Path('/fast/kolibri-goal-num/8192'))
    ap.add_argument('--logroot', type=Path, default=BENCH / 'hot-audit' / 'goal-numerical' / '8192')
    a = ap.parse_args()
    ids = read_ids(a.ids)
    if not ids:
        raise SystemExit('empty ids')
    prompt = ids[:1]
    force = ids  # one prompt token + 8191 forced positions = 8192 rows
    out = a.outroot / a.arm
    log = a.logroot / a.arm
    out.mkdir(parents=True, exist_ok=True)
    log.mkdir(parents=True, exist_ok=True)
    prompt_path = out / 'prompt.txt'
    prompt_path.write_text(','.join(map(str, prompt)))
    profile = out / 'profile.tsv'
    shutil.copyfile(BENCH / 'hot-audit' / 'seed.tsv', profile)
    env = engine_env(os.environ, False)
    env['STRATA_KOLIBRI_ATTN_PV_LOAD8'] = '1'
    swaps = ('96', '2048', '1024')
    if a.arm in ('c-q8k', 'd-packed') and not a.q8_1:
        env['STRATA_KOLIBRI_SLOT_Q8K'] = '1'
        env['STRATA_KOLIBRI_SLOT_Q8K_BATCH'] = '1'
        env['STRATA_KOLIBRI_DEC_ONE_QUEUE'] = '1'
        env['STRATA_KOLIBRI_DEC_STREAM'] = '1'
        swaps = ('0', '0', '0')
    elif a.arm in ('c-q8k', 'd-packed'):
        swaps = ('0', '0', '0')
    if a.arm == 'd-packed':
        env['STRATA_KOLIBRI_ATTN_PACKED'] = '1'  # current default is full layers only
        env['STRATA_KOLIBRI_PF_HOT_FEED'] = '1'  # the campaign D arm ran with prefill hot-feed default-on
    if a.packed_min_layer is not None:
        env['STRATA_KOLIBRI_ATTN_PACKED_MIN_LAYER'] = str(a.packed_min_layer)
    if a.attn_tile_rows is not None:
        env['STRATA_KOLIBRI_ATTN_TILE_ROWS'] = str(a.attn_tile_rows)
    if a.probe_dir:
        env['STRATA_KOLIBRI_PACKED_PROBE_DIR'] = str(a.probe_dir)
    if a.probe_pos is not None:
        env['STRATA_KOLIBRI_PACKED_PROBE_POS'] = str(a.probe_pos)
    cmd = [a.binary,
           '--model', MODEL, '--tokens-file', str(prompt_path), '--ctx', '12288',
           '--prefill', '--cpu-threads', '8', '--force', ','.join(map(str, force)),
           '--expert-slots', 'auto', '--expert-slots-hot',
           '--expert-slots-profile', str(profile),
           '--expert-slots-swaps', swaps[0], '--expert-slots-swaps-final', swaps[1],
           '--expert-slots-reselect-every', swaps[2]]
    if a.probe_only:
        pass
    elif a.dump_layers:
        cmd += ['--dump-layers', str(out / 'layers')]
    else:
        cmd += ['--dump-full-logits', str(out / 'logits')]
    (log / 'command.json').write_text(json.dumps({'command': cmd, 'environment': {
        k: v for k, v in env.items() if k.startswith(('STRATA_', 'HIP_', 'ROCR_'))}}, indent=2))
    p = subprocess.run(cmd, env=env, text=True, capture_output=True)
    (log / 'stdout').write_text(p.stdout)
    (log / 'stderr').write_text(p.stderr)
    meta = {'returncode': p.returncode, 'binary_sha256': hashlib.sha256(
                Path(a.binary).read_bytes()).hexdigest(),
            'prompt_sha256': hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
            'force_count': len(force), 'prompt_count': len(prompt)}
    size = (out / ('layers' if a.dump_layers else 'logits')).stat().st_size if (out / ('layers' if a.dump_layers else 'logits')).exists() else 0
    meta['logits_bytes'] = size
    meta['logits_rows'] = size // (128000 * 4)
    if a.dump_layers:
        meta['layers_bytes'] = size
    (log / 'run.json').write_text(json.dumps(meta, indent=2))
    print(a.arm, meta)
    if p.returncode or (not a.probe_only and not a.dump_layers and size != (len(force) + 1) * 128000 * 4) or (a.dump_layers and size == 0):
        print(p.stderr[-2000:])
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
