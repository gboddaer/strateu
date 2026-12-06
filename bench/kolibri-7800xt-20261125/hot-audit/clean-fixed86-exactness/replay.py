#!/usr/bin/env python3
"""Run the clean-build fixed-86-slot offline comparison, sequentially."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

base = Path(__file__).resolve().parent
record = json.loads((base / 'default-command.json').read_text())
env = {k: v for k, v in os.environ.items() if not k.startswith(('STRATA_', 'HIP_', 'ROCR_'))}
env.update(record['environment'])
work = Path('/dev/shm/kolibri-clean-fixed86-retry')
work.mkdir(exist_ok=False)

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

binary_sha = digest(record['command'][0])
for name, overrides in [('default', {}), ('tile64', {'STRATA_KOLIBRI_ATTN_TILE_ROWS': '64'})]:
    args = record['command'].copy()
    dump = work / (name + '.logits')
    args[args.index('--dump-full-logits') + 1] = str(dump)
    (base / (name + '-retry-command.json')).write_text(json.dumps({'command': args, 'environment': record['environment'] | overrides}, indent=2))
    start = time.monotonic()
    with (base / (name + '-retry.log')).open('w') as f:
        try:
            rc = subprocess.run(args, env=env | overrides, stdout=f, stderr=subprocess.STDOUT, timeout=1500).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    size = dump.stat().st_size if dump.exists() else 0
    result = {'exit': rc, 'seconds': round(time.monotonic()-start, 2), 'bytes': size, 'binary_sha256': binary_sha}
    if size:
        result['sha256'] = digest(dump)
    (base / (name + '-retry-result.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(name, result, flush=True)
    if rc or size != 4194304000 or digest(args[0]) != binary_sha:
        raise SystemExit(1)

rc = subprocess.run(['cmp', str(work / 'default.logits'), str(work / 'tile64.logits')]).returncode
(base / 'cmp-retry.txt').write_text(f'cmp exit {rc}\n')
raise SystemExit(rc)
