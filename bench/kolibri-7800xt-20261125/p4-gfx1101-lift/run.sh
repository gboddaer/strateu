#!/usr/bin/env bash
# P4/GPU-prefill default lift to gfx1101 - validation sequence.
# Runs from bench/kolibri-7800xt-20261125/p4-gfx1101-lift/. Results land beside this script.
set -u
cd /home/gbo/develop/strateu
OUT=bench/kolibri-7800xt-20261125/p4-gfx1101-lift
BLD=build-kolibri-7800xt
MODEL=/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf
REF_SHA=$( .venv/bin/python -c "import json;print(json.load(open('$OUT/env-mmq-expected.json'))['reference_sha256'])" 2>/dev/null || echo unknown )
echo "[build] $(date -u +%FT%TZ)" > build.log
cmake --build "$BLD" --target strata-kolibri -j 8 >> build.log 2>&1
BUILD_RC=$?
echo "[build rc=$BUILD_RC] $(date -u +%FT%TZ)" >> build.log
if [ $BUILD_RC -ne 0 ]; then tail -20 build.log; exit 1; fi
BIN="$PWD/$BLD/strata-kolibri"
sha256sum "$BIN" > binary.sha256
BIN_SHA=$(cut -d' ' -f1 binary.sha256)
echo "binary_sha256=$BIN_SHA"

mkdir -p /dev/shm/p4lift
BASE_ENV=$( .venv/bin/python - <<'PY'
import json
rec = json.load(open('bench/kolibri-7800xt-20261125/hot-audit/clean-fixed86-exactness/default-command.json'))
print(json.dumps(rec['environment']))
PY
)
FORCE=$( .venv/bin/python -c "
import json; c=json.load(open('bench/kolibri-7800xt-20261125/hot-audit/clean-fixed86-exactness/default-command.json'))['command']
i=c.index('--force')+1; print(c[i])")
TOKFILE=bench/kolibri-7800xt-20261125/hot-audit/clean-scratch-probe/prompt.txt
refsha=$( .venv/bin/python -c "import json;print(json.load(open('bench/kolibri-7800xt-20261125/hot-audit/clean-fixed86-exactness/default-retry-result.json'))['sha256'])")
echo "reference (fixed-86 env-MMQ) sha256=$refsha"

.venv/bin/python - "$OUT" "$BIN" "$BIN_SHA" "$BASE_ENV" "$FORCE" "$TOKFILE" "$refsha" <<'PY'
import json, os, pathlib, subprocess, sys, time, hashlib
OUT, BIN, BIN_SHA, BASE_ENV, FORCE, TOKFILE, REFSHA = (
    sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7])
base = pathlib.Path(OUT); base.mkdir(exist_ok=True)
def sha(p):
    h = hashlib.file_digest(open(p,'rb'),'sha256'); return h.hexdigest()

def run_forced(tag, env):
    args = [BIN, '--model', '/fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf',
            '--tokens-file', TOKFILE, '--ctx', '12288', '--prefill', '--cpu-threads', '8',
            '--expert-slots', '86', '--vram-reserve-mib', '700', '--force', FORCE,
            '--dump-full-logits', f'/dev/shm/p4lift/{tag}.logits']
    runenv = {k: v for k, v in os.environ.items() if not k.startswith(('STRATA_','HIP_','ROCR_'))}
    runenv.update(env)
    t0 = time.monotonic()
    with (base / f'{tag}.runlog').open('w') as f:
        rc = subprocess.run(args, env=runenv, stdout=f, stderr=subprocess.STDOUT, timeout=1800).returncode
    dump = f'/dev/shm/p4lift/{tag}.logits'
    size = os.path.getsize(dump) if os.path.exists(dump) else 0
    r = {'tag': tag, 'exit': rc, 'seconds': round(time.monotonic()-t0,1), 'bytes': size,
         'binary_sha256': BIN_SHA, 'environment': env}
    if size: r['sha256'] = sha(dump)
    (base / f'{tag}-result.json').write_text(json.dumps(r, indent=1))
    print(tag, json.dumps(r), flush=True)
    return r

env_mmq = dict(BASE_ENV)                                     # reference config verbatim (PF_MMQ=1 + tuning env)
env_auto = {k: v for k, v in BASE_ENV.items()
            if k not in ('STRATA_KOLIBRI_PF_MMQ', 'STRATA_HIPBLASLT_TUNING')}  # the lifted auto: table from tuning/
a = run_forced('env-mmq', env_mmq)
if a['exit'] != 0 or not a.get('sha256'):
    sys.exit(2)
b = run_forced('auto-mmq', env_auto)
log = (base / 'auto-mmq.runlog').read_text(errors='replace')
mmq_active = 'MMQ active (direct shared-expert tuning verified)' in log
tuning_packaged = 'prefill gemm: hipBLASLt tuning enabled' in log
match = (a.get('sha256') == b.get('sha256')) and b.get('sha256') == REFSHA
(base / 'exactness-verdict.json').write_text(json.dumps({
    'env_mmq_sha256': a.get('sha256'), 'auto_mmq_sha256': b.get('sha256'),
    'fixed86_reference_sha256': REFSHA, 'cmp_exit': 0 if a.get('sha256')==b.get('sha256') else 1,
    'both_equal_reference': bool(match), 'auto_mmq_active': mmq_active,
    'auto_tuning_discovered_without_env': tuning_packaged,
    'note': ('auto (no env) reproduced the env-forced MMQ reference dump bit-for-bit; '
             if match else 'MISMATCH as recorded - ')
            + 'env-mmq is the recorded fixed-86 configuration replayed on the lifted binary.'
    }, indent=1))
print('exactness-verdict:', match, 'auto_mmq_active:', mmq_active,
      'auto_tuning_discovered_without_env:', tuning_packaged, flush=True)
PY
RC=$?
echo "forced runs rc=$RC"
[ $RC -ne 0 ] && exit $RC

echo "[ledger] $(date -u +%FT%TZ)"
.venv/bin/python tools/kolibri/bench_p4.py --binary "$BIN" --model "$MODEL" \
  --tokens-file tools/kolibri/decode_ids8191.txt --ctx 12288 --runs 2 \
  --arm default --out "$OUT/ledger-default" > "$OUT/ledger-default.log" 2>&1
echo "default arm rc=$?"
.venv/bin/python tools/kolibri/bench_p4.py --binary "$BIN" --model "$MODEL" \
  --tokens-file tools/kolibri/decode_ids8191.txt --ctx 12288 --runs 2 \
  --arm pool --out "$OUT/ledger-pool" > "$OUT/ledger-pool.log" 2>&1
echo "pool arm rc=$?"
rm -f /dev/shm/p4lift/*.logits
echo "[done] $(date -u +%FT%TZ)"
