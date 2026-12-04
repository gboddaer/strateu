#!/usr/bin/env bash
# Driver for the tier-2 packed-arm certificate. Read LEDGER.md first.
# The stages map to the ledger tasks; statuses accumulate in status.json.
# This script never edits numbers and never re-runs a failed gate silently.
set -u
cd "$(dirname "$0")/../../.."   # repo root
OUT=bench/kolibri-7800xt-20261125/packed-tier2
STATUS="$OUT/status.json"
touch "$STATUS"; echo '{}' > "$STATUS"

mark() {  # mark <task> <status> <detail>
  python3 - "$STATUS" "$1" "$2" "$3" <<'PY'
import json, sys, datetime
path, task, status, detail = sys.argv[1:5]
d = json.load(open(path))
d[task] = {"status": status, "detail": detail, "at": datetime.datetime.now(
    datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
json.dump(d, open(path, "w"), indent=2)
print(f"[{task}] {status}: {detail}")
PY
}
fail_fast() { mark "$1" "FAIL" "$2"; exit 1; }

# T0 preconditions -----------------------------------------------------------
BRANCH=$(git branch --show-current)
[ "$BRANCH" = "p4-gfx1101-default" ] || fail_fast T0 "wrong branch: $BRANCH"
rocm-smi 2>/dev/null | grep -q gfx || fail_fast T0 "no healthy AMD GPU visible"
[ -f /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf ] || fail_fast T0 "model file missing"
DF=$(df --output=avail -BG /fast | tail -1 | tr -dc 0-9); [ "$DF" -ge 20 ] || fail_fast T0 "only ${DF}GB free on /fast"
pgrep -f "strata-kolibri|llama-server" >/dev/null && fail_fast T0 "an engine or llama-server is already running"
mark T0 DONE "branch $BRANCH, ${DF}GB free, GPU free"

# T1 port --------------------------------------------------------------------
# Manual, code-review-sized work: port SLOT_Q8K / SLOT_Q8K_BATCH /
# DEC_ONE_QUEUE and their kernel hunks from tile32-default (d4947d3c) so that
# every new flag defaults off. Record the build SHA when done:
if [ -n "${PORT_SHA:-}" ]; then mark T1 DONE "implemented, build SHA $PORT_SHA"; else mark T1 "NOT-RUN" "manual port; set PORT_SHA=... when landed"; exit 0; fi

# T2 default-vs-default bit-identity -----------------------------------------
# Two no-env runs of the recorded fixed-86 command must be byte-identical.
# (Commands from bench/kolibri-7800xt-20261125/hot-audit/default-retry-command.json)
[ -d "$OUT/pair" ] || { mark T2 "NOT-RUN" "run the pair manually; drop hashes in $OUT/pair"; exit 0; }
cmp -s "$OUT/pair/h0.bin" "$OUT/pair/h1.bin" && mark T2 DONE "pair cmp=0 ($(sha256sum "$OUT/pair/h0.bin" | cut -c1-16))" || fail_fast T2 "ported binary changed the default path - stop, do not measure the arm"

# T3a/T3 gate 1 --------------------------------------------------------------
if [ ! -d "$OUT/gate1" ]; then mark T3 "NOT-RUN" "add --binary to run_numerical_8192.py, run both arms into $OUT/gate1"; exit 0; fi
AGREE=$(python3 -c "import json;d=json.load(open('$OUT/gate1/compare-a-d.json'));print(f'{d[\"top1_agreement\"]:.4%}')")
if python3 -c "import json,sys;sys.exit(0 if json.load(open('$OUT/gate1/compare-a-d.json'))['top1_agreement']>=0.98 else 1)"; then
  mark T3 DONE "teacher-forced top-1 ${AGREE} (gate >= 98%)"
else
  fail_fast T3 "teacher-forced top-1 ${AGREE} < 98% - certificate records FAIL; T4-T9 stay NOT-RUN(gate 1 failed)"
fi

# T4-T9 ----------------------------------------------------------------------
for t in T4 T5 T6 T7 T8 T9; do
  [ -d "$OUT/$(echo $t | tr A-Z a-z)" ] || mark "$t" "NOT-RUN" "run per LEDGER.md; evidence dir $OUT/$(echo $t | tr A-Z a-z)/"
done
mark T9 "NOT-RUN" "assembly after stages have evidence (fast_arm_certificate.py)"
echo "Ledger status: $(cat "$STATUS")"
