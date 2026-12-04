#!/usr/bin/env bash
set -u
cd /home/gbo/develop/strateu
OUT=bench/kolibri-7800xt-20261125/p4-gfx1101-lift
BIN="$PWD/build-kolibri-7800xt/strata-kolibri"
TUNE_SH="$PWD/bench/kolibri-7800xt-20261125/gfx1101-hipblaslt-shared-experimental.txt"
TUNE_AC="$PWD/bench/kolibri-7800xt-20261125/gfx1101-hipblaslt-actual-chunks.txt"
# wait for run.sh's ledger to finish
while kill -0 "$(cat "$OUT/run.pid" 2>/dev/null)" 2>/dev/null; do sleep 20; done
echo "[debug probes] GPU free, starting $(date -u +%T)"
dprobe() {
  name="$1"; shift
  echo "[dprobe] $name start $(date -u +%T)"
  env HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 STRATA_GEMM_DETERMINISTIC=1 \
      STRATA_KOLIBRI_EXPERT_F16=0 STRATA_KOLIBRI_ATTN_MB=512 STRATA_KOLIBRI_RES_TOP=56 \
      "$OUT/ids512.txt" >/dev/null 2>&1  # placeholder kept for ordering safety
  "$@" 2>&1 | tail -c 200000 > "$OUT/dprobe-$name.log"
  rc=$?
  m=$(grep -c "MMQ active (direct" "$OUT/dprobe-$name.log" || true)
  e=$(grep -c "MMQDBG" "$OUT/dprobe-$name.log" || true)
  f=$(grep "falling back" "$OUT/dprobe-$name.log" | head -1)
  echo "[dprobe] $name rc=$rc marker=$m mmqdbg=$e | ${f:-no-fallback-print}"
}
STRATA_KOLIBRI_PF_MMQ=1 STRATA_MMQ_KQ=1 STRATA_KOLIBRI_MMQ_DEBUG=1 \
STRATA_HIPBLASLT_TUNING="$TUNE_SH" STRATA_KOLIBRI_PF_CHUNK=512 \
dprobe chunk512-env-shared \
  "$BIN" --model /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf \
  --tokens-file "$OUT/ids512.txt" --ctx 12288 --prefill --cpu-threads 8 \
  --n 8
STRATA_KOLIBRI_PF_MMQ=1 STRATA_MMQ_KQ=1 STRATA_KOLIBRI_MMQ_DEBUG=1 \
STRATA_HIPBLASLT_TUNING="$TUNE_AC" STRATA_KOLIBRI_PF_CHUNK=256 \
dprobe chunk256-env-actual \
  "$BIN" --model /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf \
  --tokens-file "$OUT/ids512.txt" --ctx 12288 --prefill --cpu-threads 8 \
  --n 8
echo "[debug probes done] $(date -u +%T)"
