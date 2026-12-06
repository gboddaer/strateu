#!/usr/bin/env bash
set -u
cd /home/gbo/develop/strateu
OUT=bench/kolibri-7800xt-20261125/p4-gfx1101-lift
BIN="$PWD/build-kolibri-7800xt/strata-kolibri"
TUNE_SH="$PWD/bench/kolibri-7800xt-20261125/gfx1101-hipblaslt-shared-experimental.txt"
TUNE_AC="$PWD/bench/kolibri-7800xt-20261125/gfx1101-hipblaslt-actual-chunks.txt"
probe() {
  name="$1"; shift
  : > "$OUT/probe-$name.env.log"
  echo "[$(date -u +%T)] probe $name started"
  env HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 STRATA_GEMM_DETERMINISTIC=1 \
      STRATA_KOLIBRI_EXPERT_F16=0 STRATA_KOLIBRI_ATTN_MB=512 STRATA_KOLIBRI_RES_TOP=56 "$@" \
      "$BIN" --model /fast/models/Kolibri-1-Q4_K_M/Kolibri-1-Q4_K_M.gguf \
      --tokens-file "$OUT/ids512.txt" --ctx 12288 --prefill --cpu-threads 8 --force "$(head -c 4000 "$OUT/ids512.txt")" \
      > "$OUT/probe-$name.out.log" 2> "$OUT/probe-$name.env.log"
  rc=$?
  marker=$(grep -c "MMQ active (direct" "$OUT/probe-$name.env.log" || true)
  tun=$(grep "prefill gemm" "$OUT/probe-$name.env.log" | head -1)
  gen=$(grep -o "PFchunk [0-9]*/[0-9]* [0-9]*ms" "$OUT/probe-$name.env.log" | tail -1)
  echo "[$(date -u +%T)] probe $name rc=$rc marker_hits=$marker | $tun | last: $gen"
}
probe kq-shared   STRATA_KOLIBRI_PF_MMQ=1 STRATA_MMQ_KQ=1 STRATA_HIPBLASLT_TUNING="$TUNE_SH"
probe kq-actual   STRATA_KOLIBRI_PF_MMQ=1 STRATA_MMQ_KQ=1 STRATA_HIPBLASLT_TUNING="$TUNE_AC"
probe kq-notune   STRATA_KOLIBRI_PF_MMQ=1 STRATA_MMQ_KQ=1
probe plain-kq0   STRATA_KOLIBRI_PF_MMQ=1
echo "[probes done]"
