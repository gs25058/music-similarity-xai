#!/usr/bin/env bash
# Last experiments for the report (docs/FINAL_RUN_20261223.md). Run from the repository root on the GPU server.
#   GPUS=0,1 bash scripts/final_run.sh collect      pack results that already exist (no GPU)
#   GPUS=0,1 bash scripts/final_run.sh smoke        2 controlled cases on the first GPU
#   GPUS=0,1 bash scripts/final_run.sh all          v2, then controlled, then v1 with masked titles, then pack
#   (single stages: v2 | controlled | v1 | pack)    a stopped stage continues when it is started again
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/final_20261223
PY=${PY:-.venv/bin/python}
QPY=${QPY:-.venv-qwen/bin/python}
mkdir -p "$OUT"

check_gpus() {
  : "${GPUS:?set GPUS, for example GPUS=0,1}"
  local busy
  busy=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
  if [ -n "$busy" ]; then echo "GPU $GPUS is in use, choose others:"; echo "$busy"; exit 1; fi
}

songpair() {  # name, extra build options
  local name=$1; shift
  check_gpus
  [ -f "$OUT/cases_$name.json" ] || CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PY scripts/songpair_qwen.py build --mask-titles --negatives 63 \
    --cases "$OUT/cases_$name.json" "$@"
  $PY scripts/songpair_qwen.py run --cases "$OUT/cases_$name.json" --out-dir "$OUT/$name" --qwen-python "$QPY" --gpus "$GPUS"
  $PY scripts/songpair_qwen.py report --cases "$OUT/cases_$name.json" --out-dir "$OUT/$name"
}

controlled() {
  check_gpus
  $QPY scripts/controlled_qwen.py build --out "$OUT/controlled"
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} $QPY scripts/controlled_qwen.py run --out "$OUT/controlled" "$@"
}

v2() { songpair v2 --protocol songpair_reasoning_v2; }
v1() { songpair v1 --protocol songpair_reasoning_v1 --no-trim-passages; }

pack() {
  tar czf "$OUT.tar.gz" --exclude='request_*' --exclude='result_*' "$OUT"
  ls -lh "$PWD/$OUT.tar.gz"
}

case "${1:-}" in
  collect)
    # Reports, evidence tables and model outputs only: no audio, features or weights.
    { find results/songpair_qwen results/full/songpair results/full/smp -type f -size -20M \
      \( -name 'report*.json' -o -name 'compare*.json' -o -name 'cases*.json' -o -name 'progress*.jsonl' -o -name '*null*.json' \
         -o -name 'missed_plagiarism_listening.csv' \) -print0 || true; } | tar czf results/existing_20261223.tar.gz --null -T -
    tar tzf results/existing_20261223.tar.gz
    ls -lh "$PWD/results/existing_20261223.tar.gz"
    ;;
  smoke) controlled --limit 2; tail -n 2 "$OUT/controlled/outputs.jsonl" ;;
  v2) v2 ;;
  v1) v1 ;;
  controlled) controlled; $QPY scripts/controlled_qwen.py report --out "$OUT/controlled"; $QPY scripts/controlled_qwen.py sheet --out "$OUT/controlled" ;;
  all) bash "$0" v2; bash "$0" pack; bash "$0" controlled; bash "$0" pack; bash "$0" v1; bash "$0" pack ;;
  pack) pack ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
