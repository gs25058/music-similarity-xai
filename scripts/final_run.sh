#!/usr/bin/env bash
# Verdict experiments with v1/v2 prompts and the controlled cases.
#   GPUS=0,1 bash scripts/final_run.sh all       v2, controlled, v1, pack
#   GPUS=0,1 bash scripts/final_run.sh smoke     two controlled cases
#   stages: collect | v2 | controlled | v1 | pack
# Stages resume from saved outputs.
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
  [ -f "$OUT/cases_$name.json" ] || CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PY -m scripts.explain.songpair_qwen build --mask-titles --negatives 63 \
    --cases "$OUT/cases_$name.json" "$@"
  $PY -m scripts.explain.songpair_qwen run --cases "$OUT/cases_$name.json" --out-dir "$OUT/$name" --qwen-python "$QPY" --gpus "$GPUS"
  $PY -m scripts.explain.songpair_qwen report --cases "$OUT/cases_$name.json" --out-dir "$OUT/$name"
}

controlled() {
  check_gpus
  $QPY -m scripts.explain.controlled_qwen build --out "$OUT/controlled"
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} $QPY -m scripts.explain.controlled_qwen run --out "$OUT/controlled" "$@"
}

v2() { songpair v2 --protocol songpair_reasoning_v2; }
v1() { songpair v1 --protocol songpair_reasoning_v1 --no-trim-passages; }

pack() {
  tar czf "$OUT.tar.gz" --exclude='request_*' --exclude='result_*' "$OUT"
  ls -lh "$PWD/$OUT.tar.gz"
}

case "${1:-}" in
  collect)
    { find results/songpair_qwen results/full/songpair results/full/smp -type f -size -20M \
      \( -name 'report*.json' -o -name 'compare*.json' -o -name 'cases*.json' -o -name 'progress*.jsonl' -o -name '*null*.json' \
         -o -name 'missed_plagiarism_listening.csv' \) -print0 || true; } | tar czf results/existing_20261223.tar.gz --null -T -
    tar tzf results/existing_20261223.tar.gz
    ls -lh "$PWD/results/existing_20261223.tar.gz"
    ;;
  smoke) controlled --limit 2; tail -n 2 "$OUT/controlled/outputs.jsonl" ;;
  v2) v2 ;;
  v1) v1 ;;
  controlled) controlled; $QPY -m scripts.explain.controlled_qwen report --out "$OUT/controlled"; $QPY -m scripts.explain.controlled_qwen sheet --out "$OUT/controlled" ;;
  all) bash "$0" v2; bash "$0" pack; bash "$0" controlled; bash "$0" pack; bash "$0" v1; bash "$0" pack ;;
  pack) pack ;;
  *) sed -n 2,6p "$0"; exit 1 ;;
esac
