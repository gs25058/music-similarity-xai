#!/usr/bin/env bash
# Synthesis experiments (songpair_synthesis_v3).
#   GPUS=0,1 bash scripts/synthesis_run.sh all      every arm, then report and pack
#   GPUS=0,1 bash scripts/synthesis_run.sh smoke    the four development cases
#   stages: context | think | think2 | think3 | direct | flip | nocontext | report | pack
# Stages resume from saved outputs. RUNNER=vllm batches an arm on the first GPU; RUNNER=transformers
# runs one case at a time over all GPUs. Do not mix the two within one arm.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/synthesis_20261224c}
PY=${PY:-.venv/bin/python}
QPY=${QPY:-.venv-qwen/bin/python}
VPY=${VPY:-.venv-vllm/bin/python}
RUNNER=${RUNNER:-vllm}
THINK_TOKENS=${THINK_TOKENS:-16000}
mkdir -p "$OUT"

check_gpus() {
  : "${GPUS:?set GPUS, for example GPUS=0,1}"
  local busy
  busy=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
  if [ -n "$busy" ]; then echo "GPU $GPUS is in use, choose others:"; echo "$busy"; exit 1; fi
}

context() {
  [ -f "$OUT/cases_v3.json" ] && return
  check_gpus
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PY -m scripts.explain.synthesis_qwen context --out "$OUT"
}

arm() {  # name, extra run options
  local name=$1; shift
  context
  check_gpus
  if [ "$RUNNER" = vllm ]; then
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} $VPY -m scripts.explain.synthesis_vllm --arms "$name" --out "$OUT" --think-tokens "$THINK_TOKENS" "$@"
    return
  fi
  $PY -m scripts.explain.synthesis_qwen run --arm "$name" --out "$OUT" --gpus "$GPUS" --qwen-python "$QPY" --think-tokens "$THINK_TOKENS" "$@"
}

report() {
  $PY -m scripts.explain.synthesis_qwen report --out "$OUT"
  $PY -m scripts.explain.synthesis_qwen sheet --out "$OUT"
}

pack() { tar czf "$OUT.tar.gz" "$OUT"; ls -lh "$PWD/$OUT.tar.gz"; }

case "${1:-}" in
  context) context ;;
  smoke)
    [ "$RUNNER" = vllm ] && arm think,think2,think3,direct --dev-only
    for a in think think2 think3 direct; do [ "$RUNNER" = vllm ] || arm "$a" --dev-only; $PY -m scripts.explain.synthesis_qwen show --arm "$a" --out "$OUT" --dev-only; done
    pack ;;
  think|think2|think3|direct|flip|nocontext) arm "$1" ;;
  all)
    [ "$RUNNER" = vllm ] && { arm think,direct,flip,nocontext,think2,think3; report; pack; exit; }
    for a in think direct flip nocontext think2 think3; do bash "$0" "$a"; bash "$0" report; bash "$0" pack; done ;;
  report) report ;;
  pack) pack ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
