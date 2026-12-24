#!/usr/bin/env bash
# songpair_synthesis_v3 (docs/SYNTHESIS_QWEN_20261224.md). Run from the repository root on the GPU server.
#   GPUS=0,1 bash scripts/synthesis_run.sh smoke    context for all cases, then the four trial cases, then pack
#   GPUS=0,1 bash scripts/synthesis_run.sh all      think, direct, flip, nocontext, packing after each
#   (single stages: context | think | direct | flip | nocontext | report | pack)
# A stopped stage continues when it is started again.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/synthesis_20261224
PY=${PY:-.venv/bin/python}
QPY=${QPY:-.venv-qwen/bin/python}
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
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PY scripts/synthesis_qwen.py context --out "$OUT"
}

arm() {  # name, extra run options
  local name=$1; shift
  context
  check_gpus
  $PY scripts/synthesis_qwen.py run --arm "$name" --out "$OUT" --gpus "$GPUS" --qwen-python "$QPY" "$@"
}

report() {
  $PY scripts/synthesis_qwen.py report --out "$OUT"
  $PY scripts/synthesis_qwen.py sheet --out "$OUT"
}

pack() { tar czf "$OUT.tar.gz" "$OUT"; ls -lh "$PWD/$OUT.tar.gz"; }

case "${1:-}" in
  context) context ;;
  smoke)
    for a in think direct; do arm "$a" --dev-only; $PY scripts/synthesis_qwen.py show --arm "$a" --out "$OUT" --dev-only; done
    pack ;;
  think|direct|flip|nocontext) arm "$1" ;;
  all) for a in think direct flip nocontext; do bash "$0" "$a"; bash "$0" report; bash "$0" pack; done ;;
  report) report ;;
  pack) pack ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
