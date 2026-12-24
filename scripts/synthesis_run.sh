#!/usr/bin/env bash
# songpair_synthesis_v3 (docs/SYNTHESIS_QWEN_20261224.md). Run from the repository root on the GPU server.
#   GPUS=0,1 bash scripts/synthesis_run.sh smoke    context for all cases, then the four trial cases (think with three seeds, direct), then pack
#   GPUS=0,1 bash scripts/synthesis_run.sh all      think, direct, flip, nocontext, think2, think3, then report and pack
#   (single stages: context | think | think2 | think3 | direct | flip | nocontext | report | pack)
# A stopped stage continues when it is started again.
# RUNNER=vllm (default) decodes all cases of an arm together on the first GPU of GPUS (scripts/synthesis_vllm.py, .venv-vllm).
# RUNNER=transformers is the original one-case-at-a-time runner over all GPUS. Do not mix them inside one arm.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/synthesis_20261224c  # third prompt; earlier trials: synthesis_20261224, synthesis_20261224b
SAME_CASES=results/synthesis_20261224b  # its measurements are unchanged, only the prompt and the checks differ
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
  if [ ! -f "$OUT/cases_v3.json" ] && [ -f "$SAME_CASES/cases_v3.json" ]; then
    cp "$SAME_CASES/relation_null.json" "$SAME_CASES/cases_v3.json" "$OUT/"
  fi
  [ -f "$OUT/cases_v3.json" ] && return
  check_gpus
  CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PY scripts/synthesis_qwen.py context --out "$OUT"
}

arm() {  # name, extra run options
  local name=$1; shift
  context
  check_gpus
  if [ "$RUNNER" = vllm ]; then
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} $VPY scripts/synthesis_vllm.py --arms "$name" --out "$OUT" --think-tokens "$THINK_TOKENS" "$@"
    return
  fi
  $PY scripts/synthesis_qwen.py run --arm "$name" --out "$OUT" --gpus "$GPUS" --qwen-python "$QPY" --think-tokens "$THINK_TOKENS" "$@"
}

report() {
  $PY scripts/synthesis_qwen.py report --out "$OUT"
  $PY scripts/synthesis_qwen.py sheet --out "$OUT"
}

pack() { tar czf "$OUT.tar.gz" "$OUT"; ls -lh "$PWD/$OUT.tar.gz"; }

case "${1:-}" in
  context) context ;;
  smoke)
    [ "$RUNNER" = vllm ] && arm think,think2,think3,direct --dev-only  # one model load; the loop below then finds nothing to run
    for a in think think2 think3 direct; do [ "$RUNNER" = vllm ] || arm "$a" --dev-only; $PY scripts/synthesis_qwen.py show --arm "$a" --out "$OUT" --dev-only; done
    pack ;;
  think|think2|think3|direct|flip|nocontext) arm "$1" ;;
  all)
    [ "$RUNNER" = vllm ] && { arm think,direct,flip,nocontext,think2,think3; report; pack; exit; }
    for a in think direct flip nocontext think2 think3; do bash "$0" "$a"; bash "$0" report; bash "$0" pack; done ;;
  report) report ;;
  pack) pack ;;
  *) sed -n 2,9p "$0"; exit 1 ;;
esac
