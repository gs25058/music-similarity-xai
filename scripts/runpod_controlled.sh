#!/usr/bin/env bash
# Controlled-evidence Qwen test on a rented GPU pod (RunPod PyTorch template, one 24 GB GPU).
#   bash scripts/runpod_controlled.sh smoke   install, download the pinned model, run 2 cases
#   bash scripts/runpod_controlled.sh full    run the remaining cases in the background (safe to close the browser)
#   bash scripts/runpod_controlled.sh finish  score, make the rating sheet, pack results
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/controlled_qwen
PY=.venv-qwen/bin/python
export HF_HOME="$PWD/.cache/huggingface" PYTHONUNBUFFERED=1

setup() {
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  if [ ! -f .venv-qwen/.ready ]; then
    # The template's own CUDA build of torch is reused; only the pinned Qwen packages go into the venv.
    python3 -c "import torch, torchvision; assert torch.cuda.is_available(); print('torch', torch.__version__)"
    python3 -m venv --system-site-packages .venv-qwen
    $PY -m pip install -q -r requirements/qwen.txt
    $PY -c "import torch, transformers, lmformatenforcer; assert torch.cuda.is_available(); print('transformers', transformers.__version__)"
    touch .venv-qwen/.ready
  fi
  [ -f models/qwen4b/artifact_version.json ] || $PY scripts/prepare_models.py qwen4b
  $PY scripts/controlled_qwen.py build --out "$OUT"
}

case "${1:-}" in
  smoke)
    setup
    $PY scripts/controlled_qwen.py run --out "$OUT" --limit 2
    tail -n 1 "$OUT/outputs.jsonl" | $PY -c "import json,sys; r=json.loads(sys.stdin.read()); print(r['seconds'],'s'); print(json.dumps(r['response'],ensure_ascii=False,indent=1) if r['response'] else r['raw'])"
    ;;
  full)
    setup
    if [ -f "$OUT/run.pid" ] && kill -0 "$(cat "$OUT/run.pid")" 2>/dev/null; then echo "already running"; exit 0; fi
    nohup $PY scripts/controlled_qwen.py run --out "$OUT" >> "$OUT/run.log" 2>&1 &
    echo $! > "$OUT/run.pid"
    echo "started; progress: tail -f $OUT/run.log"
    ;;
  finish)
    $PY scripts/controlled_qwen.py report --out "$OUT"
    $PY scripts/controlled_qwen.py sheet --out "$OUT"
    tar czf controlled_qwen_results.tar.gz -C results controlled_qwen
    echo "download: $PWD/controlled_qwen_results.tar.gz"
    ;;
  *) sed -n 2,5p "$0"; exit 1 ;;
esac
