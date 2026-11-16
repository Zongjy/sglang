#!/usr/bin/env bash
# Qwen3-8B + ZLab W16, TP2. One table covers every measured concurrency.
# Example: bash benchmark/spec_dec/profile_cut_cost.sh --temperature 0.7
set -euo pipefail
cd "$(dirname "$0")/../.."
BATCHES=1,2,4,8,16,32,64,128
OUT="benchmark/spec_dec/results/Qwen3-8B_cut_cost_$(date +%Y%m%d_%H%M%S)"
forward=()
while (($#)); do
  case "$1" in
    --concurrencies|--batch-size) BATCHES="$2"; shift 2 ;;
    --output-root) OUT="$2"; shift 2 ;;
    *) forward+=("$1"); shift ;;
  esac
done
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
# SPS step cost depends on the running batch, not on benchmark concurrency, so
# Include small batches reached during Poisson ramp-up and drain.
"${PYTHON_BIN:-.venv/bin/python}" benchmark/spec_dec/run_benchmark.py profile \
  --target-model Qwen/Qwen3-8B \
  --draft-model z-lab/Qwen3-8B-DFlash-b16 \
  --draft-kind dflash --draft-tokens 16 --2d \
  --gpus 0,1 --mem-fraction-static 0.7 \
  --batch-size "$BATCHES" --input-len 1024 \
  --min-steady-steps 32 --min-steady-seconds 1 --repeats 3 \
  "${forward[@]}" --output "$OUT/dflash.json"
echo "Cost table: $OUT/dflash.json"
