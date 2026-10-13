#!/usr/bin/env bash
# Native TP2 tree cost tables for both DeepSpec block7 drafters.
# Matches benchmark defaults: proposals 8/16/32, K=4, best-first,
# target verify graphs ON, tree-build graphs OFF.
# Quick grid: 70 windows + a short warmup per service, 6 service starts.
# Verify curve shared across N; only unstable windows are retried.
# B/context use clamped interpolation; caps never extrapolate beyond the table.
# Extra profiler arguments override shared settings, e.g.:
#   bash run_tree_profile.sh --dry-run
#   bash run_tree_profile.sh --proposal-budgets 16 --tree-build-cuda-graph
#   bash run_tree_profile.sh --full-grid --batch-size 1,2,4,8,16,32,64,128
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$REPO"
PY=${PYTHON_BIN:-$REPO/.venv/bin/python}
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTHONUNBUFFERED=1

EXP_ROOT=${EXP_ROOT:-"$REPO/benchmark/spec_dec/results/Qwen3-8B_tree_profile_$(date +%Y%m%d_%H%M%S)"}
echo "$EXP_ROOT"

# DRAFTERS=dspark restricts a targeted rerun to one drafter.
read -r -a drafts <<< "${DRAFTERS:-dflash dspark}"
for draft in "${drafts[@]}"; do
  case "$draft" in
    dflash|dspark) ;;
    *) echo "Unknown drafter: $draft" >&2; exit 2 ;;
  esac
done
status=0
for draft in "${drafts[@]}"; do
  if ! "$PY" benchmark/spec_dec/profile_block_tree.py \
    --target-model Qwen/Qwen3-8B \
    --gpus 0,1 \
    --batch-size 1,4,16,64,128 \
    --input-len 2048 \
    --proposal-budgets 8,16,32 \
    --tree-budgets 1,4,8,16,32 \
    --tree-branch-cap 4 \
    --tree-policy best-first \
    --mem-fraction-static 0.7 \
    --max-tokens 128 \
    --repeats 1 \
    "$@" \
    --draft-algorithm "$draft" \
    --draft-model "deepseek-ai/${draft}_qwen3_8b_block7" \
    --output "$EXP_ROOT/${draft}_tree_cost.json"; then
    status=1
  fi
done
exit "$status"
