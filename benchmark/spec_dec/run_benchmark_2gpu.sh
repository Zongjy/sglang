#!/usr/bin/env bash
# Equal total GPU budgets: native TP2 versus PSD target TP1 + draft GPU1.
#
# sglang families use target TP 2 on GPUs 0,1.
# PSD families use a TP 1 target on GPU 0 and a drafter on GPU 1.
# Load matches the kept sweep: QPS=C/2 and 4*C requests.
#
# Comment a line to drop that family. A command-line --methods list, or bare
# family names, replaces the uncommented lists entirely:
#
#   bash benchmark/spec_dec/run_benchmark_2gpu.sh
#   bash benchmark/spec_dec/run_benchmark_2gpu.sh dflash-tbo-cut dspark-tbo-cut
#   bash benchmark/spec_dec/run_benchmark_2gpu.sh --methods dflash-tbo-cut,dspark-tbo-cut --dry-run
# Defaults: native dflash/dspark (+cut), PSD TBO cut and PSD SBO-suffix.
# Native chain cut needs --dflash-sps-table / --dspark-sps-table.
# Add --dflash-online-calibration for native dflash+cut-online (same load/cost table).
# Tree families remain selectable by name; they need a tree cost table and are
# outside the default cut/TBO/SBO-suffix matrix.
SGLANG_METHODS=(
  ar
  dflash
  dflash-cut
  dspark
  dspark-cut
)
PSD_METHODS=(
  dflash-tbo-cut
  dspark-tbo-cut
  sbo_suffix
)

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${PYTHON_BIN:-$REPO/.venv/bin/python}
cd "$REPO"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTHONUNBUFFERED=1

is_family() {
  case "$1" in
    ar|standalone|eagle3|\
    dflash|dflash-cut|dflash-tbo|dflash-tbo-cut|dflash-tbo-cut-online|\
    dflash-cut-online|\
    dflash-cut-adaserve|dflash-cut-greedy|dflash-cut-feedback|dflash-cut-goodput|\
    dflash-cut-online-adaserve|dflash-cut-online-greedy|dflash-cut-online-goodput|\
    dflash-tbo-cut-adaserve|dflash-tbo-cut-greedy|dflash-tbo-cut-feedback|dflash-tbo-cut-goodput|\
    dflash-tbo-cut-online-adaserve|dflash-tbo-cut-online-greedy|dflash-tbo-cut-online-goodput|\
    dspark|dspark-cut|dspark-tbo|dspark-tbo-cut|\
    dspark-tbo-cut-adaserve|dspark-tbo-cut-greedy|dspark-tbo-cut-feedback|dspark-tbo-cut-goodput|\
    dflash-tree|dspark-tree|dflash-tree-cut|dspark-tree-cut|\
    dflash-tree-tbo|dspark-tree-tbo|dflash-tree-tbo-cut|dspark-tree-tbo-cut|\
    sbo_suffix|sbo_spectre-standalone|sbo_spectre-eagle3)
      return 0
      ;;
  esac
  return 1
}

selected=()
forward=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --methods)
      IFS=',' read -r -a parts <<< "$2"
      selected+=("${parts[@]}")
      shift 2
      ;;
    --methods=*)
      IFS=',' read -r -a parts <<< "${1#*=}"
      selected+=("${parts[@]}")
      shift
      ;;
    --gpus|--draft-gpus|--gpus=*|--draft-gpus=*)
      echo "this wrapper fixes two total GPUs: native 0,1; PSD target 0 plus draft 1; use run_benchmark.py for another equal-budget layout" >&2
      exit 1
      ;;
    --dry-run|--resume|--no-plot|--disable-target-cuda-graph|--disable-draft-cuda-graph|--tree-build-cuda-graph|--dflash-online-calibration|--cut-metrics)
      forward+=("$1")
      shift
      ;;
    --*)
      forward+=("$1")
      shift
      if [[ $# -gt 0 ]] && ! is_family "$1" && [[ "$1" != --* ]]; then
        forward+=("$1")
        shift
      fi
      ;;
    *)
      if is_family "$1"; then
        selected+=("$1")
        shift
      else
        echo "unknown method family: $1" >&2
        exit 1
      fi
      ;;
  esac
done
if [[ ${#selected[@]} -eq 0 ]]; then
  selected=("${SGLANG_METHODS[@]}" "${PSD_METHODS[@]}")
fi
if [[ " ${forward[*]} " == *" --dflash-online-calibration "* &&
      " ${selected[*]} " != *" dflash-cut "* ]]; then
  echo "--dflash-online-calibration requires selecting dflash-cut" >&2
  exit 1
fi

sglang=()
psd=()
for method in "${selected[@]}"; do
  [[ -z "$method" ]] && continue
  case "$method" in
    ar|standalone|eagle3|dflash|dflash-cut|dspark|dspark-cut|dflash-tree|dspark-tree|dflash-tree-cut|dspark-tree-cut)
      sglang+=("$method")
      ;;
    dflash-cut-*|dspark-cut-*|*-tbo|*-tbo-*|sbo_*)
      psd+=("$method")
      ;;
    *)
      echo "unknown method family: $method" >&2
      exit 1
      ;;
  esac
done
if [[ ${#sglang[@]} -eq 0 && ${#psd[@]} -eq 0 ]]; then
  echo "no methods selected" >&2
  exit 1
fi

ROOT=$REPO/benchmark/spec_dec/results/Qwen3-8B_sweep_$(date -u +%Y%m%d_%H%M%S)
echo "$ROOT"

run_group() {
  local methods=$1
  shift
  local arg
  local group_forward=()
  for arg in "${forward[@]}"; do
    # Calibration belongs to native DFlash, not the separate PSD invocation.
    if [[ "$arg" == --dflash-online-calibration && ",$methods," != *,dflash-cut,* ]]; then
      continue
    fi
    group_forward+=("$arg")
  done
  "$PY" - \
    --methods "$methods" \
    --datasets math500,sharegpt \
    --concurrency 32,64,128 \
    --max-tokens 1024 \
    --prompt-max-tokens 2048 \
    --output-root "$ROOT" \
    "$@" \
    "${group_forward[@]}" <<'PY'
import sys

sys.path.insert(0, "benchmark/spec_dec")
import sweep
import run_benchmark

sweep._shape = lambda c: (c, max(1, c // 2), 4 * c)
raise SystemExit(run_benchmark.main())
PY
}

status=0
if [[ ${#sglang[@]} -gt 0 ]]; then
  join=$(IFS=,; echo "${sglang[*]}")
  run_group "$join" --gpus 0,1 || status=$?
fi
if [[ ${#psd[@]} -gt 0 ]]; then
  join=$(IFS=,; echo "${psd[*]}")
  run_group "$join" --gpus 0 --draft-gpus 1 || status=$?
fi
exit "$status"
