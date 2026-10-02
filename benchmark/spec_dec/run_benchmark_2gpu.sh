#!/usr/bin/env bash
# Every method family, two GPU layouts, one output root.
#
# sglang families use target TP 2 on GPUs 0,1.
# PSD families use a TP 1 target on GPU 0 and a drafter on GPU 1.
# Load matches the kept sweep: QPS=C/2 and 4*C requests.
#
# Comment a line to drop that family. A command-line --methods list, or bare
# family names, replaces the uncommented lists entirely:
#
#   bash benchmark/spec_dec/run_benchmark_2gpu.sh
#   bash benchmark/spec_dec/run_benchmark_2gpu.sh sbo_suffix sbo_spectre
#   bash benchmark/spec_dec/run_benchmark_2gpu.sh --methods sbo_suffix,psd_tbo --dry-run
SGLANG_METHODS=(
  ar
  standalone
  eagle3
  dflash
  dflash-cut
)
PSD_METHODS=(
  tbo-minedraft
  tbo-minedraft-cut
  sbo_suffix
  sbo_spectre
  sbo_spectre-cut
  sbo_spectre-standalone
  sbo_spectre-eagle3
)

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${PYTHON_BIN:-$REPO/.venv/bin/python}
cd "$REPO"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTHONUNBUFFERED=1

is_family() {
  case "$1" in
    ar|standalone|eagle3|dflash|dflash-cut|dflash-cut_fixed|dflash-cut_auto|tbo-minedraft|tbo-minedraft-cut|psd_tbo|psd_tbo-cut_fixed|psd_tbo-cut_auto|sbo_suffix|sbo_spectre|sbo_spectre-cut|sbo_spectre-cut_auto|sbo_spectre-standalone|sbo_spectre-eagle3)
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
    --dry-run|--resume|--no-plot|--quality-only|--disable-target-cuda-graph|--disable-draft-cuda-graph)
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

sglang=()
psd=()
for method in "${selected[@]}"; do
  [[ -z "$method" ]] && continue
  case "$method" in
    ar|standalone|eagle3|dflash|dflash-cut|dflash-cut_fixed|dflash-cut_auto)
      sglang+=("$method")
      ;;
    tbo-minedraft|tbo-minedraft-cut|psd_tbo|psd_tbo-cut_fixed|psd_tbo-cut_auto|sbo_suffix|sbo_spectre|sbo_spectre-cut|sbo_spectre-cut_auto|sbo_spectre-standalone|sbo_spectre-eagle3)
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
  "$PY" - \
    --methods "$methods" \
    --datasets math500,sharegpt \
    --concurrency 4,8,16,32,64,128 \
    --max-tokens 1024 \
    --prompt-max-tokens 2048 \
    --output-root "$ROOT" \
    "$@" \
    "${forward[@]}" <<'PY'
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
