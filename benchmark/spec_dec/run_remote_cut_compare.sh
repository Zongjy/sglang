#!/usr/bin/env bash
# Unified remote benchmark entry: select methods, datasets and concurrency by flags.
# AR uses target TP2; speculative methods use target TP2 + remote draft TP1.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="benchmark/spec_dec/results/remote_tp2_compare_$(date +%Y%m%d_%H%M%S)"
REPEATS=1
CONCURRENCY=32,64,96,128
DATASETS=sharegpt,math500
METHODS=dflash-cut,dflash-cut-online,dflash-tbo-cut,dflash-tbo-cut-online,dflash,ar
forward=()
need_value() {
  (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || {
    echo "$1 requires a value" >&2; exit 2;
  }
}
while (($#)); do
  case "$1" in
    --output-root) need_value "$@"; OUT="$2"; shift 2 ;;
    --repeats) need_value "$@"; REPEATS="$2"; shift 2 ;;
    --concurrency|--concurrencies) need_value "$@"; CONCURRENCY="$2"; shift 2 ;;
    --datasets) need_value "$@"; DATASETS="$2"; shift 2 ;;
    --methods) need_value "$@"; METHODS="$2"; shift 2 ;;
    -h|--help)
      cat <<'HELP'
Usage: bash benchmark/spec_dec/run_remote_cut_compare.sh [options]
  --methods CSV       dflash-cut,dflash-cut-online,dflash-tbo-cut,
                      dflash-tbo-cut-online,dflash,ar (all six by default)
  --cut-policy MODE   cut | cut-adaserve | cut-greedy | cut-feedback | cut-goodput | all
  --datasets CSV      sharegpt,math500 (default)
  --concurrency CSV   32,64,96,128 (default)
  --repeats N         repetitions in separate rN directories (default: 1)
  --output-root PATH  use a new directory for a full rerun
  --resume            skip successful points in this output directory
  SLO suffixes: -cut-adaserve / -cut-greedy / -cut-feedback / -cut-goodput
                (serial and TBO) require --workload adaserve; cut-feedback includes
                online calibration.
  SLO thresholds: each dataset's AR C=1 mean TPOT multiplied by 1.2.
  --dry-run           print the exact commands without starting GPU workers
Additional run_benchmark.py flags, including device/port settings, are forwarded.
Load: Poisson C/2, 4C requests, 1024 output tokens, 32 held-out warmup prompts.
TBO+CUT uses G/max(V,D); -online enables calibration only for that method.
HELP
      exit 0 ;;
    *) forward+=("$1"); shift ;;
  esac
done
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || { echo "--repeats must be positive" >&2; exit 2; }
[[ "$CONCURRENCY" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || { echo "invalid --concurrency" >&2; exit 2; }
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
unset SGLANG_PSD_ACCEPTANCE_TRACE
IFS=, read -r -a batches <<< "$CONCURRENCY"
IFS=, read -r -a requested_methods <<< "$METHODS"
for ((repeat=1; repeat<=REPEATS; repeat++)); do
  for index in "${!batches[@]}"; do
    C=${batches[$index]}
    ordered=("${requested_methods[@]}")
    if (((repeat + index) % 2 == 0)); then
      ordered=()
      for ((j=${#requested_methods[@]}-1; j>=0; j--)); do
        ordered+=("${requested_methods[$j]}")
      done
    fi
    methods=$(IFS=,; echo "${ordered[*]}")
  # Prepare each C separately so the held-out warmup tail is identical at every C.
  "${PYTHON_BIN:-.venv/bin/python}" - \
    --methods "$methods" \
    --target-model Qwen/Qwen3-8B \
    --dflash-model z-lab/Qwen3-8B-DFlash-b16 --dflash-draft-tokens 16 \
    --gpus 0,1 --draft-gpus 0 --draft-host liyi@12.12.12.16 \
    --draft-repo /raid0/liyi/sglang-tp2-remote-cut \
    --draft-python /raid0/liyi/sglang-tp2-remote-cut/python-worker \
    --target-address 12.12.12.17 \
    --target-iface ibp65s0f0 --target-hca mlx5_0 \
    --draft-iface ibs1 --draft-hca mlx5_2 \
    --http-port 31180 --transport-port 32780 --local-port 32880 \
    --datasets "$DATASETS" --concurrency "$C" \
    --max-tokens 1024 --prompt-max-tokens 2048 \
    --temperature 0 --top-p 1 --mem-fraction-static 0.7 \
    --warmup-requests 32 --warmup-max-tokens 2048 --warmup-concurrency 32 \
    --startup-timeout 1800 --case-timeout 3600 \
    --output-root "$OUT/r$repeat/compare" --no-plot "${forward[@]}" <<'PY'
import sys
sys.path.insert(0, "benchmark/spec_dec")
import run_benchmark
import sweep
sweep._shape = lambda c: (c, max(1, c // 2), 4 * c)
raise SystemExit(run_benchmark.main())
PY
  done
done
echo "Results: $OUT"
