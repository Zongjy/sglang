#!/usr/bin/env bash
# Qwen3-8B + ZLab W16, TP2. Cut and PSD runs use separate result directories.
set -euo pipefail
cd "$(dirname "$0")/../.."

COST=
OUT=
STAGE=compare
CONCURRENCY=32,64,128
DATASETS=sharegpt,cnn,math500
REPEATS=1
TEMPERATURE=0
TOP_P=1
MEM_FRACTION=0.7
DATASET_DIR="$PWD/benchmark/spec_dec/dataset"
DRY_RUN=0
forward=()
while (($#)); do
  case "$1" in
    --cost-dir) COST="$2"; shift 2 ;;
    --output-root) OUT="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;
    --concurrency|--concurrencies) CONCURRENCY="$2"; shift 2 ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --temperature) TEMPERATURE="$2"; shift 2 ;;
    --top-p) TOP_P="$2"; shift 2 ;;
    --mem-fraction-static) MEM_FRACTION="$2"; shift 2 ;;
    --dataset-dir) DATASET_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; forward+=("$1"); shift ;;
    -h|--help)
      cat <<'HELP'
Usage: bash benchmark/spec_dec/run_cut_experiments.sh [options]
  --output-root DIR       Default: parent of cost directory
  --stage STAGE           compare (default), metrics, throughput, psd, or all
  --repeats N             Comparison repeats (default: 1), rotating method order
  --concurrency LIST      Default: 32,64,128
  --dataset-dir DIR       Default: /home/liyi/sglang/benchmark/spec_dec/dataset
  --cost-dir DIR          Cost profile root. Accepts one shared dflash.json
                          (default) or per-C dflash_c<C>.json tables.
                          compare profiles a new shared table if omitted.
Other benchmark options are forwarded, e.g. --dry-run, --datasets,
--temperature, --top-p, --warmup-requests, --warmup-max-tokens.
Temperature/top-p must match the cost profile.
Default: greedy, sharegpt/cnn/math500, QPS=C/2, 4*C requests, 1024 output tokens.
Compare: only CUT, CUT-online, TBO+CUT; greedy only. Summary: r<N>/compare/summary.csv.
Warmup: 32 requests x 2048 tokens, concurrency<=32, same sampling;
keeps online calibration, excludes warmup from throughput and cut metrics.
Override --warmup-requests 0 to disable. Warmup uses extra dataset entries.
Throughput: dflash, dflash-cut, dflash-cut+online (27 points).
Metrics: dflash-cut, dflash-cut+online (18 points); summarized in
$OUT/metrics/cut_metrics_report.
PSD: dflash-tbo-cut, dspark-tbo-cut, dflash+sbo-suffix (27 points); no cost
table is needed because each PSD worker calibrates its own cost profile.
HELP
      exit 0 ;;
    --methods*|--dflash-sps-table*|--cut-metrics*|--dflash-online-calibration*)
      echo "$1 is managed by this script; select --stage instead" >&2
      exit 2 ;;
    *) forward+=("$1"); shift ;;
  esac
done

case "$STAGE" in
  compare|all|throughput|metrics|psd) ;;
  *) echo "--stage must be compare, all, throughput, metrics, or psd" >&2; exit 2 ;;
esac
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || { echo "--repeats must be positive" >&2; exit 2; }
if [[ "$STAGE" != psd && "$STAGE" != compare ]]; then
  [[ -n "$COST" ]] || { echo "--cost-dir is required for $STAGE" >&2; exit 2; }
fi
OUT="${OUT:-${COST:+$(dirname "$COST")}}"
OUT="${OUT:-benchmark/spec_dec/results/cut_$(date +%Y%m%d_%H%M%S)}"
IFS=, read -ra batches <<< "$CONCURRENCY"
[[ ${#batches[@]} -gt 0 ]] || { echo "Empty concurrency list" >&2; exit 2; }

if [[ "$STAGE" == compare ]]; then
  [[ "$TEMPERATURE" == 0 || "$TEMPERATURE" == 0.0 ]] || { echo "PSD comparison requires greedy temperature 0" >&2; exit 2; }
  # Fail on missing datasets before spending GPU time on cost profiling.
  IFS=, read -ra datasets <<< "$DATASETS"
  for dataset in "${datasets[@]}"; do
    case "$dataset" in
      cnn) file=CNNDM.jsonl ;;
      sharegpt|math500|humaneval) file="$dataset.jsonl" ;;
      *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
    esac
    [[ -s "$DATASET_DIR/$file" ]] || { echo "Missing dataset: $DATASET_DIR/$file" >&2; exit 2; }
  done
  if [[ -z "$COST" ]]; then
    COST="$OUT/cost"
    profile_args=(--output-root "$COST" --temperature "$TEMPERATURE" --top-p "$TOP_P" --mem-fraction-static "$MEM_FRACTION")
    [[ "$DRY_RUN" == 0 ]] || profile_args+=(--dry-run)
    bash benchmark/spec_dec/profile_cut_cost.sh "${profile_args[@]}"
    if [[ "$DRY_RUN" == 1 ]]; then
      echo "Profile plan only; pass an existing --cost-dir for the benchmark dry-run."
      exit 0
    fi
  fi
fi

cost_table_for() {
  local C="$1"
  if [[ -s "$COST/dflash_c${C}.json" ]]; then
    printf '%s' "$COST/dflash_c${C}.json"
  elif [[ -s "$COST/dflash.json" ]]; then
    printf '%s' "$COST/dflash.json"
  else
    echo "Missing cost table: $COST/dflash.json or $COST/dflash_c${C}.json" >&2
    return 1
  fi
}
if [[ "$STAGE" != psd ]]; then
  for C in "${batches[@]}"; do
    cost_table_for "$C" >/dev/null
  done
fi

dataset_args=(--dataset-dir "$DATASET_DIR")

run_case() {
  local phase="$1" C="$2" methods="$3"
  shift 3
  local args=(
    --methods "$methods"
    --target-model Qwen/Qwen3-8B
    --dflash-model z-lab/Qwen3-8B-DFlash-b16 --dflash-draft-tokens 16
    --datasets "$DATASETS"
    --concurrency "$C" --temperature "$TEMPERATURE" --top-p "$TOP_P"
    --warmup-requests 32 --warmup-max-tokens 2048 --warmup-concurrency 32
    --max-tokens 1024 --prompt-max-tokens 2048 --mem-fraction-static "$MEM_FRACTION"
    --output-root "$OUT/$phase" --no-plot
  )
  if [[ "$phase" != psd && "$methods" != dflash-tbo-cut ]]; then
    args+=(--dflash-sps-table "$(cost_table_for "$C")")
  fi
  bash benchmark/spec_dec/run_benchmark_2gpu.sh \
    "${args[@]}" "${dataset_args[@]}" "${forward[@]}" "$@"
}

if [[ "$STAGE" == compare ]]; then
  base_out="$OUT"
  variants=(cut online tbo)
  for ((repeat=1; repeat<=REPEATS; repeat++)); do
    OUT="$base_out/r$repeat"
    for C in "${batches[@]}"; do
      for ((index=0; index<3; index++)); do
        case "${variants[$(( (index + repeat - 1) % 3 ))]}" in
          cut) run_case compare "$C" dflash-cut ;;
          online) run_case compare "$C" dflash-cut --dflash-online-calibration ;;
          tbo) run_case compare "$C" dflash-tbo-cut ;;
        esac
      done
    done
  done
fi

if [[ "$STAGE" == all || "$STAGE" == throughput ]]; then
  for C in "${batches[@]}"; do
    run_case throughput "$C" dflash,dflash-cut
    run_case throughput "$C" dflash-cut --dflash-online-calibration
  done
fi
if [[ "$STAGE" == all || "$STAGE" == metrics ]]; then
  for C in "${batches[@]}"; do
    run_case metrics "$C" dflash-cut --cut-metrics
    run_case metrics "$C" dflash-cut --cut-metrics --dflash-online-calibration
  done
  if [[ "$DRY_RUN" == 0 ]]; then
    .venv/bin/python benchmark/spec_dec/summarize_cut_metrics.py "$OUT/metrics"
  fi
fi
if [[ "$STAGE" == all || "$STAGE" == psd ]]; then
  for C in "${batches[@]}"; do
    run_case psd "$C" dflash-tbo-cut,dspark-tbo-cut,sbo_suffix
  done
fi
