#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$ROOT_DIR/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}
SGLANG_BIN=${SGLANG_BIN:-$REPO_ROOT/.venv/bin/sglang}
TARGET_MODEL=${TARGET_MODEL:-Qwen/Qwen3-8B}
TP_SIZE=${TP_SIZE:-2}
GPUS=${GPUS:-0,1}
PORT=${PORT:-31000}
DATASET=${DATASET:-$ROOT_DIR/dataset/sharegpt.jsonl}
OUTPUT_ROOT=${OUTPUT_ROOT:-$ROOT_DIR/results/sweep_Qwen_Qwen3-8B_$(date -u +%Y%m%d_%H%M%S)}
MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC:-0.7}
MAX_TOKENS=${MAX_TOKENS:-1024}
PROMPT_MAX_TOKENS=${PROMPT_MAX_TOKENS:-2048}
# Per-method verify window (incl. anchor). --draft-tokens overrides all three.
STANDALONE_DRAFT_TOKENS=${STANDALONE_DRAFT_TOKENS:-4}
EAGLE3_DRAFT_TOKENS=${EAGLE3_DRAFT_TOKENS:-4}
DFLASH_DRAFT_TOKENS=${DFLASH_DRAFT_TOKENS:-16}
DFLASH_DRAFT_MODEL=${DFLASH_DRAFT_MODEL:-z-lab/Qwen3-8B-DFlash-b16}
DRAFT_TOKENS_OVERRIDE=
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-600}
REQUEST_TIMEOUT_S=${REQUEST_TIMEOUT_S:-1800}
COOLDOWN_S=${COOLDOWN_S:-10}
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
CONCURRENCIES=(4 8 16 32 64 128)
DRAFTS=(standalone eagle3 dflash)
DCUT_RATIOS=(1.0 0.75 0.5 0.25)
DCUT_SPS_TABLE=${DCUT_SPS_TABLE:-}
DCUT_CONFIDENCE_HEAD=${DCUT_CONFIDENCE_HEAD:-}
DRY_RUN=0
FAILED_RUNS=()
SERVER_PID=

usage() {
  cat <<'EOF'
Usage: run_benchmark.sh [options]
  --target-model MODEL       Target model (default Qwen/Qwen3-8B)
  --tp-size N                Tensor parallel size (default 2)
  --gpus LIST                CUDA_VISIBLE_DEVICES (default 0,1)
  --dataset PATH             Converted ShareGPT JSONL
  --output-root PATH         Result directory (default: results/sweep_Qwen_Qwen3-8B_<ts>)
  --port N                   Server port (default 31000)
  --mem-fraction-static F    Static memory fraction (default 0.7)
  --prompt-max-tokens N      Input truncation (default 2048)
  --max-tokens N             Fixed output length, ignore_eos=true (default 1024)
  --draft-tokens N           Override verify window for all drafts
                             (default: standalone=4, eagle3=4, dflash=16)
  --draft-model MODEL        DFlash checkpoint (default z-lab/Qwen3-8B-DFlash-b16)
  --drafts LIST              Comma-separated subset of
                             ar,standalone,eagle3,dflash,dcut,selector
                             (default: standalone,eagle3,dflash; ar = no spec decode)
  --ratios LIST              D-Cut fixed ratios; only used if dcut is in --drafts
                             (default 1.0,0.75,0.5,0.25)
  --sps-table PATH           Profiled cost table; required for selector
  --confidence-head PATH     Optional DFlash-trained DSpark head (.safetensors)
  --dry-run                  Print launch commands without starting servers
  --concurrency LIST         Comma-separated values (default 4,8,16,32,64,128)
EOF
}
while (($#)); do
  case "$1" in
    --target-model|--model) TARGET_MODEL="$2"; shift 2;;
    --tp-size) TP_SIZE="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    --dataset) DATASET="$2"; shift 2;;
    --output-root) OUTPUT_ROOT="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --mem-fraction-static) MEM_FRACTION_STATIC="$2"; shift 2;;
    --prompt-max-tokens) PROMPT_MAX_TOKENS="$2"; shift 2;;
    --max-tokens) MAX_TOKENS="$2"; shift 2;;
    --draft-tokens) DRAFT_TOKENS_OVERRIDE="$2"; shift 2;;
    --draft-model) DFLASH_DRAFT_MODEL="$2"; shift 2;;
    --drafts) IFS=',' read -r -a DRAFTS <<<"$2"; shift 2;;
    --ratios) IFS=',' read -r -a DCUT_RATIOS <<<"$2"; shift 2;;
    --sps-table) DCUT_SPS_TABLE="$2"; shift 2;;
    --confidence-head) DCUT_CONFIDENCE_HEAD="$2"; shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    --concurrency) IFS=',' read -r -a CONCURRENCIES <<<"$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2;;
  esac
done
((DRY_RUN)) || [[ -f "$DATASET" ]] || { echo "dataset missing: $DATASET" >&2; echo "Run $PYTHON_BIN $ROOT_DIR/convert_sharegpt.py /path/to/sharegpt.json" >&2; exit 1; }
((TP_SIZE > 0 && MAX_TOKENS > 0 && PROMPT_MAX_TOKENS > 0)) || { echo "numeric settings must be positive" >&2; exit 2; }
if [[ -n "$DRAFT_TOKENS_OVERRIDE" ]]; then
  ((DRAFT_TOKENS_OVERRIDE > 0)) || { echo "--draft-tokens must be positive" >&2; exit 2; }
  STANDALONE_DRAFT_TOKENS=$DRAFT_TOKENS_OVERRIDE
  EAGLE3_DRAFT_TOKENS=$DRAFT_TOKENS_OVERRIDE
  DFLASH_DRAFT_TOKENS=$DRAFT_TOKENS_OVERRIDE
fi
((STANDALONE_DRAFT_TOKENS > 0 && EAGLE3_DRAFT_TOKENS > 0 && DFLASH_DRAFT_TOKENS > 0)) || { echo "draft-token settings must be positive" >&2; exit 2; }
((${#DRAFTS[@]} > 0)) || { echo "--drafts must be non-empty" >&2; exit 2; }
NEED_DCUT=0
for draft in "${DRAFTS[@]}"; do
  case "$draft" in
    ar|standalone|eagle3|dflash) ;;
    dcut) NEED_DCUT=1;;
    selector) [[ -f "$DCUT_SPS_TABLE" ]] || { echo "selector requires --sps-table PATH" >&2; exit 2; };;
    *) echo "unknown draft: $draft (want ar,standalone,eagle3,dflash,dcut,selector)" >&2; usage >&2; exit 2;;
  esac
done
for c in "${CONCURRENCIES[@]}"; do
  [[ "$c" =~ ^[0-9]+$ ]] && ((c > 0)) || { echo "invalid concurrency: $c" >&2; exit 2; }
done
if ((NEED_DCUT)); then
  "$PYTHON_BIN" - "${DCUT_RATIOS[@]}" <<'CHECK_RATIOS'
import math, sys
if len(sys.argv) < 2 or any(not math.isfinite(float(x)) or not 0 < float(x) <= 1 for x in sys.argv[1:]):
    raise SystemExit("ratios must be finite and in (0, 1]")
CHECK_RATIOS
fi
[[ -z "$DCUT_CONFIDENCE_HEAD" || -f "$DCUT_CONFIDENCE_HEAD" ]] || { echo "confidence head missing: $DCUT_CONFIDENCE_HEAD" >&2; exit 2; }
BASE_URL="http://127.0.0.1:$PORT"
if ((!DRY_RUN)); then mkdir -p "$OUTPUT_ROOT"; fi

cleanup() {
  local pid=${SERVER_PID:-}; SERVER_PID=; [[ -n "$pid" ]] || return 0
  if kill -0 -- "-$pid" 2>/dev/null; then kill -INT -- "-$pid" 2>/dev/null || true; for _ in {1..30}; do kill -0 -- "-$pid" 2>/dev/null || break; sleep 1; done; kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  elif kill -0 -- "$pid" 2>/dev/null; then kill -TERM -- "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
}
on_signal() { local status=$1; trap - INT TERM; exit "$status"; }
trap cleanup EXIT; trap 'on_signal 130' INT; trap 'on_signal 143' TERM
wait_ready() {
  local log=$1 deadline=$((SECONDS + STARTUP_TIMEOUT))
  until curl -fsS --max-time 2 "$BASE_URL/model_info" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then tail -n 120 "$log" >&2 || true; return 1; fi
    ((SECONDS < deadline)) || { tail -n 120 "$log" >&2 || true; return 1; }; sleep 1
  done
}
fail() { local dir=$1 phase=$2 code=$3; FAILED_RUNS+=("$dir: $phase (exit $code)"); printf '%s\n' "$phase (exit $code)" >"$dir/FAILED"; }
draft_k() {
  case "$1" in
    ar) echo 0;;
    standalone) echo "$STANDALONE_DRAFT_TOKENS";;
    eagle3) echo "$EAGLE3_DRAFT_TOKENS";;
    dflash|dcut|selector) echo "$DFLASH_DRAFT_TOKENS";;
    *) return 2;;
  esac
}
draft_args() {
  local method=$1 ratio=$2 k
  case "$method" in
    ar) return 0;;
    standalone|eagle3|dflash|dcut|selector) k=$(draft_k "$method");;
    *) return 2;;
  esac
  case "$method" in
    standalone) printf '%s\n' --speculative-algorithm STANDALONE --speculative-draft-model-path Qwen/Qwen3-0.6B --speculative-num-steps "$((k-1))" --speculative-num-draft-tokens "$k" --speculative-eagle-topk 1;;
    eagle3) printf '%s\n' --speculative-algorithm EAGLE3 --speculative-draft-model-path AngelSlim/Qwen3-8B_eagle3 --speculative-num-steps "$((k-1))" --speculative-num-draft-tokens "$k" --speculative-eagle-topk 1;;
    dflash) printf '%s\n' --speculative-algorithm DFLASH --speculative-draft-model-path "$DFLASH_DRAFT_MODEL" --speculative-dflash-block-size "$k";;
    dcut)
      printf '%s\n' --speculative-algorithm DFLASH --speculative-draft-model-path "$DFLASH_DRAFT_MODEL" --speculative-dflash-block-size "$k"
      printf '%s\n' --speculative-dflash-dcut-mode fixed_ratio --speculative-dflash-dcut-ratio "$ratio"
      ;;
    selector)
      printf '%s\n' --speculative-algorithm DFLASH --speculative-draft-model-path "$DFLASH_DRAFT_MODEL" --speculative-dflash-block-size "$k"
      printf '%s\n' --speculative-dflash-dcut-mode selector --speculative-dflash-dcut-sps-table-path "$DCUT_SPS_TABLE"
      ;;
  esac
  if [[ "$method" == dcut || "$method" == selector ]]; then
    if [[ -n "$DCUT_CONFIDENCE_HEAD" ]]; then printf '%s\n' --speculative-dflash-dcut-confidence-head "$DCUT_CONFIDENCE_HEAD"; fi
  fi
}
run_case() {
  local method=$1 c=$2 ratio=${3:-1.0}
  local draft=$method ragged_mode=static
  if [[ "$method" == dcut ]]; then draft="dflash_dcut_r${ratio}"; ragged_mode=compact; fi
  if [[ "$method" == selector ]]; then draft=dflash_dcut_selector; ragged_mode=compact; fi
  local qps=$((c / 2 > 0 ? c / 2 : 1))
  local n=$((c * 4))
  local tag="c${c}_qps${qps}_n${n}"
  local dir="$OUTPUT_ROOT/$draft/$tag"
  local status=0
  local actual_max_running
  local -a server_args spec_args=()
  local k_msg
  if ((!DRY_RUN)); then mkdir -p "$dir"; fi
  # Stale-server guard (from SPECTRE run_bench.sh): if anything already answers
  # on the port, the new server would fail at startup while wait_for_ready
  # passes against the stale one — silently benchmarking the wrong engine.
  ((!DRY_RUN)) && curl -fsS --max-time 2 "$BASE_URL/model_info" >/dev/null 2>&1 && { fail "$dir" precheck 1; return; }
  mapfile -t spec_args < <(draft_args "$method" "$ratio")
  server_args=(
    serve
    --model-path "$TARGET_MODEL"
    --tensor-parallel-size "$TP_SIZE"
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --max-running-requests "$c"
    --disable-prefill-cuda-graph
    --cuda-graph-max-bs-decode "$c"
    --disable-radix-cache
    --skip-server-warmup
    --random-seed 1
    --trust-remote-code
    --host 127.0.0.1
    --port "$PORT"
  )
  ((${#spec_args[@]})) && server_args+=("${spec_args[@]}")
  if [[ "$method" == ar ]]; then k_msg="spec=off"; else k_msg="k=$(draft_k "$method")"; fi
  echo "[$draft][$tag] starting: $k_msg tp=$TP_SIZE cuda_graph_max_bs_decode=$c max_running=$c mem_fraction=$MEM_FRACTION_STATIC"
  if ((DRY_RUN)); then
    printf 'CUDA_VISIBLE_DEVICES=%q SGLANG_RAGGED_VERIFY_MODE=%q %q ' "$GPUS" "$ragged_mode" "$SGLANG_BIN"
    printf '%q ' "${server_args[@]}"; printf '\n'
    return
  fi
  { printf 'CUDA_VISIBLE_DEVICES=%q SGLANG_RAGGED_VERIFY_MODE=%q %q ' "$GPUS" "$ragged_mode" "$SGLANG_BIN"; printf '%q ' "${server_args[@]}"; printf '\n'; } >"$dir/command.sh"
  CUDA_VISIBLE_DEVICES="$GPUS" \
    SGLANG_RAGGED_VERIFY_MODE="$ragged_mode" \
    PYTHONPATH="$REPO_ROOT/python${PYTHONPATH:+:$PYTHONPATH}" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
    SGLANG_FORCE_SHUTDOWN=1 \
    setsid "$SGLANG_BIN" "${server_args[@]}" >"$dir/server.log" 2>&1 &
  SERVER_PID=$!
  if ! wait_ready "$dir/server.log"; then status=$?; cleanup; fail "$dir" startup "$status"; return; fi
  # Identity check: make sure the answering server is the one we launched.
  actual_max_running=$(curl -fsS --max-time 5 "$BASE_URL/get_server_info" 2>/dev/null | "$PYTHON_BIN" -c "import json,sys; print(json.load(sys.stdin).get('max_running_requests') or '')" 2>/dev/null || true)
  if [[ -z "$actual_max_running" || "$actual_max_running" != "$c" ]]; then
    echo "[$draft][$tag] server identity mismatch: expected max_running=$c, got '${actual_max_running:-unknown}'" >&2
    cleanup; fail "$dir" identity 1; return
  fi
  HF_HUB_OFFLINE="$HF_HUB_OFFLINE" TRANSFORMERS_OFFLINE="$HF_HUB_OFFLINE" \
  "$PYTHON_BIN" "$ROOT_DIR/benchmark_client.py" --url "$BASE_URL" --label "$draft" --dataset "$DATASET" --tokenizer "$TARGET_MODEL" --load-points "$c:$qps:$n" --max-tokens "$MAX_TOKENS" --prompt-max-tokens "$PROMPT_MAX_TOKENS" --temperature 0 --seed 1 --request-timeout-s "$REQUEST_TIMEOUT_S" --cooldown-s "$COOLDOWN_S" --output-dir "$dir" || status=$?
  cleanup; ((status == 0)) || fail "$dir" benchmark "$status"
}
for draft in "${DRAFTS[@]}"; do
  if [[ "$draft" == dcut ]]; then ratios=("${DCUT_RATIOS[@]}"); else ratios=(1.0); fi
  for ratio in "${ratios[@]}"; do
    for c in "${CONCURRENCIES[@]}"; do run_case "$draft" "$c" "$ratio"; done
  done
done
((DRY_RUN)) && exit 0
"$PYTHON_BIN" "$ROOT_DIR/summarize_spectre.py" "$OUTPUT_ROOT"
"$PYTHON_BIN" "$ROOT_DIR/plot_performance.py" "$OUTPUT_ROOT/summary.csv"
if ((${#FAILED_RUNS[@]})); then printf 'Benchmark sweep completed with %d failure(s):\n' "${#FAILED_RUNS[@]}" >&2; printf '  - %s\n' "${FAILED_RUNS[@]}" >&2; exit 1; fi
echo "All benchmark points complete: $OUTPUT_ROOT"
