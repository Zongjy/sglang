#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: launch_sglang_server.sh --model-path MODEL [options]

Options:
  --enable-spec-decode             Enable speculative decoding.
  --draft-model-path MODEL         Required with --enable-spec-decode.
  --speculative-algorithm ALGO     Default: EAGLE3.
  --speculative-num-steps N        Default: per-algorithm
                                   (EAGLE3=2, STANDALONE=3, DFLASH=1).
  --speculative-num-draft-tokens N Default: per-algorithm
                                   (EAGLE3=3, STANDALONE=4, DFLASH=16).
  --speculative-eagle-topk N       Default: 1.
  --host HOST                      Default: 127.0.0.1.
  --port PORT                      Default: 30000.
  --tensor-parallel-size N         Default: 2.
  --mem-fraction-static VALUE      Default: 0.70.
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# Make this checkout's Python package available when the repository has not
# been installed in editable mode.
export PYTHONPATH="$REPO_ROOT/python${PYTHONPATH:+:${PYTHONPATH}}"

SGLANG_BIN="${SGLANG_BIN:-$REPO_ROOT/.venv/bin/sglang}"
[[ -x "$SGLANG_BIN" ]] || SGLANG_BIN=sglang
MODEL_PATH="${MODEL_PATH:-}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-}"
ENABLE_SPEC_DECODE="${ENABLE_SPEC_DECODE:-false}"
SPECULATIVE_ALGORITHM="${SPECULATIVE_ALGORITHM:-EAGLE3}"
SPECULATIVE_NUM_STEPS="${SPECULATIVE_NUM_STEPS:-}"
SPECULATIVE_NUM_DRAFT_TOKENS="${SPECULATIVE_NUM_DRAFT_TOKENS:-}"
SPECULATIVE_EAGLE_TOPK="${SPECULATIVE_EAGLE_TOPK:-1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.70}"

while (($#)); do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --draft-model-path) DRAFT_MODEL_PATH="$2"; shift 2 ;;
    --enable-spec-decode) ENABLE_SPEC_DECODE=true; shift ;;
    --speculative-algorithm) SPECULATIVE_ALGORITHM="$2"; shift 2 ;;
    --speculative-num-steps) SPECULATIVE_NUM_STEPS="$2"; shift 2 ;;
    --speculative-num-draft-tokens) SPECULATIVE_NUM_DRAFT_TOKENS="$2"; shift 2 ;;
    --speculative-eagle-topk) SPECULATIVE_EAGLE_TOPK="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --tensor-parallel-size) TENSOR_PARALLEL_SIZE="$2"; shift 2 ;;
    --mem-fraction-static) MEM_FRACTION_STATIC="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$MODEL_PATH" ]]; then
  echo "--model-path (or MODEL_PATH) is required" >&2
  usage >&2
  exit 2
fi
if [[ "$ENABLE_SPEC_DECODE" == true && -z "$DRAFT_MODEL_PATH" ]]; then
  echo "--draft-model-path (or DRAFT_MODEL_PATH) is required when spec decode is enabled" >&2
  exit 2
fi

algo_upper=$(printf '%s' "$SPECULATIVE_ALGORITHM" | tr '[:lower:]' '[:upper:]')
if [[ -z "$SPECULATIVE_NUM_DRAFT_TOKENS" ]]; then
  case "$algo_upper" in
    DFLASH) SPECULATIVE_NUM_DRAFT_TOKENS=16 ;;
    EAGLE3) SPECULATIVE_NUM_DRAFT_TOKENS=3 ;;
    STANDALONE) SPECULATIVE_NUM_DRAFT_TOKENS=4 ;;
    *) SPECULATIVE_NUM_DRAFT_TOKENS=8 ;;
  esac
fi
if [[ -z "$SPECULATIVE_NUM_STEPS" ]]; then
  if [[ "$algo_upper" == DFLASH ]]; then
    SPECULATIVE_NUM_STEPS=1
  else
    SPECULATIVE_NUM_STEPS=$((SPECULATIVE_NUM_DRAFT_TOKENS - 1))
  fi
fi

cmd=("$SGLANG_BIN" serve
  --model-path "$MODEL_PATH"
  --host "$HOST"
  --port "$PORT"
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
  --mem-fraction-static "$MEM_FRACTION_STATIC")
if [[ "$ENABLE_SPEC_DECODE" == true ]]; then
  cmd+=(--speculative-algorithm "$SPECULATIVE_ALGORITHM"
    --speculative-draft-model-path "$DRAFT_MODEL_PATH"
    --speculative-num-steps "$SPECULATIVE_NUM_STEPS"
    --speculative-num-draft-tokens "$SPECULATIVE_NUM_DRAFT_TOKENS"
    --speculative-eagle-topk "$SPECULATIVE_EAGLE_TOPK")
  if [[ "$algo_upper" == DFLASH ]]; then
    cmd+=(--speculative-dflash-block-size "$SPECULATIVE_NUM_DRAFT_TOKENS")
  fi
fi

if [[ "$ENABLE_SPEC_DECODE" == true ]]; then
  echo "Starting SGLang (spec-decode) on ${HOST}:${PORT}"
else
  echo "Starting SGLang (autoregressive) on ${HOST}:${PORT}"
fi
exec "${cmd[@]}"
