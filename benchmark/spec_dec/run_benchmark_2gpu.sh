#!/usr/bin/env bash
# Compatibility entry: native TP2, PSD target TP1 + draft TP1, Poisson C/2.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
METHODS=ar,dflash,dflash-cut,dspark,dspark-cut,dflash-tbo-cut,dspark-tbo-cut,pre_draft,pre_draft+cut
# Historical bare method names at the start remain accepted; --methods also works.
if (($#)) && [[ "$1" != -* ]]; then
  names=()
  while (($#)) && [[ "$1" != -* ]]; do names+=("$1"); shift; done
  METHODS=$(IFS=,; echo "${names[*]}")
fi
exec "${PYTHON_BIN:-.venv/bin/python}" benchmark/spec_dec/run_benchmark.py run \
  --methods "$METHODS" --datasets math500,sharegpt --concurrency 32,64,128 \
  --gpus 0,1 --psd-gpus 0 --draft-gpus 1 --request-rate-divisor 2 \
  --max-tokens 1024 --prompt-max-tokens 2048 "$@"
