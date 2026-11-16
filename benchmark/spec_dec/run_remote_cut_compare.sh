#!/usr/bin/env bash
# Legacy remote layout and defaults; all scheduling lives in the Python entry.
# Legacy dflash[-cut] names still mean remote serial here; new 'run' uses native.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
unset SGLANG_PSD_ACCEPTANCE_TRACE
exec "${PYTHON_BIN:-.venv/bin/python}" benchmark/spec_dec/run_benchmark.py run \
  --legacy-remote-methods --repeat-subdir compare \
  --methods dflash-cut,dflash-cut-online,dflash-tbo-cut,dflash-tbo-cut-online,dflash,ar \
  --target-model Qwen/Qwen3-8B \
  --dflash-model z-lab/Qwen3-8B-DFlash-b16 --dflash-draft-tokens 16 \
  --gpus 0,1 --draft-gpus 0 --draft-host liyi@12.12.12.16 \
  --draft-repo /raid0/liyi/sglang-tp2-remote-cut \
  --draft-python /raid0/liyi/sglang-tp2-remote-cut/python-worker \
  --target-address 12.12.12.17 --target-iface ibp65s0f0 --target-hca mlx5_0 \
  --draft-iface ibs1 --draft-hca mlx5_2 \
  --http-port 31180 --transport-port 32780 --local-port 32880 \
  --datasets sharegpt,math500 --concurrency 32,64,96,128 --request-rate-divisor 2 \
  --max-tokens 1024 --prompt-max-tokens 2048 \
  --temperature 0 --top-p 1 --mem-fraction-static 0.7 \
  --warmup-requests 32 --warmup-max-tokens 2048 --warmup-concurrency 32 \
  --startup-timeout 1800 --case-timeout 3600 --no-plot "$@"
