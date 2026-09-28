#!/usr/bin/env bash
# All experiment groups on two GPUs. The sglang families spread their target
# over both GPUs (TP 2); the PSD families put a drafter on GPU 1 beside a TP 1
# target on GPU 0, so they need their own invocation. Both share one
# --output-root, which is why the second one's summary covers everything.
PY=/home/liyi/sglang/.venv/bin/python
BENCH=/home/liyi/sglang/benchmark/spec_dec
ROOT=$BENCH/results/Qwen3-8B_sweep_$(date -u +%Y%m%d_%H%M%S)
COMMON="--datasets sharegpt,math500 --concurrency 4,8,16,32,64,128"

echo "$ROOT"

# AR, standalone, eagle3, DFlash, DFlash+D-Cut
$PY $BENCH/run_benchmark.py $COMMON --output-root "$ROOT" \
  --methods ar,standalone,eagle3,dflash,dflash-cut_auto \
  --draft-request-ratios 1 \
  --gpus 0,1

# PSD-TBO, PSD-SBO
$PY $BENCH/run_benchmark.py $COMMON --output-root "$ROOT" \
  --methods psd_tbo,psd_tbo-cut_auto,psd_sbo \
  --gpus 0 --draft-gpus 1
