# Adaptive Pruning Microbenchmarks & Paper Plotting

This directory contains self-contained microbenchmark runners, CSV exporters, and
SIGMOD-ready matplotlib plotting scripts for the **Adaptive Pruning (Two-Stage
V2-Online Draft-Cut)** section.

## Directory Layout

- `mb1_draft_breakdown.py`: Measures `LM-Head + Confidence` latency (`fused` vs
  `torch`) across row counts (`16..3840`) to produce the GPU Wave plateau curve
  (MB-2) and decomposes end-to-end DFlash draft latency into `Backbone` vs
  `LM-Head + Conf` (MB-1).
- `mb3_run_serial_ablation.sh`: Reproducible single-variable serial ablation
  runner covering 7 groups (`01_dcut` through `07_v2_boundary`) on `gsm8k` and
  `sharegpt` (`C=64, 128, 256`), recording `META.txt` with exact `git HEAD`.
- `mb4_online_search_overhead.py`: Microbenchmarks `select_online_rk_exact`
  (vectorized vs naive loop vs brute-force reference) across `B=16..256`.
- `export_ablation_csv.py`: Parses `summary.csv`, `verify_cut_metrics.json`, and
  PSD `engine_diagnostics.json` into standardized master CSVs under `data/`.
- Shared plotting style lives in `../common/plot_style.py`.
- `plot_mb1_breakdown.py`: Generates Fig. A (Backbone vs LM-Head breakdown +
  GPU Wave plateau curve).
- `plot_mb3_ablation.py`: Generates Fig. C (Throughput/MAT ablation evolution,
  15-token draft fate breakdown, and sensitivity comparison).
- `plot_mb4_psd_and_overhead.py`: Generates Fig. D (Online search overhead +
  Cross-Batch PSD comparison).

## Quick Usage (on `GPU07-R`)

```bash
cd /home/liyi/sglang/benchmark/spec_dec/plot/adaptive_pruning
PY=/home/liyi/sglang/.venv/bin/python

# 1. Run MB-1 & MB-2 on GPU07-R (4090) or GPU05-R (A10)
$PY mb1_draft_breakdown.py \
  --cost-profile ../../results/qwen3-8b_a10_tcp/cost/dflash+tbo+verify-cut_c256_fused256.json \
  --out-dir data/mb1_4090

# (To get exact A10 breakdown matching the A10 cost profile, run on GPU05-R!)
# ssh GPU05-R "cd /home/liyi/sglang/benchmark/spec_dec/plot/adaptive_pruning && /home/liyi/sglang/.venv/bin/python mb1_draft_breakdown.py --max-rows 1920 --cost-profile ... --out-dir data/mb1_a10"

# 2. Run MB-4 online search latency microbenchmark
$PY mb4_online_search_overhead.py --out-csv data/mb4_search_overhead.csv

# 3. Export standardized CSVs from existing (or freshly re-run) MB-3 & PSD runs
$PY export_ablation_csv.py \
  --serial-root ../../results/qwen3-8b_ablation_serial \
  --old-psd-root ../../results/qwen3-8b_a10_tcp \
  --new-psd-root ../../results/qwen3-8b_ablation_serial/PSD_a10_v2_fast_gpu05 \
  --v3-psd-root ../../results/qwen3-8b_ablation_serial/PSD_a10_v3_control_gpu05 \
  --out-dir data

# 4. Generate all PDF + PNG figures into figures/
$PY plot_mb1_breakdown.py --data-dir data/mb1_a10 --out-dir figures
$PY plot_mb3_ablation.py --csv data/mb3_serial_master.csv --out-dir figures
$PY plot_mb4_psd_and_overhead.py \
  --overhead-csv data/mb4_search_overhead.csv \
  --psd-csv data/mb4_psd_master.csv \
  --out-dir figures

# 5. Full clean re-run of MB-3 (7 single-variable groups on committed HEAD)
bash mb3_run_serial_ablation.sh
```
