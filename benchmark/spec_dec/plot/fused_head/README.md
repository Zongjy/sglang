# Fused Confidence-Extraction Head Microbenchmark (§5)

Self-contained kernel microbenchmark and SIGMOD plotting scripts for the
**Single-Pass Fused Confidence-Extraction Head** system optimization.

## Scripts

- `bench_fused_head.py`:
  - **Row-count scaling (`rows_scaling.csv`)**: Measures exact CUDA-event latency
    on Qwen3-8B (`H=4096, V=151936`) with identical chunking (`--chunk 256`)
    across:
    1. `Plain argmax` (No-Confidence lower bound, matching Standard DFlash / MineDraft)
    2. `PyTorch LM-Head + Conf` (`fp32` cast + `max` + `logsumexp`, D-Cut baseline)
    3. `Fused Triton (Ours)` (single-pass `bf16` reduction via `greedy_tokens_and_confidence`)
  - **Generality sweep (`generality.csv`)**: Sweeps vocabulary sizes
    (`32K`, `128K`, `152K`, `256K`), stochastic temperature confidence
    (`T=0.7` via `max_probability`), and DFlash2 (`Top-K + online_lse_triton`).
- `plot_fused_head.py`: Produces the 2-panel publication figure
  (`fig_fused_head_microbench.{pdf,png}`).

## Quick Usage

```bash
PY=/home/liyi/sglang/.venv/bin/python

# On NVIDIA A10 (GPU05-R, microbatch 128 x 15 = 1920 rows)
$PY bench_fused_head.py --max-rows 1920 --chunk 256 --out-dir data/a10
$PY plot_fused_head.py --data-dir data/a10 --out-dir figures --stem fig_fused_head_a10

# On NVIDIA RTX 4090 (GPU07-R, batch 256 x 15 = 3840 rows)
$PY bench_fused_head.py --max-rows 3840 --chunk 256 --out-dir data/4090
$PY plot_fused_head.py --data-dir data/4090 --out-dir figures --stem fig_fused_head_4090
```
