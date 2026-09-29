# SGLang speculative decoding benchmark

SPECTRE-style online benchmark for speculative decoding. Every config (draft
method) and load point (concurrency) starts a fresh engine — a `sglang serve`,
or the two PSD workers — drives ShareGPT traffic with open-loop Poisson
arrivals behind a client-side concurrency cap, and reports throughput,
TTFT/TPOT percentiles, and speculative accept length per point.

## Files

- [`run_benchmark.py`](run_benchmark.py) — the sweep driver: walks every
  (dataset, method, concurrency) point, records failed points, and collects
  `summary.csv` plus the plots at the end. `--methods` accepts
  `ar,standalone,eagle3,dflash,dflash-cut_fixed,dflash-cut_auto,psd_tbo,psd_tbo-cut_fixed,psd_tbo-cut_auto,psd_sbo`;
  the `-cut_fixed` families expand over `--ratios`.
- [`sweep.py`](sweep.py) — what to measure: dataset preparation, the method
  table, and the point directory layout.
- [`launch.py`](launch.py) — how one point's engines are started, watched and
  stopped, on one host or two. `--dry-run` prints the exact plan it would run.
- [`benchmark_client.py`](benchmark_client.py) — the online load generator.
- [`convert_sharegpt.py`](convert_sharegpt.py) — converts a raw ShareGPT JSON
  export into `dataset/sharegpt.jsonl` (every human turn with >= 32 chars
  becomes `{"question_id": "<id>_<human-turn ordinal>", "category":
  "conversation", "turns": [text]}`, the same schema as `math500.jsonl`
  etc.).
- [`plot_performance.py`](plot_performance.py) — plots throughput, TPOT p99,
  and TTFT p50 vs concurrency, plus the throughput/GPU frontier vs per-request
  TPS, from `summary.csv`.
- [`profile_breakdown.py`](profile_breakdown.py) — offline draft-vs-verify
  phase breakdown: per (draft method, batch size) it restarts the server,
  fills the engine with exactly `bsz` long decode requests (one per dataset
  prompt, from `dataset/GSM8K.jsonl` by default), and reads CUDA-event phase
  timing from `/server_info` (`--phase-source events`, default); with
  `--phase-source trace` it instead captures N decode iterations with the
  stage torch profiler (`/start_profile`) and attributes every GPU kernel in
  the TP-0 trace to the draft or target phase using the engine's existing
  `draft`/`draft_extend` record_function spans and `step[TARGET_VERIFY ...]`
  step spans (DFLASH emits no stage spans, so its two TARGET_VERIFY spans per
  iteration are classified by draft->verify order). Writes
  `results/breakdown/breakdown.csv`.
- [`plot_breakdown.py`](plot_breakdown.py) — plots the stacked
  absolute/relative breakdown figure from `breakdown.csv`.

## Results layout

Every experiment and profiler writes under `results/` (gitignored). Scripts
stay in this directory; the experiment kind is the directory prefix:

| prefix | producer | contents |
| --- | --- | --- |
| `<model>_<ts>/` | `run_benchmark.py` | online sweep (SPECTRE methods and/or D-Cut) |
| `breakdown/` | `profile_breakdown.py` | draft/verify phase CSV + traces |
| `lambda_eta/` | `measure_lambda_eta.py` | λ / η / β CSV + per-point logs |
| `dcut_cost_tp{N}_ctx{L}.json` | `profile_dcut_cost.py` | auto cost table |
| `dcut_cost_tp{N}_ctx{L}.profile/` | `profile_dcut_cost.py` | raw measurements, server logs |

Override with `--output-root` / `--output` if needed.

## Decode-phase breakdown profiling

For a mechanism-level draft/verify latency split (draft contribution vs
target verification at a fixed batch size), run the offline profiler — this
is separate from the online sweep on purpose:

```bash
.venv/bin/python benchmark/spec_dec/profile_breakdown.py \
  --drafts standalone,eagle3,dflash --bsz 16,32,64,128,256
.venv/bin/python benchmark/spec_dec/plot_breakdown.py \
  benchmark/spec_dec/results/breakdown/breakdown.csv
```

The spec config is fixed per draft method (TP 2; standalone k=4,
eagle3 k=4 / num_steps=3, dflash k=16, decode CUDA graph on / prefill graph
off) plus `--disable-overlap-schedule`, which is required for clean phase
attribution. Standalone and eagle3 are matched at k=4 on purpose — MAT grows
with k, so a k=4 standalone against a k=3 eagle3 is not a method comparison.
`run_benchmark.py` matches this at eagle3 k=4 (`--eagle3-draft-tokens`), so the
online sweep and this profiler compare the same window.

The fill is one dataset prompt per slot (reachable via `--dataset-path`,
default `dataset/GSM8K.jsonl`), truncated to `--prompt-max-chars 768`
(~270 tokens for every GSM8K row) with `--decode-tokens 384`, and prefilled
in one wave via `--chunked-prefill-size 65536` (also passed as
`--max-prefill-tokens`). Each point then captures `--steps` decode iterations
after the batch reaches full admission. Phase time is the GPU envelope of the
phase's kernels, averaged over iterations; `--busy` on the plotter switches to
kernel busy-sums.

## λ / η Stage-1 measurement

Isolated `T_draft` / `T_verify` vs batch size under two resource modes, both
on one GPU and differing only in how the SMs are handed out: `full` (all SMs,
the reference every ratio is divided by) and `greenctx` (an N-SM green
context). OOM points are skipped. Verify windows: standalone k=4, eagle3 k=4
(`num_steps=3`), dflash k=16. Pass `--draft-tokens N` to override all three.

```bash
.venv/bin/python benchmark/spec_dec/measure_lambda_eta.py \
  --drafts standalone,eagle3,dflash \
  --bsz 4,8,16,32,64,128 \
  --modes full,greenctx \
  --greenctx-sms 64,96,120
.venv/bin/python benchmark/spec_dec/plot_lambda_eta.py \
  benchmark/spec_dec/results/lambda_eta/lambda_eta.csv
```

`--disable-overlap-schedule` is required (the harness passes it). Greenctx
mode sets `SGLANG_SPEC_GREENCTX_SMS` so CUDA-graph capture and replay share
one restricted-SM stream.

λ, η, and β are ratios of `T_verify`/`T_draft`, so every point must be
measured at the batch size it claims. Four things get in the way, and all four
are now handled — three of them silently produced the sub-1 values in
`results/lambda_eta`:

1. **The client's connection pool.** `httpx.AsyncClient` defaults to
   `max_connections=100`, so at bsz=128 the last 28 requests never leave the
   client until the first 100 have decoded to completion: the server admits
   100, then 28. The offline client now sets the limit from `bsz`. (The online
   `benchmark_client.py` was never affected — it opens one client per
   concurrency slot, each capped at one connection.)
2. **The prefill budget.** A `--chunked-prefill-size` smaller than
   `bsz x prompt_tokens` splits the fill the same way.
3. **The KV pool.** Each draft carries a *second* KV pool sized to the same
   token count, and the cost per token differs by 1.8x between drafts
   (standalone's Qwen3-0.6B draft is 28 full-attention layers at 0.107 MB per
   token on top of the target's 0.137; the DFlash drafter's block KV is
   0.019). One `--mem-fraction-static` cannot serve all three: too low and the
   pool cannot hold the fill, too high and there is nothing left for CUDA graph
   capture or DFLASH's sampling prewarm, which allocates `bs x block_size x
   vocab` logits plus the same again for the verify probability matrix. The
   default is therefore per draft (`profile_breakdown.DRAFT_MEM_FRACTION`:
   standalone/eagle3 0.86, dflash 0.78).
4. **The arrival ramp.** Requests are posted together but arrive over HTTP one
   at a time, so the first decode iterations run at a partial batch, and
   averaging those into `T_verify` is exactly what pushes λ and η below 1. The
   client polls `/server_info` until the server has decoded at `bsz` for a
   whole decode-log interval and only then opens the phase window.

The last two guards make the residual visible rather than fixing it away:

- the server is launched with `SGLANG_RECORD_STEP_TIME=1`; `bsz_eff` is the
  batch size the window spent the most decode intervals at, and
  `window_bs` is the full histogram (`"128:2 112:1"`). `bsz_eff < bsz` writes
  the row with status `partial` and the plotter drops it; a `window_bs` with a
  minority at a smaller size is kept (a request finishing early costs a few
  percent of the mean) but listed on stdout.
- λ and η_intra are ≥ 1 by construction, so a plotted point below 1 is
  non-physical (DVFS drift, or a window that mixed batch sizes). The plotter
  marks those with a red × and lists them on stdout.

Measurement requests go through `/v1/chat/completions` with
`chat_template_kwargs.enable_thinking=false`. Qwen3 thinking is on by
default; EAGLE3 / DFlash drafts were trained with it off.


## Prepare the dataset

The benchmark uses the converted conversation JSONL, already checked in at
`dataset/sharegpt.jsonl`. To regenerate it from a raw ShareGPT export (e.g.
`ShareGPT_V3_unfiltered_cleaned_split.json` from
`lm-sys/ShareGPT_V3_unfiltered_cleaned_split`):

```bash
.venv/bin/python benchmark/spec_dec/convert_sharegpt.py \
  /path/to/sharegpt.json
# or with an explicit output path
.venv/bin/python benchmark/spec_dec/convert_sharegpt.py \
  /path/to/sharegpt.json --output-path benchmark/spec_dec/dataset/sharegpt.jsonl
```

## Run the sweep

```bash
# sglang families: target TP 2 across GPUs 0,1
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods ar,standalone,eagle3,dflash,dflash-cut_fixed,dflash-cut_auto

# PSD families: target on GPU 0, drafter on GPU 1, into the same root
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods psd_tbo,psd_tbo-cut_auto,psd_sbo --gpus 0 --draft-gpus 1
```

[`run_benchmark_2gpu.sh`](run_benchmark_2gpu.sh) is those two invocations with
the split already made, written out in full so the flags can be edited in place.

One invocation covers one GPU layout, because the engines want different ones.
The `sglang` server spreads its target over `--gpus`, so `--gpus 0,1` is TP 2;
the PSD engines put a drafter on `--draft-gpus` beside a target of
`len(--gpus)` ranks, so the two sets must be disjoint. A full comparison is
therefore two invocations sharing `--output-root` — the collector reads the
whole root either way. `--dry-run` prints every process without starting one.

Default run config: target `Qwen/Qwen3-8B` at TP 2 (GPUs 0,1), 2048-token input
truncation, greedy sampling, prefill CUDA graph disabled, decode CUDA graph
enabled (`--cuda-graph-max-bs-decode <concurrency>`), and a per-engine
`mem-fraction-static` (sglang 0.7, PSD 0.85 — a TP 2 target and a TP 1 target
beside a drafter are not the same footprint). Generation is fixed-length:
`sweep.IGNORE_EOS` is True, so every request emits exactly `--max-tokens 1024`
tokens and all methods run the same number of decode steps, as in SPECTRE
(arXiv:2605.08151 E.1). Draft lengths: standalone k=4, eagle3 k=4
(`num_steps=3`), DFlash k=16. It sweeps

{ dataset: sharegpt, math500 } x
{ method: AR, STANDALONE (`Qwen/Qwen3-0.6B`), EAGLE3
  (`AngelSlim/Qwen3-8B_eagle3`), DFlash (`z-lab/Qwen3-8B-DFlash-b16`),
  DFlash+D-Cut (`fixed` over `--ratios`, or `auto`), PSD-TBO, PSD-SBO } x
{ concurrency: 4, 8, 16, 32, 64, 128 }

restarting the engines for every (dataset, method, concurrency) point. Load
points follow the same paper: `qps = concurrency / 4` and
`num_requests = 4 * concurrency`, e.g. c=16 -> `16:4:64`.

Results land in
`results/<model>_<timestamp>/<dataset>/<method>/c{C}_qps{Q}_n{N}/` (`command.sh`,
engine logs, `client.log`, per-request JSONL, per-point summary JSON), plus
`summary.csv` and `throughput.pdf` / `throughput_per_gpu.pdf` / `tpot.pdf` /
`ttft.pdf` at the run root.

Tune the sweep with options or the corresponding environment variables (see
`run_benchmark.py --help`; `TARGET_MODEL`, `DFLASH_DRAFT_MODEL`, `GPUS`,
`DRAFT_GPUS`, `DRAFT_HOST`, `OUTPUT_ROOT`, `MAX_TOKENS`,
`PROMPT_MAX_TOKENS` and `HF_HUB_OFFLINE` are read from the environment):

```bash
# a larger target over four GPUs
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --gpus 0,1,2,3 --target-model Qwen/Qwen3-32B --concurrency 8,16,32
# D-Cut groups, with and without a selective draft-request ratio
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods dflash,dflash-cut_auto,dflash-cut_fixed --draft-request-ratios 1,0.5 \
  --cost-table benchmark/spec_dec/results/dcut_cost_tp2_ctx2048.json
# two-host run: the drafter is reached over SSH, everything else stays local
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods psd_tbo --gpus 0 --draft-host 12.12.12.17
```

Models are expected in the local Hugging Face cache (`HF_HUB_OFFLINE=1` by
default); set `HF_HUB_OFFLINE=0` to allow downloads. Failed points are marked
with a `FAILED` file and listed at the end without aborting the sweep;
`--resume` skips points that already have a summary or a `FAILED` marker.

