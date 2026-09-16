# SGLang speculative decoding benchmark

SPECTRE-style online benchmark for speculative decoding. Every config (draft
method) and load point (concurrency) starts a fresh `sglang serve`, drives
ShareGPT traffic with open-loop Poisson arrivals behind a client-side
concurrency cap, and reports throughput, TTFT/TPOT percentiles, and
speculative accept length per point.

## Files

- [`run_benchmark.sh`](run_benchmark.sh) — the sweep runner.
- [`benchmark_client.py`](benchmark_client.py) — the online load generator.
- [`convert_sharegpt.py`](convert_sharegpt.py) — converts a raw ShareGPT JSON
  export into `dataset/sharegpt.jsonl` (every human turn with >= 32 chars
  becomes `{"question_id": "<id>_<human-turn ordinal>", "category":
  "conversation", "turns": [text]}`, the same schema as `HumanEval.jsonl`
  etc.).
- [`summarize_spectre.py`](summarize_spectre.py) — collects the per-point
  summaries into `summary.csv`.
- [`plot_performance.py`](plot_performance.py) — plots throughput, TPOT p99,
  and TTFT p50 vs concurrency from `summary.csv`.
- [`launch_sglang_server.sh`](launch_sglang_server.sh) — manual server helper
  (same defaults as the sweep: TP 2; standalone k=4, eagle3 k=3,
  dflash k=16).
- [`profile_breakdown.py`](profile_breakdown.py) — offline draft-vs-verify
  phase breakdown: per (draft method, batch size) it restarts the server,
  fills the engine with exactly `bsz` long decode requests, captures N decode
  iterations with the stage torch profiler (`/start_profile`), and attributes
  every GPU kernel in the TP-0 trace to the draft or target phase using the
  engine's existing `draft`/`draft_extend` record_function spans and
  `step[TARGET_VERIFY ...]` step spans (DFLASH emits no stage spans, so its
  two TARGET_VERIFY spans per iteration are classified by draft->verify
  order). Writes `results_breakdown/breakdown.csv`.
- [`plot_breakdown.py`](plot_breakdown.py) — plots the stacked
  absolute/relative breakdown figure from `breakdown.csv`.

## Decode-phase breakdown profiling

For a mechanism-level draft/verify latency split (draft contribution vs
target verification at a fixed batch size), run the offline profiler — this
is separate from the online sweep on purpose:

```bash
.venv/bin/python benchmark/spec_dec/profile_breakdown.py \
  --drafts standalone,eagle3,dflash --bsz 16,32,64,128,256
.venv/bin/python benchmark/spec_dec/plot_breakdown.py \
  benchmark/spec_dec/results_breakdown/breakdown.csv
```

It uses the same spec config as the sweep (TP 2; standalone k=4,
eagle3 k=3 / num_steps=2, dflash k=16, mem-fraction 0.7, decode CUDA
graph on / prefill graph off) plus
`--disable-overlap-schedule`, which is required for clean phase attribution.
The fill workload is a Qwen3 chat turn with thinking disabled.
Each point captures `--steps` decode iterations after the batch reaches full
admission. TP>1: only the TP-0 trace is parsed (phases are symmetric).
Phase time is the GPU envelope of the phase's kernels, averaged over
iterations; `--busy` on the plotter switches to kernel busy-sums.

## λ / η Stage-1 measurement

Isolated `T_draft` / `T_verify` vs batch size under three resource modes
(full 1-GPU, full TP=2, and an N-SM green context). OOM points are skipped.
Each draft uses its native verify window: standalone k=4, eagle3 k=3
(`num_steps=2`), dflash k=16. Pass `--draft-tokens N` to override all three.

```bash
.venv/bin/python benchmark/spec_dec/measure_lambda_eta.py \
  --drafts standalone,eagle3,dflash \
  --bsz 4,8,16,32,64,128 \
  --modes full_tp1,full_tp2,greenctx \
  --greenctx-sms 64,80,96,112,120
.venv/bin/python benchmark/spec_dec/plot_lambda_eta.py \
  benchmark/spec_dec/results_lambda_eta/lambda_eta.csv
```

`--disable-overlap-schedule` is required (the harness passes it). Greenctx
mode sets `SGLANG_SPEC_GREENCTX_SMS` so CUDA-graph capture and replay share
one restricted-SM stream.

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
benchmark/spec_dec/run_benchmark.sh
```

Default run config: target `Qwen/Qwen3-8B` at `tp_size=2` (GPUs 0,1),
2048-token input truncation, 1024 fixed output tokens with `ignore_eos=true`,
greedy sampling, prefill CUDA graph disabled, decode CUDA graph enabled
(`--cuda-graph-max-bs-decode <concurrency>`), `mem-fraction-static=0.7`, and
per-method draft length: standalone k=4, eagle3 k=3 (`num_steps=2`),
DFlash k=16. It sweeps

{ dataset: sharegpt } x
{ draft: STANDALONE (`Qwen/Qwen3-0.6B`), EAGLE3
  (`AngelSlim/Qwen3-8B_eagle3`), DFlash (`z-lab/Qwen3-8B-DFlash-b16`) } x
{ concurrency: 4, 8, 16, 32, 64, 128 }

restarting the server for every (draft, concurrency) point. Load points use
`qps = concurrency / 2` and `num_requests = 4 * concurrency`, e.g. c=8 ->
`8:4:32`.

Results land in `results/Qwen_Qwen3-8B_<timestamp>/<draft>/c{C}_qps{Q}_n{N}/`
(server log, per-request JSONL, per-point summary JSON), plus
`summary.csv` and `throughput.pdf` / `tpot.pdf` / `ttft.pdf` at the root.

Tune the sweep with options or the corresponding environment variables (see
`run_benchmark.sh --help`):

```bash
benchmark/spec_dec/run_benchmark.sh --tp-size 4 --gpus 0,1,2,3 \
  --target-model Qwen/Qwen3-32B --concurrency 8,16,32
```

Models are expected in the local Hugging Face cache (`HF_HUB_OFFLINE=1` by
default); set `HF_HUB_OFFLINE=0` to allow downloads. Failed points are marked
with a `FAILED` file and listed at the end without aborting the sweep.

To start a server manually:

```bash
./launch_sglang_server.sh --model-path Qwen/Qwen3-8B --port 30000
./launch_sglang_server.sh --model-path Qwen/Qwen3-8B --port 30001 \
  --enable-spec-decode --draft-model-path AngelSlim/Qwen3-8B_eagle3 \
  --speculative-algorithm EAGLE3
```
