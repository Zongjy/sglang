# SGLang speculative decoding benchmark

SBO-spectre-style online benchmark for speculative decoding. Every config (draft
method) and load point (concurrency) starts a fresh engine — a `sglang serve`,
or the two PSD workers — drives ShareGPT traffic with open-loop Poisson
arrivals behind a client-side concurrency cap, and reports throughput,
TTFT/TPOT percentiles, and speculative accept length per point.

## Files

### Shared PSD executor

TBO-minedraft, SBO-suffix and SBO-spectre share the GPU greedy commit backend.
It computes acceptance and bonus tokens on CUDA, packs only committed target
features, and returns one compact host record for streaming and scheduling.
Request geometry uses a reusable pinned metadata buffer and one CUDA kernel.
Each outgoing packet owns its bonus/features/token storage, including while
another microbatch replays the target graph. Target and drafter KV budgets
still use their independent native automatic memory profiles.

The tensor channel orders NCCL operations on its communication stream and
waits on the producer event recorded by `submit`. The future is published only
after received tensors are ready. Intermediate send/receive operations do not
synchronize the host. TBO with target TP=1 consumes received GPU candidates
directly; TP>1 retains the CPU broadcast. Idle polling wakes on future completion.

Dense target graphs include small query-token buckets (1/2/4/8/12 where resident)
and half-window buckets; anchor-only batches use these small verification graphs.
DFlash and EAGLE retain target feature capture. Standalone omits it, and the
Standalone drafter uses ordinary decode for single-token context recovery.
TBO microbatch membership, SBO-suffix window selection and D-Cut semantics are retained.
Cut-auto profiles are measured again at each launch using the updated executor.

`/diagnostics` includes the executor configuration and graph grid for all PSD
modes, including TBO. TBO reports
verified versus executed graph positions, commits, verify wall time and full
draft RPC time. RPC wall time is not drafter GPU busy time. Verify wall time
ends after commit submission; packet packing can continue on the producer
stream while the CPU updates requests, with its event guarding transmission.

For an execution-backend ablation, set `SGLANG_PSD_EXECUTOR_LEGACY=1` before
launch. This restores CPU commit, original geometry/graph buckets, and AR
context recovery; communication and TP1 candidate handling remain optimized.
Exact pre-change code and GPU audit results are kept under
`benchmark/spec_dec/results/psd_executor_optimization_20261002` and
`/home/liyi/psd_executor_backups/20261002_before`.

### Benchmark components

- [`run_benchmark.py`](run_benchmark.py) — the sweep driver: walks every
  (dataset, method, concurrency) point, records failed points, and collects
  `summary.csv` plus the plots at the end. `--methods` accepts
  `ar,standalone,eagle3,dflash,dflash-cut,dflash-cut_fixed,tbo-minedraft,tbo-minedraft-cut,psd_tbo-cut_fixed,sbo_suffix,sbo_spectre,sbo_spectre-cut,sbo_spectre-standalone,sbo_spectre-eagle3`;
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
| `<model>_<ts>/` | `run_benchmark.py` | online sweep (SBO-spectre methods and/or D-Cut) |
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
  --methods ar,standalone,eagle3,dflash,dflash-cut_fixed,dflash-cut

# PSD families: target on GPU 0, drafter on GPU 1, into the same root
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods tbo-minedraft,tbo-minedraft-cut,sbo_suffix,sbo_spectre,sbo_spectre-cut --gpus 0 --draft-gpus 1
```

[`run_benchmark_2gpu.sh`](run_benchmark_2gpu.sh) starts every family at the
kept sweep's QPS=C/2 load, splitting sglang TP 2 and the PSD drafter layout
into the same output root. Comment a family in that file, or pass
`--methods sbo_suffix,psd_tbo`, to run a subset.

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
tokens and all methods run the same number of decode steps, as in SBO-spectre
(arXiv:2605.08151 E.1). Draft lengths: standalone k=4, eagle3 k=4
(`num_steps=3`), DFlash k=16. It sweeps

{ dataset: sharegpt, math500 } x
{ method: AR, STANDALONE (`Qwen/Qwen3-0.6B`), EAGLE3
  (`AngelSlim/Qwen3-8B_eagle3`), DFlash (`z-lab/Qwen3-8B-DFlash-b16`),
  DFlash+D-Cut (`fixed` over `--ratios`, or `auto`), TBO-minedraft, SBO-suffix, DFlash+SBO-spectre } x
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
  --methods dflash,dflash-cut,dflash-cut_fixed --draft-request-ratios 1,0.5 \
  --cost-table benchmark/spec_dec/results/dcut_cost_tp2_ctx2048.json
# two-host run: the drafter is reached over SSH, everything else stays local
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods psd_tbo --gpus 0 --draft-host 12.12.12.17
```

Models are expected in the local Hugging Face cache (`HF_HUB_OFFLINE=1` by
default); set `HF_HUB_OFFLINE=0` to allow downloads. Failed points are marked
with a `FAILED` file and listed at the end without aborting the sweep;
`--resume` skips points that already have a summary or a `FAILED` marker.

## SBO-spectre roll-forward

### AR drafters: Standalone and EAGLE3

`--methods sbo_spectre-standalone,sbo_spectre-eagle3` uses the SBO-spectre pre-draft and
ordinary/parallel recovery policy with autoregressive drafters. Labels are
`Standalone+SBO-spectre` and `EAGLE3+SBO-spectre`. Existing `sbo_spectre` and
`sbo_spectre-cut` remain DFlash variants. All run from this checkout; the
original `/home/liyi/spectre` checkout is a reference, not a runtime dependency.

Defaults are `Qwen/Qwen3-0.6B` and `AngelSlim/Qwen3-8B_eagle3`, with a four-input
verification window including the known bonus. Override models with
`--standalone-model` / `--eagle3-model`, and window widths with
`--standalone-draft-tokens` / `--eagle3-draft-tokens`. The worker receives
`--draft-algorithm standalone|eagle3`. AR variants currently use `--dcut off`,
topk=1 chains, greedy decoding, and dense Qwen3 targets. The standalone backend
currently supports dense Qwen3 drafters; the EAGLE backend supports the native
`LlamaForCausalLMEagle3` architecture with its checkpoint vocabulary mapping.

During target verification of `[bonus,d1,...]`, the drafter continues after
that entire spine and produces the next bonus prediction plus its continuation.
The continuation is used only if every verified spine input was accepted AND
the next target bonus matches the first pre-draft token. A rejection or bonus
mismatch invalidates it. Recovery either serially refreshes the failed requests
before merging verification, or verifies their bonus alone while repairing in
parallel. `--sbo-spectre-retry-fail-ratio 0.5 --sbo-spectre-retry-min-count 4
--sbo-spectre-no-draft-ratio 0.5` selects the original implementation's fixed policy
defaults; the min-count condition is batch size > 4. An explicit `auto` threshold
uses cost measurements from this deployment.

Standalone receives actual committed target input tokens, reuses identical
prefix KV (including matching speculative KV), and rewrites the suffix after a
correction. EAGLE3 also receives the real target auxiliary features for newly
confirmed inputs. It pairs each feature with the next token, as native EAGLE3
does; future spine tokens use EAGLE3's own recurrent predicted features. It does
not replace missing target features with DFlash feature-less anchors. No model
weights are trained or changed. The original reference implements standalone
pre-drafting; this EAGLE3 backend adapts its continuation and rollback policy.

`--sbo-spectre-eagle-feature-policy rollback` is the default: when the entire token
prefix matches the previous speculative KV, EAGLE3 retains that KV and its last
predicted feature, feeds the last spine token, and continues drafting. This
avoids replaying the entire spine. Bootstrap, correction, shortened windows and
bonus-only recovery update newly confirmed inputs with real target features.
Earlier matching KV can still contain predicted features from preceding rounds;
token acceptance does not make those features equal to the target's features.

`--sbo-spectre-eagle-feature-policy confirmed` instead rewrites the newly confirmed
positions with real target features on every RPC and recomputes the speculative
spine with predicted features. It costs more but avoids accumulating predicted
features across fully accepted rounds. These are two training-free policies to
compare, not two different trained models. Diagnostics report the selected
policy, `ar_eagle_rollforward_requests`, `ar_eagle_target_refresh_requests`,
`ar_context_forward_tokens` and `ar_recurrent_forward_tokens`.
`target_feature_tokens` counts features actually consumed by the drafter;
`target_feature_received_tokens` includes received features skipped on reuse.

Target verification shares the existing causal ragged verification/graph carrier
with DFlash; it does not load a DFlash checkpoint for an AR drafter. Draft AR
steps use causal CUDA Graphs captured at startup; prompt/confirmed-feature
extension uses eager forwards. Diagnostics record the drafter algorithm,
feature policy, KV reuse, graph RPC count, continuation reuse, rollback,
ordinary/parallel rounds, and the same acceptance counters as the DFlash runs.

Every remote PSD target and drafter manages its own KV backing, allocator and
request mapping. Both use native SGLang profiling of local free GPU memory,
loaded weights, `--mem-fraction-static` headroom and their own model's KV bytes
per token. There is no explicit total-token budget and no
`concurrency * context_capacity` cap. Per-request context limits and concurrency
still determine request-index tables and admission geometry, not KV backing size.

Native colocated draft workers inherit the target's resolved pool config; these
independent draft workers instead resolve that config from their own GPU.
The target also removes the native reservation for a colocated draft's KV,
while retaining auxiliary feature capture. Pool token capacities can differ
between the two models. Startup reports `independent_target` / `independent_draft`,
`token_budget_source=native_memory_profile`, `max_total_tokens=null` and the
allocated token capacity. Freed requests return slots to their own local pool.

Example (QPS=C/4, the current sweep default):

```bash
PYTHONPATH=python HF_HUB_OFFLINE=1 .venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods sbo_spectre-standalone,sbo_spectre-eagle3 --datasets math500,sharegpt \
  --concurrency 4,8,16,32,64,128 --gpus 0 --draft-gpus 1 \
  --target-model Qwen/Qwen3-8B --max-tokens 1024 --prompt-max-tokens 2048 \
  --mem-fraction-static 0.85 --sbo-spectre-retry-fail-ratio 0.5 \
  --sbo-spectre-retry-min-count 4 --sbo-spectre-no-draft-ratio 0.5 \
  --sbo-spectre-eagle-feature-policy rollback
```

To match the historical QPS=C/2 load of the kept sweep, use
`bash benchmark/spec_dec/run_benchmark_2gpu.sh`. With no arguments it starts
every family. Pass `--methods` or comment lines in the script to run fewer.
Current defaults are `--sbo-spectre-retry-fail-ratio auto` and
`--sbo-spectre-no-draft-ratio 1.0`. The fixed reference policy in the example
above is a separate invocation, not a different method name; pass those flags
on the `run_benchmark.py` command and use its own `--output-root`.
Serial
`standalone,eagle3` with `--gpus 0` keeps target TP1; using `--gpus 0,1` compares
equal total GPU budgets but gives the serial target TP2. Runtime differences
from the original standalone implementation include the existing NCCL tensor
transport and compact causal verification; this is an integration of its policy,
not a bitwise performance reproduction of that older SGLang revision.

For AR drafters, the automatic threshold separately measures ordinary refresh
cost D and pre-draft cost P, using
`r* = L*(D+V-max(P,V))/((D+V)*(L-1))`, clipped to `[0,1]`. EAGLE3 feature repair
can make P different from D. Matching-prefix reuse can reduce the actual runtime
cost relative to the synthetic calibration probe; the fixed 0.5 policy above is
the reference-code policy.

GPU lifecycle checks cover slot reuse, mixed output lengths, EOS, rollback,
continuation reuse and causal verification. A strict native-AR token comparison
is **not fully passing**: target VERIFY and full EXTEND on audited common
prefixes differ by up to 0.375 in BF16 logits, with some greedy outputs diverging.
Shape/kernel numerical differences are a possible explanation; the audit does
not establish the cause of every divergence. Changing future
spine tokens leaves earlier verified logits unchanged in the causality check.
This does not establish bitwise equivalence to native AR; no numerical tolerance
was relaxed. Full throughput/acceptance sweeps must be run separately.

### DFlash adaptation

`--methods sbo_spectre` launches `--execution-mode sbo_spectre`. It follows SBO-spectre's
all-accepted speculative continuation and ordinary/parallel recovery, using the
existing DFlash checkpoint with a feature-less multi-anchor input. The previous
strict-suffix implementation has been removed; there is no legacy mode switch.

For target verification `[A,B,C,D]`, the drafter runs concurrently on the same
four tokens as anchors and predicts `[E,F,...]` **after D**. It receives target
features only for the prefix preceding A. Missing features are not filled with
zeros, duplicated from another token, or synthesized as target hidden states:
A/B/C/D are token embeddings forwarded through the draft backbone. The attention
pattern is taken from [DPara §3.1–3.2](https://arxiv.org/pdf/2609.27396v1): anchors
read the featured prefix and earlier anchors including themselves; mask queries
read the featured prefix, all live anchors, and their bidirectional mask block.
Padding anchors are invisible to live queries, and their slots do not shift the
RoPE positions of the predicted continuation.

This uses **unchanged vanilla DFlash weights**, intentionally testing the quality
loss of feature-less multi-anchor conditioning. It computes only the all-accepted
branch; it does not add DPara's boundary enumeration, trained M-DFlash backbone,
or post-verification AR head. The coordination reference remains
[SPECTRE §3.1](https://arxiv.org/html/2605.08151) and
`spectre/verifier/spectre_worker.py` `_post_verify_update_drafts` / `_find_fork_point`.

If the target accepts B/C/D and its new bonus equals E, the entire returned block
`[E,F,...]` becomes the next candidate window. Rejection or a different bonus
invalidates it. No prefix is sliced off a freshly regenerated old-origin block.
Even when verify length equals the draft block length, a fully accepted round
retains a full continuation, because it was generated beyond the verify spine.
All committed tokens still pass through the target's greedy verifier.

When few requests lack candidates, those requests take one AR step while the
others verify their cached candidates. Every row concurrently drafts after its
own actual verify spine (one anchor for AR rows). When the missing fraction
exceeds the retry threshold, only those requests are first re-drafted from one
known anchor; the batch then verifies together while drafting beyond those new
spines. Startup always fills the buffer. This refresh then overlap sequence
performs two distinct forwards: the second one advances to the end of the
verification spine instead of repeating the same single-anchor input.

Real target features overwrite the speculative draft KV at their absolute
positions on the next RPC. Reads of cached target context stop at that confirmed
boundary; rejected speculative KV never becomes committed context. A distinct
`sbo_spectre_draft` wire operation and response marker reject an old single-anchor
worker instead of silently running the wrong experiment.

```bash
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods sbo_spectre,sbo_spectre-cut --datasets math500,sharegpt --concurrency 4,8,16,32,64,128 \
  --gpus 0 --draft-gpus 1 \
  --sbo-spectre-retry-fail-ratio auto \
  --output-root benchmark/spec_dec/results/sbo_spectre_rollforward
```

Two variants share the same roll-forward and ordinary/parallel recovery logic:

- `sbo_spectre` (`--dcut off`) verifies the full candidate window, matching the
  configured DFlash block size (16 by default). Missing drafts use AR, and final
  rounds are capped by the remaining output budget.
- `sbo_spectre-cut` (`--dcut auto`) still generates a full 16-position block.
  Before each overlapping RPC, D-Cut ranks prefix survival probabilities across
  the batch and selects a total budget using expected MAT divided by the measured
  pipeline period `max(V,D) + overhead`. The resulting per-request keep lengths
  may differ. The target verifies exactly those prefixes; each concurrent draft
  starts AFTER its own selected prefix, using that same prefix as feature-less
  anchors. The cut is not recomputed after the RPC starts. This is a one-cycle
  heuristic, not an optimizer of future continuation-validity probability.

There is no independent fixed verification cap. The old `--sbo-spectre-verify-tokens`
option is removed; historical K=4 measurements remain a separately configured
variant, not measurements of the new full-block default. Verification lengths
include the known anchor. The continuation has 16 predicted positions, of which
its first guesses the target's next bonus. Both variants reserve
`2 * block_size` query slots (32 by default): up to 16 anchors followed by 16 mask
positions, with invisible padding for shorter spines. Standard single-anchor
DFlash graphs cannot represent this attention pattern, so this mode has its own
FlashInfer custom-mask CUDA graphs over the backbone and LM head. Graph buckets
are captured before readiness; padding never contributes candidates. The eager
control is `--disable-draft-cuda-graph`. Mask construction and attention planning
remain outside capture and are included in the RPC time. Target graphs and the
ordinary `sbo_suffix` / `psd_tbo` drafting paths retain their existing behavior.

`--sbo-spectre-retry-fail-ratio 0.5` selects a fixed threshold. `auto` (default)
calibrates the actual multi-anchor RPC path and uses
`r* = L*min(D,V)/((D+V)*(L-1))`, clipped to `[0,1]`, based on an online accepted
length estimate L and measured draft/verify costs D/V. This remains a heuristic
extension of the paper's throughput comparison; partial refresh cost and
fresh-vs-speculative acceptance can differ. If L <= 1 it keeps parallel AR progress.
`--sbo-spectre-retry-min-count 4` requires **batch size > 4**, matching the reference
code's actual guard. `--sbo-spectre-no-draft-ratio 1.0` disables whole-batch AR by
default; lower values switch all rows to AR above that missing-candidate ratio.

`/diagnostics` and the benchmark's `engine_diagnostics.json` identify the mode as
`dflash_featureless_anchor_rollforward`. They record continuation reuse, rollback,
ordinary/parallel steps, feature-less anchor positions, mask positions, executed
query positions including graph padding, graph RPC count and host planning time.
Different configurations need separate output roots; the directory label remains
`DFlash+SBO-spectre` or `DFlash+SBO-spectre+Cut-auto`. Diagnostics also record `dcut`,
`keep_histogram`, `cut_positions`, and the last automatic budget. Previous
strict-suffix benchmark results are not results for this
implementation.

CPU tests cover exact AR equivalence under randomized rejections, full-block
roll-forward, boundary mismatches, mixed AR/speculative spines, lifecycle handling,
causal anchor visibility, padding isolation, RoPE positions and feature updates:

```bash
PYTHONPATH=python .venv/bin/python -m unittest discover \
  -s test/registered/unit/spec -p 'test_sbo_spectre*.py'
PYTHONPATH=python .venv/bin/python test/manual/speculative/test_sbo_spectre_dflash.py \
  --output benchmark/spec_dec/results/sbo_spectre_rollforward_check
# Cut-auto check; use a different output directory for each configuration.
PYTHONPATH=python .venv/bin/python test/manual/speculative/test_sbo_spectre_dflash.py \
  --dcut auto --output benchmark/spec_dec/results/sbo_spectre_rollforward_cut_auto
```

The GPU check records exact sequence matches and teacher-forces emitted tokens
through target AR at the same prefix. Its default zero logit-gap check can fail
because BF16 logits depend on batch / verification shape. It preserves ties and
nonzero gaps rather than treating every difference as a scheduler error.
`--max-logit-gap` permits an explicitly chosen numerical tolerance without claiming
bitwise equivalence. CPU tests avoid this ambiguity with deterministic logits.
