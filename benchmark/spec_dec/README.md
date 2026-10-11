# SGLang speculative decoding benchmark

Every online configuration starts a fresh engine, drives traffic with a
client concurrency cap and open-loop Poisson arrivals, and records throughput,
TTFT/TPOT and speculative acceptance statistics.

## DFlash / DSpark b8 experiments

The requested comparison contains AR plus six DeepSpec methods. All use the
`Qwen/Qwen3-8B` target; both drafter checkpoints have seven draft positions and
an eight-position verification window including the anchor. The four methods
without TBO use the shared DSPARK worker. The two TBO methods use the PSD
pipeline with the same DeepSpec checkpoints.

| method | verification layout | confidence / pruning |
| --- | --- | --- |
| `dflash` | static, full b8 window | no cut |
| `dflash-cut` | compact, variable per-request windows | automatic D-Cut from draft-logit max softmax probability |
| `dspark` | static, full b8 window | no cut |
| `dspark-cut` | compact, variable per-request windows | native DSpark scheduler using its trained confidence head |
| `dflash-tbo-cut` | PSD TBO with automatic per-request pruning | DFlash draft-logit confidence; result label `dflash+tbo+cut` |
| `dspark-tbo-cut` | PSD TBO with automatic per-request pruning | DSpark trained confidence head; result label `dspark+tbo+cut` |

`--dflash-model` defaults to `deepseek-ai/dflash_qwen3_8b_block7` and
`--dspark-model` to `deepseek-ai/dspark_qwen3_8b_block7`.
`--dflash-draft-tokens 8` and `--dspark-draft-tokens 8` include the anchor;
the generated server flags are `--speculative-dspark-block-size 7` and
`--speculative-num-draft-tokens 8`. The same four lowercase names appear in
result directories, summary labels and plots. Those four methods explicitly set
`SGLANG_RAGGED_VERIFY_MODE`, overriding any inherited layout setting. TBO family
names use hyphens at the CLI and `+` in result labels. Their worker arguments
are `--draft-algorithm dspark --execution-mode psd_tbo --block-size 8 --dcut auto`;
checkpoint configuration selects the appropriate confidence source. TBO points
save `/diagnostics` as `engine_diagnostics.json` for budget and executor analysis.

Cut uses automatic budget selection. Fixed-ratio token pruning and its ratio
CLI options have been removed from the benchmark and runtime. `dflash-cut`
requires `--dflash-sps-table`, and `dspark-cut` requires `--dspark-sps-table`.
Profile the two checkpoints independently with matching target, TP, window,
context and attention settings. Optional `--dspark-confidence-sts FILE`
calibrates DSpark confidence.

The DFlash checkpoint declares `markov_rank=0` with no confidence head. It
samples independent base logits without a Markov correction; DSpark retains
its positive-rank correction and learned head. Both follow the DeepSpec query
layout: seven inputs `[anchor, mask x 6]` predict seven draft tokens, and target
verification receives `[anchor, draft x 7]`. DFlash cut feeds conditional
probabilities to `DFlashDcutPlanner`, which applies prefix survival once and
selects a budget from the profiled costs. Both cut variants use the shared
compact verification/KV commit path. The target verifies every committed token.
The official [training query/label alignment](https://github.com/deepseek-ai/DeepSpec/blob/main/deepspec/modeling/dspark/qwen3/modeling.py#L398-L445)
is preserved.

For the complete experiment, first profile both checkpoints and then compare
AR plus all six methods:

```bash
cd /home/liyi/sglang
EXP_ROOT="benchmark/spec_dec/results/dflash_dspark_b8_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$EXP_ROOT"
for draft in dflash dspark; do
  .venv/bin/python benchmark/spec_dec/profile_dspark_sps.py \
    --target-model Qwen/Qwen3-8B \
    --draft-model "deepseek-ai/${draft}_qwen3_8b_block7" \
    --gpus 0,1 --batch-size 1,2,4,8,16,32,64,128 --input-len 2048 \
    --output "$EXP_ROOT/${draft}_sps.json"
done
bash benchmark/spec_dec/run_benchmark_2gpu.sh \
  --target-model Qwen/Qwen3-8B \
  --dflash-model deepseek-ai/dflash_qwen3_8b_block7 \
  --dspark-model deepseek-ai/dspark_qwen3_8b_block7 \
  --methods ar,dflash,dflash-cut,dspark,dspark-cut,dflash-tbo-cut,dspark-tbo-cut \
  --dflash-sps-table "$EXP_ROOT/dflash_sps.json" \
  --dspark-sps-table "$EXP_ROOT/dspark_sps.json" \
  --datasets math500,sharegpt --concurrency 4,8,16,32,64,128 \
  --prompt-max-tokens 2048 --max-tokens 1024 \
  --output-root "$EXP_ROOT/benchmark"
```

The profiling server uses static verification and simulated acceptance length
1 for timing. Those settings are scoped to that server and do not carry into
the benchmark. Keep the table with its `.records.jsonl`, `.rounds.jsonl`,
`.manifest.json` and `.profile` logs. Inspect the manifest for skipped batches
when high concurrency exceeds KV capacity. `--dry-run` prints a launch plan
without starting a model.

The two-GPU shell wrapper defaults to these seven methods and retains QPS=C/2
and 4*C requests. AR and the four ordinary methods run the target at TP=2 on
GPUs 0,1. Each TBO method runs the target at TP=1 on GPU 0 and its matching b8
drafter on GPU 1. Both layouts use two GPUs in total, with different target
parallelism; report that distinction when comparing their results. TBO measures
its own target/draft costs at startup via `--auto-profile-contexts`,
`--auto-profile-samples` and `--auto-overlap-margin`. It does not reuse the TP=2
SPS tables from the ordinary cut methods. Direct invocation
of `run_benchmark.py` retains QPS=max(1,C//4). A static smoke can use
`--methods dflash,dspark --datasets math500 --concurrency 4 --max-tokens 64`;
static methods do not require cost tables.

The client reports mean accepted length including the target bonus (maximum
8), and `mean_spec_cap_length` records the actual verification-window size
including the anchor. Values below 8 indicate pruning. DFlash additionally
reports its D-Cut keep ratio. Each of the four ordinary shared-worker points saves
`dspark_server_info.json`. `SGLANG_DSPARK_DEBUG_DUMP=core` enables per-step
budget and executed graph-token diagnostics for a separate diagnostic run;
recording adds overhead, so use default recording settings for performance.

At the raw server CLI, both checkpoints select `--speculative-algorithm DSPARK`.
DFlash cut sets `SGLANG_RAGGED_VERIFY_MODE=compact`,
`--speculative-dflash-dcut-mode auto` and
`--speculative-dflash-dcut-sps-table-path FILE`. DSpark cut instead supplies
`--speculative-dspark-sps-table-path FILE` to its native confidence scheduler.
DFlash cut does not combine native DSpark SPS/STS/graph-tier budget options or
external confidence heads. The current b8 DFlash path drafts all requests.

The TBO methods explicitly use `--dflash-model` and `--dspark-model` with their
respective draft-token options (8 by default). The benchmark also retains
independent `standalone`, `eagle3`, `sbo_spectre-standalone` and
`sbo_spectre-eagle3` configurations.

## Files

### Shared PSD executor

DeepSpec TBO and SBO-spectre AR drafters share the GPU greedy commit backend.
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
TBO microbatch membership, SBO continuation policy and D-Cut semantics are retained.
Cut profiles are measured again at each launch using the updated executor.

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
  `ar,standalone,eagle3,dflash,dflash-cut,dspark,dspark-cut,dflash-tbo-cut,dspark-tbo-cut,sbo_spectre-standalone,sbo_spectre-eagle3`.
- [`sweep.py`](sweep.py) — what to measure: dataset preparation, the method
  table, and the point directory layout.
- [`launch.py`](launch.py) — how one point's engines are started, watched and
  stopped, on one host or two. `--dry-run` prints the exact plan it would run.
- [`benchmark_client.py`](benchmark_client.py) — the online load generator.
- [`profile_dspark_sps.py`](profile_dspark_sps.py) — starts a separate static
  DSPARK engine for either DeepSpec drafter, collects an SPS table with native
  per-step timing, then stops it.
- [`dataset/convert_eval_datasets_to_jsonl.py`](dataset/convert_eval_datasets_to_jsonl.py) —
  converts supported evaluation datasets, including MATH-500, into turns JSONL.
- [`plot_performance.py`](plot_performance.py) — plots throughput, TPOT p99,
  and TTFT p50 vs concurrency, plus the throughput/GPU frontier vs per-request
  TPS, from `summary.csv`.

## Results layout

Every experiment and profiler writes under `results/` (gitignored). Scripts
stay in this directory; the experiment kind is the directory prefix:

| prefix | producer | contents |
| --- | --- | --- |
| `<model>_<ts>/` | `run_benchmark.py` | online sweep (SBO-spectre methods and/or D-Cut) |
| `<name>_sps.json` | `profile_dspark_sps.py` | checkpoint-specific b8 SPS table |
| `<name>_sps.*` | same profiler | records, rounds, manifest and `.profile/` logs |

Override with `--output-root` / `--output` if needed.

## Prepare the dataset

The default dataset directory contains `sharegpt.jsonl` and `math500.jsonl`.
Each line supplies a nonempty string in `turns[0]`; ShareGPT rows also use
`"category": "conversation"`. `--dataset-dir` selects another directory with
these filenames. ShareGPT must contain at least as many prompts as the largest
load point; MATH-500 prompts are cycled in source order when needed.

To regenerate MATH-500, the evaluation converter accepts the Hugging Face
identifier and an explicit output path (it refuses to overwrite an existing file):

```bash
.venv/bin/python benchmark/spec_dec/dataset/convert_eval_datasets_to_jsonl.py \
  HuggingFaceH4/MATH-500 \
  --output-path /path/to/new/math500.jsonl
```

## Run the sweep

```bash
# sglang families: target TP 2 across GPUs 0,1
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods ar,standalone,eagle3,dflash,dspark

# PSD families: target on GPU 0, drafter on GPU 1, into the same root
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods dflash-tbo-cut,dspark-tbo-cut --gpus 0 --draft-gpus 1
```

[`run_benchmark_2gpu.sh`](run_benchmark_2gpu.sh) defaults to the seven-method
DeepSpec comparison at the kept sweep's QPS=C/2 load, splitting sglang TP 2
and the PSD target TP 1 plus drafter layout into the same output root. Pass
`--methods dflash-tbo-cut,dspark-tbo-cut`, to run a subset.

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
(`num_steps=3`), and DeepSpec DFlash/DSpark including TBO k=8. Supported configurations are

{ dataset: sharegpt, math500 } x
{ method: AR, STANDALONE (`Qwen/Qwen3-0.6B`), EAGLE3
  (`AngelSlim/Qwen3-8B_eagle3`), dflash, dflash-cut, dspark, dspark-cut,
  dflash+tbo+cut, dspark+tbo+cut, Standalone+SBO-spectre, EAGLE3+SBO-spectre } x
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
`run_benchmark.py --help`; `TARGET_MODEL`, `DFLASH_DRAFT_MODEL`, `DSPARK_DRAFT_MODEL`, `GPUS`,
`DRAFT_GPUS`, `DRAFT_HOST`, `OUTPUT_ROOT`, `MAX_TOKENS`,
`PROMPT_MAX_TOKENS` and `HF_HUB_OFFLINE` are read from the environment):

```bash
# a larger target over four GPUs
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --gpus 0,1,2,3 --target-model Qwen/Qwen3-32B --concurrency 8,16,32
# b8 DFlash static and automatic cut
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods dflash,dflash-cut \
  --dflash-sps-table benchmark/spec_dec/results/dflash_b8_sps.json
# two-host run: the drafter is reached over SSH, everything else stays local
.venv/bin/python benchmark/spec_dec/run_benchmark.py \
  --methods dflash-tbo-cut --gpus 0 --draft-host 12.12.12.17
```

Models are expected in the local Hugging Face cache (`HF_HUB_OFFLINE=1` by
default); set `HF_HUB_OFFLINE=0` to allow downloads. Failed points are marked
with a `FAILED` file and listed at the end without aborting the sweep;
`--resume` skips points that already have a summary or a `FAILED` marker.

## SBO-spectre roll-forward

### AR drafters: Standalone and EAGLE3

`--methods sbo_spectre-standalone,sbo_spectre-eagle3` uses the SBO-spectre pre-draft and
ordinary/parallel recovery policy with autoregressive drafters. Labels are
`Standalone+SBO-spectre` and `EAGLE3+SBO-spectre`. All run from this checkout; the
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
parallel. `--sbo-spectre-retry-fail-ratio 0.5 --sbo-spectre-retry-min-count 4`
uses the reference implementation's fixed retry threshold and batch-size guard;
the min-count condition is batch size > 4. The default `auto` threshold uses
cost measurements from this deployment.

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
  --sbo-spectre-retry-min-count 4 \
  --sbo-spectre-eagle-feature-policy rollback
```

To match the historical QPS=C/2 load of the kept sweep, use
`bash benchmark/spec_dec/run_benchmark_2gpu.sh`. With no arguments it starts
the seven DeepSpec comparison methods. Pass `--methods` to select a different subset, including the independent standalone/EAGLE3 and SBO-AR configurations.
The current default is `--sbo-spectre-retry-fail-ratio auto`. The fixed retry
threshold in the example above is a separate invocation, not a different method
name; pass those flags on the `run_benchmark.py` command and use its own
`--output-root`.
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
cost relative to the synthetic calibration probe; the fixed 0.5 threshold above
matches the reference code's retry threshold.

GPU lifecycle checks cover slot reuse, mixed output lengths, EOS, rollback,
continuation reuse and causal verification. A strict native-AR token comparison
is **not fully passing**: target VERIFY and full EXTEND on audited common
prefixes differ by up to 0.375 in BF16 logits, with some greedy outputs diverging.
Shape/kernel numerical differences are a possible explanation; the audit does
not establish the cause of every divergence. Changing future
spine tokens leaves earlier verified logits unchanged in the causality check.
This does not establish bitwise equivalence to native AR; no numerical tolerance
was relaxed. Full throughput/acceptance sweeps must be run separately.
