"""Unified speculative decoding experiments: prepare, profile, run, report.

    python run_benchmark.py run --config dflash_benchmark.toml --dry-run

Subcommands share the existing dataset converter, profiler, launcher, client and
reporter. Flat legacy flags remain supported. TOML keys use CLI flag names;
relative paths in TOML are relative to that file, CLI paths to the working directory.
"""

import argparse
import csv
import hashlib
import copy
import json
import math
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import launch
import msgspec
import sweep
from method_labels import VERIFY_CUT_POLICIES, canonical_fields, canonical_label, switch_mode

BENCH = Path(__file__).resolve().parent


class Run(msgspec.Struct, frozen=True, kw_only=True):
    """One invocation: where results go, how engines start, which files feed clients."""

    root: Path
    launcher: launch.LaunchSettings
    datasets: dict[str, Path]
    request_rate: float | None = None
    num_requests: int | None = None
    request_rate_divisor: int = 4
    psd_gpus: str | None = None
    seed: int = 1
    arrival_process: str | None = None


def load_for(run, concurrency):
    return sweep.LoadPoint(concurrency,
        run.request_rate if run.request_rate is not None else max(1, concurrency // run.request_rate_divisor),
        run.num_requests if run.num_requests is not None else 4 * concurrency)


def settings_for(run, method):
    if method.engine == "psd" and run.psd_gpus is not None:
        return msgspec.structs.replace(run.launcher, gpus=run.psd_gpus)
    return run.launcher


def directory_for(run, dataset, method, concurrency):
    return sweep.point_dir(run.root, dataset, method, concurrency, load_for(run, concurrency))


def int_tuple(text):
    return tuple(int(value) for value in text.split(",") if value)


def split(text):
    return tuple(value.strip() for value in text.split(",") if value.strip())


def parse_args(argv=None, *, allow_unknown=False):
    parser = argparse.ArgumentParser(description=__doc__)

    what = parser.add_argument_group("what to measure")
    what.add_argument(
        "--methods",
        default="ar,standalone,eagle3,dflash,dflash-verify-cut",
        help="Comma-separated methods; remote verify cut variants accept -online individually",
    )
    what.add_argument("--datasets", default=",".join(sweep.DEFAULT_DATASETS))
    what.add_argument("--request-rate-divisor", type=int, default=4,
                      help="Legacy Poisson default C/divisor; ignored with --request-rate")
    what.add_argument("--repeats", type=int, default=1)
    what.add_argument("--seed", type=int, default=1)
    what.add_argument("--request-rate", type=lambda v: math.inf if v == "saturated" else float(v),
                      help="Offered requests/s; inf keeps the client concurrency cap saturated")
    what.add_argument("--num-requests", type=int,
                      help="Measured requests per point; default is 4 x concurrency")
    what.add_argument("--verify-cut-policy", choices=(*VERIFY_CUT_POLICIES, "all"),
                      help="Select a remote chain verify cut policy, or all")
    what.add_argument("--workload", choices=("individual", "adaserve"), default="individual",
                      help="Individual-dataset throughput sweep, or AdaServe mixed trace/SLO evaluation")
    what.add_argument("--request-rates", type=lambda text: tuple(float(v) for v in text.split(",")),
                      default=tuple(round(2.4 + .2 * i, 1) for i in range(10)),
                      help="RPS sweep for --workload adaserve")
    what.add_argument("--adaserve-trace", type=Path, default=BENCH / "dataset" / "adaserve_trace.json")
    what.add_argument("--adaserve-trace-rps", type=float, default=4.0,
                      help="Nominal RPS of the source artifact trace; timestamps scale by source/target RPS")
    what.add_argument("--trace-requests", type=int, default=0,
                      help="Use a prefix of the AdaServe trace; 0 replays all requests")
    what.add_argument("--baseline-requests", type=int, default=32)
    what.add_argument("--tbt-slo-ms", type=float,
                      help="Common per-request P99 TBT SLO in ms for the replay trace; replaces AdaServe mean-TPOT labels")
    what.add_argument("--slo-scale", type=float, default=1.0,
                      help="Scale every dataset's 1.2x low-load AR mean-TPOT SLO")
    what.add_argument("--slo-max-tokens", type=int, default=0,
                      help="Root-inclusive SLO-phase cap; 0 uses the policy default "
                           "(AdaServe: 1 + floor(1.2 B/n) positions)")
    what.add_argument("--slo-reserve-ratio", type=float, default=0.02,
                      help="Fraction of each step's verify positions held for cut-goodput rescues")
    what.add_argument("--slo-rescue-max", type=int, default=8,
                      help="Maximum concurrent cut-goodput rescue plans per verify batch")
    what.add_argument("--slo-rescue-extra", type=int, default=2,
                      help="Maximum extra verify positions a cut-goodput rescue plan holds")
    what.add_argument("--psd-cost-profile", type=Path,
                      help="Reuse a target chain verify cut profile; path may contain {concurrency} and {method}")
    what.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 for greedy; positive for sampling on supported methods; use a matching cost profile",
    )
    what.add_argument("--top-p", type=float, default=1.0)
    what.add_argument(
        "--concurrency", "--concurrencies",
        type=lambda text: [int(value) for value in text.split(",")],
        default="32,64,128",
    )
    what.add_argument("--standalone-draft-tokens", type=int, default=4)
    what.add_argument("--eagle3-draft-tokens", type=int, default=4)
    what.add_argument("--standalone-model", default="Qwen/Qwen3-0.6B")
    what.add_argument("--eagle3-model", default="AngelSlim/Qwen3-8B_eagle3")
    what.add_argument(
        "--dflash-model",
        default=os.getenv("DFLASH_DRAFT_MODEL", "deepseek-ai/dflash_qwen3_8b_block7"),
    )
    what.add_argument(
        "--dflash-draft-tokens",
        type=int,
        default=8,
        help="DFlash verify window including the anchor (block7 checkpoint: 8)",
    )
    what.add_argument(
        "--dflash-sps-table",
        type=Path,
        help="Profiled target/DFlash SPS table; required for dflash-verify-cut",
    )
    what.add_argument(
        "--verify-cut-metrics",
        action="store_true",
        help="Record verify-cut AUC/ECE/log-loss in verify_cut_metrics.json; optional overhead",
    )
    what.add_argument("--draft-cut", type=split, nargs="?", const=("on",),
                      help="Post-backbone draft cut for raw DFlash verify cut: off,on for a paired sweep")
    what.add_argument("--draft-cut-execution", type=split, metavar="eager,graph",
                      help="Run native adaptive vocabulary pruning eagerly or with segmented CUDA graphs")
    what.add_argument("--draft-cut-plan",
                      help="Native DFlash only: adaptive, calibrated (fixed B64), or K:P")
    what.add_argument("--draft-cut-mat-hint", type=float,
                      help="Relative MAT drop that triggers a more cautious comparison of TBO draft-cut plans")
    what.add_argument("--async_overlap", "--async-overlap", type=split, nargs="?",
                      const=("on",), metavar="MODE[,MODE]",
                      help="DFlash TBO with verify cut auxiliary scheduling: default (omit worker flag), off or on")
    what.add_argument("--tbo-verify-cut-objective", choices=["period"],
                      help="Compatibility flag: remote chain TBO verify cut uses G/max(V,D) by default")
    what.add_argument("--psd-draft-head", choices=("torch", "fused"),
                      help="Vocabulary reduction for remote chain DFlash")
    what.add_argument("--psd-dflash-backend", choices=("dflash", "dspark"),
                      help="PSD DFlash executor: dflash for z-lab b16; dspark for DeepSpec checkpoints (default)")
    what.add_argument("--target-kv-offload-fraction", type=float, default=0.,
                      help="Experimental committed target KV offload for chain TBO methods; 0 disables")
    what.add_argument(
        "--dflash-online-calibration",
        action="store_true",
        help="Enable online acceptance calibration for DFlash native/remote chain verify cut; "
        "append -online to result labels",
    )
    what.add_argument(
        "--dspark-model",
        default=os.getenv("DSPARK_DRAFT_MODEL", "deepseek-ai/dspark_qwen3_8b_block7"),
    )
    what.add_argument(
        "--dspark-draft-tokens",
        type=int,
        default=8,
        help="DSpark verify window including the anchor (block7 checkpoint: 8)",
    )
    what.add_argument(
        "--dspark-sps-table",
        type=Path,
        help="Profiled DSpark SPS cost table; required for dspark-verify-cut",
    )
    what.add_argument(
        "--dspark-confidence-sts",
        type=Path,
        help="Optional DSpark confidence calibration table",
    )
    what.add_argument(
        "--tree-budgets",
        type=int_tuple,
        default=(8, 16, 32),
        help="Root-inclusive node budgets; each expands into a distinct method",
    )
    what.add_argument("--tree-branch-cap", type=int, default=4)
    what.add_argument(
        "--tree-policy",
        choices=("best-first", "chain-preserving"),
        default="best-first",
    )
    what.add_argument(
        "--tree-cut-policy",
        choices=("uniform-prefix", "global"),
        default="uniform-prefix",
        help="Uniform prefix for stages 2/3; global is a separate PSD tree-cut ablation",
    )
    what.add_argument("--tree-calibration-a", type=float, default=1.0)
    what.add_argument("--tree-calibration-b", type=float, default=0.0)
    what.add_argument(
        "--tree-build-cuda-graph",
        action="store_true",
        help="Capture tree shaping; target tree verification uses decode CUDA Graphs by default",
    )
    what.add_argument(
        "--tree-cost-table",
        type=Path,
        help="Native tree profile for a single drafter; rejects legacy chain tables",
    )
    what.add_argument("--dflash-tree-cost-table", type=Path)
    what.add_argument("--dspark-tree-cost-table", type=Path)

    where = parser.add_argument_group("where the engines run")
    where.add_argument(
        "--target-model", "--model", default=os.getenv("TARGET_MODEL", "Qwen/Qwen3-8B")
    )
    where.add_argument("--gpus", default=os.getenv("GPUS", "0,1"))
    where.add_argument("--psd-gpus", help="Optional target GPU override for PSD methods (equal-GPU comparisons)")
    where.add_argument("--draft-gpus", default=os.getenv("DRAFT_GPUS"))
    where.add_argument("--draft-host", default=os.getenv("DRAFT_HOST", "local"))
    where.add_argument("--draft-repo")
    where.add_argument("--draft-python")
    where.add_argument("--target-address")
    where.add_argument("--target-iface")
    where.add_argument("--draft-iface")
    where.add_argument("--target-hca")
    where.add_argument("--draft-hca")
    where.add_argument("--http-port", type=int, default=31000)
    where.add_argument("--transport-port", type=int, default=32580)
    where.add_argument("--local-port", type=int, default=32600)
    where.add_argument("--draft-local-port", type=int)

    limits = parser.add_argument_group("limits")
    limits.add_argument(
        "--max-tokens", type=int, default=int(os.getenv("MAX_TOKENS", "1024"))
    )
    limits.add_argument(
        "--prompt-max-tokens",
        type=int,
        default=int(os.getenv("PROMPT_MAX_TOKENS", "0")),
        help="0 preserves full input prompts; positive values enable truncation",
    )
    limits.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=False)
    limits.add_argument("--mem-fraction-static", type=float)
    limits.add_argument("--chunked-prefill-size", type=int,
                        help="Native prefill token chunk size; -1 disables chunking; unset uses engine default")
    limits.add_argument("--psd-target-mem-fraction-static", type=float,
                        help="PSD target-only override; otherwise use --mem-fraction-static")
    limits.add_argument("--psd-draft-mem-fraction-static", type=float,
                        help="PSD draft-only override; otherwise use --mem-fraction-static")
    limits.add_argument("--psd-prefill-token-budget", type=int,
                        help="PSD prefill batch token budget (default 8192); one prompt may exceed it")
    limits.add_argument("--psd-pending-packet-mib", type=int,
                        help="PSD buffered features per lane in MiB (default 1024); flush before growing past it")
    limits.add_argument("--startup-timeout", type=int, default=600)
    limits.add_argument("--case-timeout", type=int, default=3600)
    limits.add_argument("--request-timeout-s", type=float, default=1800)
    limits.add_argument("--cooldown-s", type=float, default=10)
    limits.add_argument("--warmup-requests", type=int, default=4,
                        help="Additional dataset entries for untimed warmup; 0 disables")
    limits.add_argument("--warmup-max-tokens", type=int, default=32)
    limits.add_argument("--warmup-concurrency", type=int, default=1,
                        help="Concurrent warmup requests; 0 uses the measured concurrency")
    limits.add_argument(
        "--auto-profile-contexts", type=int_tuple, default=(128, 512, 2048)
    )
    limits.add_argument("--auto-profile-samples", type=int, default=3)
    limits.add_argument("--auto-overlap-margin", type=float, default=1.0)
    from sglang.srt.speculative.psd_tbo.pre_draft_budget import parse_branch_setting

    limits.add_argument("--pre-draft-branches", type=parse_branch_setting, default="auto",
                        help="auto fits the most branches into verify time; an integer fixes the count")
    limits.add_argument("--sbo-spectre-retry-fail-ratio", default="auto")
    limits.add_argument("--sbo-spectre-retry-min-count", type=int, default=4)
    limits.add_argument(
        "--sbo-spectre-eagle-feature-policy",
        choices=["rollback", "confirmed"],
        default="rollback",
    )
    limits.add_argument("--disable-target-cuda-graph", action="store_true")
    limits.add_argument("--disable-draft-cuda-graph", action="store_true")

    control = parser.add_argument_group("run control")
    control.add_argument("--dataset-dir", type=Path, default=sweep.DEFAULT_DATASET_DIR)
    control.add_argument("--output-root", type=Path, default=os.getenv("OUTPUT_ROOT"))
    control.add_argument("--hf-hub-offline", default=os.getenv("HF_HUB_OFFLINE", "1"))
    control.add_argument(
        "--resume", action="store_true", help="skip points already measured"
    )
    control.add_argument("--repeat-subdir", default="", help=argparse.SUPPRESS)
    control.add_argument("--no-plot", action="store_true")
    control.add_argument("--dry-run", action="store_true")

    if allow_unknown:
        args, remaining = parser.parse_known_args(argv)
    else:
        args = parser.parse_args(argv)
    if args.request_rate is not None and (math.isnan(args.request_rate) or args.request_rate <= 0):
        parser.error("--request-rate must be positive (inf is allowed)")
    if args.num_requests is not None and args.num_requests < 1:
        parser.error("--num-requests must be positive")
    if args.repeats < 1 or args.request_rate_divisor < 1 or args.max_tokens < 1 or args.prompt_max_tokens < 0:
        parser.error("repeat counts, rate divisor and output cap must be positive; prompt cap must be nonnegative")
    if args.repeat_subdir not in ("", "compare"):
        parser.error("repeat-subdir only supports the legacy 'compare' layout")
    args.methods = split(args.methods)
    args.datasets = split(args.datasets)
    if args.async_overlap is not None and (
        not args.async_overlap or not set(args.async_overlap) <= {"default", "off", "on"}
        or {"default", "off"} <= set(args.async_overlap)
        or len(args.async_overlap) != len(set(args.async_overlap))
    ):
        parser.error("--async_overlap accepts default or off as baseline, and on, each at most once")
    try:
        args.methods = sweep.select_verify_cut_policy(args.methods, args.verify_cut_policy)
    except ValueError as error:
        parser.error(str(error))
    if not args.methods or not args.datasets:
        parser.error("methods and datasets must be nonempty")
    if len(set(args.concurrency)) != len(args.concurrency) or len(set(args.datasets)) != len(args.datasets):
        parser.error("datasets and concurrency must not contain duplicates")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if any(name in ("pre_draft", "pre_draft+verify-cut") for name in args.methods):
        from sglang.srt.speculative.psd_tbo.pre_draft_budget import branch_grid

        try:
            branch_grid(args.dflash_draft_tokens, args.pre_draft_branches)
        except ValueError as exc:
            parser.error(str(exc))
    if args.warmup_requests < 0 or args.warmup_concurrency < 0 or args.warmup_max_tokens < 1:
        parser.error("warmup requests/concurrency must be nonnegative and tokens positive")
    if not args.concurrency or any(c < 1 for c in args.concurrency):
        parser.error("concurrency must contain positive integers")
    if args.slo_max_tokens < 0:
        parser.error("SLO max-tokens must be nonnegative")
    if (not math.isfinite(args.target_kv_offload_fraction)
            or not 0 <= args.target_kv_offload_fraction <= 1):
        parser.error("target KV offload fraction must be finite and in [0, 1]")
    if args.chunked_prefill_size is not None and (args.chunked_prefill_size == 0 or args.chunked_prefill_size < -1):
        parser.error("chunked prefill size must be positive or -1")
    if args.psd_prefill_token_budget is not None and args.psd_prefill_token_budget < 1:
        parser.error("PSD prefill token budget must be positive")
    if args.psd_pending_packet_mib is not None and not 1 <= args.psd_pending_packet_mib <= 1024:
        parser.error("PSD pending packet budget must be in [1, 1024] MiB")
    for name in ("mem_fraction_static", "psd_target_mem_fraction_static", "psd_draft_mem_fraction_static"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or not 0 < value < 1):
            parser.error(f"--{name.replace('_', '-')} must be finite and in (0, 1)")
    if args.tbt_slo_ms is not None:
        if not math.isfinite(args.tbt_slo_ms) or args.tbt_slo_ms <= 0:
            parser.error("--tbt-slo-ms must be finite and positive")
        if args.workload != "adaserve":
            parser.error("--tbt-slo-ms requires --workload adaserve")
        if any(sweep.cut_family(name)[1] in sweep.SLO_CUT_POLICIES for name in args.methods):
            parser.error("SLO verify cut policies optimize mean TPOT, not P99 TBT; use the baseline methods for TBT evaluation")
        if args.slo_scale != 1.0:
            parser.error("--tbt-slo-ms replaces the mean-TPOT scale; omit --slo-scale")
    if any(sweep.cut_family(name)[1] in sweep.SLO_CUT_POLICIES for name in args.methods) and args.workload != "adaserve":
        parser.error("SLO verify cut methods require --workload adaserve")
    if (not args.request_rates or any(not math.isfinite(q) or q <= 0 for q in args.request_rates)
            or not math.isfinite(args.adaserve_trace_rps) or args.adaserve_trace_rps <= 0
            or args.trace_requests < 0 or args.baseline_requests < 1
            or not math.isfinite(args.slo_scale) or args.slo_scale <= 0):
        parser.error("invalid AdaServe rate/reference/SLO setting")
    if (
        not math.isfinite(args.tree_calibration_a)
        or args.tree_calibration_a <= 0
        or not math.isfinite(args.tree_calibration_b)
    ):
        parser.error("tree calibration requires finite a > 0 and finite b")
    return (args, remaining) if allow_unknown else args


def method_options(args):
    return sweep.MethodOptions(
        standalone_draft_tokens=args.standalone_draft_tokens,
        eagle3_draft_tokens=args.eagle3_draft_tokens,
        standalone_model=args.standalone_model,
        eagle3_model=args.eagle3_model,
        dflash_draft_tokens=args.dflash_draft_tokens,
        dflash_model=args.dflash_model,
        psd_dflash_backend=args.psd_dflash_backend,
        dflash_sps_table=args.dflash_sps_table,
        dflash_online_calibration=args.dflash_online_calibration,
        tbo_verify_cut_objective=args.tbo_verify_cut_objective,
        async_overlap=args.async_overlap,
        draft_cut=args.draft_cut, draft_cut_plan=args.draft_cut_plan,
        draft_cut_mat_hint=args.draft_cut_mat_hint,
        draft_cut_execution=args.draft_cut_execution,
        slo_max_tokens=args.slo_max_tokens,
        slo_reserve_ratio=args.slo_reserve_ratio,
        slo_rescue_max=args.slo_rescue_max,
        slo_rescue_extra=args.slo_rescue_extra,
        target_kv_offload_fraction=args.target_kv_offload_fraction,
        verify_cut_metrics=args.verify_cut_metrics,
        dspark_draft_tokens=args.dspark_draft_tokens,
        dspark_model=args.dspark_model,
        dspark_sps_table=args.dspark_sps_table,
        dspark_confidence_sts=args.dspark_confidence_sts,
        tree_budgets=args.tree_budgets,
        tree_branch_cap=args.tree_branch_cap,
        tree_policy=args.tree_policy,
        tree_cut_policy=args.tree_cut_policy,
        tree_calibration_a=args.tree_calibration_a,
        tree_calibration_b=args.tree_calibration_b,
        tree_build_cuda_graph=args.tree_build_cuda_graph,
        dflash_tree_cost_table=args.dflash_tree_cost_table or args.tree_cost_table,
        dspark_tree_cost_table=args.dspark_tree_cost_table or args.tree_cost_table,
        target_model=args.target_model,
        target_tp=len(args.gpus.split(",")),
    )


def dataset_prompt_capacity(args):
    """Size PSD buffers from full prepared inputs without truncating requests."""
    if args.prompt_max_tokens:
        return args.prompt_max_tokens
    maximum = 0
    tokenizer = None
    from benchmark_client import render_prompt
    for name in args.datasets:
        path = args.dataset_dir / sweep.DATASETS[name]
        if not path.is_file():
            raise FileNotFoundError(f"Prepare full-length datasets first: {path}")
        for row in sweep._prompts(path):
            size = row.get("prompt_tokens")
            if not isinstance(size, int) or size < 1:
                if tokenizer is None:
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained(
                        args.target_model, local_files_only=args.hf_hub_offline == "1")
                if row.get("rendered_prompt"):
                    size = len(tokenizer.encode(row["rendered_prompt"], add_special_tokens=False))
                else:
                    messages = row.get("messages") or [dict(role="user", content=row["turns"][0])]
                    _, _, size = render_prompt(tokenizer, messages, 0)
            maximum = max(maximum, size)
    if maximum < 1:
        raise ValueError("No nonempty input prompts found")
    return maximum


def launcher_for(args, options):
    return launch.LaunchSettings(
        target_model=args.target_model,
        draft_model=options.dflash_model,
        draft_tokens=options.dflash_draft_tokens,
        max_tokens=args.max_tokens,
        prompt_max_tokens=args.prompt_max_tokens,
        prompt_capacity=dataset_prompt_capacity(args),
        ignore_eos=args.ignore_eos,
        gpus=args.gpus,
        draft_gpus=args.draft_gpus,
        http_port=args.http_port,
        transport_port=args.transport_port,
        local_port=args.local_port,
        draft_local_port=args.draft_local_port,
        mem_fraction_static=args.mem_fraction_static,
        chunked_prefill_size=args.chunked_prefill_size,
        psd_target_mem_fraction_static=args.psd_target_mem_fraction_static,
        psd_draft_mem_fraction_static=args.psd_draft_mem_fraction_static,
        psd_prefill_token_budget=args.psd_prefill_token_budget,
        psd_pending_packet_mib=args.psd_pending_packet_mib,
        psd_draft_head=args.psd_draft_head,
        startup_timeout=args.startup_timeout,
        case_timeout=args.case_timeout,
        request_timeout_s=args.request_timeout_s,
        cooldown_s=args.cooldown_s,
        auto_profile_contexts=args.auto_profile_contexts,
        auto_profile_samples=args.auto_profile_samples,
        auto_overlap_margin=args.auto_overlap_margin,
        psd_cost_profile=args.psd_cost_profile,
        pre_draft_branches=args.pre_draft_branches,
        sbo_spectre_retry_fail_ratio=args.sbo_spectre_retry_fail_ratio,
        sbo_spectre_retry_min_count=args.sbo_spectre_retry_min_count,
        sbo_spectre_eagle_feature_policy=args.sbo_spectre_eagle_feature_policy,
        draft_host=args.draft_host,
        draft_repo=args.draft_repo,
        draft_python=args.draft_python,
        target_address=args.target_address,
        target_iface=args.target_iface,
        draft_iface=args.draft_iface,
        target_hca=args.target_hca,
        draft_hca=args.draft_hca,
        disable_target_cuda_graph=args.disable_target_cuda_graph,
        disable_draft_cuda_graph=args.disable_draft_cuda_graph,
        hf_hub_offline=args.hf_hub_offline,
        temperature=args.temperature,
        top_p=args.top_p,
        warmup_requests=args.warmup_requests,
        warmup_max_tokens=args.warmup_max_tokens,
        warmup_concurrency=args.warmup_concurrency,
    )


def build_run(args):
    """Resolve the datasets, then freeze everything the point loop needs."""
    options = method_options(args)
    needed = (args.num_requests or max(4 * c for c in args.concurrency)) + args.warmup_requests
    root = args.output_root or sweep.default_root(args.target_model)
    datasets = {
        name: prepare_dataset(args, root, name, needed, dry_run=args.dry_run)
        for name in args.datasets
    }
    return Run(root=root, launcher=launcher_for(args, options), datasets=datasets,
        request_rate=args.request_rate, num_requests=args.num_requests,
        request_rate_divisor=args.request_rate_divisor, psd_gpus=args.psd_gpus, seed=args.seed)


def prepare_dataset(args, root, name, needed, *, dry_run):
    """Point the client at a file holding at least `needed` prompts."""
    if name not in sweep.DATASETS:
        raise SystemExit(
            f"unknown dataset {name!r}; known: {', '.join(sweep.DATASETS)}"
        )
    source = args.dataset_dir / sweep.DATASETS[name]
    if not source.is_file():
        raise SystemExit(f"missing dataset file: {source}")
    return sweep.prepare(
        name,
        source,
        root / "datasets" / f"n{needed}_warm{args.warmup_requests}" / source.name,
        needed,
        dry_run=dry_run,
        warmup_count=args.warmup_requests,
    )


def run_point(run, dataset, method, concurrency, directory):
    """One measurement: engines up, client driven to completion, artifacts written."""
    directory.mkdir(parents=True, exist_ok=True)
    settings = settings_for(run, method)
    with launch.start(
        method, settings, concurrency=concurrency, directory=directory
    ) as engines:
        client = launch.client_command(
            method,
            settings,
            dataset=run.datasets[dataset],
            concurrency=concurrency,
            directory=directory,
            ignore_eos=settings.ignore_eos,
            point=load_for(run, concurrency), seed=run.seed,
        )
        with (directory / "command.sh").open("a") as handle:
            handle.write(launch.format_command(client) + "\n")
        launch.run_client(
            client, engines, timeout=settings.case_timeout, directory=directory
        )
        if method.execution_mode in ("psd_tbo", "pre_draft", "sbo_spectre"):
            capture_diagnostics(engines.url, directory)
        if method.engine == "sglang" and method.draft_algorithm in ("dflash", "dspark"):
            capture_dspark_info(engines.url, directory)


def capture_diagnostics(url, directory):
    """Keep single-batch scheduling and recovery decisions beside the results."""
    with urlopen(f"{url}/diagnostics", timeout=30) as response:
        payload = json.load(response)
    (directory / "engine_diagnostics.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    return payload


def capture_dspark_info(url, directory):
    """Preserve runtime counters and optional DSpark core records before shutdown."""
    with urlopen(f"{url}/server_info", timeout=30) as response:
        payload = json.load(response)
    (directory / "dspark_server_info.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    metrics = [
        s.get("verify_cut_metrics", s.get("cut_metrics"))
        for s in payload.get("internal_states", [])
        if s.get("verify_cut_metrics", s.get("cut_metrics"))
    ]
    if metrics:
        (directory / "verify_cut_metrics.json").write_text(
            json.dumps({
                "per_dp_rank": metrics,
                "includes_warmup": any(m.get("includes_warmup", True) for m in metrics),
            }, indent=2)
            + "\n"
        )


def print_plan(run, points):
    """The exact processes a run would start, in the order it would start them."""
    for dataset, method, concurrency in points:
        directory = directory_for(run, dataset, method, concurrency)
        print(f"[{canonical_label(method.name)}] C={concurrency}, output={directory}", flush=True)
        commands = [
            *launch.commands(method, settings_for(run, method), concurrency, directory=directory),
            launch.client_command(
                method,
                settings_for(run, method),
                dataset=run.datasets[dataset],
                concurrency=concurrency,
                directory=directory,
                ignore_eos=run.launcher.ignore_eos,
                point=load_for(run, concurrency), seed=run.seed,
            ),
        ]
        for command in commands:
            print(f"{command.role}: {launch.format_command(command)}", flush=True)


def reusable_point(run, dataset, method, concurrency, directory, fingerprint):
    identity_path = directory / "point.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != fingerprint:
        raise ValueError(f"Point configuration changed: {directory}; use a new output root")
    if sweep.done(directory, method) and identity_path.exists():
        from report import validate_case
        try:
            rows = json.loads(sweep.summary_path(directory, method).read_text())
            if len(rows) != 1:
                raise ValueError("expected one load point per directory")
            validate_case(rows[0], directory, run.launcher.max_tokens,
                          point_record(run, dataset, method, concurrency),
                          ignore_eos=run.launcher.ignore_eos, method_args=method.args)
        except (ValueError, KeyError, TypeError, OSError) as error:
            print(f"rerun invalid point: {directory}: {error}", flush=True)
        else:
            return True
    return False


def run_points(run, points, *, resume):
    """Measure each point, isolating failures so one bad point cannot stop the rest."""
    points = list(points)
    failures = []
    for dataset, method, concurrency in points:
        directory = directory_for(run, dataset, method, concurrency)
        fingerprint = point_identity(run, dataset, method, concurrency)
        identity_path = directory / "point.json"
        if resume and reusable_point(run, dataset, method, concurrency, directory, fingerprint):
            print(f"skip: {directory}", flush=True)
            continue
        if not resume and identity_path.exists() and json.loads(identity_path.read_text()) != fingerprint:
            raise ValueError(f"Point configuration changed: {directory}; use a new output root")
        print(f"[{canonical_label(method.name)}] C={concurrency}, output={directory}", flush=True)
        directory.mkdir(parents=True, exist_ok=True)
        identity_path.write_text(json.dumps(fingerprint, indent=2) + "\n")
        # A failed rerun must never leave a previously successful summary usable.
        sweep.summary_path(directory, method).unlink(missing_ok=True)
        (directory / "engine_diagnostics.json").unlink(missing_ok=True)
        try:
            run_point(run, dataset, method, concurrency, directory)
            (directory / "FAILED").unlink(missing_ok=True)
        except Exception as error:  # noqa: BLE001 - reported, then the sweep goes on
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "FAILED").write_text(f"{error}\n")
            failures.append(f"{directory}: {error}")
            print(f"FAILED: {error}", file=sys.stderr, flush=True)
        finally:
            tag_gpu_count(directory, method, settings_for(run, method))
    return failures


def tag_gpu_count(directory, method, settings):
    """Record the GPU budget and server-side concurrency beside client metrics."""
    path = sweep.summary_path(directory, method)
    if not path.is_file():
        return
    rows = json.loads(path.read_text())
    diagnostics = directory / "engine_diagnostics.json"
    runtime = canonical_fields(json.loads(diagnostics.read_text())) if diagnostics.is_file() else {}
    counters = runtime.get("draft_cut_counts")
    if method.engine == "sglang" and (directory / "verify_cut_metrics.json").exists():
        native = json.loads((directory / "verify_cut_metrics.json").read_text())["per_dp_rank"][0]
        counters = canonical_fields(native).get("draft_cut_counts")
    for row in rows:
        probe_flag = "--speculative-dflash-draft-cut" if method.engine == "sglang" else "--draft-cut"
        if probe_flag in method.args and counters is not None:
            row["draft_cut"] = method.args[method.args.index(probe_flag) + 1]
            row.update({f"draft_cut_{key}": value for key, value in counters.items()})
        row["num_gpus"] = launch.gpu_count(method, settings)
        row["output_throughput_per_gpu_tok_s"] = row["output_throughput_tok_s"] / row["num_gpus"]
        for quantile in ("p90", "p99"):
            value = row.get(f"tpot_{quantile}_s")
            row[f"tpot_{quantile}_ms"] = None if value is None else value * 1000
        for source, destination in (
            ("verify_cut_objective", "verify_cut_objective"),
            ("verify_cut_policy", "verify_cut_policy"),
            ("async_overlap", "async_overlap"),
            ("aux_exposed_steps", "aux_exposed_steps"),
            ("aux_staged_steps", "aux_staged_steps"),
            ("aux_deferred_handoffs", "aux_deferred_handoffs"),
            ("peak_active_requests", "server_peak_active_requests"),
            ("mean_active_requests_while_busy", "server_mean_active_requests_while_busy"),
            ("mean_verify_batch_size", "mean_verify_batch_size"),
            ("lane_count", "lane_count"),
            ("kv_token_capacity", "kv_token_capacity"),
            ("peak_kv_reserved_tokens", "peak_kv_reserved_tokens"),
            ("kv_admission_blocked_checks", "kv_admission_blocked_checks"),
        ):
            if source in runtime:
                row[destination] = runtime[source]
    path.write_text(json.dumps(rows, indent=2) + "\n")


def collect(root, datasets):
    """Fold every point's summary under `root` into one row per load point."""
    rows = []
    for path in sorted(root.glob("*/*/*/*_summary.json")):
        if (path.parent / "FAILED").exists():
            continue
        dataset, label = path.relative_to(root).parts[:2]
        if dataset not in datasets:
            continue
        for row in json.loads(path.read_text()):
            if row.get("completed") != row.get("num_requests"):
                continue
            rows.append({**canonical_fields(row), "dataset": dataset,
                         "label": canonical_label(row.get("label", label))})
    return rows


def write_csv(path, rows):
    if not rows:
        raise SystemExit(f"no summaries found under {path.parent}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}", flush=True)


def plot(csv_path):
    subprocess.run(
        [sys.executable, str(BENCH / "plot_performance.py"), str(csv_path)],
        check=False,
    )


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_value(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, float) and math.isinf(value):
        return "saturated"
    if isinstance(value, dict):
        # Optional placement overrides must not invalidate existing manifests
        # when unused. Explicit overrides remain part of the run identity.
        optional = {"psd_target_mem_fraction_static", "psd_draft_mem_fraction_static",
                    "async_overlap", "draft_cut", "draft_cut_plan", "draft_cut_mat_hint",
                    "draft_cut_execution", "psd_dflash_backend", "psd_prefill_token_budget",
                    "psd_pending_packet_mib",
                    "chunked_prefill_size", "psd_draft_head"}
        return {k: json_value(v) for k, v in value.items()
                if k not in optional or v is not None}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, msgspec.Struct):
        return json_value({k: getattr(value, k) for k in value.__struct_fields__})
    return value


def point_record(run, dataset, method, concurrency):
    settings = settings_for(run, method)
    point = load_for(run, concurrency)
    return dict(dataset=dataset, label=method.name, max_concurrency=concurrency,
        num_requests=point.num_requests,
        request_rate_rps=None if math.isinf(point.request_rate_rps) else point.request_rate_rps,
        arrival_process=run.arrival_process or ("saturated" if math.isinf(point.request_rate_rps) else "poisson"),
        num_gpus=launch.gpu_count(method, settings), engine=method.engine,
        execution_mode=method.execution_mode, target_tp=launch.target_tp(settings))


def identity_hash(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def point_identity(run, dataset, method, concurrency):
    settings = settings_for(run, method)
    profiles = {arg: file_hash(arg) for arg in method.args if Path(arg).is_file()}
    if method.engine == "psd" and switch_mode(method.name, "draft_cut") == "on":
        source = launch.REPO / "python/sglang/srt/speculative/psd_tbo"
        for name in ("online_draft_cut.py", "scheduler.py", "model.py", "cuda_graph.py"):
            profiles[name] = file_hash(source / name)
    if method.engine == "sglang" and switch_mode(method.name, "draft_cut") == "on":
        if "--speculative-dflash-draft-cut-plan" in method.args and method.args[
            method.args.index("--speculative-dflash-draft-cut-plan") + 1
        ] == "adaptive":
            source = launch.REPO / "python/sglang/srt/speculative"
            for name in ("dflash_probe_graph.py", "dflash_draft_probe.py",
                         "draft_distribution_confidence.py", "dspark_components/dspark_worker_v2.py"):
                profiles[name] = file_hash(source / name)
            key = "SGLANG_DFLASH_DRAFT_CUT_GRAPH"
            profiles[key] = dict(method.env).get(key, os.environ.get(key, "1"))

    profile = launch.cost_profile_path(method, settings, concurrency)
    if profile is not None:
        profiles[str(profile)] = file_hash(profile)
    return json_value(dict(schema=1, dataset=dataset,
        dataset_sha256=file_hash(run.datasets[dataset]), method=method, launcher=settings,
        profiles=profiles, load=vars(load_for(run, concurrency)), seed=run.seed, ignore_eos=settings.ignore_eos))


def config_values(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    known, remaining = parser.parse_known_args(argv)
    if known.config is None:
        return {}, remaining
    path = known.config.expanduser().resolve()
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    unknown = set(config) - {"benchmark", "prepare", "profile"}
    if unknown:
        raise ValueError(f"Unknown TOML sections: {sorted(unknown)}")
    # TOML paths are portable across working directories. Remote paths stay remote.
    path_keys = {"dataset-dir", "output-root", "output", "adaserve-trace", "psd-cost-profile",
                 "dflash-sps-table", "dspark-sps-table", "dspark-confidence-sts",
                 "tree-cost-table", "dflash-tree-cost-table", "dspark-tree-cost-table"}
    for section in config.values():
        for key in section:
            if key in path_keys:
                section[key] = str((path.parent / Path(section[key]).expanduser()).resolve())
    sources = config.get("prepare", {}).get("sources", {})
    for name, source in sources.items():
        sources[name] = str((path.parent / Path(source).expanduser()).resolve())
    return config, remaining


def cli_values(options):
    """Let the existing argparse parsers own types, choices and unknown-key errors."""
    result = []
    for key, value in options.items():
        flag = "--" + key
        if isinstance(value, bool):
            if value:
                result.append(flag)
            elif key == "ignore-eos":
                result.append("--no-ignore-eos")
        elif isinstance(value, list):
            result.extend((flag, ",".join(map(str, value))))
        elif isinstance(value, (str, int, float)):
            result.extend((flag, str(value)))
        else:
            raise ValueError(f"Unsupported TOML value for {key}")
    return result


def validate_profiles(args, methods):
    if any(m.engine == "sglang" and m.draft_algorithm == "dflash"
           and "--speculative-dflash-verify-cut-mode" in m.args for m in methods):
        from profile_dspark_sps import validate_table
        validate_table(args.dflash_sps_table, target_model=args.target_model,
            draft_model=args.dflash_model, draft_tokens=args.dflash_draft_tokens,
            target_tp=len(args.gpus.split(",")), batch_sizes=args.concurrency,
            temperature=args.temperature, top_p=args.top_p)
    settings = launcher_for(args, method_options(args))
    run = Run(root=Path(), launcher=settings, datasets={}, psd_gpus=args.psd_gpus)
    for method in methods:
        settings = settings_for(run, method)
        for concurrency in args.concurrency:
            path = launch.cost_profile_path(method, settings, concurrency)
            if path is not None:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing cost profile: {path}; run profile --config CONFIG first")
                validate_psd_profile(json.loads(path.read_text()), method, settings, concurrency)


def psd_profile_binding(method, settings):
    # Physical placement and sampling are absent from the worker's original table.
    # Keep them in the same JSON; no separate manifest/cache protocol is needed.
    keys = ("gpus", "draft_gpus", "draft_host", "target_address", "target_iface",
            "draft_iface", "target_hca", "draft_hca", "mem_fraction_static",
            "disable_target_cuda_graph", "disable_draft_cuda_graph", "temperature", "top_p",
            "auto_profile_contexts", "auto_profile_samples")
    overrides = ("psd_target_mem_fraction_static", "psd_draft_mem_fraction_static",
                 "psd_prefill_token_budget", "psd_pending_packet_mib", "psd_draft_head")
    keys += tuple(key for key in overrides if getattr(settings, key) is not None)
    # Verify cut uses the same isolated model timings under each auxiliary schedule.
    model_args = launch.cost_profile_method(method).args
    return json_value(dict(settings={key: getattr(settings, key) for key in keys},
                           method_args=model_args))


def validate_psd_profile(profile, method, settings, concurrency):
    from sglang.srt.speculative.psd_tbo.dcut import CostModel
    CostModel(profile)
    expected = dict(target_model=settings.target_model,
        draft_model=method.draft_model or settings.draft_model,
        draft_algorithm=method.draft_algorithm,
        block_size=method.draft_tokens or settings.draft_tokens,
        target_tp=launch.target_tp(settings), execution_mode=method.execution_mode,
        microbatch=concurrency if method.execution_mode == "pre_draft" else (concurrency + 1) // 2,
        context_capacity=launch._context_capacity(settings, method))
    if method.execution_mode == "pre_draft":
        from sglang.srt.speculative.psd_tbo.pre_draft_budget import branch_grid

        grid = branch_grid(expected["block_size"], settings.pre_draft_branches)
        expected.update(pre_draft_branches=settings.pre_draft_branches,
                        pre_draft_branch_grid=grid,
                        draft_query_width=expected["block_size"] * (grid[-1] + 1))
    flag = "--target-kv-offload-fraction"
    fraction = float(method.args[method.args.index(flag) + 1]) if flag in method.args else 0.
    if fraction or "target_kv_offload_fraction" in profile:
        expected.update(target_kv_offload_fraction=fraction,
                        target_kv_offload_revision=1 if fraction else 0)
    if fraction:
        expected["target_kv_offload_instrumentation"] = dict(
            validation=os.getenv("SGLANG_PSD_KV_OFFLOAD_VALIDATE", "0") == "1",
            layer_timing=os.getenv("SGLANG_PSD_KV_OFFLOAD_PROFILE", "0") == "1")
    if "benchmark_binding" in profile:
        expected["benchmark_binding"] = psd_profile_binding(method, settings)
    for key, value in expected.items():
        saved = profile.get(key)
        if key == "benchmark_binding" and isinstance(saved, dict):
            aliases = {"--dcut": "--verify-cut", "--cut-policy": "--verify-cut-policy",
                       "--tbo-cut-objective": "--tbo-verify-cut-objective"}
            saved = {**saved, "method_args": [aliases.get(arg, arg)
                      for arg in saved.get("method_args", ())]}
        if saved != value:
            raise ValueError(f"PSD cost profile {key} mismatch; reprofile with the current configuration")
    # The worker also checks the actual captured CUDA graph grid after model init.


def profile_psd(args, *, reuse):
    # Do not construct native verify cut methods here: their table may not exist yet.
    names = [name for name in args.methods
             if name in ("pre_draft", "pre_draft+verify-cut") or ("-tbo" in name and "tree" not in name)]
    options = msgspec.structs.replace(method_options(args), draft_cut_plan=None, draft_cut_execution=None)
    methods = [m for m in sweep.methods(names, options) if launch.uses_psd_cost_profile(m, args.pre_draft_branches)]
    if not methods:
        print("No remote verify cut methods selected for profiling.", flush=True)
        return 0
    run = Run(root=Path(), datasets={}, launcher=launcher_for(args, method_options(args)),
              psd_gpus=args.psd_gpus)
    jobs = {}
    for method in methods:
        method = launch.cost_profile_method(method)
        settings = settings_for(run, method)
        launch.validate(method.engine, settings)
        for concurrency in args.concurrency:
            path = launch.cost_profile_path(method, settings, concurrency)
            if path is None:
                raise ValueError("Remote profiling requires --psd-cost-profile; use {concurrency} for a sweep")
            binding = (method, settings, concurrency)
            if path in jobs and jobs[path] != binding:
                raise ValueError(f"Several profiles map to {path}; include {{concurrency}} and/or {{method}} in --psd-cost-profile")
            jobs[path] = binding
    for path, (method, settings, concurrency) in jobs.items():
        if path.exists():
            if not reuse:
                raise FileExistsError(f"Cost profile exists: {path}; use --reuse or choose another path")
            validate_psd_profile(json.loads(path.read_text()), method, settings, concurrency)
            print(f"Reusing remote profile: {path}", flush=True)
            continue
        work = path.with_suffix(".profile")
        # Reuse the worker's existing calibration and diagnostics, without a client.
        calibration_settings = msgspec.structs.replace(settings, psd_cost_profile=None)
        print(f"Profile {method.name}, C={concurrency}: {path}", flush=True)
        if args.dry_run:
            for command in launch.commands(method, calibration_settings, concurrency, directory=work):
                print(launch.format_command(command), flush=True)
            continue
        with launch.start(method, calibration_settings, concurrency=concurrency, directory=work) as engines:
            profile = capture_diagnostics(engines.url, work)["cost_profile"]
            validate_psd_profile(profile, method, settings, concurrency)
            profile["benchmark_binding"] = psd_profile_binding(method, settings)
            with path.open("x") as handle:
                handle.write(json.dumps(profile, indent=2) + "\n")
        print(f"Saved remote profile: {path}", flush=True)
    return 0


def profile_command(config, argv):
    benchmark, options = config.get("benchmark", {}), dict(config.get("profile", {}))
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--kind", choices=("all", "chain", "tbo", "tree"),
                        default=options.pop("kind", "chain"))
    parser.add_argument("--reuse", action=argparse.BooleanOptionalAction,
                        default=options.pop("reuse", False))
    selected, remaining = parser.parse_known_args(argv)
    if selected.kind == "tree":
        from profile_block_tree import main as profile
        return profile(remaining)
    from profile_dspark_sps import main as profile_native
    shared_keys = ("target-model", "gpus", "temperature", "top-p",
                   "mem-fraction-static", "chunked-prefill-size", "hf-hub-offline", "startup-timeout", "case-timeout")
    shared = {key: benchmark[key] for key in shared_keys if key in benchmark}
    shared.update({out: benchmark[key] for key, out in (
        ("dflash-model", "draft-model"), ("dflash-draft-tokens", "draft-tokens"),
        ("dflash-sps-table", "output"), ("http-port", "port")) if key in benchmark})
    if selected.kind == "chain":
        return profile_native(cli_values({**shared, **options, "reuse": selected.reuse}) + remaining)
    if "--help" in remaining or "-h" in remaining:
        parser.print_help()
        print("all: native chain + selected remote chain verify-cut methods; tbo: remote only.\n"
              "Uses run's model, placement, --methods and --concurrency flags.\n"
              "Native draft-cut options come from [profile] or CLI (see --kind chain --help).\n"
              "--dry-run prints launches; --reuse skips matching saved profiles.")
        return 0
    common_options = {key: options[key] for key in (*shared_keys, "repeats") if key in options}
    args, native_flags = parse_args(cli_values({**benchmark, **common_options}) + remaining, allow_unknown=True)
    if selected.kind == "tbo" and native_flags:
        raise ValueError(f"Unknown remote profile arguments: {' '.join(native_flags)}")
    if selected.kind == "all":
        # Common CLI overrides apply to both engines; native-only flags still use
        # the existing native profiler's parser and measurement implementation.
        shared.update({key: getattr(args, key.replace("-", "_")) for key in shared_keys
                       if getattr(args, key.replace("-", "_")) is not None})
        shared.update({"draft-model": args.dflash_model, "draft-tokens": args.dflash_draft_tokens,
                       "port": args.http_port, "repeats": args.repeats, "dry-run": args.dry_run,
                       "reuse": selected.reuse})
        if args.dflash_sps_table is not None:
            shared["output"] = args.dflash_sps_table
        # cli_values takes scalar values; profiler paths are resolved by its parser.
        shared = {key: str(value) if isinstance(value, Path) else value for key, value in shared.items()}
        status = profile_native(cli_values({**options, **shared}) + native_flags)
        if status:
            return status
    return profile_psd(args, reuse=selected.reuse)


def recorded_method(run, dataset, method, concurrency, record):
    """Reuse the original spelling only for an existing manifest entry."""
    candidate = msgspec.structs.replace(method, name=record["label"])
    # TP1 DFlash verify cut defaulted to async off before the explicit ablation.
    # Keep its original argv only if the entire saved point fingerprint matches.
    if (record["target_tp"] == 1 and candidate.execution_mode == "psd_tbo"
            and candidate.draft_algorithm == "dflash"
            and candidate.args[-2:] == ("--async_overlap", "off")
            and switch_mode(record["label"], "async_overlap") is None):
        implicit = msgspec.structs.replace(candidate, args=candidate.args[:-2])
        if identity_hash(point_identity(run, dataset, implicit, concurrency)) == record["identity_sha256"]:
            return implicit
    return candidate


def extends_async_sweep(saved, new):
    """Allow extra async modes while retaining every previous point and its identity."""
    if {k: v for k, v in saved.items() if k not in ("expected", "resolved_args")} != {
        k: v for k, v in new.items() if k not in ("expected", "resolved_args")
    }:
        return False
    old_args = saved["resolved_args"].copy()
    new_args = new["resolved_args"].copy()
    after = new_args.pop("async_overlap", None) or ["default"]
    before = old_args.pop("async_overlap", None) or (["default"] if "default" in after else ["off"])
    old = {p["path"]: p for p in saved["expected"]}
    points = {p["path"]: p for p in new["expected"]}
    if (old_args != new_args or not set(before) <= set(after)
            or len(old) != len(saved["expected"]) or len(points) != len(new["expected"])
            or any(points.get(path) != point for path, point in old.items())):
        return False
    added_modes = set(after) - set(before)
    baseline = "default" if "default" in after else "off"
    return all((switch_mode(points[path]["label"], "async_overlap") or baseline) in added_modes
               for path in points.keys() - old.keys())


def execute(args, *, legacy=False):
    methods = sweep.methods(args.methods, method_options(args))
    if args.workload == "adaserve":
        from adaserve import run as run_adaserve
        status = 0
        base = args.output_root or sweep.default_root(args.target_model)
        for repeat in range(1, args.repeats + 1):
            item = copy.copy(args)
            item.output_root = base if legacy and args.repeats == 1 else base / f"r{repeat}" / args.repeat_subdir
            status = max(status, run_adaserve(item, methods))
        return status
    validate_profiles(args, methods)
    run = build_run(args)
    manifest_path = run.root / "experiment.json"
    saved = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    resuming = bool(saved and args.resume)
    recorded = {
        (p["repeat"], p["dataset"], canonical_label(p["label"]), p["max_concurrency"]): p
        for p in saved["expected"]
    } if resuming else {}
    runs, expected = [], []
    for repeat in range(1, args.repeats + 1):
        root = run.root if legacy and args.repeats == 1 else run.root / f"r{repeat}" / args.repeat_subdir
        current = msgspec.structs.replace(run, root=root, seed=args.seed + repeat - 1)
        # Alternate method order between repetitions to reduce fixed-order effects.
        ordered = methods if repeat % 2 else list(reversed(methods))
        points = []
        runs.append((current, points))
        for dataset, method, concurrency in sweep.points(ordered, args.datasets, args.concurrency):
            previous = recorded.get((repeat, dataset, method.name, concurrency))
            if previous:
                method = recorded_method(current, dataset, method, concurrency, previous)
            points.append((dataset, method, concurrency))
            launch.validate(method.engine, settings_for(current, method))
            record = point_record(current, dataset, method, concurrency)
            record.update(repeat=repeat,
                path=str(directory_for(current, dataset, method, concurrency).relative_to(run.root)))
            if not args.dry_run or resuming:
                record["identity_sha256"] = identity_hash(point_identity(current, dataset, method, concurrency))
            expected.append(record)

    if args.dry_run and not resuming:
        for current, points in runs:
            print_plan(current, points)
        print(f"{len(expected)} points ({args.repeats} repetitions); output={run.root}", flush=True)
        return 0
    manifest = dict(schema=1, max_tokens=args.max_tokens, prompt_max_tokens=args.prompt_max_tokens,
        ignore_eos=args.ignore_eos,
        warmup_requests=args.warmup_requests, expected=expected,
        resolved_args=json_value({k: v for k, v in vars(args).items() if k not in ("resume", "dry_run", "no_plot")}),
        datasets={k: file_hash(v) for k, v in run.datasets.items()})
    if saved and saved != manifest and not (resuming and extends_async_sweep(saved, manifest)):
        raise ValueError(f"Experiment differs from {manifest_path}; use a new output root")
    if args.dry_run:
        pending_count = 0
        for current, points in runs:
            pending = []
            for dataset, method, concurrency in points:
                directory = directory_for(current, dataset, method, concurrency)
                fingerprint = point_identity(current, dataset, method, concurrency)
                if not reusable_point(current, dataset, method, concurrency, directory, fingerprint):
                    pending.append((dataset, method, concurrency))
            pending_count += len(pending)
            print_plan(current, pending)
        print(f"{len(expected)} points: {len(expected) - pending_count} reusable, {pending_count} to run", flush=True)
        return 0
    if saved != manifest:
        with TemporaryDirectory(dir=run.root) as staging:
            staged = Path(staging) / manifest_path.name
            staged.write_text(json.dumps(manifest, indent=2) + "\n")
            if saved is not None:
                staged.chmod(manifest_path.stat().st_mode & 0o777)
            staged.replace(manifest_path)
    failures = []
    all_rows = []
    for repeat, (current, points) in enumerate(runs, 1):
        failures.extend(run_points(current, points, resume=args.resume))
        rows = [dict(row, label=canonical_label(row["label"])) for row in collect(current.root, set(args.datasets))]
        if rows:
            write_csv(current.root / "summary.csv", rows)
            all_rows.extend(dict(repeat=repeat, **row) for row in rows)
    if all_rows:
        write_csv(run.root / "summary.csv", all_rows)
    for failure in failures:
        print(f"FAILED: {failure}", file=sys.stderr)
    if failures:
        return 1
    from report import report_experiment
    report_experiment(run.root, allow_incomplete=False, make_plots=not args.no_plot)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = ("prepare", "profile", "run", "report")
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__ + "\nSubcommands: prepare | profile | run | report\n"
              "Use COMMAND --help for options. Flat legacy run flags still work.")
        return 0
    command = argv.pop(0) if argv[0] in commands else None
    try:
        config, remaining = config_values(argv)
        benchmark = config.get("benchmark", {})
        if command == "profile":
            return profile_command(config, remaining)
        if command == "report":
            parser = argparse.ArgumentParser(description="Validate coverage and raw metrics, aggregate repetitions and plot.")
            parser.add_argument("--output-root", type=Path, default=benchmark.get("output-root"), required="output-root" not in benchmark)
            parser.add_argument("--allow-incomplete", action="store_true")
            parser.add_argument("--no-plot", action="store_true")
            args = parser.parse_args(remaining)
            from report import report_experiment
            report_experiment(args.output_root, allow_incomplete=args.allow_incomplete, make_plots=not args.no_plot)
            return 0
        args = parse_args(cli_values(benchmark) + remaining)
        if command == "prepare":
            from dataset.convert_eval_datasets_to_jsonl import prepare_datasets
            return prepare_datasets(args, config.get("prepare", {}))
        return execute(args, legacy=command is None)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    sys.exit(main())
