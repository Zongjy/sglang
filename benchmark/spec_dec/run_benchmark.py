"""Run every (dataset, method, concurrency) point and collect them into one CSV.

    python run_benchmark.py --methods dflash,dspark --datasets math500 --concurrency 32,64,128

The work is split three ways: `sweep` says what to measure, `launch` runs one
point, and this file walks the points, records failures and summarizes them.

One invocation covers one GPU layout, because the engines want different ones:
the sglang server spreads its target over `--gpus`, while the psd engines put a
drafter beside a smaller target. A full comparison is therefore two invocations
sharing `--output-root`; the collector reads the whole root either way.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

import launch
import msgspec
import sweep

BENCH = Path(__file__).resolve().parent


class Run(msgspec.Struct, frozen=True, kw_only=True):
    """One invocation: where results go, how engines start, which files feed clients."""

    root: Path
    launcher: launch.LaunchSettings
    datasets: dict[str, Path]


def int_tuple(text):
    return tuple(int(value) for value in text.split(",") if value)


def split(text):
    return tuple(value.strip() for value in text.split(",") if value.strip())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    what = parser.add_argument_group("what to measure")
    what.add_argument(
        "--methods",
        default="ar,standalone,eagle3,dflash,dflash-cut",
        help="Comma-separated methods; remote CUT variants accept -online individually",
    )
    what.add_argument("--datasets", default="sharegpt,math500")
    what.add_argument("--cut-policy", choices=(*sweep.CUT_POLICIES, "all"),
                      help="Select a remote chain CUT policy, or all")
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
                      help="Reuse a target chain CUT profile; model/topology/concurrency must match")
    what.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 for greedy; positive for sampling on supported methods; use a matching cost profile",
    )
    what.add_argument("--top-p", type=float, default=1.0)
    what.add_argument(
        "--concurrency",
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
        help="Profiled target/DFlash SPS table; required for dflash-cut",
    )
    what.add_argument(
        "--cut-metrics",
        action="store_true",
        help="Record chain cut AUC/ECE/log-loss in cut_metrics.json; optional overhead",
    )
    what.add_argument("--tbo-cut-objective", choices=["period"],
                      help="Compatibility flag: remote chain TBO CUT uses G/max(V,D) by default")
    what.add_argument("--target-kv-offload-fraction", type=float, default=0.,
                      help="Experimental committed target KV offload for chain TBO methods; 0 disables")
    what.add_argument("--target-kv-offload-mode", choices=["batch", "layer"], default="batch")
    what.add_argument(
        "--dflash-online-calibration",
        action="store_true",
        help="Enable online acceptance calibration for DFlash native/remote chain CUT; "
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
        help="Profiled DSpark SPS cost table; required for dspark-cut",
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
        default=int(os.getenv("PROMPT_MAX_TOKENS", "2048")),
    )
    limits.add_argument("--mem-fraction-static", type=float)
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
    control.add_argument("--dataset-dir", type=Path, default=BENCH / "dataset")
    control.add_argument("--output-root", type=Path, default=os.getenv("OUTPUT_ROOT"))
    control.add_argument("--hf-hub-offline", default=os.getenv("HF_HUB_OFFLINE", "1"))
    control.add_argument(
        "--resume", action="store_true", help="skip points already measured"
    )
    control.add_argument("--no-plot", action="store_true")
    control.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    args.methods = split(args.methods)
    args.datasets = split(args.datasets)
    try:
        args.methods = sweep.select_cut_policy(args.methods, args.cut_policy)
    except ValueError as error:
        parser.error(str(error))
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if args.warmup_requests < 0 or args.warmup_concurrency < 0 or args.warmup_max_tokens < 1:
        parser.error("warmup requests/concurrency must be nonnegative and tokens positive")
    if not args.concurrency or any(c < 1 for c in args.concurrency):
        parser.error("concurrency must contain positive integers")
    if args.slo_max_tokens < 0:
        parser.error("SLO max-tokens must be nonnegative")
    if (not math.isfinite(args.target_kv_offload_fraction)
            or not 0 <= args.target_kv_offload_fraction <= 1):
        parser.error("target KV offload fraction must be finite and in [0, 1]")
    if args.target_kv_offload_mode == "layer" and args.target_kv_offload_fraction <= 0:
        parser.error("layer KV offload requires a positive --target-kv-offload-fraction")
    if args.tbt_slo_ms is not None:
        if not math.isfinite(args.tbt_slo_ms) or args.tbt_slo_ms <= 0:
            parser.error("--tbt-slo-ms must be finite and positive")
        if args.workload != "adaserve":
            parser.error("--tbt-slo-ms requires --workload adaserve")
        if any(sweep.cut_family(name)[1] in sweep.SLO_CUT_POLICIES for name in args.methods):
            parser.error("SLO CUT policies optimize mean TPOT, not P99 TBT; use the baseline methods for TBT evaluation")
        if args.slo_scale != 1.0:
            parser.error("--tbt-slo-ms replaces the mean-TPOT scale; omit --slo-scale")
    if any(sweep.cut_family(name)[1] in sweep.SLO_CUT_POLICIES for name in args.methods) and args.workload != "adaserve":
        parser.error("SLO CUT methods require --workload adaserve")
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
    return args


def method_options(args):
    return sweep.MethodOptions(
        remote_draft=args.draft_host not in ("local", "localhost", "127.0.0.1"),
        standalone_draft_tokens=args.standalone_draft_tokens,
        eagle3_draft_tokens=args.eagle3_draft_tokens,
        standalone_model=args.standalone_model,
        eagle3_model=args.eagle3_model,
        dflash_draft_tokens=args.dflash_draft_tokens,
        dflash_model=args.dflash_model,
        dflash_sps_table=args.dflash_sps_table,
        dflash_online_calibration=args.dflash_online_calibration,
        tbo_cut_objective=args.tbo_cut_objective,
        slo_max_tokens=args.slo_max_tokens,
        slo_reserve_ratio=args.slo_reserve_ratio,
        slo_rescue_max=args.slo_rescue_max,
        slo_rescue_extra=args.slo_rescue_extra,
        target_kv_offload_fraction=args.target_kv_offload_fraction,
        target_kv_offload_mode=args.target_kv_offload_mode,
        cut_metrics=args.cut_metrics,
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


def launcher_for(args, options):
    return launch.LaunchSettings(
        target_model=args.target_model,
        draft_model=options.dflash_model,
        draft_tokens=options.dflash_draft_tokens,
        max_tokens=args.max_tokens,
        prompt_max_tokens=args.prompt_max_tokens,
        gpus=args.gpus,
        draft_gpus=args.draft_gpus,
        http_port=args.http_port,
        transport_port=args.transport_port,
        local_port=args.local_port,
        draft_local_port=args.draft_local_port,
        mem_fraction_static=args.mem_fraction_static,
        startup_timeout=args.startup_timeout,
        case_timeout=args.case_timeout,
        request_timeout_s=args.request_timeout_s,
        cooldown_s=args.cooldown_s,
        auto_profile_contexts=args.auto_profile_contexts,
        auto_profile_samples=args.auto_profile_samples,
        auto_overlap_margin=args.auto_overlap_margin,
        psd_cost_profile=args.psd_cost_profile,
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
    needed = max(sweep.request_count(c) for c in args.concurrency) + args.warmup_requests
    root = args.output_root or sweep.default_root(args.target_model)
    datasets = {
        name: prepare_dataset(args, root, name, needed, dry_run=args.dry_run)
        for name in args.datasets
    }
    return Run(root=root, launcher=launcher_for(args, options), datasets=datasets)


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
    settings = run.launcher
    with launch.start(
        method, settings, concurrency=concurrency, directory=directory
    ) as engines:
        client = launch.client_command(
            method,
            settings,
            dataset=run.datasets[dataset],
            concurrency=concurrency,
            directory=directory,
            ignore_eos=sweep.IGNORE_EOS,
        )
        with (directory / "command.sh").open("a") as handle:
            handle.write(launch.format_command(client) + "\n")
        launch.run_client(
            client, engines, timeout=settings.case_timeout, directory=directory
        )
        if method.execution_mode in ("psd_tbo", "psd_serial", "sbo_spectre"):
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


def capture_dspark_info(url, directory):
    """Preserve runtime counters and optional DSpark core records before shutdown."""
    with urlopen(f"{url}/server_info", timeout=30) as response:
        payload = json.load(response)
    (directory / "dspark_server_info.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    metrics = [
        s["cut_metrics"]
        for s in payload.get("internal_states", [])
        if s.get("cut_metrics")
    ]
    if metrics:
        (directory / "cut_metrics.json").write_text(
            json.dumps({
                "per_dp_rank": metrics,
                "includes_warmup": any(m.get("includes_warmup", True) for m in metrics),
            }, indent=2)
            + "\n"
        )


def print_plan(run, points):
    """The exact processes a run would start, in the order it would start them."""
    for dataset, method, concurrency in points:
        directory = sweep.point_dir(run.root, dataset, method, concurrency)
        print(f"[{method.name}] C={concurrency}, output={directory}", flush=True)
        commands = [
            *launch.commands(method, run.launcher, concurrency, directory=directory),
            launch.client_command(
                method,
                run.launcher,
                dataset=run.datasets[dataset],
                concurrency=concurrency,
                directory=directory,
                ignore_eos=sweep.IGNORE_EOS,
            ),
        ]
        for command in commands:
            print(f"{command.role}: {launch.format_command(command)}", flush=True)


def run_points(run, points, *, resume):
    """Measure each point, isolating failures so one bad point cannot stop the rest."""
    points = list(points)
    failures = []
    for dataset, method, concurrency in points:
        directory = sweep.point_dir(run.root, dataset, method, concurrency)
        if resume and sweep.done(directory, method):
            print(f"skip: {directory}", flush=True)
            continue
        print(f"[{method.name}] C={concurrency}, output={directory}", flush=True)
        try:
            run_point(run, dataset, method, concurrency, directory)
            (directory / "FAILED").unlink(missing_ok=True)
        except Exception as error:  # noqa: BLE001 - reported, then the sweep goes on
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "FAILED").write_text(f"{error}\n")
            failures.append(f"{directory}: {error}")
            print(f"FAILED: {error}", file=sys.stderr, flush=True)
        finally:
            tag_gpu_count(directory, method, run.launcher)
    return failures


def tag_gpu_count(directory, method, settings):
    """Record the GPU budget and server-side concurrency beside client metrics."""
    path = sweep.summary_path(directory, method)
    if not path.is_file():
        return
    rows = json.loads(path.read_text())
    diagnostics = directory / "engine_diagnostics.json"
    runtime = json.loads(diagnostics.read_text()) if diagnostics.is_file() else {}
    for row in rows:
        row["num_gpus"] = launch.gpu_count(method, settings)
        for source, destination in (
            ("cut_objective", "cut_objective"),
            ("cut_policy", "cut_policy"),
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
            rows.append({"dataset": dataset, "label": label, **row})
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


def main(argv=None):
    args = parse_args(argv)
    try:
        methods = sweep.methods(args.methods, method_options(args))
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if args.workload == "adaserve":
        from adaserve import run
        return run(args, methods)
    points = list(sweep.points(methods, args.datasets, args.concurrency))
    run = build_run(args)

    if args.dry_run:
        print_plan(run, points)
        print(
            f"{len(run.datasets)} datasets x {len(methods)} methods x "
            f"{len(args.concurrency)} concurrency points",
            flush=True,
        )
        return 0

    for method in methods:
        launch.validate(method.engine, run.launcher)
    gpu_counts = sorted({launch.gpu_count(method, run.launcher) for method in methods})
    print(
        f"{len(points)} points into {run.root}, "
        f"{'/'.join(map(str, gpu_counts))} GPUs per point depending on method",
        flush=True,
    )
    failures = run_points(run, points, resume=args.resume)
    rows = collect(run.root, set(args.datasets))
    if rows:
        write_csv(run.root / "summary.csv", rows)
        if not args.no_plot:
            plot(run.root / "summary.csv")
    if failures:
        print(f"{len(failures)} point(s) failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    if not rows:
        raise SystemExit(f"no summaries found under {run.root}")
    print(f"All benchmark points complete: {run.root}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
