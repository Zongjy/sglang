"""AdaServe-style mixed-SLO evaluation using the existing benchmark engine loop.

The public artifact's prompts, category labels and burst intervals are replayed.
Only timestamp scale and the shared low-load reference depend on this machine.
No serving algorithm is changed and no SLO is sent to the four baseline engines.
"""

import hashlib
import json
import math
from collections import Counter
from contextlib import contextmanager

import launch
import run_benchmark as benchmark
import sweep


@contextmanager
def load_shape(rate, count):
    """Use the same load/tag hook as run_remote_cut_compare.sh, then restore it."""
    previous = sweep._shape
    sweep._shape = lambda concurrency: (concurrency, rate, count)
    try:
        yield
    finally:
        sweep._shape = previous


def read_trace(path, limit=0):
    rows = json.loads(path.read_text())
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError("AdaServe trace is empty")
    previous = -1.0
    for row in rows:
        t, ratio = row["emission_time_ms"], row["slo_ratio"]
        if (not isinstance(row["prompt"], str) or not row["prompt"].strip()
                or not math.isfinite(t) or t < previous or t < 0
                or ratio not in (1.2, -50.0, -150.0)):
            raise ValueError("Expected an ordered AdaServe artifact trace with 1.2/-50/-150 SLO labels")
        previous = t
    return rows


def category(row):
    return {1.2: "humaneval", -50.0: "alpaca", -150.0: "cnn"}[row["slo_ratio"]]


def prepare_trace(rows, destination, *, rate, source_rate, slo_ms,
                  warmup_rows, dry_run=False, tbt_slo_ms=None):
    """Freeze a common workload for every method; warmup has no SLO/timestamps."""
    result = []
    start = rows[0]["emission_time_ms"]
    for index, row in enumerate(rows):
        name = category(row)
        result.append(dict(category="conversation", turns=[row["prompt"]],
            source_dataset=name, source_index=index,
            **({"tpot_slo_ms": slo_ms[name]} if tbt_slo_ms is None else {"tbt_slo_ms": tbt_slo_ms}),
            arrival_offset_s=(row["emission_time_ms"] - start) / 1000 * source_rate / rate))
    result.extend(warmup_rows)
    if not dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result)
        if destination.exists() and destination.read_text() != content:
            raise ValueError(f"Workload differs from existing {destination}; use a new --output-root")
        destination.write_text(content)
    return dict(requests=len(rows), categories=dict(Counter(category(r) for r in rows)),
                last_arrival_s=result[len(rows) - 1]["arrival_offset_s"])


def warmup_prompts(args, measured_rows):
    if not args.warmup_requests:
        return []
    source = args.dataset_dir / sweep.DATASETS["alpaca"]
    measured = {row["prompt"].strip() for row in measured_rows}
    prompts = [p for p in sweep._prompts(source) if p.strip() not in measured]
    if args.warmup_requests > len(prompts):
        raise ValueError("Not enough Alpaca warmup prompts outside the replay trace")
    return [dict(category="conversation", source_dataset="warmup", turns=[prompt])
            for prompt in prompts[-args.warmup_requests:]]


def baseline_reference(args, root, settings, dataset_name):
    """AR C=1 mean TPOT, reused across methods and request rates."""
    fingerprint = dict(target_model=args.target_model, target_tp=launch.target_tp(settings), target_gpus=args.gpus,
                       max_tokens=args.max_tokens, prompt_max_tokens=args.prompt_max_tokens,
                       temperature=args.temperature, top_p=args.top_p,
                       requests=args.baseline_requests)
    path = root / f"baseline_reference_{dataset_name}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["fingerprint"] != fingerprint:
            raise ValueError(f"Low-load reference settings changed in {path}; use a new output root")
        return saved["tpot_ms"], saved
    calibration_root = root / "calibration"
    reference = sweep.methods(("ar",), benchmark.method_options(args))[0]
    count = args.baseline_requests
    dataset = sweep.prepare(dataset_name, args.dataset_dir / sweep.DATASETS[dataset_name],
        calibration_root / "datasets" / f"{dataset_name}.jsonl", count + args.warmup_requests,
        warmup_count=args.warmup_requests, dry_run=args.dry_run)
    run = benchmark.Run(root=calibration_root, launcher=settings, datasets={dataset_name: dataset})
    with load_shape(1000, count):
        points = [(dataset_name, reference, 1)]
        if args.dry_run:
            print(f"Low-load reference ({dataset_name}): one active AR request, shared by all methods.", flush=True)
            benchmark.print_plan(run, points)
            return None, dict(source="planned AR C=1 calibration", **fingerprint)
        failures = benchmark.run_points(run, points, resume=args.resume)
        if failures:
            raise RuntimeError("Low-load AR reference failed: " + "; ".join(failures))
        directory = sweep.point_dir(calibration_root, dataset_name, reference, 1)
        summary = json.loads(sweep.summary_path(directory, reference).read_text())[0]
    if summary["completed"] != count or not summary["mean_tpot_s"]:
        raise RuntimeError("Incomplete low-load reference")
    value = summary["mean_tpot_s"] * 1000
    saved = dict(tpot_ms=value, fingerprint=fingerprint,
                 source=str(sweep.summary_path(directory, reference)), reference="AR C=1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2) + "\n")
    return value, saved


def run(args, methods):
    if args.max_tokens <= 1:
        raise SystemExit("AdaServe TPOT evaluation requires --max-tokens > 1")
    if not args.adaserve_trace.is_file():
        raise SystemExit("Missing AdaServe trace; run benchmark/spec_dec/dataset/prepare_adaserve.py first")
    rows = read_trace(args.adaserve_trace, args.trace_requests)
    if args.max_tokens != 256:
        print(f"Output length override: {args.max_tokens}; the public artifact uses 256.", flush=True)
    root = args.output_root or sweep.default_root(args.target_model)
    settings = benchmark.launcher_for(args, benchmark.method_options(args))
    if not args.dry_run:
        for method in methods:
            launch.validate(method.engine, settings)
    if args.tbt_slo_ms is None:
        reference_info, slo_ms = {}, {}
        for name in ("humaneval", "alpaca", "cnn"):
            value, reference_info[name] = baseline_reference(args, root, settings, name)
            slo_ms[name] = 1.2 * value * args.slo_scale if value is not None else None
        print("Per-dataset mean-TPOT SLOs (ms): " + json.dumps(slo_ms), flush=True)
    else:
        reference_info = None
        slo_ms = dict.fromkeys(("humaneval", "alpaca", "cnn"), args.tbt_slo_ms)
    warmup = warmup_prompts(args, rows)
    failures = []
    trace_hash = hashlib.sha256(args.adaserve_trace.read_bytes()).hexdigest()
    for rate in args.request_rates:
        with load_shape(rate, len(rows)):
            dataset = root / "datasets" / f"adaserve_rps{rate:g}.jsonl"
            workload = prepare_trace(rows, dataset, rate=rate, source_rate=args.adaserve_trace_rps,
                warmup_rows=warmup, dry_run=args.dry_run, tbt_slo_ms=args.tbt_slo_ms, slo_ms=slo_ms)
            run = benchmark.Run(root=root, launcher=settings, datasets={"adaserve": dataset})
            points = list(sweep.points(methods, ("adaserve",), args.concurrency))
            manifest = dict(paper="https://www.cs.cmu.edu/~zhihaoj2/papers/AdaServe_EuroSys26.pdf",
                trace=str(args.adaserve_trace.resolve()), trace_sha256=trace_hash,
                source_nominal_rps=args.adaserve_trace_rps, target_rps=rate,
                timestamp_scale=args.adaserve_trace_rps / rate, **workload,
                output_tokens=args.max_tokens, prompt_max_tokens=args.prompt_max_tokens,
                sampling=dict(temperature=args.temperature, top_p=args.top_p, ignore_eos=True),
                baseline_reference=reference_info,
                slo_ms=slo_ms,
                slo_metric="request_mean_tpot",
                slo_rule=f"each dataset: 1.2 * its own low-load AR TPOT * {args.slo_scale:g}",
                target_model=args.target_model, draft_model=args.dflash_model,
                metrics="client average decode TPOT excludes TTFT; Goodput counts all output of passed requests",
                adaptation="Current model/hardware; artifact intervals rescaled from one shared trace. "
                           "Client FIFO cap retained; baseline engines do not consume SLO labels. "
                           "Raw prompts use the existing chat template and prompt truncation.")
            if args.tbt_slo_ms is not None:
                manifest.update(
                    slo_metric="request_p99_tbt",
                    slo_ms=dict.fromkeys(("humaneval", "alpaca", "cnn"), args.tbt_slo_ms),
                    slo_rule="per-request nearest-rank P99 TBT <= --tbt-slo-ms",
                    metrics="Client-visible raw token TBT excludes TTFT; simultaneous tokens have zero spacing. "
                            "Per-request nearest-rank P99 determines attainment; Goodput counts all output of passed requests.")
            if args.dry_run:
                print(json.dumps(manifest, indent=2), flush=True)
                benchmark.print_plan(run, points)
                continue
            for _, method, concurrency in points:
                directory = sweep.point_dir(root, "adaserve", method, concurrency)
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / "workload.json"
                text = json.dumps(manifest, indent=2) + "\n"
                if path.exists() and path.read_text() != text:
                    raise ValueError(f"Experiment settings differ in {path}; use a new --output-root")
                path.write_text(text)
            failures.extend(benchmark.run_points(run, points, resume=args.resume))
    if args.dry_run:
        print("Dry run only." + (" Unmeasured per-dataset SLOs are shown as null until AR calibration."
                                  if args.tbt_slo_ms is None else " P99 TBT evaluation skips C=1 TPOT calibration."), flush=True)
        return 0
    collected = benchmark.collect(root, {"adaserve"})
    if collected:
        benchmark.write_csv(root / "summary.csv", collected)
    if failures:
        for failure in failures:
            print(f"FAILED: {failure}", flush=True)
        return 1
    return 0
