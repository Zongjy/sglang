"""Validate and plot the TP2 target / TP1 remote-draft six-method run."""

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from plot_performance import display_name

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# (display name, color, marker, linestyle, filled): hollow + dashed/dotted marks CUT
# and online; DFlash keeps its own color so it is not read as a CUT variant.
METHODS = {
    "AR": ("AR", "#666666", "x", "-", True),
    "dflash": ("dflash", "#D55E00", "o", "-", True),
    "dflash+cut": ("dflash + cut", "#0072B2", "o", "--", False),
    "dflash+cut-online": ("dflash + cut-online", "#0072B2", "o", ":", False),
    "dflash+tbo+cut": ("dflash + tbo + cut", "#009E73", "^", "-", True),
    "dflash+tbo+cut-online": ("dflash + tbo + cut-online", "#009E73", "^", ":", False),
}
for base in ("dflash+cut", "dflash+tbo+cut"):
    for policy, color, marker in (("cut-adaserve", "#D55E00", "X"),
                                  ("cut-greedy", "#882255", "D"),
                                  ("cut-feedback", "#A0522D", "*"),
                                  ("cut-goodput", "#44AA99", "v")):
        for suffix in (("",) if policy == "cut-feedback" else ("", "-online")):
            label = base.replace("cut", policy) + suffix
            METHODS[label] = (display_name(label), color, marker, "--" if not suffix else ":", False)

DATASETS = {"sharegpt": "ShareGPT", "math500": "MATH-500"}
FIELDS = ["dataset", "label", "max_concurrency", "repeats", "num_gpus",
          "output_throughput_tok_s", "throughput_min", "throughput_max",
          "mean_decode_advance", "mean_spec_cap_length", "mean_verify_batch_size",
          "server_peak_active_requests", "server_mean_active_requests_while_busy",
          "busy_fraction_at_concurrency_cap", "kv_admission_blocked_checks",
          "speedup_vs_cut"]


def validate_case(raw, case, max_tokens, expected=None):
    """Validate native/PSD points against raw requests without fixed N/GPU assumptions."""
    from benchmark_client import percentile
    method, c = raw["label"], int(raw["max_concurrency"])
    requests = [json.loads(line) for line in (case / f"{method}_c{c}.jsonl").read_text().splitlines() if line.strip()]
    def check(condition, detail):
        if not condition:
            raise ValueError(f"{case}: {detail}")
    check(not (case / "FAILED").exists(), "FAILED marker present")
    check(len(requests) == int(raw["completed"]) == int(raw["num_requests"]), "incomplete request count")
    check(len({r["request_index"] for r in requests}) == len(requests), "duplicate request indices")
    check(all(not r["error"] and r["completion_tokens"] == max_tokens for r in requests), "failed/short request")
    if expected:
        for key in ("num_requests", "num_gpus", "max_concurrency"):
            check(int(raw[key]) == expected[key], f"unexpected {key}")
        check(raw.get("arrival_process") == expected["arrival_process"], "arrival process differs")
        actual_rate = raw.get("request_rate_rps")
        actual_rate = None if actual_rate in (None, "", "inf", "Infinity") else float(actual_rate)
        check(actual_rate == expected["request_rate_rps"], "request rate differs")
    tpots = [r["tpot_s"] for r in requests if r.get("tpot_s") is not None]
    for q in (90, 99):
        value = percentile(tpots, q / 100)
        check(value is None and raw.get(f"tpot_p{q}_s") in (None, "") or
              value is not None and math.isclose(float(raw[f"tpot_p{q}_s"]), value, rel_tol=1e-8),
              f"P{q} TPOT differs from raw requests")
    elapsed = float(raw["measurement_duration_s"])
    check(elapsed > 0 and math.isclose(float(raw["output_throughput_tok_s"]),
          sum(r["completion_tokens"] for r in requests) / elapsed, rel_tol=1e-8), "throughput differs")
    diagnostics_path = case / "engine_diagnostics.json"
    if expected and expected["execution_mode"] in ("psd_tbo", "psd_serial"):
        check(diagnostics_path.exists(), "missing PSD diagnostics")
    if not diagnostics_path.exists():
        return None
    diagnostics = json.loads(diagnostics_path.read_text())
    if "request_verify_rounds" not in diagnostics:  # SBO has its own diagnostics schema.
        return None
    warm_path = case / f"warmup_c{c}.json"
    if warm_path.exists():
        warm = json.loads(warm_path.read_text())
        check(warm["metrics_reset"] and not diagnostics["includes_warmup"], "warmup counters not reset")
    check(diagnostics["actual_commits"] == len(requests) * (max_tokens - 1), "decode commit count differs")
    check(diagnostics["request_verify_rounds"] == int(raw["total_spec_verify_ct"]), "verify round count differs")
    rounds = diagnostics["request_verify_rounds"]
    check(sum(int(n) * v for n, v in diagnostics["verify_batch_histogram"].items()) == rounds,
          "verify histogram differs")
    if rounds:
        check(math.isclose(float(raw["mean_spec_cap_length"]), diagnostics["verify_positions"] / rounds),
              "verify cap differs")
    check(int(raw["num_gpus"]) == diagnostics["target_tp"] + diagnostics["draft_tp"], "GPU count differs")
    if expected:
        check(diagnostics["target_tp"] == expected["target_tp"], "target TP differs")
    lanes = 2 if "tbo" in method.split("+") else 1
    check(diagnostics["lane_count"] == lanes, "lane count differs")
    if lanes == 1:
        check(diagnostics["draft_rpc_wall_overlap_ms"] == 0, "serial execution reports overlap")
    # A tiny or single-request TBO run need not achieve overlap; report the metric.
    return diagnostics


def load_groups(root, manifest):
    files = sorted(root.glob("r*/compare/summary.csv"))
    if len(files) != manifest["repeats"]:
        raise ValueError("Missing repetition summary")
    groups, reference = defaultdict(list), None
    for source in files:
        seen = set()
        for raw in csv.DictReader(source.open()):
            method = raw["label"]
            if method not in METHODS:
                raise ValueError(f"Unknown method {method} in {source}")
            c = int(raw["max_concurrency"])
            key = raw["dataset"], method, c
            if key in seen:
                raise ValueError(f"Duplicate point: {key}")
            seen.add(key)
            case = source.parent / key[0] / method / f"c{c}_qps{c // 2}_n{4 * c}"
            groups[key].append((raw, validate_case(raw, case, manifest["max_tokens"])))
        labels = {k[1] for k in seen}
        expected = {(d, m, c) for d in manifest["datasets"] for m in labels
                    for c in manifest["concurrencies"]}
        if seen != expected:
            raise ValueError(f"Coverage differs: {source}: missing {expected - seen}, extra {seen - expected}")
        if reference is not None and seen != reference:
            raise ValueError(f"Repetitions cover different points: {source}")
        reference = seen
    absent = set(METHODS) - {k[1] for k in reference}
    if absent:
        print(f"Note: no data for {', '.join(sorted(absent))}", flush=True)
    return groups, files


def aggregate(groups):
    rows = []
    for (dataset, method, c), runs in sorted(groups.items()):
        elapsed = sum(float(r["measurement_duration_s"]) for r, _ in runs)
        tps = [float(r["output_throughput_tok_s"]) for r, _ in runs]
        row = dict(dataset=dataset, label=method, max_concurrency=c, repeats=len(runs),
                   num_gpus=int(runs[0][0]["num_gpus"]),
                   output_throughput_tok_s=sum(float(r["output_throughput_tok_s"]) * float(r["measurement_duration_s"]) for r, _ in runs) / elapsed,
                   throughput_min=min(tps), throughput_max=max(tps))
        specs = [d for _, d in runs if d is not None]
        if specs:
            rounds = sum(d["request_verify_rounds"] for d in specs)
            busy = sum(d["busy_seconds"] for d in specs)
            row.update(
                mean_decode_advance=sum(d["actual_commits"] for d in specs) / rounds,
                mean_spec_cap_length=sum(d["verify_positions"] for d in specs) / rounds,
                mean_verify_batch_size=rounds / sum(d["steps"] for d in specs),
                server_peak_active_requests=max(d["peak_active_requests"] for d in specs),
                server_mean_active_requests_while_busy=sum(d["mean_active_requests_while_busy"] * d["busy_seconds"] for d in specs) / busy,
                busy_fraction_at_concurrency_cap=sum(d["active_seconds_by_count"].get(str(c), 0) for d in specs) / busy,
                kv_admission_blocked_checks=sum(d["kv_admission_blocked_checks"] for d in specs),
            )
        rows.append(row)
    baseline = {(r["dataset"], r["max_concurrency"]): r["output_throughput_tok_s"]
                for r in rows if r["label"] == "dflash+cut"}
    for row in rows:
        base = baseline.get((row["dataset"], row["max_concurrency"]))
        row["speedup_vs_cut"] = row["output_throughput_tok_s"] / base if base else None
    return rows


def legend_handle(method):
    label, color, marker, linestyle, filled = METHODS[method]
    return Line2D([], [], label=label, color=color, marker=marker,
                  linestyle=linestyle, markerfacecolor=color if filled else "none")


def draw(ax, lookup, dataset, metric, concurrencies):
    plotted = []
    for method in METHODS:
        values = [lookup.get((dataset, method, c), {}).get(metric) for c in concurrencies]
        if any(value is None for value in values):
            continue
        _, color, marker, linestyle, filled = METHODS[method]
        ax.plot(range(len(concurrencies)), values, color=color, marker=marker,
                linestyle=linestyle, markerfacecolor=color if filled else "none",
                linewidth=1.8, markersize=6, label=METHODS[method][0])
        plotted.append(method)
    ax.set_xticks(range(len(concurrencies)), concurrencies)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Concurrency cap C")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return plotted


def make_plots(rows, manifest, out):
    lookup = {(r["dataset"], r["label"], r["max_concurrency"]): r for r in rows}
    datasets = [d for d in DATASETS if d in manifest["datasets"]]
    concurrencies = sorted(manifest["concurrencies"])
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "savefig.dpi": 180})
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.8),
                             squeeze=False)
    plotted = []
    for col, dataset in enumerate(datasets):
        ax = axes[0, col]
        for method in draw(ax, lookup, dataset, "output_throughput_tok_s", concurrencies):
            if method not in plotted:
                plotted.append(method)
        ax.set_title(DATASETS[dataset])
        ax.set_ylabel("Output throughput (tokens/s)")
    fig.legend(handles=[legend_handle(m) for m in plotted], loc="upper center",
               bbox_to_anchor=(.5, .95), ncol=3, frameon=False)
    fig.suptitle("Target TP2: GPU07 | Draft TP1: GPU06 | AR uses target TP2 only",
                 y=.995, fontsize=13)
    fig.text(.5, .02, "Poisson QPS=C/2 | N=4C | Warmup excluded", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .86))
    fig.savefig(out / "throughput.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--wait", action="store_true", help="Wait for run.sh's exit_status")
    parser.add_argument("--datasets", default="sharegpt,math500", help="Expected datasets if no experiment.json")
    parser.add_argument("--concurrency", default="32,64,96,128", help="Expected concurrency caps if no experiment.json")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.wait:
        deadline = time.monotonic() + 8 * 3600
        while not (root / "exit_status").exists():
            if time.monotonic() > deadline:
                raise SystemExit("Timed out waiting for benchmark completion")
            time.sleep(10)
        if (root / "exit_status").read_text().strip() != "0":
            raise SystemExit("Benchmark failed; inspect driver.log and FAILED files")
    manifest_path = root / "experiment.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(
        datasets=args.datasets.split(","),
        concurrencies=[int(c) for c in args.concurrency.split(",")],
        repeats=args.repeats,
        max_tokens=args.max_tokens,
    )
    if manifest.get("expected"):
        return report_experiment(root)
    groups, files = load_groups(root, manifest)
    rows = aggregate(groups)
    out = root / "plots"
    out.mkdir(exist_ok=True)
    with (out / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    make_plots(rows, manifest, out)
    print(f"Validated {len(rows)} points x {len(files)} repetition(s); plots: {out}", flush=True)
    for r in rows:
        extras = ""
        if r.get("server_peak_active_requests") is not None:
            extras = (f" peak={r['server_peak_active_requests']}"
                      f" mean-active={r['server_mean_active_requests_while_busy']:.1f}")
        print(r["dataset"], r["label"], r["max_concurrency"],
              f"{r['output_throughput_tok_s']:.1f} tokens/s" + extras, flush=True)


def report_experiment(root, *, allow_incomplete=False, make_plots=True):
    """Use the recorded plan for exact coverage; share collection and plotting code."""
    from run_benchmark import collect, write_csv, identity_hash
    import statistics
    root = Path(root).resolve()
    manifest = json.loads((root / "experiment.json").read_text())
    expected = manifest.get("expected")
    if not expected:
        raise ValueError("No unified experiment plan; use the legacy report options for old results")
    datasets = {p["dataset"] for p in expected}
    run_roots = {root / Path(p["path"]).parents[2] for p in expected}
    saved = {}
    for run_root in run_roots:
        for row in collect(run_root, datasets):
            key = (run_root, row["dataset"], row["label"], int(row["max_concurrency"]))
            if key in saved:
                raise ValueError(f"Duplicate point: {key}")
            saved[key] = row
    groups, accepted, errors = defaultdict(list), [], []
    for point in expected:
        case = root / point["path"]
        key = (case.parents[2], point["dataset"], point["label"], point["max_concurrency"])
        try:
            if key not in saved:
                raise ValueError("missing successful summary")
            row = saved[key]
            identity = json.loads((case / "point.json").read_text())
            if identity_hash(identity) != point["identity_sha256"]:
                raise ValueError("point configuration differs from experiment plan")
            if identity["dataset_sha256"] != manifest["datasets"][point["dataset"]]:
                raise ValueError("point uses different dataset")
            diag = validate_case(row, case, manifest["max_tokens"], point)
            groups[(point["dataset"], point["label"], point["max_concurrency"])].append((row, diag))
            accepted.append(dict(repeat=point["repeat"], **row))
        except (ValueError, KeyError, TypeError, OSError) as error:
            errors.append(dict(path=point["path"], error=str(error)))
    coverage = dict(expected=len(expected), valid=len(accepted), invalid_or_missing=errors)
    (root / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    if errors and not allow_incomplete:
        raise ValueError(f"{len(errors)}/{len(expected)} points missing or invalid; see {root / 'coverage.json'}")
    if not accepted:
        raise ValueError(f"No valid points in {root}")
    rows = aggregate(groups)
    for row in rows:
        runs = groups[(row["dataset"], row["label"], row["max_concurrency"]) ]
        samples = [r for r, _ in runs]
        row["complete"] = not errors
        row["num_requests"] = sum(int(r["num_requests"]) for r in samples)
        row["completed"] = sum(int(r["completed"]) for r in samples)
        row["measurement_duration_s"] = sum(float(r["measurement_duration_s"]) for r in samples)
        row["arrival_process"] = samples[0]["arrival_process"]
        row["request_rate_rps"] = samples[0]["request_rate_rps"]
        row["output_throughput_per_gpu_tok_s"] = row["output_throughput_tok_s"] / row["num_gpus"]
        for metric in ("output_throughput_tok_s", "output_throughput_per_gpu_tok_s",
                       "mean_tpot_s", "tpot_p90_s", "tpot_p99_s", "ttft_p50_s", "ttft_p99_s"):
            values = [float(r[metric]) for r in samples if r.get(metric) is not None]
            if values:
                row[metric + "_mean"] = statistics.mean(values)
                row[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
                if metric not in row:
                    row[metric] = row[metric + "_mean"]
        for q in (90, 99):
            row[f"tpot_p{q}_ms"] = row.get(f"tpot_p{q}_s_mean", 0) * 1000
            row[f"tpot_p{q}_ms_std"] = row.get(f"tpot_p{q}_s_std", 0) * 1000
    write_csv(root / "summary.csv", accepted)
    write_csv(root / "comparison.csv", rows)
    if make_plots:
        from plot_performance import main as plot
        plot([str(root / "comparison.csv"), "--output-dir", str(root / "plots")])
    print(f"Validated {len(accepted)}/{len(expected)} points; report: {root / 'comparison.csv'}", flush=True)
    return rows


if __name__ == "__main__":
    main()
