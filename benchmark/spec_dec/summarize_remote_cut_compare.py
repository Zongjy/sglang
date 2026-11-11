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


def validate_case(raw, case, max_tokens):
    """Check one saved point against its raw request and engine records."""
    method, c = raw["label"], int(raw["max_concurrency"])
    requests = [json.loads(s) for s in (case / f"{method}_c{c}.jsonl").read_text().splitlines()]
    assert not (case / "FAILED").exists(), case
    assert len(requests) == int(raw["completed"]) == int(raw["num_requests"]) == 4 * c, case
    assert all(not r["error"] and r["completion_tokens"] == max_tokens for r in requests), case
    warm = json.loads((case / f"warmup_c{c}.json").read_text())
    if method == "AR":
        # AR has no speculative counters, so the warmup reset has nothing to clear.
        assert int(raw["num_gpus"]) == 2 and warm["metrics_reset"] is False, case
        return None
    diagnostics = json.loads((case / "engine_diagnostics.json").read_text())
    assert warm["metrics_reset"] and not diagnostics["includes_warmup"], case
    assert diagnostics["actual_commits"] == len(requests) * (max_tokens - 1), case
    assert diagnostics["request_verify_rounds"] == int(raw["total_spec_verify_ct"]), case
    assert sum(int(n) * v for n, v in diagnostics["verify_batch_histogram"].items()) == diagnostics["request_verify_rounds"], case
    assert math.isclose(float(raw["mean_spec_cap_length"]), diagnostics["verify_positions"] / diagnostics["request_verify_rounds"]), case
    assert int(raw["num_gpus"]) == 3 and diagnostics["target_tp"] == 2 and diagnostics["draft_tp"] == 1, case
    lanes = 2 if "tbo" in method.split("+") else 1
    assert diagnostics["lane_count"] == lanes, case
    if lanes == 1:
        assert diagnostics["draft_rpc_wall_overlap_ms"] == 0, case
    else:
        assert diagnostics["draft_rpc_wall_overlap_ms"] > 0, case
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


if __name__ == "__main__":
    main()
