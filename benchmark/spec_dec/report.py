"""Validate and aggregate native SGLang and PSD benchmark experiments."""

import json
import math
from collections import defaultdict
from pathlib import Path


def validate_case(raw, case, max_tokens, expected=None, *, ignore_eos=False):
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
    check(all(not r["error"] and isinstance(r["completion_tokens"], int)
              and 0 < r["completion_tokens"] <= max_tokens
              and (not ignore_eos or r["completion_tokens"] == max_tokens)
              for r in requests), "failed request or invalid output length")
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
    if expected and expected["execution_mode"] == "psd_tbo":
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
    check(diagnostics["actual_commits"] - diagnostics.get("eos_discarded_tokens", 0)
          == sum(r["completion_tokens"] - 1 for r in requests), "decode commit count differs")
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
    check(diagnostics["lane_count"] == 2, "lane count differs")
    # A tiny or single-request TBO run need not achieve overlap; report the metric.
    return diagnostics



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
                mean_decode_advance=(sum(d["actual_commits"] - d.get("eos_discarded_tokens", 0) for d in specs) / rounds if rounds else None),
                mean_spec_cap_length=(sum(d["verify_positions"] for d in specs) / rounds if rounds else None),
                mean_verify_batch_size=(rounds / sum(d["steps"] for d in specs) if rounds else None),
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



def report_experiment(root, *, allow_incomplete=False, make_plots=True):
    """Use the recorded plan for exact coverage; share collection and plotting code."""
    from run_benchmark import collect, write_csv, identity_hash
    import statistics
    root = Path(root).resolve()
    manifest = json.loads((root / "experiment.json").read_text())
    expected = manifest.get("expected")
    if not expected:
        raise ValueError("No experiment plan found")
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
            diag = validate_case(row, case, manifest["max_tokens"], point,
                                 ignore_eos=identity["ignore_eos"])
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

