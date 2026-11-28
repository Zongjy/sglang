"""Validate and aggregate native SGLang and PSD benchmark experiments."""

import json
import math
from collections import defaultdict
from pathlib import Path

from method_labels import canonical_fields, canonical_label, legacy_label, switch_mode


def validate_case(raw, case, max_tokens, expected=None, *, ignore_eos=False, method_args=()):
    """Validate native/PSD points against raw requests without fixed N/GPU assumptions."""
    from benchmark_client import percentile, score_fixed_batch
    method, c = raw["label"], int(raw["max_concurrency"])
    archive_names = (method, canonical_label(method), legacy_label(method))
    request_path = next((case / f"{name}_c{c}.jsonl" for name in archive_names
                         if (case / f"{name}_c{c}.jsonl").is_file()), None)
    if request_path is None:
        # Historical explicit -off variants were saved with the original labels.
        matches = [p for p in case.glob(f"*_c{c}.jsonl")
                   if canonical_label(p.name.removesuffix(f"_c{c}.jsonl")) == canonical_label(method)]
        if len(matches) != 1:
            raise ValueError(f"{case}: missing or ambiguous request log")
        request_path = matches[0]
    requests = [json.loads(line) for line in request_path.read_text().splitlines() if line.strip()]
    raw = canonical_fields(raw)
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
    fixed_batch = raw.get("fixed_batch") is True
    if expected is not None:
        check(fixed_batch == bool(expected.get("fixed_batch")), "measurement mode differs")
    elapsed = float(raw["measurement_duration_s"])
    output_tokens = sum(r["completion_tokens"] for r in requests)
    if fixed_batch:
        check(raw["arrival_process"] == "saturated", "fixed batch requires saturated arrivals")
        check(ignore_eos, "fixed batch requires ignore_eos")
        window = score_fixed_batch(requests, c, max_tokens)
        check(raw["fixed_batch_output_tokens"] == window.output_tokens,
              "fixed batch output token count differs")
        e2e_elapsed = max(r["completion_offset_s"] for r in requests)
        for field, value in (
            ("fixed_batch_start_s", window.start_s),
            ("fixed_batch_end_s", window.end_s),
            ("measurement_duration_s", window.end_s - window.start_s),
            ("e2e_measurement_duration_s", e2e_elapsed),
            ("e2e_output_throughput_tok_s", output_tokens / e2e_elapsed),
        ):
            check(math.isclose(float(raw[field]), value, rel_tol=1e-8), f"{field} differs")
        output_tokens = window.output_tokens
    check(elapsed > 0 and math.isclose(float(raw["output_throughput_tok_s"]),
          output_tokens / elapsed, rel_tol=1e-8), "throughput differs")
    diagnostics_path = case / "engine_diagnostics.json"
    if expected and expected["execution_mode"] == "psd_tbo":
        check(diagnostics_path.exists(), "missing PSD diagnostics")
    def requested_mode(switch, *flags):
        for flag in flags:
            if flag in method_args:
                return method_args[method_args.index(flag) + 1]
        return switch_mode(method, switch) or raw.get(switch.replace("-", "_"))

    mode = requested_mode("draft-cut", "--draft-cut", "--speculative-dflash-draft-cut",
                          "--draft-probe", "--speculative-draft-probe")
    if mode is None and raw.get("draft_cut_steps") is not None:
        mode = "off"
    if mode is not None:
        if diagnostics_path.exists():
            probe = json.loads(diagnostics_path.read_text())
        else:
            metrics_path = case / "verify_cut_metrics.json"
            if not metrics_path.is_file():
                metrics_path = case / "cut_metrics.json"
            if (mode == "off" and not metrics_path.is_file()
                    and expected and expected.get("engine") == "sglang"
                    and "--speculative-verify-cut-metrics" not in method_args):
                return None
            check(metrics_path.is_file(), "missing native draft-cut counters")
            probe = json.loads(metrics_path.read_text())["per_dp_rank"][0]
        probe = canonical_fields(probe)
        check(probe.get("draft_cut") == mode, "worker draft-cut differs from method")
        execution = method.rsplit("+", 1)[-1]
        if execution in ("eager", "graph") and probe.get("draft_cut_execution") is not None:
            check(probe["draft_cut_execution"] == execution, "native draft-cut execution differs from method")

        counters = probe.get("draft_cut_counts", {})
        check("projected_rows" in counters and 0 <= counters["evaluated_rows"] <= counters["available_rows"],
              "invalid draft-cut counters")
        check(mode == "on" or counters["active_steps"] == 0, "off run used sparse draft output")
    if not diagnostics_path.exists():
        return None
    diagnostics = canonical_fields(json.loads(diagnostics_path.read_text()))
    mode = requested_mode("async_overlap", "--async_overlap")
    if mode is not None:
        check(diagnostics.get("async_overlap") == mode, "worker async_overlap differs from method")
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
        runs = [(canonical_fields(result), diagnostics) for result, diagnostics in runs]
        raw = runs[0][0]
        if raw.get("fixed_batch") is True:
            e2e_elapsed = sum(float(r["e2e_measurement_duration_s"]) for r, _ in runs)
            e2e_tokens = sum(float(r["e2e_output_throughput_tok_s"])
                             * float(r["e2e_measurement_duration_s"]) for r, _ in runs)
            verify_rounds = sum(int(r["total_spec_verify_ct"]) for r, _ in runs)
            accepted_drafts = sum(int(r["total_spec_num_correct_drafts"]) for r, _ in runs)
            row["fixed_batch"] = True
            row["batch_size"] = c
            row["fixed_batch_output_tokens"] = sum(int(r["fixed_batch_output_tokens"]) for r, _ in runs)
            row.update(
                e2e_measurement_duration_s=e2e_elapsed,
                e2e_output_throughput_tok_s=e2e_tokens / e2e_elapsed,
                mean_accept_length=(1 + accepted_drafts / verify_rounds if verify_rounds else None),
            )
        probe_mode = switch_mode(raw["label"], "draft_cut") or raw.get("draft_cut")
        if probe_mode is not None or raw.get("draft_cut_steps") is not None:
            row["draft_cut"] = probe_mode or "off"
            for field in ("steps", "active_steps", "available_rows", "evaluated_rows",
                          "projected_rows", "dense_reference_rows", "repair_rows"):
                key = "draft_cut_" + field
                if all(r.get(key) not in (None, "") for r, _ in runs):
                    row[key] = sum(int(r[key]) for r, _ in runs)
            dense = row.get("draft_cut_dense_reference_rows")
            if dense:
                row["draft_cut_projected_row_saving"] = 1 - row["draft_cut_projected_rows"] / dense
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
        async_modes = {
            (diagnostics.get("async_overlap") if diagnostics is not None
             else observation.get("async_overlap") or switch_mode(observation["label"], "async_overlap"))
            for observation, diagnostics in runs
        }
        if async_modes in ({"off"}, {"on"}):
            row["async_overlap"] = next(iter(async_modes))
        rows.append(row)
    baseline = {(r["dataset"], r["max_concurrency"]): r["output_throughput_tok_s"]
                for r in rows if r["label"] == "dflash+verify-cut"}
    for row in rows:
        base = baseline.get((row["dataset"], row["max_concurrency"]))
        row["speedup_vs_verify_cut"] = row["output_throughput_tok_s"] / base if base else None
    references = {(r["dataset"], r["max_concurrency"], r["label"]): r for r in rows}
    for row in rows:
        parts = row["label"].split("+")
        key = row["dataset"], row["max_concurrency"]
        def speedup(reference):
            base = references.get((*key, "+".join(reference)))
            return row["output_throughput_tok_s"] / base["output_throughput_tok_s"] if base else None

        if "draft_cut" in row:
            dense = [p for p in parts if p not in ("draft-cut", "eager", "graph")]
            row["speedup_vs_draft_cut_off"] = speedup(dense)
            if parts[-1] in ("eager", "graph"):
                row["draft_cut_execution"] = parts[-1]
                row["speedup_vs_draft_cut_eager"] = speedup(parts[:-1] + ["eager"])
        if row.get("async_overlap") == "on":
            reference = [p for p in parts if p != "async_overlap"]
            base = references.get((*key, "+".join(reference)))
            if base is not None and base.get("async_overlap") == "off":
                row["speedup_vs_async_off"] = speedup(reference)
    return rows



def report_experiment(root, *, allow_incomplete=False, make_plots=True):
    """Use the recorded plan for exact coverage; share collection and plotting code."""
    from run_benchmark import collect, write_csv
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
        key = (case.parents[2], point["dataset"], canonical_label(point["label"]), point["max_concurrency"])
        try:
            if key not in saved:
                raise ValueError("missing successful summary")
            row = saved[key]
            diag = validate_case(
                row,
                case,
                manifest["max_tokens"],
                point,
                ignore_eos=manifest.get("ignore_eos", False),
                method_args=point.get("method_args") or (),
            )
            label = canonical_label(point["label"])
            groups[(point["dataset"], label, point["max_concurrency"])].append((row, diag))
            accepted.append(dict(row, repeat=point["repeat"], label=label))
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
        plot_args = [str(root / "comparison.csv"), "--output-dir", str(root / "plots")]
        if rows[0].get("fixed_batch"):
            plot_args.append("--accept-length")
        plot(plot_args)
    print(f"Validated {len(accepted)}/{len(expected)} points; report: {root / 'comparison.csv'}", flush=True)
    return rows

