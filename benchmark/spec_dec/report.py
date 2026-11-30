"""Aggregate native SGLang and PSD benchmark results."""

import json
import math
from collections import defaultdict
from pathlib import Path

from method_labels import canonical_fields, canonical_label, switch_mode


def read_point_summary(case, expected):
    if (case / "FAILED").exists():
        raise ValueError("point failed")
    path = case / f"{expected['label']}_summary.json"
    if not path.is_file():
        # Older archives sometimes used a different spelling of the method label.
        paths = list(case.glob("*_summary.json"))
        if len(paths) != 1:
            raise ValueError("missing or ambiguous summary")
        path = paths[0]
    row, = json.loads(path.read_text())
    row = canonical_fields(row)
    if row["completed"] != row["num_requests"] or row["num_requests"] <= 0:
        raise ValueError("incomplete request count")
    for key in ("num_requests", "num_gpus", "max_concurrency", "arrival_process"):
        if row[key] != expected[key]:
            raise ValueError(f"unexpected {key}")
    if canonical_label(row["label"]) != canonical_label(expected["label"]):
        raise ValueError("method label differs")
    for mode in ("fixed_batch", "steady_concurrency"):
        if bool(row.get(mode)) != bool(expected.get(mode)):
            raise ValueError("measurement mode differs")
    for key in ("measurement_duration_s", "output_throughput_tok_s"):
        if not math.isfinite(row[key]) or row[key] <= 0:
            raise ValueError(f"invalid {key}")
    return row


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
        mode = next((m for m in ("fixed_batch", "steady_concurrency") if raw.get(m) is True), None)
        if mode is not None:
            e2e_elapsed = sum(float(r["e2e_measurement_duration_s"]) for r, _ in runs)
            e2e_tokens = sum(float(r["e2e_output_throughput_tok_s"])
                             * float(r["e2e_measurement_duration_s"]) for r, _ in runs)
            verify_rounds = sum(int(r["total_spec_verify_ct"]) for r, _ in runs)
            accepted_drafts = sum(int(r["total_spec_num_correct_drafts"]) for r, _ in runs)
            row[mode] = True
            if mode == "fixed_batch":
                row["batch_size"] = c
            tokens_field = f"{mode}_output_tokens"
            row[tokens_field] = sum(int(r[tokens_field]) for r, _ in runs)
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
    """Aggregate the points listed in the experiment plan."""
    from run_benchmark import write_csv
    import statistics
    root = Path(root).resolve()
    expected = json.loads((root / "experiment.json").read_text())["expected"]
    groups, accepted, errors = defaultdict(list), [], []
    for point in expected:
        case = root / point["path"]
        try:
            row = read_point_summary(case, point)
            diagnostics_path = case / "engine_diagnostics.json"
            diag = canonical_fields(json.loads(diagnostics_path.read_text())) if diagnostics_path.is_file() else {}
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
            errors.append(f"{point['path']}: {error}")
            continue
        label = canonical_label(point["label"])
        row.update(dataset=point["dataset"], label=label)
        groups[(point["dataset"], label, point["max_concurrency"])].append(
            (row, diag if "request_verify_rounds" in diag else None)
        )
        accepted.append(dict(row, repeat=point["repeat"]))
    if errors:
        details = "\n".join(errors)
        if not allow_incomplete or not accepted:
            raise ValueError(f"{len(errors)}/{len(expected)} points missing or incomplete\n{details}")
        print(details, flush=True)
    if not accepted:
        raise ValueError(f"No completed points in {root}")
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
        if rows[0].get("fixed_batch") or rows[0].get("steady_concurrency"):
            plot_args.append("--accept-length")
        plot(plot_args)
    print(f"Reported {len(accepted)}/{len(expected)} points in {root / 'comparison.csv'}", flush=True)
    return rows

