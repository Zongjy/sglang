"""Collect full-window DFlash acceptance sequences using the remote TP2/TP1 setup.

This measures predictability, not CUT throughput. The existing Poisson client,
warmup/reset, worker watchdogs and dataset selection are reused unchanged.
"""

import argparse
import json
import os
from pathlib import Path

import run_benchmark
import sweep


def validate_trace(directory, method, samples, max_tokens):
    metadata = None
    requests = {}
    nrows = advances = keeps = 0
    for line in (directory / "acceptance_trace.jsonl").open():
        row = json.loads(line)
        if row["type"] == "metadata":
            if metadata is not None:
                raise ValueError("duplicate trace metadata")
            metadata = row
            continue
        rid = row["request_id"]
        state = requests.setdefault(rid, dict(round=0, output=1, prompt=row["prompt_sha256"]))
        assert row["round"] == state["round"] + 1
        assert row["output_start"] == state["output"]
        assert row["prompt_sha256"] == state["prompt"]
        assert 1 <= row["advance"] <= row["keep"] <= 16
        assert row["keep"] == min(16, max_tokens - row["output_start"])
        assert len(row["output_tokens"]) == row["advance"]
        assert row["accepted_drafts"] == row["advance"] - 1
        assert len(row["confidence"]) == 15
        state["round"] += 1
        state["output"] += row["advance"]
        nrows += 1
        advances += row["advance"]
        keeps += row["keep"]
    assert metadata["warmup_excluded"] and metadata["dcut"] == "off"
    assert len(requests) == samples
    assert all(r["output"] == max_tokens for r in requests.values())
    diagnostics = json.loads((directory / "engine_diagnostics.json").read_text())
    assert diagnostics["request_verify_rounds"] == nrows
    assert diagnostics["actual_commits"] == advances == samples * (max_tokens - 1)
    assert diagnostics["verify_positions"] == keeps
    assert not diagnostics["includes_warmup"]
    summary = json.loads(sweep.summary_path(directory, method).read_text())[0]
    assert summary["completed"] == summary["num_requests"] == samples
    report = dict(requests=samples, unique_prompts=len({r["prompt"] for r in requests.values()}),
                  rounds=nrows, decode_advances=advances, verify_positions=keeps,
                  warmup_excluded=True, all_rounds_contiguous=True, counters_match=True)
    (directory / "trace_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Trace validated: " + json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", default="math500,sharegpt")
    parser.add_argument("--concurrency", default="32,128")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.samples < max(map(int, args.concurrency.split(","))):
        parser.error("samples must be at least the largest concurrency")
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    sweep._shape = lambda c: (c, max(1, c // 2), args.samples)
    original = run_benchmark.run_point

    def traced_point(run, dataset, method, concurrency, directory):
        os.environ["SGLANG_PSD_ACCEPTANCE_TRACE"] = str(directory / "acceptance_trace.jsonl")
        original(run, dataset, method, concurrency, directory)
        validate_trace(directory, method, args.samples, args.max_tokens)

    run_benchmark.run_point = traced_point
    settings = [
        "--methods", "dflash-tbo", "--target-model", "Qwen/Qwen3-8B",
        "--dflash-model", "z-lab/Qwen3-8B-DFlash-b16", "--dflash-draft-tokens", "16",
        "--gpus", "0,1", "--draft-gpus", "0", "--draft-host", "liyi@12.12.12.16",
        "--draft-repo", "/raid0/liyi/sglang-tp2-remote-cut",
        "--draft-python", "/raid0/liyi/sglang-tp2-remote-cut/python-worker",
        "--target-address", "12.12.12.17", "--target-iface", "ibp65s0f0",
        "--target-hca", "mlx5_0", "--draft-iface", "ibs1", "--draft-hca", "mlx5_2",
        "--http-port", "31120", "--transport-port", "32720", "--local-port", "32820",
        "--datasets", args.datasets, "--concurrency", args.concurrency,
        "--max-tokens", str(args.max_tokens), "--prompt-max-tokens", "2048",
        "--temperature", "0", "--top-p", "1", "--mem-fraction-static", "0.7",
        "--warmup-requests", "32", "--warmup-max-tokens", "256", "--warmup-concurrency", "32",
        "--cooldown-s", "2", "--startup-timeout", "1800", "--case-timeout", "3600",
        "--output-root", str(root / "compare"), "--no-plot",
    ]
    if args.dry_run:
        settings.append("--dry-run")
    manifest = dict(
        purpose="uncensored full-window acceptance temporal analysis, not a CUT throughput comparison",
        samples_per_point=args.samples, full_window=16, max_tokens=args.max_tokens,
        datasets=args.datasets.split(","), concurrency=list(map(int,args.concurrency.split(","))),
        execution_mode="psd_tbo", target_tp=2, draft_tp=1, poisson_qps="C/2",
        ignore_eos=True, warmup_requests=32, warmup_tokens=256,
        benchmark_argv=settings,
    )
    (root / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return run_benchmark.main(settings)


if __name__ == "__main__":
    raise SystemExit(main())
