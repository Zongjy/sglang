#!/usr/bin/env python3
"""Run historical baselines and psd_tbo with/without auto dcut on three domains."""

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parents[1]
DATASETS = dict(
    sharegpt="sharegpt.jsonl", math500="math500.jsonl", humaneval="HumanEval.jsonl"
)


def prompts(path, conversation_only=False):
    rows = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if conversation_only and row.get("category") != "conversation":
                continue
            turns = row.get("turns") or []
            if turns and isinstance(turns[0], str) and turns[0].strip():
                rows.append(turns[0])
    if not rows:
        raise ValueError(f"no usable prompts in {path}")
    return rows


def prepare_dataset(name, source, destination, count, dry_run):
    rows = prompts(source, conversation_only=name == "sharegpt")
    if name == "sharegpt":
        if len(rows) < count:
            raise ValueError(f"ShareGPT needs {count} prompts, found {len(rows)}")
        return source
    print(
        f"{name}: {len(rows)} source prompts; first {count} requests cycle in source order",
        flush=True,
    )
    if not dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w") as handle:
            for i in range(count):
                # Adapt only the client-facing schema; keep the original prompt text.
                handle.write(
                    json.dumps(
                        dict(
                            category="conversation",
                            source_dataset=name,
                            source_index=i % len(rows),
                            turns=[rows[i % len(rows)]],
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    return destination


def commands(args, name, dataset):
    root = args.output_root / name
    common = [
        "--dataset",
        str(dataset),
        "--target-model",
        "Qwen/Qwen3-8B",
        "--tp-size",
        "2",
        "--gpus",
        "0,1",
        "--mem-fraction-static",
        "0.7",
        "--concurrency",
        ",".join(map(str, args.concurrency)),
        "--max-tokens",
        str(args.max_tokens),
        "--prompt-max-tokens",
        str(args.prompt_max_tokens),
    ]
    yield [
        "bash",
        str(BENCH / "run_benchmark.sh"),
        *common,
        "--drafts",
        "ar,standalone,eagle3,dflash,auto",
        "--draft-request-ratio",
        "1",
        "--sps-table",
        str(args.sps_table),
        "--output-root",
        str(root / "baseline"),
    ]
    for mode in ("off", "auto"):
        command = [
            "bash",
            str(BENCH / "run_benchmark_psd_tbo.sh"),
            *common,
            "--draft-tokens",
            "16",
            "--dcut",
            mode,
            "--draft-gpus",
            "0",
            "--output-root",
            str(root / f"psd_{mode}"),
        ]
        yield command


def write_summary(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="sharegpt,math500,humaneval")
    parser.add_argument(
        "--concurrency",
        type=lambda s: [int(x) for x in s.split(",")],
        default="4,8,16,32,64,128",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--prompt-max-tokens", type=int, default=2048)
    parser.add_argument(
        "--sps-table", type=Path, default=BENCH / "results/dcut_cost_tp2_ctx2048.json"
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="read datasets and print commands; no GPU work or output files",
    )
    args = parser.parse_args()
    args.datasets = args.datasets.split(",")
    if any(name not in DATASETS for name in args.datasets) or len(
        set(args.datasets)
    ) != len(args.datasets):
        parser.error("datasets must be a unique subset of sharegpt,math500,humaneval")
    if min(args.concurrency + [args.max_tokens, args.prompt_max_tokens]) < 1 or len(
        set(args.concurrency)
    ) != len(args.concurrency):
        parser.error("counts must be positive; concurrency values must be unique")
    args.sps_table = args.sps_table.resolve()
    if not args.sps_table.is_file():
        parser.error(f"cost table missing: {args.sps_table}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    args.output_root = (
        args.output_root or BENCH / "results" / f"all_domains_{stamp}"
    ).resolve()
    if (
        not args.dry_run
        and args.output_root.exists()
        and any(args.output_root.iterdir())
    ):
        parser.error(f"output directory is not empty: {args.output_root}")
    count = 4 * max(args.concurrency)
    datasets = {
        name: prepare_dataset(
            name,
            BENCH / "dataset" / DATASETS[name],
            args.output_root / "datasets" / f"{name}.jsonl",
            count,
            args.dry_run,
        )
        for name in args.datasets
    }
    print(
        f"Output: {args.output_root}\n{len(datasets)} datasets × 7 methods × {len(args.concurrency)} concurrency points",
        flush=True,
    )
    env = dict(
        os.environ,
        PYTHON_BIN=sys.executable,
        SGLANG_BIN=str(REPO / ".venv/bin/sglang"),
        TARGET_MODEL="Qwen/Qwen3-8B",
        DFLASH_DRAFT_MODEL="z-lab/Qwen3-8B-DFlash-b16",
        STANDALONE_DRAFT_TOKENS="4",
        EAGLE3_DRAFT_TOKENS="4",
        DFLASH_DRAFT_TOKENS="16",
        DCUT_CONFIDENCE_HEAD="",
        COOLDOWN_S="10",
        REQUEST_TIMEOUT_S="1800",
    )
    failures, all_rows = [], []
    for name, dataset in datasets.items():
        root = args.output_root / name
        for command in commands(args, name, dataset):
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                result = subprocess.run(command, cwd=REPO, env=env)
                if result.returncode:
                    group = command[command.index("--output-root") + 1]
                    failures.append((name, group, result.returncode))
        if args.dry_run:
            continue
        rows = []
        for path in sorted(root.glob("*/summary.csv")):
            with path.open(newline="") as handle:
                rows.extend(csv.DictReader(handle))
        write_summary(root / "summary.csv", rows)
        all_rows.extend(dict(dataset=name, **row) for row in rows)
        write_summary(args.output_root / "summary.csv", all_rows)
        if any(row.get("completed") == row.get("num_requests") for row in rows):
            result = subprocess.run(
                [
                    sys.executable,
                    str(BENCH / "plot_performance.py"),
                    str(root / "summary.csv"),
                ]
            )
            if result.returncode:
                failures.append((name, "plot", result.returncode))
    if failures:
        print(f"Failed groups: {failures}", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
