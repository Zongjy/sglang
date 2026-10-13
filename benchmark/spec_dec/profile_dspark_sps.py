#!/usr/bin/env python3
"""Launch DeepSpec b8 and profile its SPS table for compact scheduling.

b8 means seven draft positions plus the anchor. The DSPARK execution path supports
DSpark and DeepSpec DFlash (markov_rank=0) checkpoints via --draft-model. A table
is bound to its target/draft models, TP layout and context length; it must be
profiled again when these change. --dry-run only prints commands.
--2d profiles a compact DSpark request-count x verify-budget grid and fits an
additive cost model; no existing SPS table is needed. Without --2d, use the
static one-dimensional sweep. Two-dimensional sampling requires a DSpark
checkpoint with its trained confidence head.
The native profiler records the batches that fit the server's KV capacity;
inspect its manifest/rounds before using the table at larger concurrency.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import launch
import sweep


def batch_sizes(value):
    try:
        values = sorted({int(item) for item in value.split(",")})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or values[0] < 1:
        raise argparse.ArgumentTypeError("batch sizes must be positive")
    return values


def budget_fractions(value):
    try:
        values = sorted({float(item) for item in value.split(",")})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated fractions") from exc
    if not values or any(not math.isfinite(item) or not 0 < item <= 1 for item in values):
        raise argparse.ArgumentTypeError("budget fractions must be finite and in (0, 1]")
    return values


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="deepseek-ai/dspark_qwen3_8b_block7")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--2d", dest="two_dimensional", action="store_true",
                        help="Profile a compact request-count x budget grid without an existing SPS table")
    parser.add_argument("--fracs", type=budget_fractions,
                        help="Comma-separated extra-token budget fractions; implies --2d (default: 0.125,0.25,0.5,0.75,1)")
    parser.add_argument("--batch-size", type=batch_sizes, default=batch_sizes("1,2,4,8,16,32,64,128"),
                        help="Comma-separated running-request counts; max sets server and graph capacity")
    parser.add_argument("--input-len", type=int, default=2048)
    parser.add_argument("--min-steady-steps", type=int, default=32)
    parser.add_argument("--min-steady-seconds", type=float, default=10.0)
    parser.add_argument("--round-timeout", type=float, default=300.0)
    parser.add_argument("--ramp-token-slack", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=launch.MEM_FRACTION["sglang"])
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--case-timeout", type=int, default=7200)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--sglang-bin", default=str(launch.REPO / ".venv/bin/sglang"))
    parser.add_argument("--hf-hub-offline", choices=("0", "1"), default="1")
    parser.add_argument("--output", type=Path,
                        help="New SPS JSON path; default includes draft, target, b8, TP, context and a unique UTC timestamp")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.two_dimensional = args.two_dimensional or args.fracs is not None
    if args.two_dimensional and args.fracs is None:
        args.fracs = budget_fractions("0.125,0.25,0.5,0.75,1")
    if any(value < 1 for value in (args.input_len, args.min_steady_steps, args.repeats,
                                  args.startup_timeout, args.case_timeout)):
        parser.error("length, step/repeat counts and timeouts must be positive")
    if (not math.isfinite(args.min_steady_seconds) or args.min_steady_seconds < 0
            or not math.isfinite(args.round_timeout) or args.round_timeout <= 0
            or args.ramp_token_slack < 0):
        parser.error("invalid steady seconds, round timeout or ramp token slack")
    if not 0 < args.mem_fraction_static < 1:
        parser.error("--mem-fraction-static must be between 0 and 1")
    devices = [part.strip() for part in args.gpus.split(",")]
    if any(not device for device in devices) or len(set(devices)) != len(devices):
        parser.error("--gpus must contain distinct nonempty device identifiers")
    args.gpus = ",".join(devices)
    if args.output is None:
        model = re.sub(r"[^a-z0-9]+", "_", args.target_model.rsplit("/", 1)[-1].lower()).strip("_")
        draft = re.sub(r"[^a-z0-9]+", "_", args.draft_model.rstrip("/").rsplit("/", 1)[-1].lower()).strip("_")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = launch.BENCH / "results" / (
            f"{draft}_{model}_b8_tp{len(devices)}_ctx{args.input_len}_sps_"
            f"{'2d_' if args.two_dimensional else ''}{stamp}.json"
        )
    args.output = args.output.expanduser().resolve()
    if args.output.suffix != ".json":
        parser.error("--output must end in .json")
    return args


def build_plan(args):
    # Keep the native profiler's request budget in sync with round_max_new_tokens:
    # 8 warmup steps + max(steps, ceil(seconds / 0.02)) + 64 slack steps.
    max_tokens = 8 + max(args.min_steady_steps, math.ceil(args.min_steady_seconds / 0.02)) + 64
    max_tokens += args.ramp_token_slack
    method = sweep.Method(
        name="DeepSpec-SPS-profile",
        engine="sglang",
        draft_algorithm="dspark",
        draft_model=args.draft_model,
        draft_tokens=8,
        args=(
            "--speculative-algorithm", "DSPARK",
            "--speculative-draft-model-path", args.draft_model,
            "--speculative-dspark-block-size", "7",
            "--speculative-num-draft-tokens", "8",
            # SPS rounds must admit the full requested batch, including tail slots.
            "--min-free-slots-delay", "1",
            "--context-length", str(args.input_len + max_tokens + 8 + 256),
        ),
        # fetch_server_context in the native profiler requires all three.
        env=(
            ("SGLANG_RAGGED_VERIFY_MODE", "compact" if args.two_dimensional else "static"),
            ("SGLANG_SIMULATE_ACC_LEN", "1"),
            ("SGLANG_DSPARK_ENABLE_SPS_RECORD", "1"),
        ),
    )
    settings = launch.LaunchSettings(
        target_model=args.target_model, draft_model=args.draft_model, draft_tokens=8,
        max_tokens=max_tokens, prompt_max_tokens=args.input_len, gpus=args.gpus,
        python_bin=args.python_bin, sglang_bin=args.sglang_bin, http_port=args.port,
        mem_fraction_static=args.mem_fraction_static, startup_timeout=args.startup_timeout,
        case_timeout=args.case_timeout, hf_hub_offline=args.hf_hub_offline,
    )
    profiler = launch.Command(
        role="profiler",
        cwd=str(launch.REPO),
        argv=(
            args.python_bin, "-m", "sglang.benchmark.dspark_sps_profiler", "all",
            "--base-url", launch.base_url(settings),
            "--batch-size", *(str(size) for size in args.batch_size),
            *(("--fracs", *(str(frac) for frac in args.fracs)) if args.two_dimensional else ()),
            "--input-len", str(args.input_len), "--temperature", "0",
            "--min-steady-steps", str(args.min_steady_steps),
            "--min-steady-seconds", str(args.min_steady_seconds),
            "--round-timeout", str(args.round_timeout),
            "--ramp-token-slack", str(args.ramp_token_slack),
            "--repeats", str(args.repeats),
            "--out", str(args.output), "--no-plot",
        ),
        env=(
            ("PYTHONPATH", str(launch.REPO / "python")),
            ("HF_HUB_OFFLINE", args.hf_hub_offline),
            ("TRANSFORMERS_OFFLINE", args.hf_hub_offline),
        ),
    )
    return method, settings, profiler


def main():
    args = parse_args()
    work = args.output.with_suffix(".profile")
    paths = [
        args.output, work,
        args.output.with_name(args.output.stem + ".records.jsonl"),
        args.output.with_name(args.output.stem + ".rounds.jsonl"),
        args.output.with_name(args.output.name + ".manifest.json"),
        args.output.with_name(args.output.stem + ".plot.png"),
    ]
    if any(path.exists() for path in paths):
        raise FileExistsError(f"Output artifacts already exist; choose a new --output: {args.output}")
    method, settings, profiler = build_plan(args)
    plan = launch.commands(method, settings, max(args.batch_size), directory=work)
    print(f"Output: {args.output}", flush=True)
    print(f"Table binding: target={args.target_model}, draft={args.draft_model}, "
          f"verify_window=8, TP={len(args.gpus.split(','))}, context={args.input_len}, "
          f"mode={'compact/2d' if args.two_dimensional else 'static/1d'}", flush=True)
    print(f"Logs: {work} (client.log contains profiler output)", flush=True)
    for command in (*plan, profiler):
        print(f"cd {command.cwd} && {launch.format_command(command)}", flush=True)
    if args.dry_run:
        return
    # Refuse an existing listener before starting or sending traffic to a server.
    with socket.socket() as probe:
        # Match the server socket so a recently closed listener in TIME_WAIT
        # does not look occupied; an active listener still makes bind fail.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    work.mkdir(parents=True, exist_ok=False)
    (work / "profiler-command.sh").write_text(launch.format_command(profiler) + "\n")
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (work / "args.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Run server and profiler through the benchmark launcher.
    with launch.start(method, settings, concurrency=max(args.batch_size), directory=work) as engines:
        launch.run_client(profiler, engines, timeout=args.case_timeout, directory=work)
    # The native table stores timing buckets; keep model identity in its manifest.
    # Its existing settings, rounds and conversion details remain intact.
    manifest_path = args.output.with_name(args.output.name + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest.update(
        target_model=args.target_model,
        draft_model=args.draft_model,
        speculative_algorithm="DSPARK",
        speculative_dspark_block_size=7,
        verify_num_draft_tokens=8,
        ragged_verify_mode="compact" if args.two_dimensional else "static",
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

