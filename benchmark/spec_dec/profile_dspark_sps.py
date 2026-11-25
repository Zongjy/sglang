#!/usr/bin/env python3
"""Profile chain SD costs using the DSPARK execution path (TP layout unchanged).

Supports DSpark and independent DFlash checkpoints, including ZLab W16.
--draft-tokens includes the anchor. --2d scans request counts and extra-token
budgets on one server, then fits the native additive cost model. Use --draft-kind
dflash for logits-based D-Cut; its bootstrap table is only used to start the
server and is bypassed by forced budgets during measurement. Default caps cover
low/full verification and powers of two, deduplicated by executed graph.
Real acceptance preserves the serving kernels; temperature 0
profiles greedy, positive temperature profiles sampling. Legacy --fracs supported.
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
    if not values or any(not math.isfinite(item) or not 0 <= item <= 1 for item in values):
        raise argparse.ArgumentTypeError("budget fractions must be finite and in [0, 1]")
    return values


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="deepseek-ai/dspark_qwen3_8b_block7")
    parser.add_argument("--draft-kind", choices=("dspark", "dflash"), default="dspark")
    parser.add_argument("--draft-tokens", type=int, default=8,
                        help="Verify window including the anchor; use 16 for ZLab b16")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--2d", dest="two_dimensional", action="store_true",
                        help="Profile a compact request-count x budget grid without an existing SPS table")
    parser.add_argument("--fracs", type=budget_fractions,
                        help="Optional legacy extra-token fractions; implies --2d; duplicate graphs are skipped")
    parser.add_argument("--verify-caps", type=batch_sizes, help="Average anchor-inclusive caps; default powers of two up to window; deduplicated by graph")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--batch-size", type=batch_sizes, default=batch_sizes("32,64,128"),
                        help="Comma-separated running-request counts; max sets server and graph capacity")
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--min-steady-steps", type=int, default=32)
    parser.add_argument("--min-steady-seconds", type=float, default=1.0)
    parser.add_argument("--round-timeout", type=float, default=300.0)
    parser.add_argument("--ramp-token-slack", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=launch.MEM_FRACTION["sglang"])
    parser.add_argument("--chunked-prefill-size", type=int,
                        help="Native prefill token chunk size; -1 disables chunking")
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--case-timeout", type=int, default=7200)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--sglang-bin", default=str(launch.REPO / ".venv/bin/sglang"))
    parser.add_argument("--hf-hub-offline", choices=("0", "1"), default="1")
    parser.add_argument("--output", type=Path,
                        help="New SPS JSON path; default includes draft, target, window, TP, context and a unique UTC timestamp")
    parser.add_argument("--reuse", action="store_true", help="Validate and reuse an existing complete matching profile")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.draft_tokens < 2:
        parser.error("--draft-tokens must be >= 2")
    if args.fracs is not None and args.verify_caps is not None:
        parser.error("--fracs and --verify-caps are mutually exclusive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    args.two_dimensional = args.two_dimensional or args.fracs is not None or args.verify_caps is not None
    if args.two_dimensional and args.fracs is None and args.verify_caps is None:
        # A non-power-of-two cap connects B=48/96 graph buckets to the powers-of-two
        # grid. A disconnected additive fit can predict negative unmeasured costs.
        args.verify_caps = sorted({1, min(3, args.draft_tokens), args.draft_tokens,
                                  *[2**k for k in range(1, 16) if 2**k < args.draft_tokens]})
    if any(value < 1 for value in (args.input_len, args.min_steady_steps, args.repeats,
                                  args.startup_timeout, args.case_timeout)):
        parser.error("length, step/repeat counts and timeouts must be positive")
    if (not math.isfinite(args.min_steady_seconds) or args.min_steady_seconds < 0
            or not math.isfinite(args.round_timeout) or args.round_timeout <= 0
            or args.ramp_token_slack < 0):
        parser.error("invalid steady seconds, round timeout or ramp token slack")
    if args.chunked_prefill_size is not None and (args.chunked_prefill_size == 0 or args.chunked_prefill_size < -1):
        parser.error("chunked prefill size must be positive or -1")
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
            f"{draft}_{model}_b{args.draft_tokens}_tp{len(devices)}_ctx{args.input_len}_sps_"
            f"{'2d_' if args.two_dimensional else ''}{stamp}.json"
        )
    args.output = args.output.expanduser().resolve()
    if args.output.suffix != ".json":
        parser.error("--output must end in .json")
    return args


def build_plan(args):
    # Keep the native profiler's request budget in sync with round_max_new_tokens:
    # 8 warmup steps + max(steps, ceil(seconds / 0.02)) + 16 slack steps.
    max_tokens = (8 + max(args.min_steady_steps, math.ceil(args.min_steady_seconds / 0.02)) + 16) * args.draft_tokens
    max_tokens += args.ramp_token_slack
    method = sweep.Method(
        name="DeepSpec-SPS-profile",
        engine="sglang",
        draft_algorithm=args.draft_kind,
        draft_model=args.draft_model,
        draft_tokens=args.draft_tokens,
        args=(
            "--speculative-algorithm", "DSPARK",
            "--speculative-draft-model-path", args.draft_model,
            "--speculative-dspark-block-size", str(args.draft_tokens - 1),
            "--speculative-num-draft-tokens", str(args.draft_tokens),
            # SPS rounds must admit the full requested batch, including tail slots.
            "--min-free-slots-delay", "1",
            # Leave one request slot for in-flight chunked prefill. Capture
            # remains capped at max(batch_size); measured rows must still match B.
            "--cuda-graph-max-bs-decode", str(max(args.batch_size)),
            "--context-length", str(args.input_len + max_tokens + args.draft_tokens + 256),
        ) + ((
            "--speculative-dflash-verify-cut-mode", "auto",
            "--speculative-dflash-verify-cut-sps-table-path",
            str(args.output.with_suffix(".profile") / "bootstrap_sps.json"),
        ) if args.draft_kind == "dflash" and args.two_dimensional else ()),
        # fetch_server_context in the native profiler requires all three.
        env=(
            ("SGLANG_RAGGED_VERIFY_MODE", "compact" if args.two_dimensional else "static"),
            ("SGLANG_SIMULATE_ACC_LEN", "0"),
            ("SGLANG_DSPARK_ENABLE_SPS_RECORD", "1"),
        ),
    )
    settings = launch.LaunchSettings(
        target_model=args.target_model, draft_model=args.draft_model, draft_tokens=args.draft_tokens,
        max_tokens=max_tokens, prompt_max_tokens=args.input_len, gpus=args.gpus,
        python_bin=args.python_bin, sglang_bin=args.sglang_bin, http_port=args.port,
        mem_fraction_static=args.mem_fraction_static, chunked_prefill_size=args.chunked_prefill_size,
        startup_timeout=args.startup_timeout,
        case_timeout=args.case_timeout, hf_hub_offline=args.hf_hub_offline,
    )
    profiler = launch.Command(
        role="profiler",
        cwd=str(launch.REPO),
        argv=(
            args.python_bin, "-m", "sglang.benchmark.dspark_sps_profiler", "all",
            "--base-url", launch.base_url(settings),
            "--batch-size", *(str(size) for size in args.batch_size),
            *(("--fracs", *(str(frac) for frac in args.fracs)) if args.fracs is not None else ()),
            *(("--verify-caps", *(str(cap) for cap in args.verify_caps)) if args.verify_caps is not None else ()),
            "--input-len", str(args.input_len), "--temperature", str(args.temperature),
            "--top-p", str(args.top_p),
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


def validate_table(path, *, target_model, draft_model, draft_tokens, target_tp,
                   batch_sizes, temperature, top_p, input_len=None):
    """Do not silently use a partial grid or another model/topology's native table."""
    path = Path(path)
    table = json.loads(path.read_text())
    manifest = json.loads(path.with_name(path.name + ".manifest.json").read_text())
    expected = dict(target_model=target_model, draft_model=draft_model,
                    verify_num_draft_tokens=draft_tokens, tp_size=target_tp,
                    ragged_verify_mode="compact")
    mismatch = {k: (manifest.get(k), v) for k, v in expected.items() if manifest.get(k) != v}
    if mismatch:
        raise ValueError(f"Native profile identity mismatch in {path}: {mismatch}")
    if manifest.get("skipped_cases"):
        raise ValueError(f"Incomplete profile (skipped cases): {path}")
    missing = set(batch_sizes) - set(table.get("bs_probes", []))
    if missing:
        raise ValueError(f"Profile {path} lacks batch sizes {sorted(missing)}")
    settings = manifest.get("settings", {})
    for key, value in dict(temperature=temperature, top_p=top_p, input_len=input_len).items():
        if value is not None and settings.get(key) != value:
            raise ValueError(f"Profile {path}: {key}={settings.get(key)}, expected {value}")
    from sglang.srt.speculative.dspark_components.dspark_sps import SpsAdditiveCostTable
    fitted = SpsAdditiveCostTable.from_json(path.read_text())
    grid = sorted(manifest.get("graph_tokens", []))
    for batch in range(1, max(batch_sizes) + 1):
        upper = next((m for m in grid if m >= batch * draft_tokens), batch * draft_tokens)
        for tokens in range(batch, upper + 1):
            seconds = fitted.step_time(num_reqs=batch, budget=tokens - batch)
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Profile {path}: non-positive cost at B={batch}, M={tokens}; "
                                 "reprofile with connected budget probes (include --verify-caps 1,2,3,4,8,16 for W16)")
    return manifest


def main(argv=None):
    args = parse_args(argv)
    if args.reuse and args.output.is_file() and not args.dry_run:
        validate_table(args.output, target_model=args.target_model, draft_model=args.draft_model,
            draft_tokens=args.draft_tokens, target_tp=len(args.gpus.split(",")),
            batch_sizes=args.batch_size, temperature=args.temperature, top_p=args.top_p,
            input_len=args.input_len)
        print(f"Reusing validated native profile: {args.output}", flush=True)
        return 0
    work = args.output.with_suffix(".profile")
    paths = [
        args.output, work,
        args.output.with_name(args.output.stem + ".records.jsonl"),
        args.output.with_name(args.output.stem + ".rounds.jsonl"),
        args.output.with_name(args.output.name + ".manifest.json"),
        args.output.with_name(args.output.stem + ".plot.png"),
    ]
    if not args.dry_run and any(path.exists() for path in paths):
        raise FileExistsError(f"Output artifacts already exist; choose a new --output: {args.output}")
    method, settings, profiler = build_plan(args)
    plan = launch.commands(method, settings, max(args.batch_size) + 1, directory=work)
    print(f"Output: {args.output}", flush=True)
    print(f"Table binding: target={args.target_model}, draft={args.draft_model}, "
          f"verify_window={args.draft_tokens}, TP={len(args.gpus.split(','))}, context={args.input_len}, "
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
    if args.draft_kind == "dflash" and args.two_dimensional:
        # A positive placeholder lets D-Cut initialize. Every measured round
        # supplies a forced budget; this is never the resulting cost table.
        (work / "bootstrap_sps.json").write_text(json.dumps({
            "bias_seconds": 1.0, "bs_probes": [1], "alpha_seconds": [0.0],
            "m_probes": [1], "theta_seconds": [0.0],
        }) + "\n")
    (work / "profiler-command.sh").write_text(launch.format_command(profiler) + "\n")
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (work / "args.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Run server and profiler through the benchmark launcher.
    with launch.start(method, settings, concurrency=max(args.batch_size) + 1, directory=work) as engines:
        launch.run_client(profiler, engines, timeout=args.case_timeout, directory=work)
    # The native table stores timing buckets; keep model identity in its manifest.
    # Its existing settings, rounds and conversion details remain intact.
    manifest_path = args.output.with_name(args.output.name + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest.update(
        target_model=args.target_model,
        draft_model=args.draft_model,
        speculative_algorithm="DSPARK",
        draft_kind=args.draft_kind,
        speculative_dspark_block_size=args.draft_tokens - 1,
        verify_num_draft_tokens=args.draft_tokens,
        ragged_verify_mode="compact" if args.two_dimensional else "static",
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.two_dimensional:
        validate_table(args.output, target_model=args.target_model, draft_model=args.draft_model,
            draft_tokens=args.draft_tokens, target_tp=len(args.gpus.split(",")),
            batch_sizes=args.batch_size, temperature=args.temperature, top_p=args.top_p,
            input_len=args.input_len)


if __name__ == "__main__":
    main()

