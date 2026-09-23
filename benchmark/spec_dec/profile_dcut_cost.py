#!/usr/bin/env python3
"""Measure DFlash D-Cut decode cadence and write an auto cost JSON.

Launch one server per ratio, sweep real batch sizes, and fit
T_step(B, M_graph) = bias + alpha(B) + theta(M_graph). Times come from
SGLANG_RECORD_STEP_TIME, not request throughput or attention-only GPU time.
Adjacent full-batch decode log intervals identify steady samples; intervals
crossing prefill, idle, batch changes, or request retraction are rejected.
The profile sidecar retains raw observations, context lengths and launch args.
With --draft-request-ratio, fit a separate table for that fixed request ratio;
the JSON schema stays unchanged because drafted request count is a function of B.
Default table path: ``results/dcut_cost_tp{tp}_ctx{input_len}.json``.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
DECODE = re.compile(
    r"Decode batch(?: \[[^]]+\])?, #running-req: (\d+), #token: (\d+),"
    r".*?cuda graph: (True|False)"
)


def parse_list(value, convert):
    return sorted(set(convert(x) for x in value.split(",")))


def executed_tokens(total, grid):
    idx = bisect.bisect_left(grid, total)
    if idx == len(grid):
        raise ValueError(f"{total} tokens exceeds captured graph grid {grid}")
    return grid[idx]


def step_hist(info):
    states = info.get("internal_states") or []
    if not states or "step_time_dict" not in states[0]:
        raise RuntimeError("Server did not expose SGLANG_RECORD_STEP_TIME counters")
    return {int(k): v for k, v in states[0]["step_time_dict"].items()}


def steady_samples(log, before, after, batch_size, discard, min_intervals):
    """Match each decode marker with its exact wall-clock interval sample."""
    pending = {b: values[len(before.get(b, [])) :] for b, values in after.items()}
    offsets = {b: 0 for b in pending}
    rows = []
    previous_full = False
    for line in log.splitlines():
        if "Prefill batch" in line:
            previous_full = False
        match = DECODE.search(line)
        if not match:
            continue
        bs, tokens, graph = int(match[1]), int(match[2]), match[3] == "True"
        index = offsets.get(bs, 0)
        if index >= len(pending.get(bs, [])):
            raise RuntimeError(
                "Decode logs and timing counters disagree; refusing to fit"
            )
        seconds = pending[bs][index]
        offsets[bs] = index + 1
        full = bs == batch_size and graph
        if full and previous_full:
            if not math.isfinite(seconds) or seconds <= 0:
                raise RuntimeError("Non-positive or non-finite decode step time")
            rows.append({"seconds": seconds, "mean_context_tokens": tokens / bs})
        previous_full = full
    if any(offsets[b] != len(values) for b, values in pending.items()):
        raise RuntimeError("Timing counters have unmatched decode logs")
    # The first full interval can still contain graph/JIT warmup; the last
    # interval is discarded conservatively around the completion boundary.
    rows = rows[discard:-1]
    if len(rows) < min_intervals:
        raise RuntimeError(
            f"Only {len(rows)} steady intervals at B={batch_size}; need {min_intervals}. "
            "Increase --decode-tokens or reduce --log-interval. Check KV capacity "
            "and the actual running batch size in server.log."
        )
    return rows


def fit_table(cells):
    """Unbinned additive least squares; preserve small CUDA graph tiers."""
    batches = sorted({c["bs"] for c in cells})
    tokens = sorted({c["M"] for c in cells})
    if len(batches) < 2 or len(tokens) < 2:
        raise ValueError(
            "Fit requires at least two batch sizes and two graph token sizes"
        )
    bcols = {b: i + 1 for i, b in enumerate(batches[1:])}
    mcols = {m: len(batches) + i for i, m in enumerate(tokens[1:])}
    design = np.zeros((len(cells), len(batches) + len(tokens) - 1))
    target = np.array([c["T"] for c in cells])
    for i, cell in enumerate(cells):
        design[i, 0] = 1
        if cell["bs"] in bcols:
            design[i, bcols[cell["bs"]]] = 1
        if cell["M"] in mcols:
            design[i, mcols[cell["M"]]] = 1
    beta, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != design.shape[1]:
        raise ValueError(
            "Disconnected B/M probes: add overlapping batch sizes or ratios"
        )
    table = {
        "bias_seconds": float(beta[0]),
        "bs_probes": batches,
        "alpha_seconds": [0.0] + [float(beta[bcols[b]]) for b in batches[1:]],
        "m_probes": tokens,
        "theta_seconds": [0.0] + [float(beta[mcols[m]]) for m in tokens[1:]],
    }
    if table["bias_seconds"] <= 0 or not np.isfinite(beta).all():
        raise ValueError("Invalid fit; inspect raw timings and add calibration probes")
    # Clamped linear interpolation lies between grid corners; positivity at
    # every corner guarantees valid costs for all interpolated candidates.
    if any(
        beta[0] + a + t <= 0
        for a in table["alpha_seconds"]
        for t in table["theta_seconds"]
    ):
        raise ValueError("Fit predicts non-positive costs; inspect profile data")
    relative = np.abs(design @ beta - target) / target
    stats = {
        "mean_relative_error": float(relative.mean()),
        "max_relative_error": float(relative.max()),
        "num_cells": len(cells),
        "rank": int(rank),
    }
    return table, stats


def get_info(base):
    response = requests.get(base + "/server_info", timeout=30)
    response.raise_for_status()
    return response.json()


def stop_server(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def generate(base, input_ids, batch_size, tokens, timeout):
    response = requests.post(
        base + "/generate",
        json={
            "input_ids": [input_ids] * batch_size,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": tokens,
                "ignore_eos": True,
            },
        },
        timeout=timeout,
    )
    response.raise_for_status()
    rows = response.json()
    if len(rows) != batch_size or any(
        r["meta_info"]["completion_tokens"] != tokens for r in rows
    ):
        raise RuntimeError("Incomplete measurement requests")
    if any(r["meta_info"].get("num_retractions", 0) for r in rows):
        raise RuntimeError(
            "KV retraction contaminated the point; increase memory or shorten input/output"
        )
    return rows


def run(args):
    from transformers import AutoTokenizer

    args.output = args.output.resolve()
    work = args.output.with_suffix(".profile")
    if args.output.exists() or work.exists():
        raise ValueError(
            f"Output already exists: {args.output} or {work}; use a new path"
        )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    work.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.target_model,
        trust_remote_code=True,
        local_files_only=os.environ.get("HF_HUB_OFFLINE", "1") == "1",
    )
    seed = tokenizer.encode(
        "Explain how a computer executes a program using memory, arithmetic and control flow. ",
        add_special_tokens=False,
    )
    input_ids = (seed * (args.input_len // len(seed) + 1))[: args.input_len]
    base = f"http://127.0.0.1:{args.port}"
    cells = []
    metadata = {
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "measurement": "steady decode wall-clock cadence, overlap enabled, synthetic greedy input",
        "cost_token_axis": "executed CUDA graph tokens including padding",
        "selector_cpu_overhead_included": False,
        "hostname": socket.gethostname(),
        "servers": [],
        "cells": cells,
    }
    for ratio in args.ratios:
        point = work / f"ratio_{ratio:g}"
        point.mkdir()
        log_path = point / "server.log"
        command = [
            str(args.sglang_bin),
            "serve",
            "--model-path",
            args.target_model,
            "--tensor-parallel-size",
            str(args.tp_size),
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            args.draft_model,
            "--speculative-dflash-block-size",
            str(args.window),
            "--speculative-dflash-dcut-mode",
            "fixed",
            "--speculative-dflash-dcut-ratio",
            str(ratio),
            "--speculative-dflash-draft-request-ratio",
            str(args.draft_request_ratio),
            "--attention-backend",
            args.attention_backend,
            "--speculative-draft-attention-backend",
            args.draft_attention_backend,
            "--mem-fraction-static",
            str(args.mem_fraction_static),
            "--max-running-requests",
            str(max(args.batch_sizes)),
            "--min-free-slots-delay",
            str(args.min_free_slots_delay),
            "--cuda-graph-max-bs-decode",
            str(max(args.batch_sizes)),
            "--decode-log-interval",
            str(args.log_interval),
            "--disable-prefill-cuda-graph",
            "--disable-radix-cache",
            "--skip-server-warmup",
            "--random-seed",
            "1",
            "--trust-remote-code",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ]
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES=args.gpus,
            PYTHONPATH=str(ROOT / "python"),
            HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE", "1"),
            SGLANG_FORCE_SHUTDOWN="1",
            SGLANG_RAGGED_VERIFY_MODE="compact",
            SGLANG_RECORD_STEP_TIME="1",
            SGLANG_SPEC_PHASE_PROF="0",
        )
        (point / "command.json").write_text(json.dumps(command, indent=2))
        print(f"Starting rho={ratio:g}; log: {log_path}", flush=True)
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                env=env,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                deadline = time.monotonic() + args.startup_timeout
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"Server exited during startup; see {log_path}"
                        )
                    try:
                        response = requests.get(base + "/model_info", timeout=2)
                        if response.ok:
                            break
                    except requests.RequestException:
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Server startup timed out; see {log_path}")
                    time.sleep(1)
                info = get_info(base)
                capture_bs = info["cuda_graph_config"]["decode"]["bs"]
                grid = sorted(b * args.window for b in capture_bs)
                metadata["servers"].append(
                    {"ratio": ratio, "capture_num_tokens": grid, "server_info": info}
                )
                for bs in args.batch_sizes:
                    generate(
                        base, input_ids, bs, args.warmup_tokens, args.request_timeout
                    )
                    before = step_hist(get_info(base))
                    offset = log_path.stat().st_size
                    generate(
                        base, input_ids, bs, args.decode_tokens, args.request_timeout
                    )
                    after = step_hist(get_info(base))
                    with log_path.open("rb") as handle:
                        handle.seek(offset)
                        text = handle.read().decode()
                    samples = steady_samples(
                        text,
                        before,
                        after,
                        bs,
                        args.discard_intervals,
                        args.min_intervals,
                    )
                    draft_bs = min(bs, math.ceil(bs * args.draft_request_ratio))
                    total = bs + max(
                        0, math.ceil(draft_bs * args.window * ratio) - draft_bs
                    )
                    cell = {
                        "bs": bs,
                        "draft_bs": draft_bs,
                        "ratio": ratio,
                        "kept_tokens": total,
                        "M": executed_tokens(total, grid),
                        "T": statistics.median(r["seconds"] for r in samples),
                        "steady_decode_steps": len(samples) * args.log_interval,
                        "samples": samples,
                    }
                    cells.append(cell)
                    (work / "measurements.json").write_text(
                        json.dumps(metadata, indent=2)
                    )
                    print(
                        f"B={bs} rho={ratio:g} kept={total} graph={cell['M']} "
                        f"T_step={1000 * cell['T']:.3f} ms ({len(samples)} intervals)",
                        flush=True,
                    )
            finally:
                stop_server(process)
    table, fit = fit_table(cells)
    metadata["fit"] = fit
    (work / "measurements.json").write_text(json.dumps(metadata, indent=2))
    args.output.write_text(json.dumps(table, indent=2) + "\n")
    print(
        f"Wrote {args.output}; fit mean error={fit['mean_relative_error']:.1%}, "
        f"max error={fit['max_relative_error']:.1%}. Raw data: {work}",
        flush=True,
    )
    if fit["max_relative_error"] > 0.25:
        print(
            "WARNING: additive fit error exceeds 25%; inspect measurements before using this table.",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Cost table JSON (default: results/dcut_cost_tp{tp}_ctx{input_len}.json)",
    )
    parser.add_argument(
        "--fit-from",
        type=Path,
        help="Refit a saved .profile/measurements.json without starting a server",
    )
    parser.add_argument("--target-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument("--batch-sizes", default="4,8,16,32,64,128")
    parser.add_argument("--ratios", default="0.0625,0.125,0.25,0.5,0.75,1")
    parser.add_argument(
        "--draft-request-ratio",
        type=float,
        default=1.0,
        help="Fixed fraction of requests to draft, in (0,1]; use a separate table per fraction",
    )
    parser.add_argument(
        "--sglang-bin",
        type=Path,
        default=Path(os.environ.get("SGLANG_BIN", str(ROOT / ".venv/bin/sglang"))),
        help="sglang executable (or SGLANG_BIN); PYTHONPATH always selects this worktree",
    )
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument(
        "--input-len",
        type=int,
        default=2048,
        help="Initial prompt tokens; actual KV lengths are saved with samples",
    )
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--warmup-tokens", type=int, default=64)
    parser.add_argument("--log-interval", type=int, default=2)
    parser.add_argument("--discard-intervals", type=int, default=1)
    parser.add_argument("--min-intervals", type=int, default=3)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument(
        "--attention-backend", choices=("flashinfer", "fa3"), default="flashinfer"
    )
    parser.add_argument(
        "--draft-attention-backend", choices=("flashinfer", "fa3"), default="flashinfer"
    )
    parser.add_argument("--mem-fraction-static", type=float, default=0.7)
    parser.add_argument(
        "--min-free-slots-delay",
        type=int,
        default=1,
        help="Forwarded to the server; 1 disables prefill refill delay so profiling can reach the requested full batch (default: 1)",
    )
    parser.add_argument("--port", type=int, default=32117)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--request-timeout", type=float, default=1200)
    args = parser.parse_args()
    if (
        not math.isfinite(args.draft_request_ratio)
        or not 0 < args.draft_request_ratio <= 1
    ):
        parser.error(
            "--draft-request-ratio must be in (0,1]; all-AR needs no auto table"
        )
    if args.output is None:
        suffix = (
            f"_draftreq{args.draft_request_ratio:g}"
            if args.draft_request_ratio != 1
            else ""
        )
        args.output = (
            RESULTS / f"dcut_cost_tp{args.tp_size}_ctx{args.input_len}{suffix}.json"
        )
    if args.fit_from is not None:
        if args.output.exists():
            parser.error("Output exists; choose a new --output path")
        data = json.loads(args.fit_from.read_text())
        table, stats = fit_table(data["cells"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(table, indent=2) + "\n")
        print(json.dumps(stats, indent=2))
        return
    args.batch_sizes = parse_list(args.batch_sizes, int)
    args.ratios = parse_list(args.ratios, float)
    if len(args.batch_sizes) < 2 or min(args.batch_sizes) < 1:
        parser.error("--batch-sizes needs at least two positive sizes")
    if len(args.ratios) < 2 or any(
        not math.isfinite(r) or not 0 < r <= 1 for r in args.ratios
    ):
        parser.error("--ratios needs at least two finite ratios in (0,1]")
    if (
        args.window < 2
        or min(
            args.input_len,
            args.decode_tokens,
            args.warmup_tokens,
            args.log_interval,
            args.min_intervals,
            args.tp_size,
        )
        < 1
    ):
        parser.error("window must be >=2 and length/count arguments must be positive")
    if args.discard_intervals < 0 or not 0 < args.mem_fraction_static < 1:
        parser.error(
            "discard intervals must be >=0 and memory fraction must be in (0,1)"
        )
    if args.min_free_slots_delay < 0:
        parser.error("--min-free-slots-delay must be >=0 (0 or 1 disables the delay)")

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    run(args)


if __name__ == "__main__":
    main()
