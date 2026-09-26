#!/usr/bin/env python3
"""Run on the target host; reuse run_benchmark.sh's client and experiment logic."""

import argparse
import json
import math
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

REPO = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent


def csv_values(text, cast):
    return [cast(x.strip()) for x in text.split(",")]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--target-model", "--model", default=os.getenv("TARGET_MODEL", "Qwen/Qwen3-8B")
    )
    p.add_argument(
        "--draft-model",
        default=os.getenv("DFLASH_DRAFT_MODEL", "z-lab/Qwen3-8B-DFlash-b16"),
    )
    p.add_argument("--tp-size", type=int, default=int(os.getenv("TP_SIZE", "2")))
    p.add_argument("--gpus", default=os.getenv("GPUS", "0,1"))
    p.add_argument("--draft-gpus", default=os.getenv("DRAFT_GPUS", "0"))
    p.add_argument("--draft-host", default=os.getenv("DRAFT_HOST", "liyi@100.64.0.8"))
    p.add_argument("--draft-repo", default="/home/liyi/sglang-remote-psd")
    p.add_argument("--draft-python", default="/home/liyi/sglang/.venv/bin/python")
    p.add_argument(
        "--target-address", default="12.12.12.17", help="target's RDMA address"
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=os.getenv("DATASET", str(BENCH / "dataset/sharegpt.jsonl")),
    )
    p.add_argument("--output-root", type=Path, default=os.getenv("OUTPUT_ROOT"))
    p.add_argument(
        "--concurrency", type=lambda s: csv_values(s, int), default="4,8,16,32,64,128"
    )
    p.add_argument(
        "--dcut",
        choices=["off", "fixed", "auto"],
        default="off",
        help="independent pruning policy; psd_tbo always uses two microbatches",
    )
    p.add_argument(
        "--ratios",
        type=lambda s: csv_values(s, float),
        help="only with --dcut fixed; default 1,0.75,0.5,0.25",
    )
    p.add_argument("--draft-tokens", type=int, default=16)
    p.add_argument(
        "--max-tokens", type=int, default=int(os.getenv("MAX_TOKENS", "1024"))
    )
    p.add_argument(
        "--prompt-max-tokens",
        type=int,
        default=int(os.getenv("PROMPT_MAX_TOKENS", "2048")),
    )
    p.add_argument("--mem-fraction-static", type=float, default=0.7)
    p.add_argument("--request-timeout-s", type=float, default=1800)
    p.add_argument("--cooldown-s", type=float, default=10)
    p.add_argument("--port", type=int, default=31000)
    p.add_argument("--transport-port", type=int, default=32580)
    p.add_argument("--local-port", type=int, default=32600)
    p.add_argument("--startup-timeout", type=int, default=600)
    p.add_argument("--case-timeout", type=int, default=3600)
    p.add_argument("--disable-target-cuda-graph", action="store_true")
    p.add_argument("--disable-draft-cuda-graph", action="store_true")
    p.add_argument(
        "--auto-profile-contexts",
        type=lambda s: csv_values(s, int),
        default="128,512,2048",
    )
    p.add_argument("--auto-profile-samples", type=int, default=3)
    p.add_argument("--auto-overlap-margin", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.ratios is not None and a.dcut != "fixed":
        p.error("--ratios is only used with --dcut fixed; auto uses --dcut auto")
    a.ratios = a.ratios if a.ratios is not None else [1, 0.75, 0.5, 0.25]
    if any(not math.isfinite(r) or not 0 < r <= 1 for r in a.ratios):
        p.error("ratios must be finite and in (0,1]")
    if (
        min(
            a.concurrency
            + [
                a.tp_size,
                a.max_tokens,
                a.prompt_max_tokens,
                a.auto_profile_samples,
                a.startup_timeout,
                a.case_timeout,
            ]
        )
        < 1
        or a.draft_tokens < 2
    ):
        p.error("counts must be positive and draft-tokens >= 2")
    if (
        not 0 < a.mem_fraction_static < 1
        or not math.isfinite(a.cooldown_s)
        or a.cooldown_s < 0
        or not math.isfinite(a.request_timeout_s)
        or a.request_timeout_s <= 0
    ):
        p.error("invalid memory fraction, cooldown or timeout")
    if (
        not math.isfinite(a.auto_overlap_margin)
        or a.auto_overlap_margin < 1
        or min(a.auto_profile_contexts) < a.draft_tokens
    ):
        p.error("invalid auto profiling contexts or overlap margin")
    if len(a.gpus.split(",")) != a.tp_size or len(a.draft_gpus.split(",")) != 1:
        p.error("gpus must match tp-size; draft requires one GPU")
    if a.draft_host.startswith("-") or any(c.isspace() for c in a.draft_host):
        p.error("invalid draft SSH destination")
    ports = [a.port, a.transport_port, a.transport_port + 1, a.local_port]
    if len(set(ports)) != len(ports) or any(not 1024 <= x <= 65535 for x in ports):
        p.error("invalid or overlapping ports")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    a.output_root = (
        a.output_root
        or BENCH / "results" / f"psd_tbo_{a.target_model.replace('/', '_')}_{stamp}"
    ).resolve()
    a.dataset = a.dataset.resolve()
    return a


def label_for(dcut, ratio):
    return "psd_tbo" + (
        "" if dcut == "off" else "_dcut_auto" if dcut == "auto" else f"_dcut_r{ratio:g}"
    )


def worker_spec(a, role, concurrency, ratio):
    repo = str(REPO) if role == "target" else a.draft_repo
    python = sys.executable if role == "target" else a.draft_python
    command = [
        python,
        "-m",
        "sglang.srt.speculative.psd_tbo",
        "--role",
        role,
        "--model",
        a.target_model,
        "--draft-model",
        a.draft_model,
        "--host",
        a.target_address,
        "--port",
        str(a.transport_port),
        "--local-port",
        str(a.local_port),
        "--http-port",
        str(a.port),
        "--target-tp",
        str(a.tp_size),
        "--max-running-requests",
        str(concurrency),
        "--block-size",
        str(a.draft_tokens),
        "--max-tokens",
        str(a.max_tokens),
        "--context-capacity",
        str(a.prompt_max_tokens + max(32, a.max_tokens) + a.draft_tokens + 256),
        "--mem-fraction-static",
        str(a.mem_fraction_static),
        "--timeout",
        str(a.startup_timeout),
        "--dcut",
        a.dcut,
        "--dcut-ratio",
        str(ratio),
        "--auto-profile-contexts",
        ",".join(map(str, a.auto_profile_contexts)),
        "--auto-profile-samples",
        str(a.auto_profile_samples),
        "--auto-overlap-margin",
        str(a.auto_overlap_margin),
    ]
    for name in ("disable_target_cuda_graph", "disable_draft_cuda_graph"):
        if getattr(a, name):
            command.append("--" + name.replace("_", "-"))
    env = dict(
        CUDA_VISIBLE_DEVICES=a.gpus if role == "target" else a.draft_gpus,
        PYTHONPATH=repo + "/python",
        PYTHONUNBUFFERED="1",
        NCCL_NET=os.getenv("NCCL_NET", "IB"),
        NCCL_IB_HCA=os.getenv("NCCL_IB_HCA", "mlx5_0"),
        NCCL_SOCKET_IFNAME=os.getenv("NCCL_SOCKET_IFNAME", "ibp65s0f0"),
        NCCL_DEBUG=os.getenv("NCCL_DEBUG", "WARN"),
        HF_HUB_OFFLINE=os.getenv("HF_HUB_OFFLINE", "1"),
    )
    return dict(command=command, env=env, cwd=repo, timeout=a.case_timeout)


def client_command(a, c, label, directory):
    return [
        sys.executable,
        str(BENCH / "benchmark_client.py"),
        "--url",
        f"http://127.0.0.1:{a.port}",
        "--label",
        label,
        "--dataset",
        str(a.dataset),
        "--tokenizer",
        a.target_model,
        "--load-points",
        f"{c}:{max(1, c // 2)}:{4 * c}",
        "--max-tokens",
        str(a.max_tokens),
        "--prompt-max-tokens",
        str(a.prompt_max_tokens),
        "--temperature",
        "0",
        "--seed",
        "1",
        "--request-timeout-s",
        str(a.request_timeout_s),
        "--cooldown-s",
        str(a.cooldown_s),
        "--output-dir",
        str(directory),
    ]


def stop_workers(workers):
    for process in workers:
        process.stdin.close()
    for process in workers:
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def run_point(a, c, label, ratio, directory):
    # Refuse occupied ports before starting either model.
    for host, port in [
        ("127.0.0.1", a.port),
        (a.target_address, a.transport_port),
        (a.target_address, a.transport_port + 1),
        ("0.0.0.0", a.local_port),
    ]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
    workers, logs = [], []
    client = None
    deadline = time.monotonic() + a.case_timeout
    try:
        for role in ("draft", "target"):
            spec = worker_spec(a, role, c, ratio)
            command = [
                spec["command"][0],
                spec["cwd"] + "/benchmark/spec_dec/psd_tbo_process.py",
                json.dumps(spec),
            ]
            if role == "draft":
                command = [
                    "ssh",
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=10",
                    "-o",
                    "ServerAliveInterval=10",
                    "-o",
                    "ServerAliveCountMax=3",
                    a.draft_host,
                    shlex.join(command),
                ]
            log = (directory / f"{role}.log").open("w")
            logs.append(log)
            workers.append(
                subprocess.Popen(
                    command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT
                )
            )
        ready_deadline = min(deadline, time.monotonic() + a.startup_timeout)
        while True:
            if any(p.poll() is not None for p in workers):
                raise RuntimeError(
                    "model worker exited; inspect target.log and draft.log"
                )
            try:
                with urlopen(
                    f"http://127.0.0.1:{a.port}/model_info", timeout=2
                ) as response:
                    info = json.load(response)
                if (
                    info["execution_mode"] != "psd_tbo"
                    or info["max_running_requests"] != c
                ):
                    raise RuntimeError("unexpected HTTP server")
                break
            except (URLError, TimeoutError):
                if time.monotonic() >= ready_deadline:
                    raise TimeoutError("model startup timed out")
                time.sleep(0.5)
        command = client_command(a, c, label, directory)
        (directory / "command.sh").write_text(shlex.join(command) + "\n")
        with (directory / "client.log").open("w") as log:
            client = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "HF_HUB_OFFLINE": os.getenv("HF_HUB_OFFLINE", "1")},
            )
            while client.poll() is None:
                if any(p.poll() is not None for p in workers):
                    raise RuntimeError("model worker exited during benchmark")
                if time.monotonic() >= deadline:
                    raise TimeoutError("benchmark point exceeded case-timeout")
                time.sleep(0.2)
            if client.returncode:
                raise RuntimeError("benchmark client failed; inspect client.log")
    finally:
        if client is not None and client.poll() is None:
            client.terminate()
            try:
                client.wait(timeout=5)
            except subprocess.TimeoutExpired:
                client.kill()
                client.wait()
        stop_workers(workers)
        for log in logs:
            log.close()


def main(argv=None):
    a = parse_args(argv)
    ratios = a.ratios if a.dcut == "fixed" else [1.0]
    if not a.dry_run:
        if not a.dataset.is_file():
            raise ValueError(f"dataset missing: {a.dataset}")
        a.output_root.mkdir(parents=True, exist_ok=True)
        if any(a.output_root.iterdir()):
            raise ValueError(f"output directory is not empty: {a.output_root}")
        (a.output_root / "config.json").write_text(
            json.dumps(vars(a), default=str, indent=2) + "\n"
        )
    failed = []
    for ratio in ratios:
        label = label_for(a.dcut, ratio)
        for c in a.concurrency:
            directory = a.output_root / label / f"c{c}_qps{max(1, c // 2)}_n{4 * c}"
            print(f"[{label}] C={c}, output={directory}", flush=True)
            if a.dry_run:
                for role in ("target", "draft"):
                    spec = worker_spec(a, role, c, ratio)
                    print(
                        role
                        + ": "
                        + shlex.join(
                            ["env"]
                            + [f"{k}={v}" for k, v in spec["env"].items()]
                            + spec["command"]
                        )
                    )
                print("client: " + shlex.join(client_command(a, c, label, directory)))
                continue
            directory.mkdir(parents=True)
            try:
                run_point(a, c, label, ratio, directory)
            except (OSError, ValueError, RuntimeError) as exc:
                failed.append(str(directory))
                (directory / "FAILED").write_text(str(exc) + "\n")
                print(f"FAILED: {exc}", file=sys.stderr, flush=True)
    if a.dry_run:
        return 0
    if list(a.output_root.glob("*/*/*_summary.json")):
        subprocess.run(
            [sys.executable, str(BENCH / "summarize_spectre.py"), str(a.output_root)],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(BENCH / "plot_performance.py"),
                str(a.output_root / "summary.csv"),
            ],
            check=True,
        )
    print(f"Completed: {a.output_root}; failed points: {len(failed)}")
    return int(bool(failed))


if __name__ == "__main__":

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
