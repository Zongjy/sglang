#!/usr/bin/env python3
"""Diagnose PSD verify latency at fixed shapes, without changing its scheduler.

Runs on the target host with a local drafter on a second GPU. Reuses the real
TargetExecutor.verify and benchmark worker configuration. Profiling traces are
collected separately from latency samples to avoid charging profiler overhead.
"""

import argparse
from collections import Counter
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import launch
import sweep


def profiler_config(contexts):
    """The SBO-suffix method and the single-host two-GPU layout this profiler drives."""
    method = sweep.methods(["sbo_suffix"], sweep.MethodOptions())[0]
    settings = launch.LaunchSettings(
        target_model=os.getenv("TARGET_MODEL", "Qwen/Qwen3-8B"),
        draft_model=os.getenv("DFLASH_DRAFT_MODEL", "z-lab/Qwen3-8B-DFlash-b16"),
        draft_tokens=16,
        max_tokens=int(os.getenv("MAX_TOKENS", "1024")),
        prompt_max_tokens=max(2048, max(contexts)),
        gpus="0",
        draft_gpus="1",
        draft_host="local",
    )
    return method, settings


def worker_spec(config, role, concurrency, directory):
    """One PSD engine as a plain dict, the shape this profiler spawns it in.

    Unwrapped on purpose: unlike a sweep point, this script drives the engine
    directly so it can hold the target in-process for shape-controlled probes.
    """
    method, settings = config
    command = launch.worker_command(
        role, method, settings, concurrency, directory=directory
    )
    return dict(command=list(command.argv), cwd=command.cwd, env=dict(command.env))


def summarize_trace(path):
    """GPU work within CPU probe spans; nested CPU durations are not additive."""
    events = json.loads(path.read_text())["traceEvents"]
    spans = [
        e
        for e in events
        if e.get("cat") == "user_annotation"
        and e.get("ph") == "X"
        and e.get("name", "").startswith("PROBE/")
    ]
    result = []
    for mode in ("PROBE/target_only", "PROBE/overlap"):
        selected = [s for s in spans if s["name"] == mode]
        if not selected:
            continue
        gpu, host = Counter(), Counter()
        for span in selected:
            start, end = span["ts"], span["ts"] + span["dur"]
            for event in events:
                if (
                    event.get("ph") != "X"
                    or event.get("ts", -1) < start
                    or event.get("ts", 0) + event.get("dur", 0) > end
                ):
                    continue
                category, name = event.get("cat"), event["name"]
                duration = event["dur"] / 1000 / len(selected)
                if category in ("gpu_memcpy", "gpu_memset"):
                    gpu[category] += duration
                elif category == "kernel":
                    group = (
                        "NCCL"
                        if "nccl" in name.lower()
                        else (
                            "GEMM and split-K reduction"
                            if "gemm" in name.lower() or "splitKreduce" in name
                            else (
                                "Attention"
                                if "PagedKVCacheKernel" in name
                                or "MergeStatesKernel" in name
                                else "Other kernels"
                            )
                        )
                    )
                    gpu[group] += duration
                elif category == "cuda_runtime":
                    host[name] += duration
        result.append(
            dict(
                mode=mode,
                iterations=len(selected),
                profiled_cpu_span_ms=statistics.mean(s["dur"] / 1000 for s in selected),
                gpu_categories_ms=dict(gpu),
                cpu_cuda_runtime_ms=dict(host.most_common(8)),
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batch-sizes", default="1,4,16,32")
    parser.add_argument("--contexts", default="128,512")
    parser.add_argument("--keeps", default="1,2,4")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    sizes = [int(x) for x in args.batch_sizes.split(",")]
    contexts = [int(x) for x in args.contexts.split(",")]
    keeps = [int(x) for x in args.keeps.split(",")]
    if min(sizes + contexts + keeps + [args.samples]) < 1 or max(keeps) > 16:
        parser.error("invalid profiling shapes")
    if args.output_root is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        args.output_root = sweep.BENCH / "results" / f"Qwen_Qwen3-8B_{stamp}"
    args.output_root = args.output_root.resolve()
    config = profiler_config(contexts)
    if not args.worker:
        args.output_root.mkdir(parents=True, exist_ok=False)
        (args.output_root / "profile_config.json").write_text(
            json.dumps(vars(args), default=str, indent=2) + "\n"
        )
        spec = worker_spec(config, "draft", max(sizes), args.output_root)
        with (args.output_root / "draft.log").open("w") as log:
            draft = subprocess.Popen(
                spec["command"],
                cwd=spec["cwd"],
                env={**os.environ, **spec["env"]},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                spec = worker_spec(config, "target", max(sizes), args.output_root)
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--batch-sizes",
                    args.batch_sizes,
                    "--contexts",
                    args.contexts,
                    "--keeps",
                    args.keeps,
                    "--samples",
                    str(args.samples),
                    "--output-root",
                    str(args.output_root),
                ]
                result = subprocess.run(
                    command, cwd=spec["cwd"], env={**os.environ, **spec["env"]}
                )
                if result.returncode:
                    raise SystemExit(result.returncode)
            finally:
                try:
                    draft.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    draft.terminate()
                    try:
                        draft.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        draft.kill()
                        draft.wait()
        print(f"Completed: {args.output_root}", flush=True)
        return

    import torch
    from transformers import AutoTokenizer

    from sglang.srt.speculative.psd_tbo.__main__ import parse_args
    from sglang.srt.speculative.psd_tbo.model import TargetExecutor, resolve_checkpoint
    from sglang.srt.speculative.psd_tbo.transport import RemoteDraftClient

    spec = worker_spec(config, "target", max(sizes), args.output_root)
    saved_argv = sys.argv
    sys.argv = [saved_argv[0], *spec["command"][3:]]
    runtime = parse_args()
    sys.argv = saved_argv
    os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "0"
    torch.set_grad_enabled(False)
    executor = TargetExecutor(runtime, 0)
    client = RemoteDraftClient(
        host=runtime.host, port=runtime.port, timeout=runtime.timeout
    )
    tokenizer = AutoTokenizer.from_pretrained(str(resolve_checkpoint(runtime.model)))
    seed = tokenizer.encode(
        "Explain how parallel speculative decoding works.", add_special_tokens=False
    )
    rows = []
    report = args.output_root / "verify_latency.json"
    try:
        for context in contexts:
            executor.release(range(executor.request_count))
            client.submit(dict(op="reset"), {}).result()
            prompt = (seed * ((context + len(seed) - 1) // len(seed)))[:context]
            tails, bonuses, proposals = [], [], []
            chunk = max(1, 8192 // context)
            for first in range(0, max(sizes), chunk):
                ids = list(range(first, min(max(sizes), first + chunk)))
                batch = executor.prefill(ids, [prompt] * len(ids))
                _, values = client.submit(batch["packet"], batch["tensors"]).result()
                tails.append(
                    batch["tensors"]["features"]
                    .view(len(ids), context, -1)[:, -16:]
                    .clone()
                )
                bonuses.append(batch["bonus"].clone())
                proposals.append(values["candidates"].clone())
            tail, bonus, candidates = (
                torch.cat(tails),
                torch.cat(bonuses),
                torch.cat(proposals),
            )
            del batch, values
            for bs in sizes:
                packet = dict(
                    op="draft",
                    request_ids=list(range(bs)),
                    starts=[context - 1] * bs,
                    counts=[1] * bs,
                )
                tensors = dict(
                    features=tail[:bs, -1:].reshape(bs, -1).contiguous(),
                    bonus=bonus[:bs].contiguous(),
                )

                def step(keep, mode):
                    lane = dict(
                        ids=list(range(bs)),
                        prefix=[context] * bs,
                        bonus=bonus[:bs],
                        output=[[int(x)] for x in bonus[:bs].cpu().tolist()],
                    )
                    start = time.perf_counter()
                    future = (
                        client.submit(packet, tensors)
                        if mode != "target_only"
                        else None
                    )
                    result = (
                        None
                        if mode == "draft_only"
                        else executor.verify(lane, [keep] * bs, candidates[:bs])
                    )
                    response = future.result()[0] if future else None
                    return dict(
                        call_wall_ms=1000 * (time.perf_counter() - start),
                        verify_wall_ms=result["verify_wall_ms"] if result else 0,
                        draft_rpc_ms=(
                            (
                                response["target_rpc_end_ns"]
                                - response["target_rpc_start_ns"]
                            )
                            / 1e6
                            if response
                            else 0
                        ),
                        graph_tokens=result["verify_graph_tokens"] if result else 0,
                    )

                modes = [
                    (k, mode) for k in keeps for mode in ("target_only", "overlap")
                ] + [(1, "draft_only")]
                for keep, mode in modes:
                    for _ in range(3):
                        step(keep, mode)
                    samples = [step(keep, mode) for _ in range(args.samples)]
                    row = dict(
                        batch_size=bs,
                        context=context,
                        keep=keep,
                        mode=mode,
                        **{
                            name: statistics.median(s[name] for s in samples)
                            for name in samples[0]
                        },
                        samples=samples,
                    )
                    rows.append(row)
                    report.write_text(json.dumps(dict(rows=rows), indent=2) + "\n")
                    print(
                        json.dumps({k: v for k, v in row.items() if k != "samples"}),
                        flush=True,
                    )

                if bs == max(sizes) and context == max(contexts):
                    originals = []

                    def annotate(owner, name, label):
                        original = getattr(owner, name)
                        originals.append((owner, name, original))

                        def wrapped(*a, **kw):
                            with torch.profiler.record_function(label):
                                return original(*a, **kw)

                        setattr(owner, name, wrapped)

                    annotate(executor, "forward", "VERIFY/native_forward")
                    annotate(executor, "geometry", "VERIFY/geometry")
                    annotate(executor.runner, "forward", "VERIFY/runner_forward")
                    try:
                        with torch.profiler.profile(
                            activities=[
                                torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA,
                            ]
                        ) as prof:
                            for mode in ("target_only", "overlap"):
                                for _ in range(4):
                                    with torch.profiler.record_function(
                                        "PROBE/" + mode
                                    ):
                                        step(1, mode)
                        trace = args.output_root / "verify_trace.json"
                        prof.export_chrome_trace(str(trace))
                        (args.output_root / "trace_breakdown.json").write_text(
                            json.dumps(summarize_trace(trace), indent=2) + "\n"
                        )
                    finally:
                        for owner, name, original in originals:
                            setattr(owner, name, original)
    finally:
        client.submit(dict(op="close"), {}).result()
        client.close()
        from sglang.srt.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
