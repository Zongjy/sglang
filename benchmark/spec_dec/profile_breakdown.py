#!/usr/bin/env python3
"""Offline decode-phase breakdown profiling: draft vs target (verify) GPU time.

Unlike run_benchmark.sh (SPECTRE-style online load), this script measures the
per-decode-iteration breakdown needed for the paper-style figure: for each
(draft method, batch size) point it

  1. launches a fresh ``sglang serve`` with the speculative config (TP only,
     decode CUDA graph on, prefill graph off, overlap schedule off — phases
     must not interleave for clean attribution),
  2. fills the server with exactly ``bsz`` longdecode requests
     (Qwen3 chat, thinking off, ignore_eos, greedy) so decode runs at a
     fixed batch size,
  3. arms the stage profiler (``/start_profile``, profile_by_stage, decode
     only; SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS=bsz makes it wait until the
     decode batch is full), capturing ``--steps`` scheduler decode iterations,
  4. attributes every GPU kernel in the TP-0 chrome trace to a phase using
     the profiler spans the engine already emits:
       - EAGLE3 / STANDALONE: record_function spans ``draft`` /
         ``draft_extend`` (spec_stage_span in EAGLEWorkerV2) => draft;
         ``step[TARGET_VERIFY ...]`` span => target.
       - DFLASH emits no stage spans; its draft block forward and target
         verify both appear as ``step[TARGET_VERIFY ...]`` spans, in order
         draft -> verify within each iteration, so spans are classified by
         alternation (odd/even occurrence).

No engine modifications are required for the trace source. With
``--phase-source events`` (default) the server's built-in CUDA-event phase
timing (SGLANG_SPEC_PHASE_PROF=1, exposed via /server_info's
internal_states) is used instead — wall-clock semantics, no trace parsing.
Writes one row per point to ``breakdown.csv``; plot with plot_breakdown.py.

Caveats:
  - phase time = GPU envelope (first kernel start -> last kernel end) per span
    instance; CPU scheduling gaps inside a phase are excluded.
  - run with --disable-overlap-schedule (default) or phase attribution is
    invalid. TP>1: only TP-0's trace is parsed (phases are symmetric).
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import glob
import gzip
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
DEFAULT_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
DEFAULT_SGLANG = REPO_ROOT / ".venv" / "bin" / "sglang"

STEP_SPAN_RE = re.compile(r"^step\[(\w+) bs=(\d+)")

# Keep in sync with run_benchmark.sh draft_args().
# k is the verify window (incl. anchor). Native operating points:
#   standalone k=4 (num_steps=3), eagle3 k=3 (num_steps=2), dflash k=16 (block).
DRAFT_CONFIGS = {
    "standalone": {
        "algorithm": "STANDALONE",
        "model": os.environ.get("STANDALONE_DRAFT_MODEL", "Qwen/Qwen3-0.6B"),
        "k": 4,
    },
    "eagle3": {
        "algorithm": "EAGLE3",
        "model": os.environ.get("EAGLE3_DRAFT_MODEL", "AngelSlim/Qwen3-8B_eagle3"),
        "k": 3,
    },
    "dflash": {
        "algorithm": "DFLASH",
        "model": os.environ.get("DFLASH_DRAFT_MODEL", "z-lab/Qwen3-8B-DFlash-b16"),
        "k": 16,
    },
}


def draft_k(args: argparse.Namespace, draft: str) -> int:
    override = getattr(args, "draft_tokens", None)
    if override is not None:
        return int(override)
    return int(DRAFT_CONFIGS[draft]["k"])

PROMPT = (
    "Write a very long, detailed, chapter-by-chapter fantasy story about a "
    "dragon and a lighthouse keeper. Be thorough and never stop early."
)


def chat_completion_body(prompt: str, max_new_tokens: int) -> dict:
    """Qwen3 chat turn with thinking disabled.

    EAGLE3 / DFlash drafts are trained on the chat template; Qwen3 defaults
    thinking on unless ``enable_thinking`` is False.
    """
    return {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_new_tokens,
        "ignore_eos": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target-model", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--drafts", default="standalone,eagle3,dflash",
        help="Comma-separated subset of standalone,eagle3,dflash.",
    )
    parser.add_argument(
        "--bsz", default="4,8,16,32,64,128",
        help="Comma-separated fixed decode batch sizes.",
    )
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--port", type=int, default=32000)
    parser.add_argument("--mem-fraction-static", type=float, default=0.7)
    parser.add_argument(
        "--draft-tokens", type=int, default=None,
        help="Override verify window for every draft. Default is per-method: "
             "standalone=4, eagle3=3 (num_steps=2), dflash=16.",
    )
    parser.add_argument("--steps", type=int, default=8,
                        help="Profiled decode iterations per point (trace source).")
    parser.add_argument("--decode-tokens", type=int, default=512,
                        help="max_new_tokens for the measurement requests; must "
                             "exceed --steps x accept length (plus arm delay).")
    parser.add_argument("--warmup-tokens", type=int, default=64)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results_breakdown")
    parser.add_argument("--keep-overlap-schedule", action="store_true",
                        help="Do NOT pass --disable-overlap-schedule (not "
                             "recommended: phases interleave).")
    parser.add_argument("--python-bin", default=str(DEFAULT_PYTHON))
    parser.add_argument("--sglang-bin", default=str(DEFAULT_SGLANG))
    parser.add_argument("--phase-source", choices=["events", "trace"], default="events",
                        help="events: server-side CUDA-event timing (default). "
                             "trace: parse the torch profiler chrome trace.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Server management (same lifecycle discipline as run_benchmark.sh)
# ---------------------------------------------------------------------------


def http_get(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


def launch_server(
    args: argparse.Namespace,
    draft: str,
    bsz: int,
    out_dir: Path,
    *,
    tp_size: int | None = None,
    gpus: str | None = None,
    extra_env: dict | None = None,
) -> subprocess.Popen:
    cfg = DRAFT_CONFIGS[draft]
    k = draft_k(args, draft)
    tp_size = args.tp_size if tp_size is None else tp_size
    gpus = args.gpus if gpus is None else gpus
    cmd = [
        args.sglang_bin, "serve",
        "--model-path", args.target_model,
        "--tensor-parallel-size", str(tp_size),
        "--mem-fraction-static", str(args.mem_fraction_static),
        "--max-running-requests", str(bsz),
        "--disable-prefill-cuda-graph",
        "--cuda-graph-max-bs-decode", str(bsz),
        "--disable-radix-cache",
        "--skip-server-warmup",
        "--random-seed", "1",
        "--trust-remote-code",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--speculative-algorithm", cfg["algorithm"],
        "--speculative-draft-model-path", cfg["model"],
        "--speculative-num-draft-tokens", str(k),
    ]
    if draft == "dflash":
        cmd += ["--speculative-dflash-block-size", str(k)]
    else:
        cmd += ["--speculative-num-steps", str(k - 1), "--speculative-eagle-topk", "1"]
    if not args.keep_overlap_schedule:
        cmd += ["--disable-overlap-schedule"]

    log_path = out_dir / "server.log"
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES=gpus,
        PYTHONPATH=f"{REPO_ROOT / 'python'}:{os.environ.get('PYTHONPATH', '')}",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE", "1"),
        SGLANG_FORCE_SHUTDOWN="1",
        # Defer the decode-stage capture until the batch is fully admitted.
        SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS=str(bsz),
        SGLANG_TORCH_PROFILER_DIR=str(out_dir),
    )
    if extra_env:
        env.update(extra_env)
    if args.phase_source == "events":
        env["SGLANG_SPEC_PHASE_PROF"] = "1"
    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT,
        start_new_session=True,  # setsid: kill the whole process group later
    )
    base = f"http://127.0.0.1:{args.port}"
    deadline = time.monotonic() + args.startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited during startup; see {log_path}")
        if http_get(f"{base}/model_info", timeout=2.0) is not None:
            break
        time.sleep(1)
    else:
        raise RuntimeError(f"server startup timed out; see {log_path}")

    # Identity check: the answering server must be the one we just launched.
    info = http_get(f"{base}/get_server_info") or {}
    actual = info.get("max_running_requests")
    if actual != bsz:
        raise RuntimeError(
            f"server identity mismatch: expected max_running={bsz}, got {actual!r}; "
            f"kill any stale server on port {args.port} first"
        )
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        proc.wait()
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


# ---------------------------------------------------------------------------
# Workload driver + profiling
# ---------------------------------------------------------------------------


async def run_point_client(args: argparse.Namespace, bsz: int, out_dir: Path) -> dict | None:
    """Drive warmup + measurement. Returns spec_phase_prof stats for the
    events source, None for the trace source."""

    import httpx

    base = f"http://127.0.0.1:{args.port}"
    timeout = httpx.Timeout(max(args.startup_timeout, 600.0))

    async with httpx.AsyncClient(base_url=base, timeout=timeout) as client:

        async def generate(max_new_tokens: int) -> None:
            resp = await client.post(
                "/v1/chat/completions",
                json=chat_completion_body(PROMPT, max_new_tokens),
            )
            resp.raise_for_status()

        async def collect_phase_prof() -> dict:
            # /server_info resets spec_phase_prof on read, so the first call
            # after warmup brackets the measurement window exactly.
            resp = await client.get("/server_info")
            resp.raise_for_status()
            states = resp.json().get("internal_states") or []
            return (states[0] if states else {}).get("spec_phase_prof") or {}

        # Warmup: fill the batch, run through prefill + a short decode once.
        await asyncio.gather(*(generate(args.warmup_tokens) for _ in range(bsz)))

        if args.phase_source == "events":
            await collect_phase_prof()  # reset counters after warmup

        # Measurement: re-fill the batch with long generations.
        tasks = [asyncio.create_task(generate(args.decode_tokens)) for _ in range(bsz)]
        if args.phase_source == "trace":
            await asyncio.sleep(1.0)  # let prefills finish and decode ramp up
            resp = await client.post(
                "/start_profile",
                json={
                    "output_dir": str(out_dir),
                    "num_steps": args.steps,
                    "profile_by_stage": True,
                    "profile_stages": ["decode"],
                    "activities": ["CPU", "GPU"],
                    "with_stack": False,
                    "record_shapes": False,
                    "profile_id": f"bs{bsz}",
                },
            )
            resp.raise_for_status()
            msg = resp.json()
            if not msg.get("success", True):
                raise RuntimeError(f"/start_profile failed: {msg}")
        await asyncio.gather(*tasks)

        if args.phase_source == "events":
            return await collect_phase_prof()
    return None


def summarize_events(prof: dict) -> dict:
    if not prof:
        raise RuntimeError(
            "spec_phase_prof missing/empty in internal_states; was the server "
            "launched with SGLANG_SPEC_PHASE_PROF=1 and did any decode run?"
        )
    verify = prof.get("verify") or {}
    iters = int(verify.get("count", 0))
    if iters == 0:
        raise RuntimeError(f"no verify rounds recorded: {prof}")
    draft_ms = (
        (prof.get("draft") or {}).get("total_ms", 0.0)
        + (prof.get("draft_extend") or {}).get("total_ms", 0.0)
    ) / iters
    target_ms = verify["total_ms"] / iters
    return {
        "iterations": iters,
        "draft_ms": draft_ms,
        "target_ms": target_ms,
        # Event timing is wall-clock by construction; keep busy columns equal.
        "draft_busy_ms": draft_ms,
        "target_busy_ms": target_ms,
    }


def find_trace(out_dir: Path) -> Path:
    # Old scheduler profiler: <prefix><profile_id>-TP-0-DECODE.trace.json.gz;
    # v2 ProfileManager: <prefix><profile_id>-TP-0-decode.trace.json.gz.
    for pattern in ("*TP-0*DECODE*.trace.json*", "*TP-0*decode*.trace.json*", "*TP-0*.trace.json*"):
        hits = sorted(glob.glob(str(out_dir / pattern)), key=os.path.getmtime)
        if hits:
            return Path(hits[-1])
    raise RuntimeError(f"no TP-0 trace found under {out_dir}")


# ---------------------------------------------------------------------------
# Trace attribution
# ---------------------------------------------------------------------------


@dataclass
class Kernel:
    ts: float  # us
    dur: float  # us
    correlation: int


@dataclass
class Span:
    kind: str  # "draft_span" | "draft_extend_span" | "step"
    mode: str | None  # ForwardMode name for step spans
    ts: float
    end: float
    tid: int
    kernels: list[Kernel] = field(default_factory=list)
    assigned: str | None = None  # "draft" | "target" after classification


def load_trace(path: Path) -> tuple[dict[int, tuple[float, int]], list[Kernel], list[Span], int]:
    with gzip.open(path, "rt") as handle:
        trace = json.load(handle)
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]

    launches: dict[int, tuple[float, int]] = {}
    kernels: list[Kernel] = []
    spans: list[Span] = []
    total_ts = 0
    for e in events:
        cat = e.get("cat")
        name = e.get("name", "")
        dur = float(e.get("dur", 0) or 0)
        if cat == "cuda_runtime":
            corr = e.get("args", {}).get("correlation")
            if corr is not None:
                launches[corr] = (e["ts"], e["tid"])
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset", "Kernel"):
            corr = e.get("args", {}).get("correlation")
            if corr is not None and dur > 0:
                kernels.append(Kernel(e["ts"], dur, corr))
        elif name in ("draft", "draft_extend"):
            spans.append(Span(name + "_span", None, e["ts"], e["ts"] + dur, e["tid"]))
        elif m := STEP_SPAN_RE.match(name):
            spans.append(Span("step", m.group(1), e["ts"], e["ts"] + dur, e["tid"]))
        total_ts = max(total_ts, int(e["ts"] + dur))
    return launches, kernels, spans, total_ts


def attribute_kernels(
    launches: dict[int, tuple[float, int]], kernels: list[Kernel], spans: list[Span]
) -> tuple[list[Span], list[Kernel]]:
    """Attach each kernel to the innermost special span enclosing its launch.

    Priority: an enclosing ``draft``/``draft_extend`` record_function span
    beats the step span (draft work is nested inside it). Returns
    (matched spans, unattributable kernels).
    """
    by_tid: dict[int, list[Span]] = {}
    for span in spans:
        by_tid.setdefault(span.tid, []).append(span)
    for tid_spans in by_tid.values():
        tid_spans.sort(key=lambda s: s.ts)

    span_set = {id(s): s for s in spans}
    other: list[Kernel] = []
    for kernel in kernels:
        launch = launches.get(kernel.correlation)
        if launch is None:
            other.append(kernel)
            continue
        ts, tid = launch
        candidates = [s for s in by_tid.get(tid, ()) if s.ts <= ts <= s.end]
        if not candidates:
            continue
        coarse = [s for s in candidates if s.kind in ("draft_span", "draft_extend_span")]
        chosen = coarse[0] if coarse else candidates[-1]  # innermost = latest start
        chosen.kernels.append(kernel)
    return [s for s in span_set.values() if s.kernels], other


def classify_spans(spans: list[Span], draft: str) -> None:
    """Label every span instance 'draft' or 'target' in place."""
    if draft == "dflash":
        verify = sorted(
            (s for s in spans if s.mode == "TARGET_VERIFY"), key=lambda s: s.ts
        )
        if len(verify) % 2 != 0:
            print(
                f"warning: odd TARGET_VERIFY span count ({len(verify)}); "
                "DFLASH classification assumes draft->verify pairs",
                file=sys.stderr,
            )
        for index, span in enumerate(verify):
            span.assigned = "draft" if index % 2 == 0 else "target"
    else:
        for span in spans:
            if span.kind in ("draft_span", "draft_extend_span"):
                span.assigned = "draft"
            elif span.mode == "TARGET_VERIFY":
                span.assigned = "target"
            elif span.mode in ("DECODE", "DRAFT_EXTEND_V2"):
                span.assigned = "draft"


def summarize(spans: list[Span], draft: str) -> dict:
    classify_spans(spans, draft)
    phase_env = {"draft": [], "target": []}  # per span instance: GPU envelope
    phase_busy = {"draft": 0.0, "target": 0.0}
    for span in spans:
        if span.assigned not in phase_env or not span.kernels:
            continue
        first = min(k.ts for k in span.kernels)
        last = max(k.ts + k.dur for k in span.kernels)
        phase_env[span.assigned].append(last - first)
        phase_busy[span.assigned] += sum(k.dur for k in span.kernels)

    n_iter = len(phase_env["target"])
    if n_iter == 0:
        raise RuntimeError(
            "no target (verify) forward spans with kernels found in trace; "
            "profiling may not have captured decode iterations"
        )
    if not phase_env["draft"]:
        print(
            "warning: no draft-phase kernels found — drafting disabled at this "
            "batch size (adaptive spec) or trace attribution failed",
            file=sys.stderr,
        )
    return {
        "iterations": n_iter,
        # GPU envelope per phase occurrence, averaged over iterations (us->ms).
        "draft_ms": sum(phase_env["draft"]) / n_iter / 1000.0,
        "target_ms": sum(phase_env["target"]) / n_iter / 1000.0,
        # Busy-sum variants (sum of kernel durations; no intra-phase gaps).
        "draft_busy_ms": phase_busy["draft"] / n_iter / 1000.0,
        "target_busy_ms": phase_busy["target"] / n_iter / 1000.0,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

CSV_FIELDS = (
    "draft", "k", "bsz", "iterations",
    "draft_ms", "target_ms", "draft_busy_ms", "target_busy_ms",
)


def append_row(csv_path: Path, row: dict) -> None:
    import csv as csv_mod

    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as handle:
        writer = csv_mod.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_point(args: argparse.Namespace, draft: str, bsz: int, csv_path: Path) -> None:
    out_dir = args.output_root / draft / f"bs{bsz}"
    out_dir.mkdir(parents=True, exist_ok=True)
    k = draft_k(args, draft)
    print(f"[{draft}][k={k}][bs={bsz}] launching server (tp={args.tp_size})...")
    proc = launch_server(args, draft, bsz, out_dir)
    try:
        event_prof = asyncio.run(run_point_client(args, bsz, out_dir))
    finally:
        stop_server(proc)
    if args.phase_source == "events":
        stats = summarize_events(event_prof)
        extra = ""
    else:
        trace = find_trace(out_dir)
        launches, kernels, spans, _ = load_trace(trace)
        matched, other = attribute_kernels(launches, kernels, spans)
        stats = summarize(matched, draft)
        extra = f" (unattributed={sum(kern.dur for kern in other) / 1000.0:.3f}ms trace={trace.name})"
    row = {"draft": draft, "k": k, "bsz": bsz, **stats}
    append_row(csv_path, row)
    print(
        f"[{draft}][k={k}][bs={bsz}] iters={stats['iterations']} "
        f"draft={stats['draft_ms']:.3f}ms target={stats['target_ms']:.3f}ms{extra}"
    )


def main() -> None:
    args = parse_args()
    if http_get(f"http://127.0.0.1:{args.port}/model_info", timeout=2.0) is not None:
        raise SystemExit(
            f"port {args.port} already serves a model; kill the stale server first"
        )
    csv_path = args.output_root / "breakdown.csv"
    args.output_root.mkdir(parents=True, exist_ok=True)
    failures = []
    for draft in args.drafts.split(","):
        draft = draft.strip()
        if draft not in DRAFT_CONFIGS:
            raise SystemExit(f"unknown draft method: {draft!r}")
        for bsz in sorted(int(x) for x in args.bsz.split(",")):
            try:
                run_point(args, draft, bsz, csv_path)
            except Exception as exc:  # noqa: BLE001 - keep the sweep going
                failures.append(f"{draft}/bs{bsz}: {exc!r}")
                print(f"[{draft}][bs={bsz}] FAILED: {exc!r}", file=sys.stderr)
    print(f"csv: {csv_path}")
    if failures:
        print(f"{len(failures)} failed point(s):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
