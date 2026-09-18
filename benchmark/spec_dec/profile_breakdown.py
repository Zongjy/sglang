#!/usr/bin/env python3
"""Offline decode-phase breakdown profiling: draft vs target (verify) GPU time.

Unlike run_benchmark.sh (SPECTRE-style online load), this script measures the
per-decode-iteration breakdown needed for the paper-style figure: for each
(draft method, batch size) point it

  1. launches a fresh ``sglang serve`` with the speculative config (TP only,
     decode CUDA graph on, prefill graph off, overlap schedule off — phases
     must not interleave for clean attribution),
  2. fills the server with exactly ``bsz`` long-decode requests
     (Qwen3 chat, thinking off, ignore_eos, greedy), slot i taking dataset row
     i (cycled if bsz > rows), so decode runs at a fixed batch size,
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
  - the events window is "everything since the reset", so it is only a
    steady-state number if the fill was admitted in one wave. The server is
    launched with SGLANG_RECORD_STEP_TIME=1 and the per-point batch-size
    histogram is read back from /server_info (step_time_dict) as the check:
    any batch size other than ``bsz`` means the point is contaminated.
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

# k is the verify window (incl. anchor). Offline operating points:
#   standalone k=4 (num_steps=3), eagle3 k=4 (num_steps=3), dflash k=16 (block).
# standalone and eagle3 are matched at k=4 on purpose: MAT grows with k, so a
# k=3 eagle3 against a k=4 standalone is not a method comparison.
# NOTE: run_benchmark.sh (the online sweep) still runs eagle3 k=3; that sweep
# was completed with the old window, so the two are deliberately not in sync.
DRAFT_CONFIGS = {
    "standalone": {
        "algorithm": "STANDALONE",
        "model": os.environ.get("STANDALONE_DRAFT_MODEL", "Qwen/Qwen3-0.6B"),
        "k": 4,
    },
    "eagle3": {
        "algorithm": "EAGLE3",
        "model": os.environ.get("EAGLE3_DRAFT_MODEL", "AngelSlim/Qwen3-8B_eagle3"),
        "k": 4,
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


DRAFT_MEM_FRACTION = {
    "standalone": 0.86,
    "eagle3": 0.86,
    "dflash": 0.76,
}


def mem_fraction_for(args: argparse.Namespace, draft: str) -> float:
    """Per-draft static fraction; --mem-fraction-static overrides it."""
    explicit = getattr(args, "mem_fraction_static", None)
    if explicit is not None:
        return float(explicit)
    return float(DRAFT_MEM_FRACTION.get(draft, 0.80))

DEFAULT_DATASET = ROOT / "dataset" / "GSM8K.jsonl"


def load_prompts(dataset_path: Path, max_chars: int) -> list[str]:
    """Read the ``turns[0]`` of every row, in file order (deterministic)."""
    prompts: list[str] = []
    with Path(dataset_path).open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            turns = json.loads(line).get("turns") or []
            if not turns:
                continue
            text = turns[0].strip()
            if max_chars > 0:
                text = text[:max_chars]
            prompts.append(text)
    if not prompts:
        raise SystemExit(f"no prompts with a non-empty turns[0] in {dataset_path}")
    return prompts


def prompts_for_bsz(prompts: list[str], bsz: int) -> list[str]:
    """Slot i -> prompts[i % n], so a larger bsz nests a smaller one.

    Nesting keeps ``lambda(B) = 2 T(B/2)/T(B)`` a comparison over nested prompt
    sets instead of two unrelated ones, and makes every point of the sweep use
    the same workload.
    """
    return [prompts[i % len(prompts)] for i in range(bsz)]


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
    parser.add_argument(
        "--mem-fraction-static", type=float, default=None,
        help="Static memory fraction; the default is per draft "
             "(standalone/eagle3 0.86, dflash 0.78) because the draft's own KV "
             "pool is sized to the same token count and costs 1.8x more per "
             "token for standalone than for dflash. See DRAFT_MEM_FRACTION.",
    )
    parser.add_argument(
        "--dataset-path", type=Path, default=DEFAULT_DATASET,
        help="Turns JSONL; slot i of a batch gets row i's turns[0], in file "
             "order, so larger bsz nests smaller ones.",
    )
    parser.add_argument(
        "--prompt-max-chars", type=int, default=768,
        help="Truncate each prompt to this many chars (0 = no truncation). "
             "GSM8K turns[0] is a uniform 8-shot prompt: 768 chars -> ~270 "
             "tokens for every row, which together with --decode-tokens 384 is "
             "what lets bsz=128 be admitted in one wave.",
    )
    parser.add_argument(
        "--chunked-prefill-size", type=int, default=65536,
        help="Prefill token budget. Must exceed bsz x prompt_tokens or the "
             "scheduler admits the fill in waves instead of all at once.",
    )
    parser.add_argument(
        "--draft-tokens", type=int, default=None,
        help="Override verify window for every draft. Default is per-method: "
             "standalone=4, eagle3=4 (num_steps=3), dflash=16.",
    )
    parser.add_argument("--steps", type=int, default=8,
                        help="Profiled decode iterations per point (trace source).")
    parser.add_argument("--decode-tokens", type=int, default=384,
                        help="max_new_tokens for the measurement requests; must "
                             "exceed --steps x accept length (plus arm delay). "
                             "384 rather than 512 so bsz=128 fits the KV pool; "
                             "keep it uniform across the sweep, since it is the "
                             "workload every T_draft/T_verify ratio divides.")
    parser.add_argument("--warmup-tokens", type=int, default=64)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "breakdown")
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


def read_batch_sizes(port: int) -> dict[int, int] | None:
    """{num_running_reqs: n_log_intervals} over the whole server lifetime.

    Requires SGLANG_RECORD_STEP_TIME=1 (set in launch_server). Only decode
    intervals at the decode-log cadence are counted, so a one- or two-iteration
    admission ramp does not show up; a wave-split fill does.

    Returns None when the counter is unavailable (env off, or /server_info did
    not answer) and ``{}`` when it is available but no decode interval has been
    logged yet — callers that poll need to tell those apart, since the second
    is simply "too early".
    """
    info = http_get(f"http://127.0.0.1:{port}/server_info") or {}
    states = info.get("internal_states") or []
    if not states:
        return None
    step_time = states[0].get("step_time_dict")
    if step_time is None:
        return None
    return {int(k): len(v) for k, v in step_time.items()}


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
        "--mem-fraction-static", str(mem_fraction_for(args, draft)),
        "--max-running-requests", str(bsz),
        "--chunked-prefill-size", str(args.chunked_prefill_size),
        "--max-prefill-tokens", str(args.chunked_prefill_size),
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
        # Per-iteration running-request histogram, read back via /server_info's
        # step_time_dict. This is the guard against a point silently running at
        # a smaller batch than it claims (see read_batch_sizes).
        SGLANG_RECORD_STEP_TIME="1",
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

    prompts = prompts_for_bsz(args.prompt_pool, bsz)

    # httpx defaults to max_connections=100. Above that, the excess requests
    # never leave the client: the server admits 100, decodes them to
    # completion, then sees the remaining bsz-100. That is a second admission
    # wave by another name, and it contaminates the phase window exactly like a
    # KV-pool or chunked-prefill split would.
    limits = httpx.Limits(
        max_connections=bsz + 8, max_keepalive_connections=bsz + 8
    )
    async with httpx.AsyncClient(base_url=base, timeout=timeout, limits=limits) as client:

        async def generate(slot: int, max_new_tokens: int) -> None:
            resp = await client.post(
                "/v1/chat/completions",
                json=chat_completion_body(prompts[slot], max_new_tokens),
            )
            resp.raise_for_status()

        async def collect_phase_prof() -> dict:
            # /server_info resets spec_phase_prof on read, so the first call
            # after warmup brackets the measurement window exactly.
            resp = await client.get("/server_info")
            resp.raise_for_status()
            states = resp.json().get("internal_states") or []
            return (states[0] if states else {}).get("spec_phase_prof") or {}

        window_hist: dict[int, int] = {}

        async def wait_for_full_batch() -> bool:
            """Poll until the server has decoded at ``bsz`` for a whole
            decode-log interval, i.e. the fill ramp is over.

            Requests arrive over HTTP one at a time, so the first decode
            iterations of a window run at a partial batch; averaging those into
            T_verify is what makes λ and η_intra come out below 1. The last poll
            here doubles as the window's start: /server_info resets the phase
            counters on read, so no poll may happen again until the window ends.
            """
            deadline = time.monotonic() + max(args.startup_timeout, 600.0)
            while time.monotonic() < deadline:
                hist = read_batch_sizes(args.port)
                if hist is None:
                    return False  # counter unavailable; caller reports it
                if hist.get(bsz, 0) >= 1:
                    window_hist.update(hist)  # baseline for the window diff
                    return True
                await asyncio.sleep(0.1)
            return False

        # Warmup: fill the batch, run through prefill + a short decode once.
        await asyncio.gather(*(generate(i, args.warmup_tokens) for i in range(bsz)))

        if args.phase_source == "events":
            await collect_phase_prof()  # reset counters after warmup

        # Measurement: re-fill the batch with long generations.
        tasks = [
            asyncio.create_task(generate(i, args.decode_tokens)) for i in range(bsz)
        ]
        ramped = await wait_for_full_batch()
        if not ramped:
            print(
                f"[bs={bsz}] WARN window started before the batch was full; "
                f"the phase averages include the fill ramp",
                file=sys.stderr,
            )
        if args.phase_source == "trace":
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

        # Order matters: collect_phase_prof reads *and resets* the phase
        # counters, so it has to be the first /server_info call after the
        # window. The histogram read that follows resets counters nobody reads
        # again.
        prof = await collect_phase_prof() if args.phase_source == "events" else None

        # Batch-size histogram of the measurement window alone: the cumulative
        # histogram now minus the gate's baseline.
        after = read_batch_sizes(args.port) or {}
        args.window_batch_hist = {
            b: n - window_hist.get(b, 0)
            for b, n in after.items()
            if n - window_hist.get(b, 0) > 0
        }
        return prof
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
    args.prompt_pool = load_prompts(args.dataset_path, args.prompt_max_chars)
    print(
        f"{len(args.prompt_pool)} prompts from {args.dataset_path} "
        f"(truncated to {args.prompt_max_chars or 'inf'} chars)"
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
