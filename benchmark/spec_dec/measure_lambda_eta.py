#!/usr/bin/env python3
"""Stage-1 isolated T_draft / T_verify sweep for λ, η, β vs batch size.

For each (resource mode, draft method, batch size) point this launches a
fresh ``sglang serve``, fills it with exactly ``bsz`` long-decode requests,
and reads CUDA-event phase timing from ``/server_info`` (same source as
``profile_breakdown.py``).

Resource modes (both 1 GPU; they differ only in how the SMs are handed out)
  full      — all SMs (the reference every ratio is divided by)
  greenctx  — verify and draft both on an N-SM greenctx stream

Derived (by plot_lambda_eta.py, same resource for λ):
  λ(B)         = 2 T_verify(B/2) / T_verify(B)
  η_intra(B,N) = T_verify(sm=N, B) / T_verify(full, B)
  β(B)         = T_draft / T_verify

OOM (and other per-point crashes) are skipped; larger batch sizes of the
same (mode, draft, sm) are not attempted after an OOM.

The requests are posted all at once but arrive over HTTP one at a time, so the
first decode iterations of a point run at a *partial* batch; averaging those
into T_verify is what makes λ and η_intra come out below 1. The client
therefore polls /server_info until the server has decoded at ``bsz`` for a
whole decode-log interval and only then opens the phase window. Two columns
record how well that worked, both from SGLANG_RECORD_STEP_TIME=1's
step_time_dict:

  bsz_eff    the batch size the window spent the most decode intervals at;
             ``bsz_eff < bsz`` means the fill was still split into admission
             waves (chunked prefill, KV pool, or the client's connection
             limit) and the point is written with status ``partial``
  window_bs  the window's decode-interval counts by batch size, e.g.
             ``"128:2 112:1"`` — the residual is a request finishing early
             during the window, which is small but not zero
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_breakdown as pb

OOM_RE = re.compile(
    r"out of memory|OutOfMemoryError|\bOOM\b|cudaMalloc.*failed",
    re.IGNORECASE,
)

CSV_FIELDS = (
    "mode",
    "draft",
    "k",
    "bsz",
    "bsz_eff",
    "window_bs",
    "tp",
    "sm_v",
    "iterations",
    "draft_ms",
    "target_ms",
    "accept_length",
    "status",
)


@dataclass(frozen=True)
class Point:
    mode: str
    draft: str
    bsz: int
    tp: int
    gpus: str
    sm_v: int  # 0 = full device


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
    parser.add_argument(
        "--modes", default="full,greenctx",
        help="Comma-separated subset of full,greenctx.",
    )
    parser.add_argument(
        "--greenctx-sms", default="64,96,120",
        help="SM counts for greenctx mode (Ada: even, leftover >= 4).",
    )
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--port", type=int, default=32000)
    parser.add_argument(
        "--mem-fraction-static", type=float, default=None,
        help="Static memory fraction; the default is per draft "
             "(standalone/eagle3 0.86, dflash 0.76).",
    )
    parser.add_argument(
        "--dataset-path", type=Path, default=pb.DEFAULT_DATASET,
        help="Turns JSONL; slot i of a batch gets row i's turns[0], in file "
             "order, so larger bsz nests smaller ones.",
    )
    parser.add_argument(
        "--prompt-max-chars", type=int, default=768,
        help="Truncate each prompt to this many chars (0 = no truncation).",
    )
    parser.add_argument(
        "--chunked-prefill-size", type=int, default=65536,
        help="Prefill token budget; must exceed bsz x prompt_tokens or the "
             "scheduler admits the fill in waves.",
    )
    parser.add_argument(
        "--draft-tokens", type=int, default=None,
        help="Override verify window for every draft. Default is per-method: "
             "standalone=4, eagle3=4 (num_steps=3), dflash=16.",
    )
    parser.add_argument(
        "--decode-tokens", type=int, default=384,
        help="Decode window per request; uniform across the sweep so every "
             "batch size is measured on the same workload. 384 rather than 512 "
             "so bsz=128 is admitted in one wave.",
    )
    parser.add_argument("--warmup-tokens", type=int, default=64)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument(
        "--output-root", type=Path,
        default=pb.ROOT / "results" / "lambda_eta",
    )
    parser.add_argument("--python-bin", default=str(pb.DEFAULT_PYTHON))
    parser.add_argument("--sglang-bin", default=str(pb.DEFAULT_SGLANG))
    parser.add_argument(
        "--keep-overlap-schedule", action="store_true",
        help="Not recommended; greenctx requires overlap schedule off.",
    )
    parser.set_defaults(phase_source="events")
    return parser.parse_args()


def parse_csv_ints(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",") if x.strip()]


def build_points(args: argparse.Namespace) -> list[Point]:
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpu_list:
        raise SystemExit("no GPUs given")
    gpu0 = gpu_list[0]
    drafts = [d.strip() for d in args.drafts.split(",") if d.strip()]
    for draft in drafts:
        if draft not in pb.DRAFT_CONFIGS:
            raise SystemExit(f"unknown draft method: {draft!r}")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = set(modes) - {"full", "greenctx"}
    if unknown:
        raise SystemExit(f"unknown modes: {sorted(unknown)}")

    sizes = sorted(parse_csv_ints(args.bsz))
    sms = sorted(parse_csv_ints(args.greenctx_sms)) if "greenctx" in modes else []
    points: list[Point] = []
    for draft in drafts:
        for bsz in sizes:
            if "full" in modes:
                points.append(Point("full", draft, bsz, 1, gpu0, 0))
            if "greenctx" in modes:
                for sm in sms:
                    points.append(Point("greenctx", draft, bsz, 1, gpu0, sm))
    return points


def is_oom(exc: BaseException, log_path: Path | None) -> bool:
    chunks = [repr(exc), str(exc)]
    if log_path is not None and log_path.exists():
        try:
            chunks.append(log_path.read_text(errors="replace")[-16384:])
        except OSError:
            pass
    return bool(OOM_RE.search("\n".join(chunks)))


def tail_log(log_path: Path, n: int = 8) -> str:
    try:
        lines = log_path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return " | ".join(lines[-n:])


def append_row(csv_path: Path, row: dict) -> None:
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def read_accept_length(port: int) -> float | None:
    info = pb.http_get(f"http://127.0.0.1:{port}/server_info") or {}
    states = info.get("internal_states") or []
    if not states:
        return None
    val = states[0].get("avg_spec_accept_length")
    return None if val is None else float(val)


def window_bs_str(hist: dict[int, int]) -> str:
    """``"128:2 112:1"`` — the window's decode-interval counts by batch size."""
    return " ".join(f"{b}:{n}" for b, n in sorted(hist.items()))


def bsz_eff_from_hist(hist: dict[int, int] | None) -> int | None:
    """Batch size the server spent the most decode intervals at.

    ``step_time_dict`` samples ``len(batch.reqs)`` once per decode-log
    interval, so the count under each key is a histogram of the window's
    decode iterations by batch size, and the largest count is the batch size
    ``T_verify`` mostly corresponds to. ``run_point_client`` gates the window
    on the batch being full and returns the window-only histogram, so a
    leftover count at a smaller size is a genuine second wave.

    Ties break toward the larger batch, and ``max`` is deliberately not used:
    a window that only reached ``bsz`` for its last few iterations would pass
    that check while still being an average over the smaller wave.
    """
    if not hist:
        return None
    return max(hist.items(), key=lambda kv: (kv[1], kv[0]))[0]


def run_point(args: argparse.Namespace, point: Point, csv_path: Path) -> str:
    """Run one point. Returns 'ok', 'oom', or 'fail'."""
    tag = f"{point.mode}/sm{point.sm_v}" if point.mode == "greenctx" else point.mode
    out_dir = args.output_root / point.draft / tag / f"bs{point.bsz}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "server.log"
    extra_env = {
        "SGLANG_SPEC_GREENCTX_SMS": str(point.sm_v) if point.sm_v else "0",
    }
    k = pb.draft_k(args, point.draft)
    print(
        f"[{point.draft}][k={k}][{tag}][bs={point.bsz}] launching "
        f"(tp={point.tp} gpus={point.gpus})..."
    )
    args.phase_source = "events"
    proc = None
    try:
        proc = pb.launch_server(
            args, point.draft, point.bsz, out_dir,
            tp_size=point.tp, gpus=point.gpus, extra_env=extra_env,
        )
        event_prof = asyncio.run(pb.run_point_client(args, point.bsz, out_dir))
        stats = pb.summarize_events(event_prof)
        accept = read_accept_length(args.port)
        hist = getattr(args, "window_batch_hist", None)
        bsz_eff = bsz_eff_from_hist(hist)
        status = "ok"
        if bsz_eff is None:
            print(
                f"[{point.draft}][{tag}][bs={point.bsz}] WARN no step_time_dict; "
                f"batch-size guard is blind for this point",
                file=sys.stderr,
            )
        elif bsz_eff < point.bsz:
            status = "partial"
        row = {
            "mode": point.mode,
            "draft": point.draft,
            "k": k,
            "bsz": point.bsz,
            "bsz_eff": "" if bsz_eff is None else bsz_eff,
            "window_bs": "" if not hist else window_bs_str(hist),
            "tp": point.tp,
            "sm_v": point.sm_v,
            "iterations": stats["iterations"],
            "draft_ms": f"{stats['draft_ms']:.6f}",
            "target_ms": f"{stats['target_ms']:.6f}",
            "accept_length": "" if accept is None else f"{accept:.4f}",
            "status": status,
        }
        append_row(csv_path, row)
        acc = "" if accept is None else f" mat={accept:.3f}"
        if hist and len(hist) > 1:
            acc += f"  window_bs={{{window_bs_str(hist)}}}"
        print(
            f"[{point.draft}][k={k}][{tag}][bs={point.bsz}] "
            f"iters={stats['iterations']} draft={stats['draft_ms']:.3f}ms "
            f"verify={stats['target_ms']:.3f}ms{acc}"
            + (f" bsz_eff={bsz_eff}" if bsz_eff not in (None, point.bsz) else "")
        )
        return status
    except Exception as exc:  # noqa: BLE001 - sweep must keep going
        status = "oom" if is_oom(exc, log_path) else "fail"
        append_row(csv_path, {
            "mode": point.mode,
            "draft": point.draft,
            "k": k,
            "bsz": point.bsz,
            "tp": point.tp,
            "sm_v": point.sm_v,
            "iterations": 0,
            "draft_ms": "",
            "target_ms": "",
            "accept_length": "",
            "status": status,
        })
        extra = tail_log(log_path)
        print(
            f"[{point.draft}][k={k}][{tag}][bs={point.bsz}] {status.upper()}: {exc!r}"
            + (f"\n  log: {extra}" if extra else ""),
            file=sys.stderr,
        )
        return status
    finally:
        if proc is not None:
            pb.stop_server(proc)


def main() -> None:
    args = parse_args()
    if pb.http_get(f"http://127.0.0.1:{args.port}/model_info", timeout=2.0) is not None:
        raise SystemExit(
            f"port {args.port} already serves a model; kill the stale server first"
        )
    args.prompt_pool = pb.load_prompts(args.dataset_path, args.prompt_max_chars)
    print(
        f"{len(args.prompt_pool)} prompts from {args.dataset_path} "
        f"(truncated to {args.prompt_max_chars or 'inf'} chars)"
    )
    points = build_points(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_root / "lambda_eta.csv"
    print(f"{len(points)} points -> {csv_path}")

    # After OOM, skip larger bsz for the same (mode, draft, sm_v).
    oom_keys: set[tuple[str, str, int]] = set()
    n_ok = n_partial = n_oom = n_fail = n_skip = 0
    for point in points:
        key = (point.mode, point.draft, point.sm_v)
        if key in oom_keys:
            n_skip += 1
            print(
                f"[{point.draft}][{point.mode}][bs={point.bsz}] SKIP "
                f"(earlier OOM at this mode)"
            )
            continue
        status = run_point(args, point, csv_path)
        if status == "ok":
            n_ok += 1
        elif status == "partial":
            n_partial += 1
        elif status == "oom":
            n_oom += 1
            oom_keys.add(key)
        else:
            n_fail += 1

    print(
        f"csv: {csv_path}  ok={n_ok} partial={n_partial} oom={n_oom} "
        f"fail={n_fail} skip={n_skip}"
    )
    if n_partial:
        print(
            "partial = the fill was admitted in more than one wave, so T_verify "
            "mixed batch sizes; raise --chunked-prefill-size or lower "
            "--prompt-max-chars before using those rows for lambda/eta.",
            file=sys.stderr,
        )
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
