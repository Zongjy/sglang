#!/usr/bin/env python3
"""Stage-1 isolated T_draft / T_verify sweep for λ, η, β vs batch size.

For each (resource mode, draft method, batch size) point this launches a
fresh ``sglang serve``, fills it with exactly ``bsz`` long-decode requests,
and reads CUDA-event phase timing from ``/server_info`` (same source as
``profile_breakdown.py``).

Resource modes
  full_tp1   — 1 GPU, full SMs (baseline for η_intra; numerator of η_inter)
  full_tp2   — 2 GPU TP=2, full SMs (denominator of η_inter)
  greenctx   — 1 GPU, verify+draft both on an N-SM greenctx stream (η_intra)

Derived (by plot_lambda_eta.py, same resource for λ):
  λ(B)         = 2 T_verify(B/2) / T_verify(B)
  η_inter(B)   = T_verify(tp1, B) / T_verify(tp2, B)
  η_intra(B,N) = T_verify(sm=N, B) / T_verify(full_tp1, B)
  β(B)         = T_draft / T_verify

OOM (and other per-point crashes) are skipped; larger batch sizes of the
same (mode, draft, sm) are not attempted after an OOM.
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
        "--modes", default="full_tp1,full_tp2,greenctx",
        help="Comma-separated subset of full_tp1,full_tp2,greenctx.",
    )
    parser.add_argument(
        "--greenctx-sms", default="64,80,96,112,120",
        help="SM counts for greenctx mode (Ada: even, leftover >= 4).",
    )
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--port", type=int, default=32000)
    parser.add_argument("--mem-fraction-static", type=float, default=0.7)
    parser.add_argument(
        "--draft-tokens", type=int, default=None,
        help="Override verify window for every draft. Default is per-method: "
             "standalone=4, eagle3=3 (num_steps=2), dflash=16.",
    )
    parser.add_argument("--decode-tokens", type=int, default=512)
    parser.add_argument("--warmup-tokens", type=int, default=64)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument(
        "--output-root", type=Path,
        default=pb.ROOT / "results_lambda_eta",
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
    gpu01 = ",".join(gpu_list[:2]) if len(gpu_list) >= 2 else gpu0
    drafts = [d.strip() for d in args.drafts.split(",") if d.strip()]
    for draft in drafts:
        if draft not in pb.DRAFT_CONFIGS:
            raise SystemExit(f"unknown draft method: {draft!r}")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = set(modes) - {"full_tp1", "full_tp2", "greenctx"}
    if unknown:
        raise SystemExit(f"unknown modes: {sorted(unknown)}")
    if "full_tp2" in modes and len(gpu_list) < 2:
        raise SystemExit("full_tp2 needs two GPUs in --gpus")

    sizes = sorted(parse_csv_ints(args.bsz))
    sms = sorted(parse_csv_ints(args.greenctx_sms)) if "greenctx" in modes else []
    points: list[Point] = []
    for draft in drafts:
        for bsz in sizes:
            if "full_tp1" in modes:
                points.append(Point("full_tp1", draft, bsz, 1, gpu0, 0))
            if "full_tp2" in modes:
                points.append(Point("full_tp2", draft, bsz, 2, gpu01, 0))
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
        row = {
            "mode": point.mode,
            "draft": point.draft,
            "k": k,
            "bsz": point.bsz,
            "tp": point.tp,
            "sm_v": point.sm_v,
            "iterations": stats["iterations"],
            "draft_ms": f"{stats['draft_ms']:.6f}",
            "target_ms": f"{stats['target_ms']:.6f}",
            "accept_length": "" if accept is None else f"{accept:.4f}",
            "status": "ok",
        }
        append_row(csv_path, row)
        acc = "" if accept is None else f" mat={accept:.3f}"
        print(
            f"[{point.draft}][k={k}][{tag}][bs={point.bsz}] "
            f"iters={stats['iterations']} draft={stats['draft_ms']:.3f}ms "
            f"verify={stats['target_ms']:.3f}ms{acc}"
        )
        return "ok"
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
    points = build_points(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_root / "lambda_eta.csv"
    print(f"{len(points)} points -> {csv_path}")

    # After OOM, skip larger bsz for the same (mode, draft, sm_v).
    oom_keys: set[tuple[str, str, int]] = set()
    n_ok = n_oom = n_fail = n_skip = 0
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
        elif status == "oom":
            n_oom += 1
            oom_keys.add(key)
        else:
            n_fail += 1

    print(
        f"csv: {csv_path}  ok={n_ok} oom={n_oom} fail={n_fail} skip={n_skip}"
    )
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
