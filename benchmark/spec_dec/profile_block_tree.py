"""Measure native block-tree costs using the exact tree verifier and commit path.

This profiler never consumes a chain SPS table. It preserves raw server logs and
reuses one service per proposal and writes a shared-verify block_tree_cost_v2
table. --full-grid retains independent per-proposal v1 curves.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

import launch
import sweep


def positive_ints(text):
    values = tuple(sorted(set(int(value) for value in text.split(","))))
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model")
    parser.add_argument(
        "--draft-algorithm", choices=("dflash", "dspark"), default="dspark"
    )
    parser.add_argument(
        "--draft-tokens", type=int, default=8, help="Draft depth plus anchor"
    )
    parser.add_argument(
        "--gpus", default="0,1", help="Same total GPU count as native benchmark"
    )
    parser.add_argument("--batch-size", type=positive_ints, default=(1, 4, 16, 64, 128))
    parser.add_argument(
        "--service-max-batch",
        type=int,
        help="Keep the original service/graph batch limit when remeasuring a subset",
    )
    parser.add_argument(
        "--graph-max-tokens",
        type=int,
        help="Optional target graph envelope for a subset rerun; otherwise use planned caps",
    )
    parser.add_argument("--input-len", type=positive_ints, default=(2048,))
    parser.add_argument(
        "--tree-budgets",
        type=positive_ints,
        default=(1, 4, 8, 16, 32),
        help="Root-inclusive verify caps; include 1 for root-only cut coverage",
    )
    parser.add_argument(
        "--proposal-budgets",
        type=positive_ints,
        help="Measure each full proposal separately; default only the maximum verify cap/depth",
    )
    parser.add_argument("--tree-branch-cap", type=int, default=4)
    parser.add_argument(
        "--tree-policy",
        choices=("best-first", "chain-preserving"),
        default="best-first",
    )
    parser.add_argument("--tree-calibration-a", type=float, default=1.0)
    parser.add_argument("--tree-calibration-b", type=float, default=0.0)
    parser.add_argument("--tree-build-cuda-graph", action="store_true")
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="Measure independent verify curves for every proposal (still reuses services)",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--requests-per-batch", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--discard-steps", type=int, default=8)
    parser.add_argument("--min-samples", type=int, default=16)
    parser.add_argument("--warmup-seconds", type=float, default=5.0)
    parser.add_argument("--case-retries", type=int, default=2)
    parser.add_argument(
        "--max-timing-drift",
        type=float,
        default=0.25,
        help="Maximum relative spread of four consecutive timing-block medians",
    )
    parser.add_argument("--mem-fraction-static", type=float, default=0.7)
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--startup-timeout", type=int, default=600)
    parser.add_argument("--request-timeout", type=int, default=1800)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--sglang-bin", default=str(launch.REPO / ".venv/bin/sglang"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--from-logs",
        type=Path,
        nargs="+",
        help="Aggregate existing profile logs without launching GPUs",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.draft_model = (
        args.draft_model or f"deepseek-ai/{args.draft_algorithm}_qwen3_8b_block7"
    )
    args.proposal_budgets = args.proposal_budgets or (
        max(max(args.tree_budgets), args.draft_tokens),
    )
    if (
        min(
            args.draft_tokens - 1,
            args.tree_branch_cap,
            args.max_tokens,
            args.requests_per_batch,
            args.repeats,
            args.min_samples,
            args.startup_timeout,
            args.request_timeout,
        )
        < 1
    ):
        parser.error("lengths, counts, branch cap and timeouts must be positive")
    if args.discard_steps < 0 or not 0 < args.mem_fraction_static < 1:
        parser.error("invalid discard steps or memory fraction")
    if (
        not math.isfinite(args.warmup_seconds)
        or args.warmup_seconds < 0
        or args.case_retries < 0
        or not math.isfinite(args.max_timing_drift)
        or args.max_timing_drift <= 0
        or args.min_samples < 8
    ):
        parser.error("invalid warmup/retry/stability settings; min-samples must be >=8")
    if args.service_max_batch is None:
        args.service_max_batch = max(args.batch_size)
    if args.service_max_batch < max(args.batch_size):
        parser.error("service-max-batch must cover every measured batch")
    if args.graph_max_tokens is not None and args.graph_max_tokens < 1:
        parser.error("graph-max-tokens must be positive")
    if min(args.proposal_budgets) < args.draft_tokens or any(
        min(args.tree_budgets) > budget for budget in args.proposal_budgets
    ):
        parser.error(
            "each proposal must cover draft depth + anchor and at least one verify cap"
        )
    if (
        not math.isfinite(args.tree_calibration_a)
        or args.tree_calibration_a <= 0
        or not math.isfinite(args.tree_calibration_b)
    ):
        parser.error("tree calibration requires finite a > 0 and finite b")
    devices = args.gpus.split(",")
    if any(not value.strip() for value in devices) or len(set(devices)) != len(devices):
        parser.error("gpus must contain distinct device IDs")
    args.output = args.output.expanduser().resolve()
    if args.output.suffix != ".json":
        parser.error("output must end in .json")
    return args


def method_for(args, budget, proposal_budget=None, *, graph_max_tokens=None):
    options = sweep.MethodOptions(
        dflash_draft_tokens=args.draft_tokens,
        dspark_draft_tokens=args.draft_tokens,
        dflash_model=args.draft_model,
        dspark_model=args.draft_model,
    )
    native_args = sweep._sglang_args(args.draft_algorithm, options) + (
        "--speculative-tree-budget",
        str(proposal_budget or max(args.proposal_budgets)),
        "--speculative-tree-verify-cap",
        str(budget),
        "--speculative-tree-branch-cap",
        str(args.tree_branch_cap),
        "--speculative-tree-policy",
        args.tree_policy,
        "--speculative-tree-calibration-a",
        str(args.tree_calibration_a),
        "--speculative-tree-calibration-b",
        str(args.tree_calibration_b),
        "--speculative-tree-cut-mode",
        "off",
        "--speculative-tree-profile",
        "--attention-backend",
        "flashinfer",
        # DFlash/DSpark otherwise stop admitting prefills with <4 free slots,
        # leaving a requested B=128 at B=125/126 indefinitely.
        "--min-free-slots-delay",
        "1",
    )
    if args.tree_build_cuda_graph:
        native_args += ("--speculative-tree-build-cuda-graph",)
    if graph_max_tokens is not None:
        native_args += ("--speculative-tree-graph-max-tokens", str(graph_max_tokens))
    return sweep.Method(
        name=f"tree-profile-n{budget}",
        engine="sglang",
        draft_algorithm="dspark",
        draft_model=args.draft_model,
        draft_tokens=args.draft_tokens,
        args=native_args,
        env=(("SGLANG_RAGGED_VERIFY_MODE", "static"),),
    )


def settings_for(args, context):
    return launch.LaunchSettings(
        target_model=args.target_model,
        draft_model=args.draft_model,
        draft_tokens=args.draft_tokens,
        max_tokens=args.max_tokens,
        prompt_max_tokens=context,
        gpus=args.gpus,
        http_port=args.port,
        python_bin=args.python_bin,
        sglang_bin=args.sglang_bin,
        startup_timeout=args.startup_timeout,
        mem_fraction_static=args.mem_fraction_static,
    )


def cases(args):
    for repeat in range(args.repeats):
        for context in args.input_len:
            for batch in args.batch_size:
                for proposal in args.proposal_budgets:
                    if args.full_grid:
                        caps = args.tree_budgets
                    elif proposal == max(args.proposal_budgets):
                        caps = sorted(
                            {1, args.draft_tokens, proposal, *args.tree_budgets}
                        )
                    else:
                        caps = (args.draft_tokens,)
                    for budget in caps:
                        if budget <= proposal:
                            yield repeat, context, batch, proposal, budget


def case_config(case):
    repeat, context, batch, proposal, cap = case
    return dict(
        case_id=f"r{repeat}_ctx{context}_b{batch}_p{proposal}_n{cap}",
        verify_cap=cap,
        batch_size=batch,
        context=context,
    )


def configure_case(engines, case, *, case_id=None):
    """Drain the previous window before changing the cap on every TP rank."""
    engines.check()
    with urlopen(engines.url + "/flush_cache?timeout=30", timeout=40) as response:
        response.read()
    config = case_config(case)
    if case_id is not None:
        config["case_id"] = case_id
    request = Request(
        engines.url + "/set_internal_state",
        data=json.dumps({"server_args": {"block_tree_profile": config}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        replies = json.load(response)
    replies = replies if isinstance(replies, list) else [replies]
    if not replies or any(
        not (r is True or (isinstance(r, dict) and r.get("updated") is True))
        for r in replies
    ):
        raise RuntimeError(f"tree profile control was rejected: {replies}")
    return config


def drive(engines, args, context, batch, tokenizer=None, *, requests_per_batch=None):
    """Keep the requested number of requests active, using exact input token counts."""
    from transformers import AutoTokenizer

    tokenizer = tokenizer or AutoTokenizer.from_pretrained(
        args.target_model, trust_remote_code=True
    )
    seed = tokenizer.encode(
        "Explain this computation step by step. ", add_special_tokens=False
    )
    ids = (seed * ((context + len(seed) - 1) // len(seed)))[:context]
    payload = json.dumps(
        {
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": args.max_tokens,
                "ignore_eos": True,
            },
            "stream": False,
        }
    ).encode()

    def request_one(_):
        engines.check()
        request = Request(
            engines.url + "/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=args.request_timeout) as response:
            data = json.load(response)
        if data.get("meta_info", {}).get("completion_tokens") != args.max_tokens:
            raise RuntimeError("incomplete tree profiling request")

    with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
        count = (
            args.requests_per_batch
            if requests_per_batch is None
            else requests_per_batch
        )
        list(pool.map(request_one, range(batch * count)))


def read_records(path, offset=0):
    with path.open(errors="replace") as handle:
        handle.seek(offset)
        return [
            json.JSONDecoder().raw_decode(
                line.split("BLOCK_TREE_PROFILE ", 1)[1].lstrip()
            )[0]
            for line in handle
            if "BLOCK_TREE_PROFILE " in line
        ]


def steady_records(records, args, case):
    """Reject incomplete or drifting windows; never relabel an actual batch."""
    stable = [r for r in records if r["batch_size"] == case["batch_size"]]
    retained = stable[args.discard_steps :]
    if len(retained) < args.min_samples:
        raise ValueError(
            f"{case['case_id']}: only {len(retained)} steady samples after discard; "
            f"need {args.min_samples}; actual batches={dict(Counter(r['batch_size'] for r in records))}"
        )
    for record in retained:
        if (
            record["profile_case"] != case
            or record["verify_tokens"] != case["batch_size"] * case["verify_cap"]
        ):
            raise ValueError(f"profile geometry changed inside {case['case_id']}")
        if not record.get("target_cuda_graph"):
            raise ValueError(f"target graph fallback inside {case['case_id']}")
    stats = {"samples": len(retained)}
    for stage in ("draft", "verify", "cycle"):
        values = [r[stage + "_ms"] for r in retained]
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f"invalid {stage} timing in {case['case_id']}")
        blocks = [
            statistics.median(values[i * len(values) // 4 : (i + 1) * len(values) // 4])
            for i in range(4)
        ]
        drift = max(blocks) / min(blocks) - 1
        if drift > args.max_timing_drift:
            raise ValueError(
                f"{case['case_id']}: {stage} timing drift {drift:.1%}; "
                f"block medians (ms)={[round(v, 3) for v in blocks]}"
            )
        stats[stage] = {"median_ms": statistics.median(values), "drift": drift}
    return retained, stats


def accepted_cases(log):
    """A checkpoint distinguishes accepted attempts from warmup/failed retries."""
    checkpoint = log.parent / "cases.jsonl"
    latest = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            entry = json.loads(line)
            if "status" in entry:
                latest[entry["measurement_id"]] = entry
    if not latest:  # Older, tagged logs have no attempt checkpoints.
        return None
    failed = [key for key, entry in latest.items() if entry["status"] != "ok"]
    if failed:
        raise ValueError(
            f"unfinished/failed windows in {checkpoint}: {', '.join(failed)}"
        )
    return {entry["case_id"] for entry in latest.values()}


def measure_case(engines, args, case, tokenizer, directory):
    log = directory / "server.log"
    measurement_id = case_config(case)["case_id"]
    for attempt in range(args.case_retries + 1):
        config = configure_case(engines, case, case_id=f"{measurement_id}_a{attempt}")
        print(f"profile {config['case_id']}", flush=True)
        started, offset = time.monotonic(), log.stat().st_size
        entry = dict(config, measurement_id=measurement_id, status="running")
        with (directory / "cases.jsonl").open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        drive(engines, args, case[1], case[2], tokenizer)
        records = read_records(log, offset)
        try:
            _, stats = steady_records(records, args, config)
            entry.update(status="ok", **stats)
        except ValueError as exc:
            entry.update(status="failed", error=str(exc))
            print(f"Retryable profile error: {exc}", file=sys.stderr, flush=True)
        entry["actual_batches"] = dict(Counter(r["batch_size"] for r in records))
        entry["wall_seconds"] = time.monotonic() - started
        with (directory / "cases.jsonl").open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        if entry["status"] == "ok":
            return True
    return False


def aggregate(logs, args):
    """Separate reused-service cases before warmup removal and aggregation."""
    metadata = None
    windows = defaultdict(list)
    tagged = False
    for path in logs:
        identity = None
        accepted = accepted_cases(path)
        seen = set()
        for line in path.read_text(errors="replace").splitlines():
            if "BLOCK_TREE_PROFILE_METADATA " in line:
                identity = json.JSONDecoder().raw_decode(
                    line.split("BLOCK_TREE_PROFILE_METADATA ", 1)[1].lstrip()
                )[0]
            elif "BLOCK_TREE_PROFILE " in line:
                record = json.JSONDecoder().raw_decode(
                    line.split("BLOCK_TREE_PROFILE ", 1)[1].lstrip()
                )[0]
                case = record.get("profile_case")
                if case is None or case["case_id"].startswith("warmup_"):
                    continue
                if accepted is not None and case["case_id"] not in accepted:
                    continue
                tagged = True
                seen.add(case["case_id"])
                if identity is None:
                    raise ValueError(f"missing tree profile metadata: {path}")
                if metadata is None:
                    metadata = dict(identity)
                else:
                    for key in (set(metadata) | set(identity)) - {"tree_budget"}:
                        if metadata.get(key) != identity.get(key):
                            raise ValueError(
                                f"mixed tree profile metadata {key}: {path}"
                            )
                    metadata["tree_budget"] = max(
                        metadata["tree_budget"], identity["tree_budget"]
                    )
                windows[(str(path), case["case_id"], identity["tree_budget"])].append(
                    record
                )
        if accepted is not None and accepted - seen:
            raise ValueError(
                f"accepted windows missing from {path}: {sorted(accepted - seen)}"
            )
    if not tagged:
        raise ValueError(
            "no tagged measurement windows; use logs from the reused-service profiler"
        )
    if metadata.get("timing_layout") != "precut_v2":
        raise ValueError("reused tree profiling requires precut_v2 timing boundaries")

    raw, groups, checks = [], defaultdict(list), defaultdict(list)
    reference = metadata["tree_budget"]
    if not args.full_grid:
        metadata["verify_reference_budget"] = reference
    for (source, case_id, proposal), records in windows.items():
        case = records[0]["profile_case"]
        retained, _ = steady_records(records, args, case)
        for record in retained:
            batch = case["batch_size"]
            context = case["context"]
            tokens = batch * case["verify_cap"]
            if (
                record["verify_tokens"] != tokens
                or record.get("proposal_nodes") != proposal
            ):
                raise ValueError(f"profile geometry changed inside {case_id}")
            raw.append({**record, "source": source, "proposal_budget": proposal})
            if args.full_grid:
                for stage in ("draft", "verify", "cycle"):
                    groups[(proposal, batch, context, tokens, stage)].append(record)
            else:
                if case["verify_cap"] == args.draft_tokens:
                    groups[(proposal, batch, context, 0, "draft")].append(record)
                    checks[(proposal, batch, context)].append(record["verify_ms"])
                if proposal == reference:
                    groups[(reference, batch, context, tokens, "verify")].append(record)

    rows = []
    for (proposal, batch, context, tokens, stage), records in sorted(groups.items()):
        values = [r[stage + "_ms"] for r in records]
        row = dict(
            batch_size=batch,
            context=context,
            stage=stage,
            milliseconds=statistics.median(values),
            samples=len(values),
            p90_ms=sorted(values)[
                min(len(values) - 1, math.ceil(0.9 * len(values)) - 1)
            ],
            mean_observed_context=statistics.fmean(r["context"] for r in records),
        )
        if args.full_grid or stage == "draft":
            row["proposal_budget"] = proposal
        if args.full_grid or stage == "verify":
            row["verify_tokens"] = tokens
            row["executed_verify_tokens"] = sorted(
                {r["executed_verify_tokens"] for r in records}
            )
        if not args.full_grid and stage == "verify":
            row["source_proposal_budget"] = reference
        rows.append(row)
    comparisons = []
    for (proposal, batch, context), values in sorted(checks.items()):
        if proposal == reference:
            continue
        reference_values = checks.get((reference, batch, context))
        if not reference_values:
            raise ValueError("missing reference measurement for shared verify check")
        measured, shared = (
            statistics.median(values),
            statistics.median(reference_values),
        )
        comparisons.append(
            dict(
                proposal_budget=proposal,
                batch_size=batch,
                context=context,
                verify_cap=args.draft_tokens,
                measured_ms=measured,
                reference_ms=shared,
                relative_error=abs(measured - shared) / shared,
            )
        )
    if comparisons and max(r["relative_error"] for r in comparisons) > 0.2:
        print(
            "WARNING: shared verify differs by >20% at an anchor; inspect sharing_checks or profile --full-grid.",
            file=sys.stderr,
        )
    return dict(
        format="block_tree_cost_v1" if args.full_grid else "block_tree_cost_v2",
        metadata=metadata,
        rows=rows,
        profiling=dict(
            logs=[str(p) for p in logs],
            discard_steps_per_case=args.discard_steps,
            min_samples=args.min_samples,
            max_timing_drift=args.max_timing_drift,
            steady_batch_only=True,
            context_axis="initial_prompt_length",
            sharing_checks=comparisons,
        ),
    ), raw


def main(argv=None):
    args = parse_args(argv)
    work = args.output.with_suffix(".profile")
    if args.output.exists() and not args.dry_run:
        raise SystemExit(f"refusing to overwrite existing tree table: {args.output}")
    logs = list(args.from_logs or [])
    failed = []
    if not logs:
        planned = list(cases(args))
        sessions = {
            proposal: [case for case in planned if case[3] == proposal]
            for proposal in args.proposal_budgets
        }
        print(
            f"{len(planned)} measurement windows, {len(sessions)} service starts; "
            f"verify={'independent' if args.full_grid else 'shared across proposals'}",
            flush=True,
        )
        tokenizer = None
        if not args.dry_run:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                args.target_model, trust_remote_code=True
            )
        for proposal, session_cases in sessions.items():
            directory = work / f"proposal{proposal}"
            needed = max(case[2] * case[4] for case in session_cases)
            graph_max_tokens = args.graph_max_tokens or max(
                needed, args.service_max_batch
            )
            if (
                not max(needed, args.service_max_batch)
                <= graph_max_tokens
                <= args.service_max_batch * proposal
            ):
                raise ValueError(
                    f"invalid target graph envelope for proposal={proposal}: {graph_max_tokens}"
                )
            method, settings = (
                method_for(
                    args,
                    session_cases[0][4],
                    proposal,
                    graph_max_tokens=graph_max_tokens,
                ),
                settings_for(args, max(args.input_len)),
            )
            print(
                f"proposal={proposal}: target graph max verify tokens={graph_max_tokens}",
                flush=True,
            )
            if args.dry_run:
                for command in launch.commands(
                    method, settings, args.service_max_batch, directory=directory
                ):
                    print(launch.format_command(command))
                for repeat, context, batch, _, budget in session_cases:
                    print(
                        f"profile repeat={repeat} context={context} B={batch} proposal={proposal} root-inclusive verify cap={budget}"
                    )
                continue
            directory.mkdir(parents=True, exist_ok=False)
            with (directory / "cases.jsonl").open("x") as handle:
                for case in session_cases:
                    config = case_config(case)
                    handle.write(
                        json.dumps(
                            dict(
                                config,
                                measurement_id=config["case_id"],
                                status="pending",
                            )
                        )
                        + "\n"
                    )
            with launch.start(
                method,
                settings,
                concurrency=args.service_max_batch,
                directory=directory,
            ) as engines:
                if args.warmup_seconds:
                    warmup = (0, session_cases[0][1], 1, proposal, session_cases[0][4])
                    configure_case(engines, warmup, case_id=f"warmup_p{proposal}")
                    print(
                        f"warmup proposal={proposal} for at least {args.warmup_seconds:g}s",
                        flush=True,
                    )
                    deadline = time.monotonic() + args.warmup_seconds
                    while time.monotonic() < deadline:
                        drive(
                            engines, args, warmup[1], 1, tokenizer, requests_per_batch=1
                        )
                for case in session_cases:
                    if not measure_case(engines, args, case, tokenizer, directory):
                        failed.append(case_config(case)["case_id"])
            logs.append(directory / "server.log")
    if args.dry_run:
        print(
            f"tree table: {args.output}; total GPUs per native point={len(args.gpus.split(','))}"
        )
        return 0
    if failed:
        raise SystemExit(
            f"Profile failed after retries: {', '.join(failed)}. "
            f"Successful windows and failure diagnostics are preserved in {work}; no cost table published."
        )
    table, records = aggregate(logs, args)
    # Validate the exact artifact before publishing it to the benchmark.
    from sglang.srt.speculative.block_tree_cost import load_tree_cost_table

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(table, indent=2) + "\n")
    try:
        load_tree_cost_table(temporary)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    args.output.with_suffix(".records.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    print(f"wrote {len(table['rows'])} measured tree cost rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
