"""Paired cache-reuse probes on real prompts, before serving any requests."""

import json
from pathlib import Path

import torch

from .acceptance import AcceptanceCalibration
from .sbo import CandidateWindow


def load_prompts(paths, tokenizer, count, max_tokens, offset):
    """Use the original benchmark's prompt loader and non-thinking template."""
    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[5]
    path = root / "benchmark/spec_dec/benchmark_client.py"
    spec = importlib.util.spec_from_file_location("psd_quality_client", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return [
        dict(
            dataset=str(path),
            prompts=[
                tokenizer.encode(text, add_special_tokens=False)
                for text in module.load_prompts(
                    Path(path), count + offset, max_tokens, tokenizer
                )[offset:]
            ],
        )
        for path in paths
    ]


def clone_batch(batch):
    # Tensor inputs are immutable; verify assigns newly allocated features/bonus.
    return dict(
        batch, prefix=list(batch["prefix"]), output=[list(x) for x in batch["output"]]
    )


def probe(executor, client, args, rank, shared):
    """Compare all methods at the SAME true prefix and matched token budget.

    Only accepted causal input features are carried to the next real step.
    Shadow verifications may overwrite speculative KV slots but not the prefix;
    the final fresh verify restores the committed suffix before advancing.
    """
    calibration = AcceptanceCalibration()
    report = dict(
        format="psd_sbo_quality_v1",
        correction="absolute-position rebase and true bonus; no DFlash logit correction",
        cut=args.quality_cut,
        model=args.model,
        draft_model=args.draft_model,
        block_size=args.block_size,
        steps_per_prompt=args.quality_steps,
        greedy_prefix_checks=0,
        datasets=[],
    )
    window = args.block_size
    for source in args.quality_prompts:
        methods, groups = {}, {}

        def record(name, candidate, kept, committed):
            # Group every method by the SAME stale candidate's state so fresh
            # vs rebase remains a paired comparison even after a mismatch.
            keys = [
                name,
                f"{name}/{'mismatch' if candidate.repaired else 'match'}/shift{candidate.offset}",
            ]
            for table, key in zip((methods, groups), keys):
                row = table.setdefault(
                    key, dict(request_steps=0, committed=0, accepted=0, verified=0)
                )
                row["request_steps"] += 1
                row["committed"] += committed
                row["accepted"] += committed - 1
                row["verified"] += kept

        def draft(batch):
            payload = None
            if rank == 0:
                response, values = client.submit(
                    batch["packet"], batch["tensors"]
                ).result()
                payload = (response["confidence"], values["candidates"].cpu().tolist())
            scores, rows = shared(payload, rank)
            return [
                CandidateWindow(tuple(row), tuple(score))
                for row, score in zip(rows, scores)
            ]

        def verify(batch, candidates, keep):
            rows = [list(c.tokens) + [0] * (window - len(c.tokens)) for c in candidates]
            tokens = torch.tensor(rows, device=executor.device, dtype=torch.int64)
            return executor.verify(batch, keep, tokens)

        prompts = source["prompts"]
        for start in range(0, len(prompts), args.microbatch):
            selected = prompts[start : start + args.microbatch]
            batch = executor.prefill(list(range(len(selected))), selected)
            carry = None
            for step in range(args.quality_steps):
                fresh = draft(batch)
                starts = [len(x) for x in batch["output"]]
                anchor = batch["bonus"].cpu().tolist()
                stage = carry or fresh
                verify(
                    batch, stage, [min(args.quality_cut, len(c.tokens)) for c in stage]
                )
                stale, strict = [], []
                for i, candidate in enumerate(fresh):
                    generated = batch["output"][i][starts[i] :]
                    inputs, bonus = [anchor[i]] + generated[:-1], generated[-1]
                    fallback = CandidateWindow((bonus,), ())
                    stale.append(candidate.advance(inputs, bonus) or fallback)
                    strict.append(
                        candidate.advance(inputs, bonus, strict=True) or fallback
                    )
                refreshed = draft(batch)
                # Rebase vs fresh uses identical lengths, including graph shape.
                budget = [min(len(c.tokens), window // 2) for c in stale]
                stale_batch, strict_batch = clone_batch(batch), clone_batch(batch)
                stale_result = verify(stale_batch, stale, budget)
                strict_result = verify(
                    strict_batch,
                    strict,
                    [min(n, len(c.tokens)) for n, c in zip(budget, strict)],
                )
                base_lengths = list(map(len, batch["output"]))
                base_bonus = batch["bonus"].cpu().tolist()
                fresh_result = verify(batch, refreshed, budget)
                carry = []
                for i, (old, new, aligned) in enumerate(zip(stale, refreshed, strict)):
                    for name, candidate, result in (
                        ("rebase", old, stale_result),
                        ("fresh", new, fresh_result),
                        ("strict", aligned, strict_result),
                    ):
                        record(
                            name,
                            old,
                            result["per_request_keep"][i],
                            result["per_request_commits"][i],
                        )
                    for candidate, result in ((old, stale_result), (new, fresh_result)):
                        calibration.observe(
                            candidate,
                            result["per_request_keep"][i],
                            result["per_request_commits"][i],
                        )
                    a = stale_batch["output"][i][base_lengths[i] :]
                    b = batch["output"][i][base_lengths[i] :]
                    common = min(len(a), len(b))
                    if a[:common] != b[:common]:
                        raise RuntimeError(
                            "rebased and fresh verification disagree on greedy output"
                        )
                    report["greedy_prefix_checks"] += 1
                    carry.append(
                        new.advance([base_bonus[i]] + b[:-1], b[-1])
                        or CandidateWindow((b[-1],), ())
                    )
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            quality_dataset=source["dataset"],
                            prompts_done=start + len(selected),
                        )
                    ),
                    flush=True,
                )
        for table in (methods, groups):
            for row in table.values():
                row["mat"] = row["committed"] / row["request_steps"]
                row["accepted_per_verified_proposal"] = row["accepted"] / max(
                    1, row["verified"] - row["request_steps"]
                )
        report["datasets"].append(
            dict(
                dataset=source["dataset"],
                prompts=len(prompts),
                methods=methods,
                groups=groups,
            )
        )
    report["acceptance_calibration"] = calibration.records()
    if rank == 0:
        client.submit(dict(op="reset"), {}).result()
        if args.quality_output:
            Path(args.quality_output).write_text(json.dumps(report, indent=2) + "\n")
    shared(None, rank)
    executor.release(range(executor.request_count))
    return report
