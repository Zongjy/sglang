"""Compare precomputed and fresh DFlash proposals on the same verified prefix."""

import json
from pathlib import Path

import torch

from .acceptance import AcceptanceCalibration
from .pre_draft import pre_draft_packet, select_branch, top_boundaries
from .sbo import CandidateWindow, padded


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
        format="pre_draft_quality_v1",
        correction="select the accepted anchor branch and install the true bonus",
        cut=args.quality_cut,
        model=args.model,
        draft_model=args.draft_model,
        block_size=args.block_size,
        steps_per_prompt=args.quality_steps,
        greedy_prefix_checks=0,
        branch_hits=0,
        branch_misses=0,
        pre_draft_branches=args.pre_draft_branches,
        datasets=[],
    )
    window = args.block_size
    for source in args.quality_prompts:
        methods, groups = {}, {}

        def record(name, candidate, kept, committed):
            # Use the same branch's bonus-match label for both methods.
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

        def rpc(packet, tensors):
            payload = None
            if rank == 0:
                response, values = client.submit(packet, tensors).result()
                payload = (response["confidence"], values["candidates"].cpu().tolist())
            return shared(payload, rank)

        def draft(batch):
            scores, rows = rpc(batch["packet"], batch["tensors"])
            return [
                CandidateWindow(tuple(row), tuple(score))
                for row, score in zip(rows, scores)
            ]

        def verify(batch, candidates, keep):
            rows = [padded(c.tokens, window, 0) for c in candidates]
            tokens = torch.tensor(rows, device=executor.device, dtype=torch.int64)
            return executor.verify(batch, keep, tokens)

        prompts = source["prompts"]
        for start in range(0, len(prompts), args.microbatch):
            selected = prompts[start : start + args.microbatch]
            batch = executor.prefill(list(range(len(selected))), selected)
            for _ in range(args.quality_steps):
                fresh = draft(batch)
                boundaries = [
                    top_boundaries(calibration.survival(c), args.quality_cut, args.pre_draft_branch_grid[-1])
                    for c in fresh
                ]
                anchors = torch.tensor(
                    [padded(c.tokens[:max(positions)], window, 0)
                     for c, positions in zip(fresh, boundaries)],
                    device=executor.device, dtype=torch.int64,
                )
                packet, tensors = pre_draft_packet(
                    batch["packet"], batch["tensors"], anchors, boundaries,
                )
                scores, rows = rpc(packet, tensors)
                stage = verify(batch, fresh, [args.quality_cut] * len(fresh))
                precomputed = [
                    select_branch(row, score, positions, n, output[-1])
                    for row, score, positions, n, output in zip(
                        rows, scores, boundaries, stage["per_request_commits"], batch["output"]
                    )
                ]
                refreshed = draft(batch)
                report["branch_hits"] += sum(c is not None for c in precomputed)
                report["branch_misses"] += sum(c is None for c in precomputed)
                effective = [c or fresh for c, fresh in zip(precomputed, refreshed)]
                budget = [args.quality_cut] * len(fresh)
                shadow = clone_batch(batch)
                pre_result = verify(shadow, effective, budget)
                base_lengths = list(map(len, batch["output"]))
                fresh_result = verify(batch, refreshed, budget)
                for i, (old, new) in enumerate(zip(effective, refreshed)):
                    for name, candidate, result in (
                        ("pre_draft", old, pre_result),
                        ("fresh", new, fresh_result),
                    ):
                        kept = result["per_request_keep"][i]
                        committed = result["per_request_commits"][i]
                        record(name, old, kept, committed)
                        calibration.observe(candidate, kept, committed)
                    a = shadow["output"][i][base_lengths[i] :]
                    b = batch["output"][i][base_lengths[i] :]
                    common = min(len(a), len(b))
                    if a[:common] != b[:common]:
                        raise RuntimeError(
                            "precomputed and fresh verification disagree on greedy output"
                        )
                    report["greedy_prefix_checks"] += 1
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
