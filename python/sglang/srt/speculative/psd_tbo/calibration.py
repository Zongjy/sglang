"""Calibrate target verify and remote draft RPC on the actual PSD GPUs.

Runs before HTTP readiness/client warmup. Scratch KV is overwritten before
online admission. Repeated shadow steps never advance a user's request.
"""

import json
import time

import torch

from .dcut import PROFILE_FORMAT, CostModel, measured_row


def prefill_chunk_size(args, executor, context):
    """Bound calibration prefill batches by the same budgets as online TBO."""
    request_bytes = context * executor.context_bytes_per_token + 8
    packet_budget = args.pending_packet_mib * 1024**2
    if request_bytes > packet_budget:
        raise ValueError("single profiling prompt exceeds the pending packet budget")
    return min(max(1, args.prefill_token_budget // context),
               packet_budget // request_bytes)


def fitting_sizes(sizes, context, window, capacity):
    """Mirror NativeExecutor's 64-token growth and reserve the verify suffix."""
    tokens_per_request = ((context + window + 63) // 64) * 64
    return [bs for bs in sizes if bs * tokens_per_request <= capacity]


def calibrate(executor, client, args, rank, shared):
    chain_dflash = (
        args.execution_mode == "psd_tbo" and getattr(args, "draft_algorithm", "dflash") == "dflash"
        and not getattr(args, "tree_budget", 0)
    )
    tail_merge = getattr(args, "tail_merge", False)
    head = getattr(args, "draft_head", "torch")
    temperature = getattr(args, "profile_temperature", 0.0)
    top_p = getattr(args, "profile_top_p", 1.0)
    sample = (temperature, 0, top_p, 0.0) if temperature >= 1e-6 else None
    if getattr(args, "cost_profile", None):
        from pathlib import Path

        profile = json.loads(Path(args.cost_profile).read_text())
        expected = dict(target_model=args.model, draft_model=args.draft_model,
                        draft_algorithm=args.draft_algorithm, block_size=args.block_size,
                        target_tp=args.target_tp, execution_mode=args.execution_mode,
                        microbatch=args.microbatch, context_capacity=args.context_capacity,
                        verify_graph_tokens=executor.verify_graph_grid())
        if args.execution_mode == "pre_draft":
            expected.update(draft_query_width=args.pre_draft_query_width,
                            pre_draft_branches=args.pre_draft_branches,
                            pre_draft_branch_grid=args.pre_draft_branch_grid)
        for key, value in expected.items():
            if profile.get(key) != value:
                raise ValueError(f"cost profile {key} mismatch: {profile.get(key)!r} != {value!r}")
        if chain_dflash:
            measured = (
                profile.get("draft_head", "torch"),
                profile.get("profile_temperature", 0.0),
                profile.get("profile_top_p", 1.0),
            )
            requested = (head, temperature, top_p)
            if measured != requested:
                raise ValueError(
                    f"cost profile draft head or sampling mismatch: {measured!r} != {requested!r}"
                )
        if tail_merge and not profile.get("serial_verify"):
            raise ValueError("tail merge requires standalone verify samples (serial_verify) in the cost profile")
        CostModel(profile)
        return profile
    if getattr(args, "tree_budget", 0):
        from .tree_execution import calibrate_tree

        return calibrate_tree(executor, client, args, rank, shared)
    sbo_spectre = args.execution_mode == "sbo_spectre"
    pre_draft = args.execution_mode == "pre_draft"
    ar_draft = getattr(args, "draft_algorithm", "dflash") not in ("dflash", "dspark")
    draft_width = (
        args.pre_draft_query_width if pre_draft
        else args.block_size * (2 if sbo_spectre else 1)
    )

    def submit(packet, tensors, spine=None, branches=None):
        if pre_draft and spine is not None:
            from .pre_draft import pre_draft_packet

            # The deepest branches exercise the full shared spine.
            boundaries = list(range(args.block_size - branches + 1, args.block_size + 1))
            packet, tensors = pre_draft_packet(
                packet, tensors, spine.contiguous(), [boundaries] * len(spine)
            )
        if sbo_spectre:
            from .sbo_spectre_draft import sbo_spectre_packet

            bs = len(packet["request_ids"])
            anchors = torch.zeros(
                (bs, args.block_size),
                dtype=torch.int64,
                device=executor.device,
            )
            phase = "refresh" if spine is None else "overlap"
            if spine is None:
                anchors[:, 0] = tensors["bonus"]
                count = 1
            else:
                count = spine.shape[1]
                anchors[:, :count] = spine
            packet, tensors = sbo_spectre_packet(
                packet, tensors, anchors, [count] * bs, phase
            )
        return client.submit(packet, tensors)

    start = time.monotonic()
    profile = dict(
        format=PROFILE_FORMAT,
        target_model=getattr(args, "model", None),
        draft_model=getattr(args, "draft_model", None),
        draft_algorithm=getattr(args, "draft_algorithm", "dflash"),
        block_size=args.block_size,
        target_tp=args.target_tp,
        execution_mode=args.execution_mode,
        microbatch=args.microbatch,
        context_capacity=args.context_capacity,
        verify=[],
        draft=[],
        overlap_draft=[],
        overlap_committed=min(4, args.block_size),
        verify_graph_tokens=executor.verify_graph_grid(),
        timer="target host wall time; draft includes full RPC; verify includes compact verify/commit",
        overlap="paired V(K)/RPC(K) per verify budget; additional unblocked RPC probes",
        samples=args.auto_profile_samples,
        skipped_shapes=[],
    )
    if chain_dflash:
        profile.update(draft_head=head, profile_temperature=temperature, profile_top_p=top_p)
    if tail_merge:
        profile["serial_verify"] = []
    sizes = sorted(
        {args.microbatch}
        | {2**i for i in range(args.microbatch.bit_length()) if 2**i <= args.microbatch}
    )
    contexts = sorted(
        {
            min(c, args.context_capacity - draft_width - 1)
            for c in args.auto_profile_contexts
        }
    )
    if contexts[0] < args.block_size:
        raise ValueError("context capacity too small for PSD auto profiling")
    lengths = sorted(
        {1, args.block_size} | {k for k in [2, 4, 8, 12] if k <= args.block_size}
    )
    if pre_draft:
        profile["draft_semantics"] = "featureless_anchor_top_boundaries"
        profile["draft_query_width"] = draft_width
        profile["pre_draft_branches"] = args.pre_draft_branches
        profile["pre_draft_branch_grid"] = args.pre_draft_branch_grid
        if args.pre_draft_branches == "auto":
            profile["pre_draft_branch_costs"] = {
                str(n): dict(draft=[], overlap_draft=[])
                for n in args.pre_draft_branch_grid
            }
    branch_shapes = args.pre_draft_branch_grid if pre_draft else [None]
    if sbo_spectre:
        profile["draft_semantics"] = (
            "ar_rollforward" if ar_draft else "featureless_anchor_rollforward"
        )
        profile["draft_algorithm"] = getattr(args, "draft_algorithm", "dflash")
        profile["draft_query_width"] = draft_width
    commit_lengths = sorted(
        {1, args.block_size} | {k for k in [4, 8] if k <= args.block_size}
    )
    # Use a real tokenized prompt, repeated only to set the profiled KV length.
    seed_tokens = args.profile_tokens
    for context in contexts:
        # A full batch on TP1 may not fit a long synthetic context, even
        # when the real mixed-length workload fits. Probe only resident shapes;
        # retain all requested online concurrency and prompt/output limits.
        if rank == 0:
            client.submit(dict(op="reset"), {}).result()
        shared(None, rank)
        executor.release(range(executor.request_count))
        capacity = executor.runner.token_to_kv_pool_allocator.available_size()
        active_sizes = fitting_sizes(sizes, context, draft_width, capacity)
        for bs in sizes:
            if bs not in active_sizes:
                skipped = dict(
                    batch_size=bs,
                    context=context,
                    reason="target_kv_capacity",
                    capacity_tokens=capacity,
                )
                profile["skipped_shapes"].append(skipped)
                if rank == 0:
                    print(
                        json.dumps(dict(auto_profile="skipped", **skipped)), flush=True
                    )
        if not active_sizes:
            continue
        context_batch = max(active_sizes)
        tails, bonuses, candidates = [], [], []
        chunk_size = prefill_chunk_size(args, executor, context)
        prompt = (seed_tokens * ((context + len(seed_tokens) - 1) // len(seed_tokens)))[
            :context
        ]
        for first in range(0, context_batch, chunk_size):
            ids = list(range(first, min(context_batch, first + chunk_size)))
            options = {"sampling": [sample] * len(ids)} if sample is not None else {}
            batch = executor.prefill(ids, [prompt] * len(ids), **options)
            packet = dict(batch["packet"], op="draft")
            payload = None
            if rank == 0:
                response, values = submit(packet, batch["tensors"]).result()
                payload = values["candidates"].cpu().tolist()
            token_list = shared(payload, rank)
            features = batch["tensors"]["features"].view(
                len(ids), context, batch["tensors"]["features"].shape[-1]
            )
            tails.append(features[:, -args.block_size :].clone())
            bonuses.append(batch["bonus"].clone())
            candidates.append(
                torch.tensor(token_list, device=executor.device, dtype=torch.int64)
            )
            del batch, features
        tail, bonus, proposed = (
            torch.cat(tails),
            torch.cat(bonuses),
            torch.cat(candidates),
        )
        for bs in active_sizes:
            ids = list(range(bs))

            def run_verify(keep):
                scratch = dict(
                    ids=ids,
                    prefix=[context] * bs,
                    bonus=bonus[:bs],
                    output=[[int(t)] for t in bonus[:bs].cpu().tolist()],
                )
                if sample is not None:
                    scratch["sampling"] = [sample] * bs
                return executor.verify(scratch, [keep] * bs, proposed[:bs])

            def step(keep, committed, *, refresh=False, branches=None):
                tensors = dict(
                    features=tail[:bs, -committed:]
                    .reshape(bs * committed, tail.shape[-1])
                    .contiguous(),
                    bonus=bonus[:bs].contiguous(),
                )
                if ar_draft:
                    tensors["tokens"] = torch.tensor(
                        prompt[-committed:] * bs,
                        device=executor.device,
                        dtype=torch.int64,
                    )
                packet = dict(
                    op="draft",
                    request_ids=ids,
                    starts=[context - committed] * bs,
                    counts=[committed] * bs,
                )
                spine = (
                    proposed[
                        :bs,
                        : min(
                            keep or args.block_size,
                            args.block_size,
                        ),
                    ]
                    if sbo_spectre and not refresh
                    else None
                )
                if pre_draft:
                    spine = proposed[:bs]
                future = submit(packet, tensors, spine, branches) if rank == 0 else None
                result = run_verify(keep) if keep is not None else None
                timings = None
                if rank == 0:
                    response, _ = future.result()
                    timings = (
                        result["verify_wall_ms"] if result else 0,
                        (
                            response["target_rpc_end_ns"]
                            - response["target_rpc_start_ns"]
                        )
                        / 1e6,
                    )
                return shared(timings, rank)

            # Several cuts may replay the same graph. Profile the largest real
            # prefix in each bucket once; charge all cuts for executed tokens.
            probes = {}
            for keep in lengths:
                positions = CostModel.executed_positions_for_grid(
                    bs * keep, executor.verify_graph_grid()
                )
                probes[positions] = keep
            for branches in branch_shapes:
                branch_table = profile.get("pre_draft_branch_costs", {}).get(str(branches))
                base_shape = branches == branch_shapes[0]
                for positions, keep in sorted(probes.items()):
                    samples = [
                        step(keep, profile["overlap_committed"], branches=branches)
                        for _ in range(args.auto_profile_samples + 1)
                    ][1:]
                    verify_samples = [v for v, _ in samples]
                    rpc_samples = [d for _, d in samples]
                    rpc_row = measured_row(bs, context, positions / bs, rpc_samples)
                    if base_shape:
                        profile["verify"].append(
                            measured_row(bs, context, positions / bs, verify_samples)
                        )
                        profile["overlap_draft"].append(rpc_row)
                        if tail_merge:
                            # The paired samples have drained their RPCs. Replay
                            # the identical graph points without a draft in flight.
                            serial_samples = [
                                run_verify(keep)["verify_wall_ms"]
                                for _ in range(args.auto_profile_samples + 1)
                            ][1:]
                            profile["serial_verify"].append(
                                measured_row(bs, context, positions / bs, serial_samples)
                            )
                    if branch_table is not None:
                        branch_table["overlap_draft"].append(rpc_row)
                for committed in commit_lengths:
                    samples = [
                        step(None, committed, refresh=ar_draft, branches=branches)[1]
                        for _ in range(args.auto_profile_samples + 1)
                    ][1:]
                    rpc_row = measured_row(bs, context, committed, samples)
                    if base_shape:
                        profile["draft"].append(rpc_row)
                    if branch_table is not None:
                        branch_table["draft"].append(rpc_row)
            if rank == 0:
                print(
                    json.dumps(
                        dict(auto_profile="measured", microbatch=bs, context=context)
                    ),
                    flush=True,
                )
    if rank == 0:
        client.submit(dict(op="reset"), {}).result()
    shared(None, rank)  # All TP ranks see reset complete before online admission.
    executor.release(range(executor.request_count))
    profile["duration_s"] = time.monotonic() - start
    CostModel(profile)
    return shared(profile if rank == 0 else None, rank)
