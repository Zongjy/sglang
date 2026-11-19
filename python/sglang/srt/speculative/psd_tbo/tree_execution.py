"""Greedy PSD trees: native draft logits, measured subtree budgets and KV commit.

The target forward uses custom-mask token-bucket graphs when enabled; attention
planning and path commit stay outside the graph. Costs are measured on this path.
"""

import math
import os
import time

import torch

from .dcut import CostModel


class DeepSpecTreeDraftHead:
    def __init__(self, model, window, max_batch, device, args):
        self.model, self.gamma = model, window - 1
        self.query_token_num = self.gamma if model.sample_from_anchor else window
        self.args = args
        if model.gamma != self.gamma:
            raise ValueError("tree depth must match the checkpoint block size")
        if getattr(model.markov_head, "markov_head_type", None) not in (
            "independent",
            "vanilla",
        ):
            raise ValueError(
                "PSD tree supports independent DFlash or vanilla Markov DSpark"
            )
        self.confidence_source = "calibrated_tree_path_survival"
        weight = model.lm_head.weight
        self.base_logits = torch.empty(
            (max_batch, self.gamma, model.lm_head.org_vocab_size),
            device=device,
            dtype=weight.dtype,
        )
        self.anchors = torch.zeros(max_batch, device=device, dtype=torch.int64)

    def capture_hook(self, runner, out, forward_batch, num_tokens):
        self.project(out.hidden_states)

    def project(self, hidden):
        batch = hidden.shape[0] // self.query_token_num
        if not self.model.sample_from_anchor:
            from sglang.srt.speculative.dspark_components.dspark_draft import (
                select_draft_hidden_without_anchor,
            )

            hidden, _ = select_draft_hidden_without_anchor(
                hidden, bs=batch, gamma=self.gamma
            )
        logits, _ = self.model.compute_base_logits(hidden)
        self.base_logits[:batch].copy_(logits.view(batch, self.gamma, -1))
        return self.base_logits[:batch]

    def _build(self, anchors):
        from sglang.srt.speculative.block_tree import build_block_tree

        return build_block_tree(
            self.base_logits[: len(anchors)],
            anchors,
            node_budget=self.args.tree_budget,
            branch_topk=self.args.tree_branch_cap,
            markov_head=self.model.markov_head,
            preserve_chain=self.args.tree_policy == "chain-preserving",
            calibration_a=self.args.tree_calibration_a,
            calibration_b=self.args.tree_calibration_b,
        )

    def init_tree_graphs(self):
        if not getattr(self.args, "tree_build_cuda_graph", False):
            return
        from sglang.srt.speculative.block_tree import BlockTreeCudaGraph

        from .cuda_graph import batch_buckets

        self.tree_builder = BlockTreeCudaGraph(
            node_budget=self.args.tree_budget,
            branch_topk=self.args.tree_branch_cap,
            markov_head=self.model.markov_head,
            preserve_chain=self.args.tree_policy == "chain-preserving",
            calibration_a=self.args.tree_calibration_a,
            calibration_b=self.args.tree_calibration_b,
            clone_outputs=True,
        )
        self.base_logits.zero_()
        self.tree_grid = batch_buckets(len(self.anchors))
        for size in reversed(self.tree_grid):
            self.tree_builder.warmup(self.base_logits[:size], self.anchors[:size])

    def propose(self, anchors, hidden=None):
        from sglang.srt.speculative.block_tree import TreeDraftOutput

        if hidden is not None:
            self.project(hidden)
        builder = getattr(self, "tree_builder", None)
        if builder is None:
            return self._build(anchors)
        size = next(n for n in self.tree_grid if n >= len(anchors))
        self.anchors[: len(anchors)].copy_(anchors)
        if size > len(anchors):
            self.anchors[len(anchors) : size].zero_()
            self.base_logits[len(anchors) : size].zero_()
        tree = builder(self.base_logits[:size], self.anchors[:size])
        # Shared builder returns owned tensors; slices remain safe across RPCs.
        batch = len(anchors)
        return TreeDraftOutput(
            tree.tokens[:batch],
            tree.parents[:batch],
            tree.depths[:batch],
            tree.survival[:batch],
            tree.node_lens[:batch],
            tree.gamma,
            tree.preserve_chain,
        )


def tree_metadata(tree):
    return dict(
        parents=tree.parents.cpu().tolist(),
        depths=tree.depths.cpu().tolist(),
        survival=tree.survival.cpu().tolist(),
        node_lens=tree.node_lens.cpu().tolist(),
        gamma=tree.gamma,
    )


class TreeCostModel(CostModel):
    """Measured-cost uniform prefixes or global ancestor-closed tree budgets."""

    def __init__(self, profile):
        if profile.get("verify_geometry") != "block_tree":
            raise ValueError("tree cut requires a measured tree cost profile")
        super().__init__(profile)

    def select_tree(
        self, metadata, remaining, context, peer, margin=1.0, policy="uniform-prefix"
    ):
        if policy == "uniform-prefix":
            return self._uniform_prefix(metadata, remaining, context, peer, margin)
        if policy != "global":
            raise ValueError("unknown tree cut policy")
        ordered, confidence, survivals, limits = [], [], [], []
        width = len(metadata["parents"][0])
        for parents, depths, values, length, available in zip(
            metadata["parents"],
            metadata["depths"],
            metadata["survival"],
            metadata["node_lens"],
            remaining,
        ):
            eligible = [j for j in range(1, length) if depths[j] < available]
            eligible.sort(key=lambda j: (-values[j], depths[j], j))
            # A path survival is never larger than an ancestor's. Depth resolves
            # exact ties, so prefixes of this order are ancestor closed.
            score = [float(values[j]) for j in eligible]
            if any(not math.isfinite(s) or not 0 <= s <= 1 for s in score):
                raise ValueError("invalid tree survival")
            row, previous = [], 1.0
            for value in score:
                row.append(value / previous if previous else 0.0)
                previous = value
            row += [0.0] * (width - 1 - len(row))
            score += [0.0] * (width - 1 - len(score))
            confidence.append(row)
            survivals.append(score)
            ordered.append(eligible)
            limits.append(len(eligible) + 1)
        result = self.select(
            confidence,
            limits,
            context,
            peer,
            margin,
            survival=survivals,
        )
        result["selected_nodes"] = [
            [0] + sorted(order[: count - 1])
            for order, count in zip(ordered, result["keep"])
        ]
        return result

    def _uniform_prefix(self, metadata, remaining, context, peer, margin):
        bs = len(remaining)
        reference = self.predict(
            "draft", bs, context, self.profile["overlap_committed"]
        )
        base = self.predict("draft", *peer) if peer is not None else 0.0
        best, fallback = None, None
        for cap in range(1, max(metadata["node_lens"]) + 1):
            keep = [min(cap, n) for n in metadata["node_lens"]]
            positions = sum(keep)
            length = self.executed_positions(positions) / bs
            verify_ms = self.predict("verify", bs, context, length)
            draft_ms = (
                max(
                    base,
                    base
                    + self.predict("overlap_draft", bs, context, length)
                    - reference,
                )
                if peer is not None
                else 0.0
            )
            gain = sum(
                sum(s for s, d in zip(scores[:count], depths[:count]) if d < available)
                for scores, depths, count, available in zip(
                    metadata["survival"],
                    metadata["depths"],
                    keep,
                    remaining,
                )
            )
            candidate = dict(
                keep=keep,
                selected_nodes=[list(range(n)) for n in keep],
                verify_positions=positions,
                verify_graph_tokens=self.executed_positions(positions),
                expected_mat=gain / bs,
                estimated_verify_ms=verify_ms,
                estimated_draft_ms=draft_ms,
                estimated_period_ms=max(verify_ms, draft_ms),
                objective_mat_per_ms=gain / bs / verify_ms,
                feasible=verify_ms >= margin * draft_ms,
            )
            if candidate["feasible"] and (
                best is None
                or candidate["objective_mat_per_ms"] > best["objective_mat_per_ms"]
            ):
                best = candidate
            if (
                fallback is None
                or gain / candidate["estimated_period_ms"]
                > fallback["expected_mat"] * bs / fallback["estimated_period_ms"]
            ):
                fallback = candidate
        result = best or fallback
        result.update(
            reason="uniform_prefix_feasible"
            if best is not None
            else "uniform_prefix_no_feasible_budget",
            overlap_margin=margin,
            peer_geometry=peer,
            verify_context=context,
            tree_cut_policy="uniform-prefix",
            estimated_unblocked_draft_ms=base,
            selected_ratio=result["verify_positions"] / sum(metadata["node_lens"]),
        )
        return result


def materialize_subtree(candidates, metadata, keep):
    """Compact an arbitrary ancestor-closed selected set into a topological tree."""
    from sglang.srt.speculative.block_tree import TreeDraftOutput

    width = candidates.shape[1]
    selections = metadata.get("selected_nodes") or [list(range(k)) for k in keep]
    indices, parents, depths, survival = [], [], [], []
    for original, ds, ss, length, selected, count in zip(
        metadata["parents"],
        metadata["depths"],
        metadata["survival"],
        metadata["node_lens"],
        selections,
        keep,
    ):
        if len(selected) != count or not selected or selected[0] != 0:
            raise ValueError("tree selection must contain its root exactly once")
        if selected != sorted(set(selected)) or any(
            j >= length or j < 0 for j in selected
        ):
            raise ValueError("invalid or non-topological tree selection")
        remap = {old: new for new, old in enumerate(selected)}
        if any(original[j] not in remap for j in selected[1:]):
            raise ValueError("tree selection must contain all ancestors")
        indices.append(selected + [0] * (width - count))
        parents.append(
            [-1] + [remap[original[j]] for j in selected[1:]] + [-1] * (width - count)
        )
        depths.append([ds[j] for j in selected] + [0] * (width - count))
        survival.append([ss[j] for j in selected] + [0.0] * (width - count))
    device = candidates.device
    gather = torch.tensor(indices, device=device, dtype=torch.int64)
    return TreeDraftOutput(
        tokens=candidates.gather(1, gather),
        parents=torch.tensor(parents, device=device, dtype=torch.int64),
        depths=torch.tensor(depths, device=device, dtype=torch.int64),
        survival=torch.tensor(survival, device=device, dtype=torch.float32),
        node_lens=torch.tensor(keep, device=device, dtype=torch.int64),
        gamma=metadata["gamma"],
    )


def tree_attention_geometry(tree, prefixes, counts):
    """Packed FlashInfer allow masks and logical RoPE positions for ragged trees."""
    from sglang.srt.speculative.block_tree import tree_ancestor_mask

    ancestors = tree_ancestor_mask(tree)
    masks, positions = [], []
    for i, (prefix, count) in enumerate(zip(prefixes, counts)):
        masks.append(
            torch.cat(
                (
                    torch.ones(
                        (count, prefix), device=tree.tokens.device, dtype=torch.bool
                    ),
                    ancestors[i, :count, :count],
                ),
                dim=1,
            ).flatten()
        )
        positions.append(tree.depths[i, :count] + prefix)
    return torch.cat(masks), torch.cat(positions)


def verify_tree(executor, lane, keep, candidates, metadata):
    from sglang.srt.speculative.block_tree import greedy_verify_tree

    if len(keep) != len(lane["ids"]) or any(
        not 1 <= count <= length for count, length in zip(keep, metadata["node_lens"])
    ):
        raise ValueError("invalid tree verify budget")
    if tuple(candidates.shape) != (len(keep), executor.window):
        raise ValueError("invalid tree candidate shape")
    if not torch.equal(candidates[:, 0], lane["bonus"]):
        raise RuntimeError("draft tree anchor differs from committed bonus")
    start_ns = time.monotonic_ns()
    tree = materialize_subtree(candidates, metadata, keep)
    tokens = torch.cat([tree.tokens[i, :n] for i, n in enumerate(keep)])
    out = executor.forward(
        ids=lane["ids"],
        starts=lane["prefix"],
        counts=keep,
        tokens=tokens,
        tree=tree,
    )
    predictions = torch.zeros_like(tree.tokens)
    offset = 0
    for i, count in enumerate(keep):
        predictions[i, :count] = out.next_token_logits[offset : offset + count].argmax(
            -1
        )
        offset += count
    accepted = greedy_verify_tree(tree, predictions)
    commits = accepted.commit_lens.cpu().tolist()
    paths = accepted.accepted_indices.cpu().tolist()
    generated = accepted.output_tokens.cpu().tolist()
    limits = lane.get("output_limits")
    if limits is not None:
        commits = [
            min(n, limit - len(output))
            for n, limit, output in zip(commits, limits, lane["output"])
        ]
    if any(n < 1 for n in commits):
        raise RuntimeError("finished request reached tree verifier")
    if (
        "output_limits" in lane
        and os.getenv("SGLANG_PSD_TREE_CHECK_CAUSAL", "0") == "1"
    ):
        # Diagnostic only: preserve the selected root path, change all other
        # tree tokens, and replay the identical packed shape. Ancestor logits
        # must stay unchanged. This probes masking independently of TP rounding.
        # Calibration scratch lanes omit output_limits, so their cost profile
        # always measures exactly one target forward even with this flag set.
        import json
        from dataclasses import replace

        perturbed = tree.tokens.clone()
        selected_rows, offset = [], 0
        vocabulary = out.next_token_logits.shape[-1]
        for i, (count, committed) in enumerate(zip(keep, commits)):
            on_path = set(paths[i][:committed])
            for node in range(count):
                if node not in on_path:
                    perturbed[i, node] = (perturbed[i, node] + 37) % vocabulary
            selected_rows.extend(offset + node for node in paths[i][:committed])
            offset += count
        selected_rows = torch.tensor(
            selected_rows, device=executor.device, dtype=torch.int64
        )
        reference = out.next_token_logits.index_select(0, selected_rows).float().clone()
        out.hidden_states = out.hidden_states.clone()
        changed = replace(tree, tokens=perturbed)
        diagnostic = executor.forward(
            ids=lane["ids"],
            starts=lane["prefix"],
            counts=keep,
            tokens=torch.cat([changed.tokens[i, :n] for i, n in enumerate(keep)]),
            tree=changed,
        )
        difference = (
            diagnostic.next_token_logits.index_select(0, selected_rows).float()
            - reference
        ).abs()
        check = dict(
            max_abs=float(difference.max()),
            mean_abs=float(difference.mean()),
            selected_rows=len(selected_rows),
            requests=len(keep),
        )
        with open("/tmp/psd-tree-causal-check.jsonl", "a") as handle:
            handle.write(json.dumps(check) + "\n")
        if check["max_abs"] > 1e-3:
            raise RuntimeError(f"tree mask leaked sibling/future tokens: {check}")
    feature_indices, next_bonus, offset = [], [], 0
    table = executor.runner.req_to_token_pool.req_to_token
    for i, (slot, prefix, count, committed) in enumerate(
        zip(
            lane["ids"],
            lane["prefix"],
            keep,
            commits,
        )
    ):
        path = paths[i][:committed]
        if path[0] != 0 or len(set(path)) != committed:
            raise RuntimeError("invalid accepted tree path")
        # Permute slot ownership rather than copying KV. Unselected allocations
        # stay in the suffix and can be overwritten by the next verify round.
        remaining = [j for j in range(count) if j not in set(path)]
        order = torch.tensor(
            path + remaining, device=executor.device, dtype=torch.int64
        )
        locations = executor.mapping[slot, prefix : prefix + count].clone()
        reordered = locations[order]
        executor.mapping[slot, prefix : prefix + count] = reordered
        table[executor.rows[slot], prefix : prefix + count] = reordered.to(table.dtype)
        feature_indices.extend(offset + j for j in path)
        addition = generated[i][:committed]
        lane["output"][i].extend(addition)
        next_bonus.append(addition[-1])
        offset += count
    gather = torch.tensor(feature_indices, device=executor.device, dtype=torch.int64)
    features = out.hidden_states.index_select(0, gather).contiguous()
    bonus = torch.tensor(next_bonus, device=executor.device, dtype=torch.int64)
    executor._store_verify(lane, commits, bonus, features)
    result = executor._verify_result(start_ns, commits, keep)
    result["tree_depth_committed"] = commits
    return result


def calibrate_tree(executor, client, args, rank, shared):
    """Measure real tree masks, path commit and full draft/tree RPC costs."""
    from .calibration import fitting_sizes
    from .dcut import PROFILE_FORMAT, measured_row

    started = time.monotonic()
    maximum = args.tree_budget
    committed_probe = min(4, args.block_size)
    profile = dict(
        format=PROFILE_FORMAT,
        verify_geometry="block_tree",
        target_model=args.model,
        draft_model=args.draft_model,
        draft_algorithm=args.draft_algorithm,
        block_size=args.block_size,
        tree_budget=maximum,
        tree_branch_cap=args.tree_branch_cap,
        tree_policy=args.tree_policy,
        tree_cut_policy=getattr(args, "tree_cut_policy", "uniform-prefix"),
        tree_calibration_a=args.tree_calibration_a,
        tree_calibration_b=args.tree_calibration_b,
        tree_build_cuda_graph=getattr(args, "tree_build_cuda_graph", False),
        target_verify=(
            "custom_mask_cuda_graph_v1"
            if executor.graph_enabled
            else "custom_mask_eager"
        ),
        verify_graph_tokens=executor.verify_graph_grid(),
        verify=[],
        draft=[],
        overlap_draft=[],
        overlap_committed=committed_probe,
        samples=args.auto_profile_samples,
        skipped_shapes=[],
        timer="actual tree target forward + path mapping/hidden commit; full draft/tree RPC",
    )
    sizes = sorted(
        {args.microbatch} | {2**i for i in range(args.microbatch.bit_length())}
    )
    contexts = sorted(
        {
            min(c, args.context_capacity - max(maximum, args.block_size) - 1)
            for c in args.auto_profile_contexts
        }
    )
    if contexts[0] < args.block_size:
        raise ValueError("context capacity too small for tree profiling")
    for context in contexts:
        if rank == 0:
            client.submit(dict(op="reset"), {}).result()
        shared(None, rank)
        executor.release(range(executor.request_count))
        capacity = executor.runner.token_to_kv_pool_allocator.available_size()
        active_sizes = fitting_sizes(sizes, context, maximum, capacity)
        for bs in set(sizes) - set(active_sizes):
            profile["skipped_shapes"].append(
                dict(batch_size=bs, context=context, reason="target_kv_capacity")
            )
        if not active_sizes:
            continue
        seed = args.profile_tokens
        prompt = (seed * ((context + len(seed) - 1) // len(seed)))[:context]
        maximum_bs = max(active_sizes)
        tails, bonuses, candidates, metadatas = [], [], [], []
        from .calibration import prefill_chunk_size

        chunk_size = prefill_chunk_size(args, executor, context)
        for first in range(0, maximum_bs, chunk_size):
            ids = list(range(first, min(maximum_bs, first + chunk_size)))
            batch = executor.prefill(ids, [prompt] * len(ids))
            payload = None
            if rank == 0:
                response, values = client.submit(
                    batch["packet"], batch["tensors"]
                ).result()
                payload = response["tree"], values["candidates"].cpu().tolist()
            metadata, token_list = shared(payload, rank)
            width = batch["tensors"]["features"].shape[-1]
            features = batch["tensors"]["features"].view(len(ids), context, width)
            tails.append(features[:, -args.block_size :].clone())
            bonuses.append(batch["bonus"].clone())
            candidates.append(
                torch.tensor(token_list, device=executor.device, dtype=torch.int64)
            )
            metadatas.append(metadata)
        metadata = {
            key: sum((m[key] for m in metadatas), [])
            for key in ("parents", "depths", "survival", "node_lens")
        }
        metadata["gamma"] = metadatas[0]["gamma"]
        tail, bonus, proposed = (
            torch.cat(tails),
            torch.cat(bonuses),
            torch.cat(candidates),
        )
        for bs in active_sizes:
            ids = list(range(bs))
            meta = {
                key: value[:bs] if isinstance(value, list) else value
                for key, value in metadata.items()
            }
            max_keep = min(meta["node_lens"])
            lengths = sorted(
                {1, max_keep} | {k for k in (2, 4, 8, 16, 32) if k <= max_keep}
            )

            def step(keep, committed):
                packet = dict(
                    op="draft",
                    request_ids=ids,
                    starts=[context - committed] * bs,
                    counts=[committed] * bs,
                )
                tensors = dict(
                    features=tail[:bs, -committed:]
                    .reshape(bs * committed, -1)
                    .contiguous(),
                    bonus=bonus[:bs].contiguous(),
                )
                future = client.submit(packet, tensors) if rank == 0 else None
                result = None
                if keep is not None:
                    scratch = dict(
                        ids=ids,
                        prefix=[context] * bs,
                        bonus=bonus[:bs],
                        output=[[int(t)] for t in bonus[:bs].cpu().tolist()],
                    )
                    result = executor.verify(
                        scratch, [keep] * bs, proposed[:bs], tree_metadata=meta
                    )
                timings = None
                if rank == 0:
                    response, _ = future.result()
                    timings = (
                        result["verify_wall_ms"] if result else 0.0,
                        (
                            response["target_rpc_end_ns"]
                            - response["target_rpc_start_ns"]
                        )
                        / 1e6,
                    )
                return shared(timings, rank)

            for keep in lengths:
                samples = [
                    step(keep, committed_probe)
                    for _ in range(args.auto_profile_samples + 1)
                ][1:]
                profile["verify"].append(
                    measured_row(
                        bs,
                        context,
                        executor.last_graph_tokens / bs,
                        [v for v, _ in samples],
                    )
                )
                profile["overlap_draft"].append(
                    measured_row(
                        bs,
                        context,
                        executor.last_graph_tokens / bs,
                        [d for _, d in samples],
                    )
                )
            for committed in sorted({1, committed_probe, args.block_size}):
                samples = [
                    step(None, committed)[1]
                    for _ in range(args.auto_profile_samples + 1)
                ][1:]
                profile["draft"].append(measured_row(bs, context, committed, samples))
            if rank == 0:
                import json

                print(
                    json.dumps(
                        dict(
                            auto_profile="tree_measured", microbatch=bs, context=context
                        )
                    ),
                    flush=True,
                )
    if rank == 0:
        client.submit(dict(op="reset"), {}).result()
    shared(None, rank)
    executor.release(range(executor.request_count))
    profile["duration_s"] = time.monotonic() - started
    TreeCostModel(profile)
    return shared(profile if rank == 0 else None, rank)
