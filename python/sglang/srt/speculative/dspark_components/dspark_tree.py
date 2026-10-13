"""Greedy DeepSpec block-tree decoding using native target/draft models.

The checkpoint horizon and scheduler output stride stay gamma+1. Verification
has its own root-inclusive node budget. Rejected nodes retain allocator ownership
in the reserved tail; accepted physical KV slots are remapped to the logical
prefix, so no overlapping KV copy is required. The first implementation uses
FlashInfer custom-mask target graphs and optional graph-captured drafting.
"""

import json
import logging
import time

import torch

from sglang.srt.speculative.block_tree import (
    build_block_tree,
    greedy_verify_tree,
    tree_ancestor_mask,
)

logger = logging.getLogger(__name__)


def packed_tree_mask(tree, prefix_lens, prefix_sum):
    """FlashInfer packed [query, prefix+tree] allow mask, with GPU geometry."""
    bs, width = tree.tokens.shape
    ancestors = tree_ancestor_mask(tree)
    lengths = prefix_lens.to(torch.long) + width
    ends = lengths.cumsum(0) * width
    starts = ends - lengths * width
    flat = torch.arange(
        (int(prefix_sum) + bs * width) * width, device=tree.tokens.device
    )
    rows = torch.searchsorted(ends, flat, right=True).clamp(max=bs - 1)
    local = flat - starts[rows]
    queries = local // lengths[rows]
    keys = local % lengths[rows]
    tree_keys = (keys - prefix_lens[rows]).clamp(min=0, max=width - 1)
    return (keys < prefix_lens[rows]) | ancestors[rows, queries, tree_keys]


def accepted_slot_permutation(locations, accepted_indices, commit_lens):
    """Move accepted slots first in a bijection; preserve all reserved ownership."""
    bs, width = locations.shape
    device = locations.device
    indices = torch.arange(width, device=device).expand(bs, width)
    ranks = indices + width
    for depth in range(accepted_indices.shape[1]):
        selected = accepted_indices[:, depth : depth + 1]
        live = (depth < commit_lens)[:, None]
        ranks = torch.where(live & (indices == selected), depth, ranks)
    order = ranks.argsort(dim=1, stable=True)
    return locations.gather(1, order)


class BlockTreeDecoder:
    def __init__(self, worker):
        from sglang.srt.runtime_context import get_model, get_spec

        cfg = get_spec()
        self.worker = worker
        self.budget = int(cfg.speculative_tree_budget)
        self.branch_cap = int(cfg.speculative_tree_branch_cap)
        self.policy = cfg.speculative_tree_policy
        self.profile = bool(cfg.speculative_tree_profile)
        self.verify_cap = int(cfg.speculative_tree_verify_cap)
        self.profile_case = None
        self.calibration_a = float(cfg.speculative_tree_calibration_a)
        self.calibration_b = float(cfg.speculative_tree_calibration_b)
        self.cut = cfg.speculative_tree_cut_mode == "auto"
        self.build_graph = bool(cfg.speculative_tree_build_cuda_graph)
        self._builder = None
        self._tree_grid = []
        if self.budget < worker.gamma + 1:
            raise ValueError(
                "tree budget must cover gamma+1 draft-query scratch slots; use tree verify cap for smaller verification"
            )
        if worker.page_size != 1 or worker._target_is_mambaish or worker._draft_is_moe:
            raise ValueError(
                "block-tree decoding currently requires dense full-attention target/draft and page_size=1"
            )
        if type(worker.draft_model.markov_head).__name__ not in (
            "IndependentDraftHead",
            "VanillaMarkov",
        ):
            raise ValueError(
                "block-tree decoding supports independent DFlash and VanillaMarkov DSpark checkpoints"
            )
        from sglang.srt.runtime_context import get_parallel

        if get_parallel().enable_dp_attention or worker.ps.pp_size != 1:
            raise ValueError(
                "block-tree decoding currently supports tensor parallelism without DP attention or pipeline parallelism"
            )
        self.metadata = dict(
            model=get_model().model_path,
            draft_model=cfg.speculative_draft_model_path,
            gamma=worker.gamma,
            target_tp=worker.ps.tp_size,
            executor="native",
            tree_budget=self.budget,
            branch_cap=self.branch_cap,
            policy=self.policy,
            calibration_a=self.calibration_a,
            calibration_b=self.calibration_b,
            backend="flashinfer",
            root_inclusive=True,
            tree_build_cuda_graph=self.build_graph,
            target_verify=(
                "custom_mask_eager"
                if worker.target_worker.model_runner.server_args.disable_cuda_graph
                else "custom_mask_cuda_graph_v1"
            ),
            timing_layout="precut_v2",
        )
        self.cost = None
        if self.cut:
            from sglang.srt.speculative.block_tree_cost import load_tree_cost_table

            self.cost = load_tree_cost_table(
                cfg.speculative_tree_cost_table_path,
                expected_metadata={
                    key: value
                    for key, value in self.metadata.items()
                    if key != "timing_layout"
                },
            )
        self.stats = dict(steps=0, verify_positions=0)
        if worker.ps.tp_rank == 0:
            logger.info("BLOCK_TREE_PROFILE_METADATA %s", json.dumps(self.metadata))
            logger.info(
                "Block-tree target verification: %s", self.metadata["target_verify"]
            )

    def _sync_profile(self):
        if self.profile:
            torch.cuda.synchronize(self.worker.device)

    def validate_profile_case(self, config):
        """Validate an idle-only profiling command without mutating the worker."""
        if not self.profile or self.cut:
            raise ValueError(
                "tree profile controls require profiling enabled and cut off"
            )
        required = {"case_id", "verify_cap", "batch_size", "context"}
        if not isinstance(config, dict) or set(config) != required:
            raise ValueError(f"tree profile command requires {sorted(required)}")
        if (
            not isinstance(config["case_id"], str)
            or not 1 <= len(config["case_id"]) <= 128
        ):
            raise ValueError(
                "tree profile case_id must be a nonempty string of <=128 characters"
            )
        for key in ("verify_cap", "batch_size", "context"):
            if type(config[key]) is not int or config[key] < 1:
                raise ValueError(f"tree profile {key} must be a positive integer")
        if config["verify_cap"] > self.budget:
            raise ValueError("tree profile verify cap exceeds the proposal budget")
        graph = self.worker.target_worker.model_runner.decode_cuda_graph_runner
        if getattr(graph, "tree_verify_mode", False) and (
            config["batch_size"] > graph.max_bs
            or config["batch_size"] * config["verify_cap"] > graph.max_num_token
        ):
            raise ValueError(
                "tree profile configuration exceeds the captured target graph "
                f"envelope: batch <= {graph.max_bs}, total verify tokens <= "
                f"{graph.max_num_token}; restart with a larger graph limit"
            )

    def set_profile_case(self, config):
        self.validate_profile_case(config)
        self.profile_case = dict(config)
        self.verify_cap = config["verify_cap"]
        if self.worker.ps.tp_rank == 0:
            logger.info("BLOCK_TREE_PROFILE_CASE %s", json.dumps(config))

    def _tree_options(self):
        return dict(
            node_budget=self.budget,
            branch_topk=self.branch_cap,
            markov_head=self.worker.draft_model.markov_head,
            preserve_chain=self.policy == "chain-preserving",
            calibration_a=self.calibration_a,
            calibration_b=self.calibration_b,
        )

    def init_tree_graphs(self):
        """Capture serving buckets before requests and cost measurements arrive."""
        if not self.build_graph:
            return
        from sglang.srt.runtime_context import get_exec, get_schedule
        from sglang.srt.speculative.block_tree import BlockTreeCudaGraph

        configured = get_exec().graph.cuda_graph_config.decode.bs
        maximum = int(get_schedule().max_running_requests or max(configured or [1]))
        self._tree_grid = sorted(
            {maximum} | {2**i for i in range(maximum.bit_length())}
        )
        weight = self.worker.draft_model.lm_head.weight
        dtype = (
            weight.dtype
            if weight.dtype.is_floating_point
            else self.worker.draft_model_runner.dtype
        )
        self._tree_logits = torch.zeros(
            (
                maximum,
                self.worker.gamma,
                self.worker.draft_model.lm_head.org_vocab_size,
            ),
            device=self.worker.device,
            dtype=dtype,
        )
        self._tree_anchors = torch.zeros(
            maximum, device=self.worker.device, dtype=torch.long
        )
        self._builder = BlockTreeCudaGraph(**self._tree_options())
        for size in reversed(self._tree_grid):
            self._builder.warmup(self._tree_logits[:size], self._tree_anchors[:size])

    def _build_tree(self, logits, anchors):
        from sglang.srt.speculative.block_tree import TreeDraftOutput

        bs = len(anchors)
        if self._builder is None or bs > self._tree_grid[-1]:
            return build_block_tree(logits, anchors, **self._tree_options())
        size = next(n for n in self._tree_grid if n >= bs)
        self._tree_logits[:bs].copy_(logits)
        self._tree_anchors[:bs].copy_(anchors)
        if size > bs:
            self._tree_logits[bs:size].zero_()
            self._tree_anchors[bs:size].zero_()
        tree = self._builder(self._tree_logits[:size], self._tree_anchors[:size])
        return TreeDraftOutput(
            tree.tokens[:bs],
            tree.parents[:bs],
            tree.depths[:bs],
            tree.survival[:bs],
            tree.node_lens[:bs],
            tree.gamma,
            tree.preserve_chain,
        )

    def decode(self, batch, *, on_publish=None):
        from sglang.srt.lora.layers import unwrap_lora_layer
        from sglang.srt.managers.scheduler import GenerationBatchResult
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
        )
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            make_next_draft_input,
        )
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            alloc_verify_window,
        )
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            verify_logits_adjustments_are_noop,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        worker = self.worker
        sampling = batch.sampling_info
        if sampling is not None and not sampling.is_all_greedy:
            raise ValueError(
                "block-tree phases 1-3 currently support greedy decoding only"
            )
        if batch.has_grammar or not verify_logits_adjustments_are_noop(sampling):
            raise ValueError(
                "block-tree decoding currently requires no grammar, logit bias, custom processors or penalties"
            )
        if batch.return_logprob:
            raise ValueError(
                "block-tree return_logprob is not supported in the initial greedy implementation"
            )
        if not isinstance(batch.spec_info, DFlashDraftInputV2):
            raise RuntimeError("block-tree decode expected DFlashDraftInputV2")
        if "flashinfer" not in type(worker.model_runner.attn_backend).__name__.lower():
            raise ValueError(
                "block-tree target verification currently requires --attention-backend flashinfer"
            )

        self._sync_profile()
        started = time.perf_counter()
        prefix = batch.seq_lens
        bs = prefix.numel()
        device = worker.device
        offsets = torch.arange(self.budget, device=device, dtype=torch.long)
        window = alloc_verify_window(
            batch=batch,
            bs=bs,
            device=device,
            verify_num_draft_tokens=self.budget,
            block_pos_offsets=offsets,
            model_runner=worker.model_runner,
        )
        target_model = worker.target_worker.model_runner.model
        embed = unwrap_lora_layer(
            target_model.get_input_embeddings()
            if worker.sample_from_anchor
            else worker.draft_model.embed_tokens
        )
        with worker._draft_context():
            fwd = worker._proposer._run_forward(
                batch=batch,
                draft_input=batch.spec_info,
                verify_window=window,
                bs=bs,
                device=device,
                embed_module=embed,
                draft_sampler=None,
                sampling_info=sampling,
            )
            logits, _ = worker.draft_model.compute_base_logits(fwd.raw_hidden)
            logits = logits.view(bs, worker.gamma, -1)
            anchors = fwd.draft_block_ids[:, 0]
            tree = self._build_tree(logits, anchors)
        for tensor in (
            tree.tokens,
            tree.parents,
            tree.depths,
            tree.survival,
            tree.node_lens,
        ):
            worker._tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT_GREEDY, tensor)

        # The scheduler's CPU lengths may lag under overlap. Snapshot the real
        # resolved GPU prefix once, so packed mask and attention host geometry agree.
        prefix_cpu = prefix.to(device="cpu", dtype=torch.int64)
        prefix_sum = int(prefix_cpu.sum())
        context = float(prefix_sum / bs)
        cap = self.verify_cap or self.budget
        if self.cost is not None:
            graph = worker.target_worker.model_runner.decode_cuda_graph_runner
            cap = self.cost.select(
                tree,
                context=context,
                cycle_mode="serial",
                verify_token_grid=(
                    graph.capture_num_tokens
                    if getattr(graph, "tree_verify_mode", False) and bs <= graph.max_bs
                    else None
                ),
            )
        self._sync_profile()
        drafted = time.perf_counter()
        # Include cap-dependent compaction in verify cost, so the preceding
        # draft/build measurement can be reused for every cap of this proposal.
        tree = tree.prefix(int(cap))
        width = tree.tokens.shape[1]
        locations = window.verify_cache_loc_2d[:, :width].contiguous()
        positions = prefix[:, None] + tree.depths
        allow_mask = packed_tree_mask(tree, prefix, prefix_sum)
        spec = DFlashVerifyInput(
            draft_token=tree.tokens.reshape(-1),
            positions=positions.reshape(-1),
            draft_token_num=width,
            custom_mask=allow_mask,
            is_tree=True,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        forward = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=tree.tokens.reshape(-1),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix,
            seq_lens_cpu=prefix_cpu,
            seq_lens_sum=prefix_sum,
            out_cache_loc=locations.reshape(-1),
            positions=positions.reshape(-1),
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            spec_info=spec,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            global_num_token_non_padded_cpu=bs * width,
        )
        from sglang.srt.speculative.block_tree_graph import prepare_tree_graph_batch

        prepare_tree_graph_batch(
            forward,
            worker.target_worker.model_runner.decode_cuda_graph_runner,
            [width] * bs,
        )
        target = worker.target_worker.forward_batch_generation(
            batch=None,
            forward_batch=forward,
            is_verify=True,
        )
        output = target.logits_output
        output.next_token_logits = output.next_token_logits[: bs * width]
        if output.hidden_states is not None:
            output.hidden_states = output.hidden_states[: bs * width]
        accepted = greedy_verify_tree(
            tree, output.next_token_logits.view(bs, width, -1)
        )
        for tensor in (
            accepted.accepted_indices,
            accepted.commit_lens,
            accepted.bonus_tokens,
            accepted.output_tokens,
        ):
            worker._tp_sync.sync(SpecTpSyncSite.DSPARK_ACCEPT_GREEDY, tensor)
        lengths = accepted.commit_lens.to(torch.int32)
        new_seq_lens = prefix + lengths
        safe = accepted.accepted_indices.clamp(min=0)
        hidden = output.hidden_states
        if hidden is None:
            raise RuntimeError(
                "block-tree target verify requires auxiliary hidden capture"
            )
        hidden = hidden.view(bs, width, -1)
        gathered = hidden.gather(
            1, safe[:, :, None].expand(bs, worker.gamma + 1, hidden.shape[-1])
        ).contiguous()
        remapped = accepted_slot_permutation(
            locations, accepted.accepted_indices, lengths
        )
        mapping = worker.model_runner.req_to_token_pool.req_to_token
        rows = batch.req_pool_indices[:, None].expand(bs, width)
        logical = prefix[:, None] + torch.arange(width, device=device)
        mapping[rows, logical] = remapped.to(mapping.dtype)

        # Accepted path length is bounded by min(width, gamma+1). Pad the hidden
        # injection scratch to scheduler stride without introducing live KV slots.
        stride = worker.gamma + 1
        if width < stride:
            inject_locations = torch.nn.functional.pad(remapped, (0, stride - width))
        else:
            inject_locations = remapped[:, :stride].contiguous()
        inject_positions = prefix[:, None] + torch.arange(stride, device=device)
        worker._kv_injector.inject_target_hidden(
            target_hidden=gathered.reshape(bs * stride, -1),
            cache_loc=inject_locations.reshape(-1),
            cache_loc_2d=inject_locations,
            positions=inject_positions.reshape(-1),
            commit_lens=lengths,
        )
        output.hidden_states = None
        if on_publish is not None:
            on_publish(new_seq_lens)
        self._sync_profile()
        ended = time.perf_counter()
        if self.profile and worker.ps.tp_rank == 0:
            logger.info(
                "BLOCK_TREE_PROFILE %s",
                json.dumps(
                    dict(
                        batch_size=bs,
                        context=context,
                        nodes=width,
                        proposal_nodes=self.budget,
                        verify_tokens=bs * width,
                        executed_verify_tokens=forward.input_ids.numel(),
                        target_cuda_graph=bool(target.can_run_cuda_graph),
                        committed_tokens=int(lengths.sum()),
                        mat=float(lengths.float().mean()),
                        predicted_mat=float(tree.survival.sum() / bs),
                        profile_case=self.profile_case,
                        draft_ms=(drafted - started) * 1000,
                        verify_ms=(ended - drafted) * 1000,
                        cycle_ms=(ended - started) * 1000,
                    )
                ),
            )
        self.stats["steps"] += 1
        self.stats["verify_positions"] += bs * width
        return GenerationBatchResult(
            logits_output=output,
            next_token_ids=accepted.output_tokens.reshape(-1),
            accept_lens=lengths,
            block_accept_lens=lengths,
            cap_lens=torch.full_like(lengths, width),
            dcut_verify_lens=torch.full_like(lengths, width) if self.cut else None,
            can_run_cuda_graph=target.can_run_cuda_graph,
            next_draft_input=make_next_draft_input(
                bonus_tokens=accepted.bonus_tokens, new_seq_lens=new_seq_lens
            ),
            speculative_num_draft_tokens=stride,
            new_seq_lens=new_seq_lens,
        )
