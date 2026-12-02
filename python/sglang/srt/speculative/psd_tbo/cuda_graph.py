"""PSD graph helpers. Transport and host-side scheduling stay outside capture."""

import os

import torch
import torch.nn.functional as F

from ..dflash_draft_probe import (
    active_frontier_swap_stats,
    boundary_probe_mask,
)


def batch_buckets(count):
    """Power-of-two batch sizes up to `count`, plus `count` itself."""
    return sorted({count} | {2**i for i in range(count.bit_length()) if 2**i <= count})


def capture_cuda_buckets(device, grid, make_state):
    """Warm each bucket twice, then capture. Lazy captures stay offline."""
    states = {}
    pool = torch.cuda.graph_pool_handle()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for size in reversed(grid):
            state = make_state(size)
            for _ in range(2):
                state.run_model()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                state.result = state.run_model()
            state.graph = graph
            states[size] = state
    torch.cuda.current_stream(device).wait_stream(stream)
    return states


def bucket_state(states, grid, count, make_state):
    size = next(bucket for bucket in grid if bucket >= count)
    if size not in states:
        states[size] = make_state(size)
    return states[size]


def run_bucket(state):
    if state.graph is None:
        return state.run_model()
    state.graph.replay()
    return state.result


def chunked_greedy(hidden, weight, chunk=128, *, fused=False):
    """Greedy token and softmax confidence, in fixed vocabulary chunks."""
    proposed, confidence = [], []
    for part in hidden.split(chunk):
        logits = F.linear(part, weight)
        if fused:
            from ..draft_distribution_confidence import greedy_tokens_and_confidence

            token, probability = greedy_tokens_and_confidence(logits)
        else:
            logits = logits.float()
            maximum, token = logits.max(-1)
            probability = (maximum - torch.logsumexp(logits, -1)).exp()
        proposed.append(token)
        confidence.append(probability)
    if len(proposed) == 1:
        return proposed[0], confidence[0]
    return torch.cat(proposed), torch.cat(confidence)


def enlarge_prefill_plan_workspace(backend, batch_size):
    """Give FlashInfer graph wrappers room for a full-batch DFlash plan.

    At 128 requests the draft graph planner nearly fills its 384 MiB float
    workspace with the temporary value tensor, leaving too little for the
    softmax tensor. Wrappers created during capture share this backend buffer.
    """
    if batch_size <= 64:
        return
    size = 512 * 1024 * 1024
    if backend.workspace_buffer.numel() < size:
        backend.workspace_buffer = torch.empty(
            size, dtype=torch.uint8, device=backend.workspace_buffer.device
        )


def execution_config(args):
    return dict(
        executor=(
            "legacy"
            if os.getenv("SGLANG_PSD_EXECUTOR_LEGACY", "0") == "1"
            else "gpu_commit"
        ),
        target_verify=(
            (
                "tree_custom_mask_eager"
                if getattr(args, "disable_target_cuda_graph", False)
                else "tree_custom_mask_cuda_graph"
            )
            if getattr(args, "tree_budget", 0)
            else "eager"
            if getattr(args, "disable_target_cuda_graph", False)
            else "cuda_graph"
        ),
        draft=(
            "eager"
            if getattr(args, "disable_draft_cuda_graph", False)
            else "cuda_graph"
        ),
        draft_attention=(
            "native_dspark"
            if getattr(args, "draft_algorithm", "dflash") == "dspark"
            else (
                "causal_ar"
                if getattr(args, "draft_algorithm", "dflash") != "dflash"
                else (
                    {
                        "pre_draft": "featureless_anchor_top_boundaries",
                        "sbo_spectre": "causal_anchors_bidirectional_masks",
                    }.get(getattr(args, "execution_mode", "psd_tbo"), "native_dflash")
                )
            )
        ),
        draft_head=getattr(args, "draft_head", None),
        prefill="eager",
        tree_budget=getattr(args, "tree_budget", 0),
        tree_policy=getattr(args, "tree_policy", None),
        tree_branch_cap=getattr(args, "tree_branch_cap", None),
        tree_shaping=(
            "cuda_graph" if getattr(args, "tree_build_cuda_graph", False) else "eager"
        )
        if getattr(args, "tree_budget", 0)
        else None,
    )


def install_target_graph_runner(runner, *, capture_features):
    """Use the native graph runner with smaller causal verify token buckets.

    The factory is local to this ModelRunner, including independent TP ranks;
    no process-global SGLang graph implementation is patched.
    """
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    class PSDVerifyCudaGraphRunner(DecodeCudaGraphRunner):
        def _build_ragged_verify_token_buckets(self):
            original = super()._build_ragged_verify_token_buckets()
            if self.tree_verify_mode:
                return original
            if (
                envs.SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE.get()
                or self.attention_graph_variants is not None
            ):
                return original
            maximum = original[-1]
            small = {1, 2, 4, 8, 12}
            half = {max(1, self.captured_req_width // 2) * bs for bs in self.capture_bs}
            return sorted(set(original) | {n for n in small | half if n <= maximum})

        def _capture_one_stream(self, stream_idx=None):
            super()._capture_one_stream(stream_idx)
            if self.tree_verify_mode:
                return
            if not self.ragged_verify_mode:
                return
            original = {bs * self.captured_req_width for bs in self.capture_bs}
            for count in sorted(set(self.capture_num_tokens) - original, reverse=True):
                self.capture_one_shape(
                    max(
                        1,
                        (count + self.captured_req_width - 1)
                        // self.captured_req_width,
                    ),
                    self.model_runner.model.forward,
                    stream_idx,
                    num_tokens=count,
                )

        def get_spec_info(self, num_tokens):
            info = super().get_spec_info(num_tokens)
            if info is not None and not capture_features:
                info.capture_hidden_mode = CaptureHiddenMode.NULL
            return info

    runner._decode_cuda_graph_runner_cls = lambda: PSDVerifyCudaGraphRunner


class DraftHead:
    """Fold the full-vocabulary greedy head and confidence into native capture.

    Bounded chunks preserve the eager algorithm and avoid materializing a
    batch * window * vocabulary FP32 tensor. Static output is consumed before
    another draft replay; the response owns a separate candidate tensor.
    """

    def __init__(self, weight, window, max_batch, *, fused=False):
        self.fused = fused
        # Wider chunks amortize vocabulary reduction and GEMM launches.
        self.chunk = 256 if fused else 128
        self.weight, self.window = weight, window
        self.proposed = torch.empty(
            (max_batch, window - 1), device=weight.device, dtype=torch.int64
        )
        self.confidence = torch.empty_like(self.proposed, dtype=torch.float32)

    def compute(self, hidden):
        batch = hidden.shape[0] // self.window
        hidden = hidden.view(batch, self.window, -1)[:, 1:].reshape(
            -1, self.weight.shape[1]
        )
        proposed, confidence = chunked_greedy(
            hidden, self.weight, chunk=self.chunk, fused=self.fused
        )
        return proposed.view(batch, -1), confidence.view(batch, -1)

    def capture_hook(self, runner, out, forward_batch, num_tokens):
        batch = num_tokens // self.window
        proposed, confidence = self.compute(out.hidden_states)
        self.proposed[:batch].copy_(proposed)
        self.confidence[:batch].copy_(confidence)


DRAFT_CUT_ROW_QUANTUM = 32


def project_bounded_draft_cut(
    hidden, project, limits, history, budget, pilot, repair=0, *, return_swap_stats=False,
):
    """Run Stage-1 pilot and Stage-2 active-frontier repair with fixed capacities."""
    batch, depth, width = hidden.shape
    count = batch * depth
    # Pad the captured shapes with a separate row so extra work cannot become
    # a candidate or overwrite an actual proposal.
    flat = F.pad(hidden.reshape(count, width), (0, 0, 0, 1))
    ids = torch.zeros(count + 1, device=hidden.device, dtype=torch.int64)
    confidence = torch.full(
        (count + 1,), -1.0, device=hidden.device, dtype=torch.float32
    )
    observed = confidence[:count].view(batch, depth)
    legal = torch.arange(depth, device=hidden.device)[None, :] < limits[:, None]

    def evaluate(mask, capacity):
        valid, rows = mask.flatten().int().topk(capacity, sorted=False)
        rows = torch.where(valid.bool(), rows, count)
        tokens, scores = project(flat.index_select(0, rows))
        ids.index_copy_(0, rows, tokens)
        confidence.index_copy_(0, rows, scores)

    seed = boundary_probe_mask(history, budget, legal)
    evaluate(seed, pilot)
    swap_stats = None
    if repair > 0 or return_swap_stats:
        order, swap_gains, positive, base_gain = active_frontier_swap_stats(
            observed, budget, legal
        )
        if return_swap_stats:
            cum = swap_gains.cumsum(0)
            q = DRAFT_CUT_ROW_QUANTUM
            sample_idx = torch.arange(q - 1, count, q, device=hidden.device)
            sampled = cum.index_select(0, sample_idx) if sample_idx.numel() else cum[:0]
            swap_stats = (base_gain, positive.sum(), sampled)
        if repair > 0:
            rank = torch.arange(count, device=hidden.device)
            take = positive & (rank < repair)
            extra = torch.zeros_like(take).scatter_(0, order, take).view(depth, batch).T
            evaluate(extra, repair)
    lengths = (observed >= 0).sum(dim=1)
    repairs = lengths - seed.sum(dim=1)
    result = (ids[:count].view(batch, depth), observed.clamp_min(0), lengths, repairs)
    if return_swap_stats:
        return (*result, swap_stats)
    return result


class BoundedDraftHead:
    """Replay packed vocabulary projections at supported row counts."""

    class Bucket:
        def __init__(self, hidden, weight, chunk, fused):
            self.hidden = hidden
            self.weight = weight
            self.chunk = chunk
            self.fused = fused

        def run_model(self):
            return chunked_greedy(
                self.hidden, self.weight, chunk=self.chunk, fused=self.fused,
            )

    def __init__(self, weight, max_rows, *, fused=False):
        self.buckets = {}
        grid = range(DRAFT_CUT_ROW_QUANTUM, max_rows, DRAFT_CUT_ROW_QUANTUM)
        if not grid:
            return
        # All graphs reuse the same input buffer and run serially. Keep room
        # for transport/attention buffers when using wider vocabulary GEMMs.
        hidden = weight.new_zeros((grid[-1], weight.shape[1]))
        available, _ = torch.cuda.mem_get_info(weight.device)
        bytes_per_row = weight.shape[0] * (weight.element_size() + 2 * 4)
        max_chunk = max(128, available // (2 * bytes_per_row))
        self.buckets = capture_cuda_buckets(
            weight.device, grid,
            lambda rows: self.Bucket(hidden[:rows], weight, min(rows, max_chunk), fused),
        )
        self.head_ms = {}
        stream = torch.cuda.current_stream(weight.device)
        for rows, state in self.buckets.items():
            run_bucket(state)
            samples = []
            for _ in range(3):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record(stream)
                run_bucket(state)
                e1.record(stream)
                e1.synchronize()
                samples.append(e0.elapsed_time(e1))
            samples.sort()
            self.head_ms[int(rows)] = max(0.001, samples[1])

    def supports(self, pilot, repair):
        return pilot in self.buckets and (repair == 0 or repair in self.buckets)

    def project(self, hidden):
        state = self.buckets[hidden.shape[0]]
        state.hidden.copy_(hidden)
        return run_bucket(state)


class ContextKVGraphs:
    """Capture committed-feature projection and KV writes for decode packets.

    Prompt-sized packets remain eager. Decode uses power-of-two token buckets;
    zero padding writes only dummy KV slot 0. All capture occurs at startup,
    including when a measured cost table is reused.
    """

    def __init__(self, executor, *, feature_width=None):
        self.executor = executor
        maximum = executor.args.microbatch * executor.window
        self.grid = batch_buckets(maximum)
        self.width = int(
            executor.model.fc.in_features if feature_width is None else feature_width
        )
        self.features = torch.zeros(
            (maximum, self.width),
            device=executor.device,
            dtype=torch.bfloat16,
        )
        self.positions = torch.zeros(maximum, device=executor.device, dtype=torch.int64)
        self.locations = torch.zeros_like(self.positions)
        self.graphs = {}
        self.replays = 0
        self.eager_calls = 0
        self.pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=executor.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for size in reversed(self.grid):
                for _ in range(2):
                    executor.materialize_context(
                        self.features[:size],
                        self.positions[:size],
                        self.locations[:size],
                    )
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                    executor.materialize_context(
                        self.features[:size],
                        self.positions[:size],
                        self.locations[:size],
                    )
                self.graphs[size] = graph
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize(executor.device)

    def run(self, features, positions, locations):
        from bisect import bisect_left

        count = features.shape[0]
        if count > self.grid[-1]:
            self.executor.materialize_context(features, positions, locations)
            self.eager_calls += 1
            return False
        size = self.grid[bisect_left(self.grid, count)]
        self.features[:count].copy_(features)
        self.positions[:count].copy_(positions)
        self.locations[:count].copy_(locations)
        if size > count:
            self.features[count:size].zero_()
            self.positions[count:size].zero_()
            self.locations[count:size].zero_()
        self.graphs[size].replay()
        self.replays += 1
        return True
