"""PSD graph helpers. Transport and host-side scheduling stay outside capture."""

import os

import torch
import torch.nn.functional as F

from ..block_proposer.protocol import draft_capabilities
from ..block_cut.frontier import DRAFT_CUT_ROW_QUANTUM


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


def chunked_greedy(
    hidden,
    weight,
    chunk=128,
    *,
    fused=False,
    output_multiplier=1.0,
    final_logit_softcapping=None,
):
    """Greedy token and softmax confidence, in fixed vocabulary chunks."""
    proposed, confidence = [], []
    for part in hidden.split(chunk):
        logits = F.linear(part, weight)
        if output_multiplier != 1.0:
            logits.mul_(float(output_multiplier))
        if final_logit_softcapping is not None:
            cap = float(final_logit_softcapping)
            if logits.is_cuda:
                from sglang.srt.layers.logits_processor import fused_softcap

                fused_softcap(logits, cap)
            else:
                logits = (logits.float() / cap).tanh().mul(cap).to(logits.dtype)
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


def required_prefill_plan_workspace_bytes(batch_size):
    """Return FlashInfer workspace size needed for full-batch DFlash plans."""
    if batch_size <= 64:
        return 0
    if batch_size <= 128:
        return 768 * 1024 * 1024
    return 1024 * 1024 * 1024


def enlarge_prefill_plan_workspace(backend, batch_size):
    """Give FlashInfer graph wrappers room for a full-batch DFlash plan.

    At 128 requests the draft graph planner nearly fills its 384 MiB float
    workspace with the temporary value tensor, leaving too little for the
    softmax tensor. Wrappers created during capture share this backend buffer.
    """
    size = required_prefill_plan_workspace_bytes(batch_size)
    if not size:
        return
    workspace = getattr(backend, "workspace_buffer", None)
    if workspace is not None and workspace.numel() < size:
        backend.workspace_buffer = torch.empty(
            size, dtype=torch.uint8, device=workspace.device
        )


def execution_config(args):
    return dict(
        executor="gpu_commit",
        target_verify=(
            "eager" if getattr(args, "disable_target_cuda_graph", False) else "cuda_graph"
        ),
        draft=(
            "eager" if getattr(args, "disable_draft_cuda_graph", False) else "cuda_graph"
        ),
        draft_attention="native_dflash",
        draft_head=getattr(args, "draft_head", None),
        prefill="eager",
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

    def __init__(
        self,
        weight,
        window,
        max_batch,
        *,
        fused=False,
        output_multiplier=1.0,
        final_logit_softcapping=None,
    ):
        self.fused = fused
        self.output_multiplier = float(output_multiplier)
        self.final_logit_softcapping = final_logit_softcapping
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
            hidden,
            self.weight,
            chunk=self.chunk,
            fused=self.fused,
            output_multiplier=self.output_multiplier,
            final_logit_softcapping=self.final_logit_softcapping,
        )
        return proposed.view(batch, -1), confidence.view(batch, -1)

    def capture_hook(self, runner, out, forward_batch, num_tokens):
        batch = num_tokens // self.window
        proposed, confidence = self.compute(out.hidden_states)
        self.proposed[:batch].copy_(proposed)
        self.confidence[:batch].copy_(confidence)




from ..block_cut.frontier import project_bounded_draft_cut


class BoundedDraftHead:
    """Replay packed vocabulary projections at supported row counts."""

    class Bucket:
        def __init__(
            self,
            hidden,
            weight,
            chunk,
            fused,
            output_multiplier=1.0,
            final_logit_softcapping=None,
        ):
            self.hidden = hidden
            self.weight = weight
            self.chunk = chunk
            self.fused = fused
            self.output_multiplier = float(output_multiplier)
            self.final_logit_softcapping = final_logit_softcapping

        def run_model(self):
            return chunked_greedy(
                self.hidden,
                self.weight,
                chunk=self.chunk,
                fused=self.fused,
                output_multiplier=self.output_multiplier,
                final_logit_softcapping=self.final_logit_softcapping,
            )

    def __init__(
        self,
        weight,
        max_rows,
        *,
        fused=False,
        output_multiplier=1.0,
        final_logit_softcapping=None,
    ):
        self.buckets = {}
        self.output_multiplier = float(output_multiplier)
        self.final_logit_softcapping = final_logit_softcapping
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
            weight.device,
            grid,
            lambda rows: self.Bucket(
                hidden[:rows],
                weight,
                min(rows, max_chunk),
                fused,
                output_multiplier=output_multiplier,
                final_logit_softcapping=final_logit_softcapping,
            ),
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
        helper = getattr(executor, "_fused_kv_helper", None)
        # Keep the captured workspaces alive even if a later eager call (> grid[-1])
        # grows helper's workspace buffers.
        self._captured_fused_workspaces = (
            (helper._proj_workspace, helper._k_workspace, helper._v_workspace)
            if helper is not None
            else None
        )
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
