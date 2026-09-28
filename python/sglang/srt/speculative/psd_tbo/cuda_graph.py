"""PSD graph helpers. Transport and host-side scheduling stay outside capture."""

import torch
import torch.nn.functional as F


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
        target_verify="eager"
        if getattr(args, "disable_target_cuda_graph", False)
        else "cuda_graph",
        draft="eager"
        if getattr(args, "disable_draft_cuda_graph", False)
        else "cuda_graph",
        prefill="eager",
    )


class DraftHead:
    """Fold the full-vocabulary greedy head and confidence into native capture.

    Bounded chunks preserve the eager algorithm and avoid materializing a
    batch * window * vocabulary FP32 tensor. Static output is consumed before
    another draft replay; the response owns a separate candidate tensor.
    """

    def __init__(self, weight, window, max_batch):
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
        proposed, confidence = [], []
        for part in hidden.split(128):
            logits = F.linear(part, self.weight)
            logits = logits.float()
            maximum, index = logits.max(dim=-1)
            proposed.append(index)
            confidence.append((maximum - torch.logsumexp(logits, dim=-1)).exp())
        return torch.cat(proposed).view(batch, -1), torch.cat(confidence).view(
            batch, -1
        )

    def capture_hook(self, runner, out, forward_batch, num_tokens):
        batch = num_tokens // self.window
        proposed, confidence = self.compute(out.hidden_states)
        self.proposed[:batch].copy_(proposed)
        self.confidence[:batch].copy_(confidence)


class ContextKVGraphs:
    """Capture committed-feature projection and KV writes for decode packets.

    Prompt-sized packets remain eager. Decode uses power-of-two token buckets;
    zero padding writes only dummy KV slot 0. All capture occurs at startup,
    including when a measured cost table is reused.
    """

    def __init__(self, executor):
        self.executor = executor
        maximum = executor.args.microbatch * executor.window
        self.grid = sorted({maximum} | {2**i for i in range(maximum.bit_length())})
        self.features = torch.zeros(
            (maximum, executor.model.fc.in_features),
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
