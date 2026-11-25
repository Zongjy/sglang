"""Segmented CUDA graphs for native greedy DFlash vocabulary pruning."""

from bisect import bisect_left

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.parallel_state import graph_capture

from .dflash_draft_probe import empty_counts, unresolved_boundary_mask
from .draft_distribution_confidence import greedy_tokens_and_confidence


@triton.jit
def _pack_rows(mask, rows, count, N: tl.constexpr, BLOCK: tl.constexpr):
    # Stable compaction. Padding addresses a reserved, non-candidate row.
    i = tl.arange(0, BLOCK)
    live = tl.load(mask + i, i < N, 0).to(tl.int32)
    prefix = tl.cumsum(live, 0)
    total = tl.sum(live, 0)
    dst = tl.where(live != 0, prefix - 1, total + i - prefix)
    tl.store(rows + dst, tl.where(live != 0, i, N), i < N)
    tl.store(count, total)


class DFlashProbeGraphs:
    """One set of planner buffers and one vocabulary graph per physical capacity.

    Model weights and all inter-graph tensors have stable addresses. Graphs run
    serially on the worker stream and share only temporary allocation storage.
    A request's logical P and both repair counts can change on every replay.
    """

    def __init__(self, model, max_bs, depth, capacities, width, dtype, device, *, tp_size=1):
        self.model = model
        self.max_bs = max_bs
        self.depth = depth
        self.n = max_bs * depth
        self.capacities = sorted({min(c, self.n) for c in capacities if c > 0} | {self.n})
        self.hidden = torch.zeros((self.n + 1, width), dtype=dtype, device=device)
        self.ids = torch.zeros(self.n + 1, device=device, dtype=torch.long)
        self.q = torch.zeros(self.n + 1, device=device, dtype=torch.float32)
        self.rates = torch.zeros(self.n + 1, device=device, dtype=torch.float64)
        self.bs = torch.ones((), device=device, dtype=torch.long)
        self.k = torch.zeros_like(self.bs)
        self.history = torch.zeros(max_bs, device=device, dtype=torch.long)
        self.requests = torch.arange(max_bs, device=device)
        self.pos = torch.arange(depth, device=device)
        self.budgets = torch.arange(self.n + 1, device=device)
        self.row_ids = self.budgets[:-1]
        self.rows = self.row_ids.clone()
        self.counts = torch.zeros(3, device=device, dtype=torch.int32)
        self.host_counts = torch.empty_like(self.counts, device='cpu', pin_memory=True)
        self.pool = torch.cuda.graph_pool_handle()

        # Capture before the first request, largest GEMM first to reuse scratch.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        # The sharded LM head gathers vocabulary logits. Register this stream
        # with TP before capture so each replay includes that collective.
        capture_context = (graph_capture(stream=stream) if tp_size > 1
                           else torch.cuda.stream(stream))
        with capture_context:
            self.heads = {
                cap: self._capture(lambda cap=cap: self._head(cap), stream)
                for cap in reversed(self.capacities)
            }
            self.seed = self._capture(self._seed, stream)
            self.optimistic = self._capture(lambda: self._decide(False), stream)
            self.certify = self._capture(lambda: self._decide(True), stream)
        stream.synchronize()

    def _capture(self, fn, stream):
        fn()  # warm up JIT kernels and the BLAS handle outside capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=stream):
            fn()
        return graph

    def _capacity(self, rows):
        return self.capacities[bisect_left(self.capacities, rows)]

    def _pack(self, mask, slot):
        flat = mask.contiguous().view(-1)
        # Keep scan registers within one thread block; larger workspaces use a stable sort.
        if self.n <= 65536:
            _pack_rows[(1,)](flat, self.rows, self.counts[slot], self.n,
                             triton.next_power_of_2(self.n))
        else:
            order = flat.to(torch.int32).argsort(stable=True, descending=True)
            count = flat.sum()
            self.rows.copy_(torch.where(self.row_ids < count, order, self.n))
            self.counts[slot].copy_(count)

    def _seed(self):
        prior = torch.where(self.history >= 0, self.history, self.k // self.bs)
        active = self.requests < self.bs
        priority = (self.pos[None, :] - prior[:, None]).masked_fill(~active[:, None], 2 * self.depth + 1)
        owners = priority.T.contiguous().flatten().argsort(stable=True).remainder(self.max_bs)
        length = torch.zeros_like(prior).scatter_add_(0, owners, (self.row_ids < self.k).long())
        self._pack(active[:, None] & (self.pos[None, :] <= length[:, None]), 0)
        self.ids.zero_()
        self.q[:-1].view(self.max_bs, self.depth).copy_(-active.float()[:, None])

    def _head(self, cap):
        rows = self.rows[:cap]
        logits, _ = self.model.compute_base_logits(self.hidden.index_select(0, rows))
        ids, q = greedy_tokens_and_confidence(logits)
        self.ids.index_copy_(0, rows, ids)
        self.q.index_copy_(0, rows, q)

    def _decide(self, certify):
        mask = unresolved_boundary_mask(
            self.q[:-1].view(self.max_bs, self.depth), self.k, self.bs,
            self.rates, self.budgets, certify=certify,
        )
        self._pack(mask, 2 if certify else 1)
        if certify:
            self.host_counts[2:].copy_(self.counts[2:], non_blocking=True)
        else:
            self.host_counts[:2].copy_(self.counts[:2], non_blocking=True)

    def project(self, hidden, budget, history, rates):
        bs, depth, width = hidden.shape
        n = bs * depth
        self.hidden[:n].view(bs, depth, width).copy_(hidden)
        counts = empty_counts()
        counts.update(steps=1, available_rows=n, dense_reference_rows=self._capacity(n))
        if budget is None or budget == n:
            cap = self._capacity(n)
            self.rows[:n].copy_(self.row_ids[:n])
            self.rows[n:cap].fill_(self.n)
            self.heads[cap].replay()
            counts.update(evaluated_rows=n, projected_rows=cap)
        else:
            self.bs.fill_(bs)
            self.k.fill_(budget)
            self.history[:bs].copy_(history)
            self.rates[: n + 1].copy_(rates)
            self.rates[n + 1 :].zero_()
            cap = self._capacity(min(budget + bs, n))
            self.seed.replay()
            self.heads[cap].replay()
            self.optimistic.replay()
            stream = torch.cuda.current_stream(hidden.device)
            stream.synchronize()  # graph includes D2H of both branch sizes
            seed, repair = self.host_counts[:2].tolist()
            evaluated = seed + repair
            projected = cap
            if repair:
                cap = self._capacity(repair)
                self.heads[cap].replay()
                projected += cap
                if evaluated < n:
                    self.certify.replay()
                    stream.synchronize()
                    final = self.host_counts[2].item()
                    if final:
                        cap = self._capacity(final)
                        self.heads[cap].replay()
                        projected += cap
                        evaluated += final
            counts.update(active_steps=1, evaluated_rows=evaluated, projected_rows=projected,
                          repair_rows=evaluated - seed)
        # Results outlive the graph buffers, e.g. when staged for the next K.
        return (self.ids[:n].view(bs, depth).clone(),
                self.q[:n].view(bs, depth).clamp_min(0), counts)
