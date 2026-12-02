"""Segmented CUDA graphs for native cost-aware two-stage DFlash vocabulary pruning."""

from bisect import bisect_left
import statistics

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.parallel_state import graph_capture

from .dflash_draft_probe import (
    active_frontier_swap_stats,
    empty_counts,
    select_repair_budget,
)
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

    Captures Stage-1 pilot selection, Stage-2 active-frontier swap ranking, and
    per-capacity LM-head graphs. Profiles each head graph's exact latency once
    at startup so Stage-2 repair budget R* is chosen directly by the throughput
    objective (G_1 + Delta_G(R)) / (T_step + T_head(R)) with zero magic caps.
    """

    def __init__(
        self, model, max_bs, depth, capacities, width, dtype, device, *, tp_size=1,
    ):
        self.model = model
        self.max_bs = max_bs
        self.depth = depth
        self.n = max_bs * depth
        self.capacities = sorted({min(c, self.n) for c in capacities if c > 0} | {self.n})
        self.cap_indices = torch.tensor([c - 1 for c in self.capacities], device=device, dtype=torch.long)
        self.hidden = torch.zeros((self.n + 1, width), dtype=dtype, device=device)
        self.ids = torch.zeros(self.n + 1, device=device, dtype=torch.long)
        self.q = torch.zeros(self.n + 1, device=device, dtype=torch.float32)
        self.bs = torch.ones((), device=device, dtype=torch.long)
        self.k = torch.zeros_like(self.bs)
        self.history = torch.zeros(max_bs, device=device, dtype=torch.long)
        self.requests = torch.arange(max_bs, device=device)
        self.pos = torch.arange(depth, device=device)
        self.row_ids = torch.arange(self.n, device=device)
        self.rows = self.row_ids.clone()
        self.counts = torch.zeros(2, device=device, dtype=torch.int32)
        # [base_gain, cum_swap_gain_at_cap_0, ..., cum_swap_gain_at_cap_{M-1}]
        self.repair_gains = torch.zeros(1 + len(self.capacities), device=device, dtype=torch.float32)
        self.host_counts = torch.empty_like(self.counts, device="cpu", pin_memory=True)
        self.host_gains = torch.empty_like(self.repair_gains, device="cpu", pin_memory=True)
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
            self.repair = self._capture(self._pack_repairs, stream)
        stream.synchronize()

        self.tp_size = tp_size
        self.sync_cap = torch.zeros(1, device=device, dtype=torch.int32)
        # Profile exact per-bucket LM-head replay latency once at startup.
        self.head_ms = {}
        self.rows[:self.n].copy_(self.row_ids[:self.n])
        with torch.cuda.stream(stream):
            for cap in self.capacities:
                self.heads[cap].replay()
                samples = []
                for _ in range(3):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(stream)
                    self.heads[cap].replay()
                    e1.record(stream)
                    e1.synchronize()
                    samples.append(e0.elapsed_time(e1))
                self.head_ms[cap] = max(0.001, statistics.median(samples))
        stream.synchronize()
        if tp_size > 1:
            from sglang.srt.distributed import get_tp_group

            head_ms_t = torch.tensor(
                [self.head_ms[cap] for cap in self.capacities],
                device=device,
                dtype=torch.float32,
            )
            get_tp_group().broadcast(head_ms_t, src=0)
            for cap, val in zip(self.capacities, head_ms_t.cpu().tolist()):
                self.head_ms[cap] = float(val)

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

    def _pack_repairs(self):
        observed = self.q[:-1].view(self.max_bs, self.depth)
        legal = (self.requests < self.bs)[:, None].expand(self.max_bs, self.depth)
        order, swap_gains, positive, base_gain = active_frontier_swap_stats(
            observed, self.k, legal,
        )
        # order is depth-major (pos * max_bs + req) and already sorted descending
        # by frontier priority; positive is a contiguous prefix [0 .. count-1].
        row_major = (
            order.remainder(self.max_bs) * self.depth
            + order.div(self.max_bs, rounding_mode="floor")
        )
        self.rows.copy_(torch.where(positive, row_major, self.n))
        self.counts[1].copy_(positive.sum().to(torch.int32))
        cum_gains = swap_gains.cumsum(0)
        self.repair_gains[0].copy_(base_gain)
        self.repair_gains[1:].copy_(cum_gains.index_select(0, self.cap_indices))
        self.host_counts.copy_(self.counts, non_blocking=True)
        self.host_gains.copy_(self.repair_gains, non_blocking=True)

    def project(self, hidden, budget, history, *, step_time_ms=None):
        bs, depth, width = hidden.shape
        n = bs * depth
        self.hidden[:n].view(bs, depth, width).copy_(hidden)
        counts = empty_counts()
        dense_cap = self._capacity(n)
        counts.update(steps=1, available_rows=n, dense_reference_rows=dense_cap)
        if budget is None or budget == n:
            self.rows[:n].copy_(self.row_ids[:n])
            self.rows[n:dense_cap].fill_(self.n)
            self.heads[dense_cap].replay()
            counts.update(evaluated_rows=n, projected_rows=dense_cap)
        else:
            self.bs.fill_(bs)
            self.k.fill_(budget)
            self.history[:bs].copy_(history)
            pilot_cap = self._capacity(min(budget + bs, n))
            self.seed.replay()
            self.heads[pilot_cap].replay()
            self.repair.replay()
            stream = torch.cuda.current_stream(hidden.device)
            stream.synchronize()  # graph includes D2H of counts and cumulative swap gains
            seed_count, repair_demand = self.host_counts.tolist()
            projected = pilot_cap
            actual_repair = 0
            chosen_cap = 0
            if repair_demand > 0:
                if step_time_ms is not None and step_time_ms > 0:
                    gains = self.host_gains.tolist()
                    base_gain = gains[0]
                    # Cap candidates so pilot + repair never exceeds dense projection cost.
                    best_r = 0
                    best_score = base_gain / step_time_ms
                    for idx, cap in enumerate(self.capacities):
                        if pilot_cap + cap >= dense_cap:
                            break
                        delta_g = gains[idx + 1]
                        score = (base_gain + delta_g) / (step_time_ms + self.head_ms[cap])
                        if score > best_score:
                            best_score = score
                            best_r = cap
                        if cap >= repair_demand:
                            break
                    chosen_cap = best_r
                else:
                    chosen_cap = self._capacity(repair_demand)
            if self.tp_size > 1:
                from sglang.srt.distributed import get_tp_group

                self.sync_cap.fill_(chosen_cap)
                get_tp_group().broadcast(self.sync_cap, src=0)
                chosen_cap = int(self.sync_cap.item())
            if chosen_cap > 0:
                self.heads[chosen_cap].replay()
                projected += chosen_cap
                actual_repair = min(chosen_cap, repair_demand)
            evaluated = seed_count + actual_repair
            counts.update(
                active_steps=1,
                evaluated_rows=evaluated,
                projected_rows=projected,
                repair_rows=actual_repair,
            )
        # Results outlive the graph buffers, e.g. when staged for the next K.
        return (
            self.ids[:n].view(bs, depth).clone(),
            self.q[:n].view(bs, depth).clone(),
            counts,
        )
