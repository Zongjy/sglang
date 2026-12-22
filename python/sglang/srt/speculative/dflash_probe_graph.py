"""Segmented CUDA graphs for native Joint Budget Allocator DFlash vocabulary pruning."""

from bisect import bisect_left
import statistics

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.parallel_state import graph_capture

from .dflash_draft_probe import active_frontier_swap_stats, empty_counts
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
    """Captured per-capacity LM-head graphs + zero-sync Joint Budget Allocator Stage-1/2 graphs."""

    def __init__(
        self, model, max_bs, depth, capacities, width, dtype, device, *, tp_size=1,
    ):
        self.model = model
        self.max_bs = max_bs
        self.depth = depth
        self.n = max_bs * depth
        self.capacities = sorted({min(c, self.n) for c in capacities if c > 0} | {self.n})
        self.hidden = torch.zeros((self.n + 1, width), dtype=dtype, device=device)
        self.ids = torch.zeros(self.n + 1, device=device, dtype=torch.long)
        self.q = torch.zeros(self.n + 1, device=device, dtype=torch.float32)
        self.bs = torch.ones((), device=device, dtype=torch.long)
        self.k = torch.zeros_like(self.bs)
        self.priors = torch.full((max_bs,), 0.5, device=device, dtype=torch.float32)
        self.pilot_rows_t = torch.zeros((), device=device, dtype=torch.long)
        self.requests = torch.arange(max_bs, device=device)
        self.pos = torch.arange(depth, device=device)
        self.row_ids = torch.arange(self.n, device=device)
        self.rows = self.row_ids.clone()
        self.counts = torch.zeros(2, device=device, dtype=torch.int32)
        self.pool = torch.cuda.graph_pool_handle()

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        capture_context = (
            graph_capture(stream=stream) if tp_size > 1 else torch.cuda.stream(stream)
        )
        with capture_context:
            self.heads = {
                cap: self._capture(lambda cap=cap: self._head(cap), stream)
                for cap in reversed(self.capacities)
            }
            self.seed_prior = self._capture(self._seed_prior, stream)
            self.repair_fixed = self._capture(self._pack_repairs_fixed, stream)
        stream.synchronize()

        self.tp_size = tp_size
        self.sync_plan = torch.zeros(3, device=device, dtype=torch.int32)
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
        fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool, stream=stream):
            fn()
        return graph

    def _capacity(self, rows):
        return self.capacities[bisect_left(self.capacities, rows)]

    def _pack(self, mask, slot):
        flat = mask.contiguous().view(-1)
        if self.n <= 65536:
            _pack_rows[(1,)](
                flat, self.rows, self.counts[slot], self.n, triton.next_power_of_2(self.n)
            )
        else:
            order = flat.to(torch.int32).argsort(stable=True, descending=True)
            count = flat.sum()
            self.rows.copy_(torch.where(self.row_ids < count, order, self.n))
            self.counts[slot].copy_(count)

    def _seed_prior(self):
        active = self.requests < self.bs
        col = (self.pos + 1).to(torch.float32)
        p = self.priors.clamp(1e-6, 1.0 - 1e-6)
        scores = p[:, None].pow(col[None, :]).masked_fill(~active[:, None], -1.0)
        flat = scores.T.contiguous().flatten()
        values, order = flat.sort(descending=True, stable=True)
        take = (self.row_ids < self.pilot_rows_t) & (values >= 0.0)
        mask = torch.zeros_like(take).scatter_(0, order, take).view(self.depth, self.max_bs).T
        self._pack(mask, 0)
        self.ids.zero_()
        self.q[:-1].view(self.max_bs, self.depth).copy_(-active.float()[:, None])

    def _head(self, cap):
        rows = self.rows[:cap]
        logits, _ = self.model.compute_base_logits(self.hidden.index_select(0, rows))
        ids, q = greedy_tokens_and_confidence(logits)
        self.ids.index_copy_(0, rows, ids)
        self.q.index_copy_(0, rows, q)

    def _pack_repairs_fixed(self):
        observed = self.q[:-1].view(self.max_bs, self.depth)
        legal = (self.requests < self.bs)[:, None].expand(self.max_bs, self.depth)
        order, _, positive, _ = active_frontier_swap_stats(observed, self.k, legal)
        row_major = (
            order.remainder(self.max_bs) * self.depth
            + order.div(self.max_bs, rounding_mode="floor")
        )
        self.rows.copy_(torch.where(positive, row_major, self.n))

    def broadcast_budget_plan(self, pilot: int, repair: int, k_ref: int):
        """Synchronize a newly calibrated (pilot, repair, k_ref) across TP ranks."""
        if self.tp_size <= 1:
            return int(pilot), int(repair), int(k_ref)
        from sglang.srt.distributed import get_tp_group

        self.sync_plan[0].fill_(int(pilot))
        self.sync_plan[1].fill_(int(repair))
        self.sync_plan[2].fill_(int(k_ref))
        get_tp_group().broadcast(self.sync_plan, src=0)
        vals = self.sync_plan.cpu().tolist()
        return int(vals[0]), int(vals[1]), int(vals[2])

    def project_budget(self, hidden, pilot_cap: int, repair_cap: int, k_ref: int, priors):
        """Zero-sync CUDA-graph replay for Joint Budget Allocator (Dense / 1-Stage / 2-Stage)."""
        bs, depth, width = hidden.shape
        n = bs * depth
        self.hidden[:n].view(bs, depth, width).copy_(hidden)
        counts = empty_counts()
        dense_cap = self._capacity(n)
        counts.update(steps=1, available_rows=n, dense_reference_rows=dense_cap)
        if pilot_cap <= 0:
            self.rows[:n].copy_(self.row_ids[:n])
            self.rows[n:dense_cap].fill_(self.n)
            self.heads[dense_cap].replay()
            counts.update(evaluated_rows=n, projected_rows=dense_cap)
        else:
            self.bs.fill_(bs)
            self.pilot_rows_t.fill_(min(int(pilot_cap), n))
            self.priors[:bs].copy_(priors)
            self.seed_prior.replay()
            self.heads[pilot_cap].replay()
            projected = int(pilot_cap)
            rep_rows = 0
            if repair_cap > 0:
                self.k.fill_(max(1, min(int(k_ref), n)))
                self.repair_fixed.replay()
                self.heads[repair_cap].replay()
                projected += int(repair_cap)
                rep_rows = int(repair_cap)
            counts.update(
                active_steps=1,
                evaluated_rows=min(n, projected),
                projected_rows=projected,
                repair_rows=rep_rows,
            )
        return (
            self.ids[:n].view(bs, depth).clone(),
            self.q[:n].view(bs, depth).clone(),
            counts,
        )


class NativeSerialCostAdapter:
    """Expose native DFlashDcutPlanner SPS table + profiled head_ms to JointBudgetAllocator."""

    def __init__(self, dcut_planner, head_ms, model_runner, depth: int):
        self.dcut_planner = dcut_planner
        self.draft_head_ms = {
            int(k): float(v) for k, v in (head_ms or {}).items() if float(v) > 0.0
        }
        self.model_runner = model_runner
        self.depth = int(depth)
        self._keys = sorted(self.draft_head_ms)

    def predict_head_ms(self, batch_size, context, length, rows, dense_rows):
        if rows <= 0 or not self._keys:
            return 0.0
        idx = bisect_left(self._keys, int(rows))
        return self.draft_head_ms[self._keys[idx] if idx < len(self._keys) else self._keys[-1]]

    def predict_draft_plan(self, batch_size, context, length, plan, *, include_aux=False):
        del include_aux
        dense_rows = max(1, int(batch_size) * self.depth)
        pilot, repair = int(plan[0]), int(plan[1])
        if pilot <= 0 and repair <= 0:
            return self.predict_head_ms(batch_size, context, length, dense_rows, dense_rows)
        return self.predict_head_ms(batch_size, context, length, pilot, dense_rows) + (
            self.predict_head_ms(batch_size, context, length, repair, dense_rows)
            if repair > 0
            else 0.0
        )

    def verify_grid_costs(self, batch_size, context, legal_budget, *, paired=False):
        del paired
        bs = int(batch_size)
        legal = max(0, int(legal_budget))
        if bs <= 0 or legal <= 0:
            return []
        from .dflash_dcut import ragged_capture_num_tokens

        grid = ragged_capture_num_tokens(model_runner=self.model_runner)
        sps_table = self.dcut_planner._cost_table_for_graph(bs, grid, bs)
        dense_rows = max(1, bs * self.depth)
        dense_head = self.predict_head_ms(bs, context, 1.0, dense_rows, dense_rows)
        if grid:
            first = bisect_left(grid, bs)
            last = bisect_left(grid, bs + legal)
            end = min(len(grid) - 1, last)
            cand_totals = [int(t) for t in grid[first:end + 1]]
        else:
            cand_totals = [bs * l for l in range(2, self.depth + 2)]
        result = []
        seen_k = set()
        for total in cand_totals:
            k = min(legal, max(0, total - bs))
            if k < 0 or k in seen_k:
                continue
            seen_k.add(k)
            if hasattr(sps_table, "lookup"):
                sps = float(sps_table.lookup(bs + k))
                if sps <= 0.0:
                    continue
                dense_step_ms = 1000.0 / sps
            else:
                sec = float(sps_table.step_time(num_reqs=bs, budget=k))
                if sec <= 0.0:
                    continue
                dense_step_ms = 1000.0 * sec
            v_eff = max(0.001, dense_step_ms - dense_head)
            result.append((k, v_eff, 0.0))
        return result
