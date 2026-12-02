"""Training-free two-stage vocabulary pruning via certified monotone bounds.

Stage 1 (Pilot) probes each request's predicted prefix plus one boundary token
(budget + B rows), establishing a certified lower bound tau_K on the K-th
largest prefix survival probability. Because prefix survival S_{i,d} is
monotonically nonincreasing in d, any request whose observed boundary survival
S_{i,m_i} < tau_K is certifiably pruned.

Stage 2 (Active-Frontier Repair) ranks only the remaining alive suffixes
(S_{i,m_i} >= tau_K) and compares the j-th candidate against the j-th weakest
Stage-1 top-K entry S_{(K-j+1)} to compute the exact marginal swap gain
Delta_G(R) = sum_{j=1}^R (S_hat_{(j)} - S_{(K-j+1)})_+. The repair budget R* is
chosen by maximizing (G_1 + Delta_G(R)) / T(R) under the same throughput
objective as Verify Cut, eliminating hardcoded repair caps.
"""

import torch


def empty_counts():
    return dict(steps=0, active_steps=0, available_rows=0, evaluated_rows=0,
                projected_rows=0, dense_reference_rows=0, repair_rows=0)


def boundary_probe_mask(previous, budget, legal):
    """Predict a feasible top-K prefix per request, then inspect its first successor.

    previous contains retained lengths in the current request order; -1 is new.
    Ranking by depth minus the prior length preserves the previous allocation
    when its sum is still K and adjusts it when K or batch membership changes.
    """
    batch, depth = legal.shape
    pos = torch.arange(depth, device=previous.device)
    prior = torch.where(previous >= 0, previous, budget // max(1, batch))
    priority = (pos[None, :] - prior[:, None]).masked_fill(~legal, 2 * depth)
    order = priority.T.contiguous().flatten().argsort(stable=True)[:budget]
    owners = order.remainder(batch)
    length = torch.zeros_like(previous).scatter_add_(0, owners, torch.ones_like(owners))
    return legal & (pos[None, :] <= length[:, None])


def boundary_probe_rows(previous, budget, depth):
    legal = torch.ones((previous.numel(), depth), device=previous.device, dtype=torch.bool)
    return boundary_probe_mask(previous, budget, legal).flatten().nonzero().flatten()


def impute_tail_confidence(observed, known):
    """Shrink each request's observed mean with one pooled observation."""
    counts = known.sum(dim=1, keepdim=True)
    totals = observed.masked_fill(~known, 0).sum(dim=1, keepdim=True)
    pooled = totals.sum() / counts.sum().clamp_min(1)
    return torch.where(known, observed, (totals + pooled) / (counts + 1))


def active_frontier_swap_stats(observed, budget, legal):
    """Compute certified monotone frontier order and exact top-K swap gains.

    Returns:
        order: depth-major flattened indices sorted descending by frontier score
        swap_gains: nonnegative marginal top-K swap gain at each rank j
        positive: contiguous prefix boolean mask where swap_gains > 0
        base_gain: Stage-1 expected accepted tokens (B_active + sum top-K known)
    """
    batch, depth = observed.shape
    n = batch * depth
    device = observed.device
    known = (observed >= 0) & legal
    measured = observed.masked_fill(~known, 1.0).cumprod(dim=1)
    ranked_known = measured.masked_fill(~known, -torch.inf).flatten().sort(descending=True).values

    rank = torch.arange(n, device=device)
    if isinstance(budget, int):
        k_val = max(0, min(budget, n))
        threshold = ranked_known[max(0, k_val - 1)] if k_val > 0 else torch.full((), torch.inf, dtype=measured.dtype, device=device)
        base_gain = legal.any(dim=1).float().sum() + (
            ranked_known[:k_val].clamp_min(0.0).sum() if k_val > 0 else 0.0
        )
        weak_idx = (k_val - 1 - rank).clamp(0, n - 1)
        in_k = rank < k_val
    else:
        k_t = budget.clamp(0, n)
        threshold = torch.where(
            k_t > 0,
            ranked_known.gather(0, (k_t - 1).clamp_min(0).reshape(1)).squeeze(0),
            torch.full((), torch.inf, dtype=measured.dtype, device=device),
        )
        base_gain = legal.any(dim=1).float().sum() + (
            ranked_known.clamp_min(0.0) * (rank < k_t).float()
        ).sum()
        weak_idx = (k_t - 1 - rank).clamp(0, n - 1)
        in_k = rank < k_t

    # Certified monotone upper bound: S_{i, d} <= S_{i, m_i} for all d > m_i.
    # For prefix-closed known positions, the last known survival is the minimum.
    boundary_survival = measured.masked_fill(~known, torch.inf).amin(dim=1)
    boundary_survival = torch.where(known.any(dim=1), boundary_survival, torch.ones_like(boundary_survival))
    alive = boundary_survival >= threshold

    estimated = impute_tail_confidence(observed, known).cumprod(dim=1)
    priority = estimated.masked_fill(known | ~legal | ~alive[:, None], -torch.inf)
    # Depth-major order ensures ties stay prefix-closed.
    values, order = priority.T.contiguous().flatten().sort(descending=True, stable=True)

    weakest = ranked_known.gather(0, weak_idx)
    diff = values - weakest
    positive = in_k & (values >= 0) & (diff > 0)
    swap_gains = torch.where(positive, diff, torch.zeros_like(diff))
    return order, swap_gains, positive, base_gain


def select_repair_budget(base_gain, swap_gains_cum, repair_count, candidate_buckets, step_time_fn):
    """Select R* in {0} U candidate_buckets maximizing (base_gain + Delta_G(R)) / T(R)."""
    if repair_count <= 0:
        return 0
    base_time = step_time_fn(0)
    best_r = 0
    best_score = base_gain / base_time if base_time > 0 else -float("inf")
    for cap in candidate_buckets:
        if cap <= 0:
            continue
        effective = min(cap, repair_count)
        delta_g = float(swap_gains_cum[effective - 1])
        time_ms = step_time_fn(cap)
        if time_ms > 0:
            score = (base_gain + delta_g) / time_ms
            if score > best_score:
                best_score = score
                best_r = cap
        if cap >= repair_count:
            break
    return best_r


def active_frontier_repair_mask(observed, budget, limit, legal):
    """Select up to limit unknown active-frontier rows with strictly positive top-K swap gain."""
    batch, depth = observed.shape
    order, _, positive, _ = active_frontier_swap_stats(observed, budget, legal)
    rank = torch.arange(order.numel(), device=observed.device)
    take = positive & (rank < limit)
    return torch.zeros_like(take).scatter_(0, order, take).view(depth, batch).T


def project_bounded_boundaries(
    hidden, project, budget, history, *, head_cost_fn=None, step_time_ms=None, capacities=None,
):
    """Project a Stage-1 pilot prefix and cost-aware active-frontier Stage-2 repairs.

    Dense projection bootstraps a missing budget. Negative confidence marks
    unprojected rows so a measured zero can still participate in verification.
    """
    batch, depth, width = hidden.shape
    n = batch * depth
    if history.shape != (batch,) or (budget is not None and not 0 <= budget <= n):
        raise ValueError("invalid boundary probe budget or request history")
    flat = hidden.reshape(n, width)
    counts = empty_counts()
    counts.update(steps=1, available_rows=n, dense_reference_rows=n)
    seed = None if budget in (None, n) else boundary_probe_rows(history, budget, depth)
    if seed is None or seed.numel() == n:
        ids, confidence = project(flat)
        counts.update(evaluated_rows=n, projected_rows=n)
        return ids.view(batch, depth), confidence.view(batch, depth), counts

    ids = torch.zeros(n, dtype=torch.long, device=hidden.device)
    q = torch.full((n,), -1.0, dtype=torch.float32, device=hidden.device)

    def evaluate(rows):
        tokens, probabilities = project(flat.index_select(0, rows))
        ids.index_copy_(0, rows, tokens)
        q.index_copy_(0, rows, probabilities)

    evaluate(seed)
    observed = q.view(batch, depth)
    legal = torch.ones((batch, depth), device=hidden.device, dtype=torch.bool)
    order, swap_gains, positive, base_gain = active_frontier_swap_stats(observed, budget, legal)
    repair_demand = int(positive.sum().item())
    max_repair = n - seed.numel()
    if repair_demand > 0 and max_repair > 0:
        if head_cost_fn is not None and step_time_ms is not None and step_time_ms > 0:
            cum_gains = swap_gains.cumsum(0).cpu().tolist()
            buckets = (
                [c for c in sorted(capacities) if 0 < c <= max_repair]
                if capacities
                else list(range(1, min(repair_demand, max_repair) + 1))
            )
            limit = select_repair_budget(
                float(base_gain.item()),
                cum_gains,
                min(repair_demand, max_repair),
                buckets,
                lambda r: step_time_ms + (head_cost_fn(r) if r > 0 else 0.0),
            )
        else:
            limit = min(repair_demand, max_repair)
    else:
        limit = 0

    repair_count = 0
    if limit > 0:
        take = positive & (torch.arange(n, device=hidden.device) < limit)
        mask = torch.zeros_like(take).scatter_(0, order, take).view(depth, batch).T
        repair = mask.flatten().nonzero().flatten()
        if repair.numel():
            evaluate(repair)
            repair_count = repair.numel()
    evaluated = seed.numel() + repair_count
    counts.update(
        active_steps=1, evaluated_rows=evaluated, projected_rows=evaluated,
        repair_rows=repair_count,
    )
    return ids.view(batch, depth), observed, counts
