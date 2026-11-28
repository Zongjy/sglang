"""Training-free vocabulary row selection for greedy prefix-product verification."""

import torch


BOUNDED_REPAIR_BATCH_MULTIPLIER = 2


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
    prior = torch.where(previous >= 0, previous, budget // batch)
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


def bounded_boundary_mask(observed, budget, limit, legal):
    """Pick at most limit unknown rows that can improve the estimated top K."""
    known = (observed >= 0) & legal
    measured = observed.masked_fill(~known, 1).cumprod(dim=1)
    ranked = measured.masked_fill(~known, -torch.inf).flatten().sort(descending=True).values
    if isinstance(budget, int):
        threshold = ranked[max(0, budget - 1)]
    else:
        threshold = ranked.gather(0, (budget - 1).clamp_min(0).reshape(1))
    estimated = impute_tail_confidence(observed, known).cumprod(dim=1)
    priority = estimated.masked_fill(known | ~legal, -torch.inf)
    # Depth-major ties keep selected successors contiguous with the prefix.
    values, order = priority.T.contiguous().flatten().sort(descending=True, stable=True)
    rank = torch.arange(order.numel(), device=observed.device)
    take = (rank < limit) & (values >= 0) & (values >= threshold) & (budget > 0)
    return torch.zeros_like(take).scatter_(0, order, take).view(priority.T.shape).T


def project_bounded_boundaries(hidden, project, budget, history):
    """Project a native draft prefix and one bounded set of repairs.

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
    mask = bounded_boundary_mask(
        observed,
        budget,
        BOUNDED_REPAIR_BATCH_MULTIPLIER * batch,
        torch.ones((batch, 1), device=hidden.device, dtype=torch.bool),
    )
    repair = mask.flatten().nonzero().flatten()
    if repair.numel():
        evaluate(repair)
    evaluated = seed.numel() + repair.numel()
    counts.update(
        active_steps=1, evaluated_rows=evaluated, projected_rows=evaluated,
        repair_rows=repair.numel(),
    )
    return ids.view(batch, depth), observed, counts
