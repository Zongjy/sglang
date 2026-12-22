"""Training-free vocabulary pruning primitives: Beta-Geometric Stage-1 + monotone frontier Stage-2."""

import torch

DRAFT_CUT_ROW_QUANTUM = 32


def empty_counts():
    return dict(
        steps=0,
        active_steps=0,
        available_rows=0,
        evaluated_rows=0,
        projected_rows=0,
        dense_reference_rows=0,
        repair_rows=0,
    )


def prior_survival_mask(priors, pilot, legal):
    """Select up to `pilot` legal positions ranked by Beta-Geometric survival p_i^d.

    Strictly decreasing in depth d for 0 < p_i < 1; depth-major tie-breaking
    guarantees prefix-closed masks with zero GPU-to-host synchronization.
    """
    batch, depth = legal.shape
    count = batch * depth
    k = max(0, min(int(pilot), count))
    if k == 0 or count == 0:
        return torch.zeros_like(legal)
    p = priors.to(device=legal.device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
    col = torch.arange(1, depth + 1, device=legal.device, dtype=torch.float32)
    scores = p[:, None].pow(col[None, :]).masked_fill(~legal, -1.0)
    flat = scores.T.contiguous().flatten()
    values, order = flat.sort(descending=True, stable=True)
    rank = torch.arange(count, device=legal.device)
    take = (rank < k) & (values >= 0.0)
    mask = torch.zeros_like(take).scatter_(0, order, take)
    return mask.view(depth, batch).T.contiguous()


def impute_tail_confidence(observed, known):
    """Fill unprojected suffix positions with each request's boundary confidence."""
    batch, depth = observed.shape
    last = (known.sum(dim=1) - 1).clamp_min(0)
    boundary = observed.gather(1, last[:, None]).clamp_min(0.0)
    boundary = torch.where(known.any(dim=1)[:, None], boundary, torch.ones_like(boundary))
    return torch.where(known, observed.clamp_min(0.0), boundary.expand(batch, depth))


def active_frontier_swap_stats(observed, budget, legal):
    """Rank certifiably alive unprojected suffixes against Stage-1 top-K entries."""
    batch, depth = observed.shape
    n = batch * depth
    device = observed.device
    known = (observed >= 0) & legal
    measured = observed.masked_fill(~known, 1.0).cumprod(dim=1)
    ranked_known = measured.masked_fill(~known, -torch.inf).flatten().sort(descending=True).values

    rank = torch.arange(n, device=device)
    if isinstance(budget, int):
        k_val = max(0, min(budget, n))
        threshold = (
            ranked_known[max(0, k_val - 1)]
            if k_val > 0
            else torch.full((), torch.inf, dtype=measured.dtype, device=device)
        )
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

    boundary_survival = measured.masked_fill(~known, torch.inf).amin(dim=1)
    boundary_survival = torch.where(
        known.any(dim=1), boundary_survival, torch.ones_like(boundary_survival)
    )
    alive = boundary_survival >= threshold

    estimated = impute_tail_confidence(observed, known).cumprod(dim=1)
    priority = estimated.masked_fill(known | ~legal | ~alive[:, None], -torch.inf)
    values, order = priority.T.contiguous().flatten().sort(descending=True, stable=True)

    weakest = ranked_known.gather(0, weak_idx)
    diff = values - weakest
    positive = in_k & (values >= 0) & (diff > 0)
    swap_gains = torch.where(positive, diff, torch.zeros_like(diff))
    return order, swap_gains, positive, base_gain


def project_bounded_draft_cut(hidden, project, limits, priors, budget, pilot, repair=0):
    """Run zero-sync Stage-1 Beta-Geometric pilot and fixed-capacity Stage-2 frontier repair."""
    import torch.nn.functional as F

    batch, depth, width = hidden.shape
    count = batch * depth
    flat = F.pad(hidden.reshape(count, width), (0, 0, 0, 1))
    ids = torch.zeros(count + 1, device=hidden.device, dtype=torch.int64)
    confidence = torch.full((count + 1,), -1.0, device=hidden.device, dtype=torch.float32)
    observed = confidence[:count].view(batch, depth)
    legal = torch.arange(depth, device=hidden.device)[None, :] < limits[:, None]

    def evaluate(mask, capacity):
        valid, rows = mask.flatten().int().topk(capacity, sorted=False)
        rows = torch.where(valid.bool(), rows, count)
        tokens, scores = project(flat.index_select(0, rows))
        ids.index_copy_(0, rows, tokens)
        confidence.index_copy_(0, rows, scores)

    seed = prior_survival_mask(priors, pilot, legal)
    evaluate(seed, pilot)
    if repair > 0:
        order, _, positive, _ = active_frontier_swap_stats(observed, budget, legal)
        rank = torch.arange(count, device=hidden.device)
        take = positive & (rank < repair)
        extra = torch.zeros_like(take).scatter_(0, order, take).view(depth, batch).T
        evaluate(extra, repair)
    lengths = (observed >= 0).sum(dim=1)
    repairs = lengths - seed.sum(dim=1)
    return ids[:count].view(batch, depth), observed.clamp_min(0), lengths, repairs
