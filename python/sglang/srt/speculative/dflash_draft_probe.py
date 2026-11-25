"""Training-free vocabulary row selection for greedy prefix-product verification."""

import torch


def probe_plan(spec, width):
    """K/B counts candidates, excluding anchors. P/B=0 selects dense output."""
    try:
        budget, pilot = map(int, spec.split(":"))
    except (TypeError, AttributeError, ValueError):
        raise ValueError("draft-cut-plan must be K_per_request:P_per_request") from None
    if not (1 <= budget <= width and (pilot == 0 or budget <= pilot <= width)):
        raise ValueError(f"expected 1 <= K <= {width}, and P=0 or K <= P <= {width}")
    return budget, pilot


def empty_counts():
    return dict(steps=0, active_steps=0, available_rows=0, evaluated_rows=0,
                projected_rows=0, dense_reference_rows=0, repair_rows=0)


def project_prefixes(hidden, project, budget, pilot, history, *, limits=None,
                     native_fp32=False):
    """Project native fixed-budget candidates and every potential top-K row."""
    batch, depth, width = hidden.shape
    n = batch * depth
    stats = empty_counts()
    stats.update(steps=1, available_rows=n, dense_reference_rows=n)
    if not 0 <= budget <= n or not 0 <= pilot <= depth:
        raise ValueError("invalid draft probe budget")
    flat = hidden.reshape(n, width)
    if not (0 < pilot < depth and n > 128 and budget <= batch * pilot):
        ids, confidence = project(flat)
        stats.update(evaluated_rows=n, projected_rows=n)
        return ids.reshape(batch, depth), confidence.reshape(batch, depth), stats

    device = flat.device
    pos = torch.arange(depth, device=device)[None, :]
    legal = pos < (torch.as_tensor(limits, device=device)[:, None] if limits is not None else depth)
    legal = legal.expand(batch, depth)
    priority = pos - torch.as_tensor(history, device=device)[:, None]
    priority = priority.masked_fill(pos == 0, -2 * depth)
    order = priority.T.flatten().argsort(stable=True)[:batch * pilot]
    seed = order.remainder(batch) * depth + order.div(batch, rounding_mode="floor")
    ids = torch.zeros(n, dtype=torch.long, device=device)
    q = torch.full((n,), -1., dtype=torch.float32, device=device)

    def evaluate(rows):
        if rows.numel():
            ids[rows], q[rows] = project(flat[rows])

    evaluate(seed)
    observed = q.view(batch, depth)
    known = observed >= 0
    precision = torch.float32 if native_fp32 else torch.float64
    upper = observed.masked_fill(~known, 1.).to(precision).cumprod(1)
    if budget:
        lower = upper.masked_fill(~(known & legal), -1.)
        threshold = lower.flatten().topk(budget).values[-1]
        finfo = torch.finfo(precision)
        threshold = threshold * (1 - 4 * depth * finfo.eps) - finfo.tiny
        repair = ((~known) & legal & (upper >= threshold)).flatten().nonzero().flatten()
        evaluate(repair)
    else:
        repair = seed[:0]
    projected = seed.numel() + repair.numel()
    stats.update(active_steps=1, evaluated_rows=projected, projected_rows=projected,
                 repair_rows=repair.numel())
    return ids.view(batch, depth), observed.clamp_min_(0), stats


def boundary_probe_rows(previous, budget, depth):
    """Predict a feasible top-K prefix per request, then inspect its first successor.

    previous contains retained lengths in the current request order; -1 is new.
    Ranking by depth minus the prior length preserves the previous allocation
    when its sum is still K and adjusts it when K or batch membership changes.
    """
    batch = previous.numel()
    pos = torch.arange(depth, device=previous.device)
    prior = torch.where(previous >= 0, previous, budget // batch)
    priority = pos[None, :] - prior[:, None]
    order = priority.T.contiguous().flatten().argsort(stable=True)[:budget]
    owners = order.remainder(batch)
    length = torch.zeros_like(previous).scatter_add_(0, owners, torch.ones_like(owners))
    seed = pos[None, :] <= length[:, None]
    return seed.flatten().nonzero().flatten()


def unresolved_boundary_mask(observed, budget, batch, step_rates, budgets, *, certify):
    """Rows still capable of changing today's allocation or tomorrow's budget.

    Graph buffers may include inactive rows. Their probabilities and the rates
    for budgets beyond the active batch must be zero.
    """
    eps = 4 * (observed.shape[1] + 1) * torch.finfo(torch.float32).eps

    def objectives(ordered):
        gain = torch.nn.functional.pad(ordered.double().cumsum(0), (1, 0)) + batch
        return gain * step_rates

    unknown = observed < 0
    upper = observed.masked_fill(unknown, 1.).cumprod(1)
    ordered_upper = upper.flatten().sort(descending=True).values
    optimistic = objectives(ordered_upper)
    if certify:
        # Complete every budget that could beat a known attainable score.
        ordered = upper.masked_fill(unknown, 0.).flatten().sort(descending=True).values
        benchmark = objectives(ordered).amax()
    else:
        # Start with the most optimistic winner. If all its top rows are
        # known, it attains the upper bound and needs no further evaluation.
        ordered = ordered_upper
        benchmark = optimistic.amax()
    possible = optimistic >= benchmark * (1 - eps)
    horizon = torch.where(possible, budgets, 0).amax().clamp_min(budget)
    threshold = ordered.gather(0, (horizon - 1).clamp_min(0).view(1))
    threshold = threshold * (1 - eps) - torch.finfo(torch.float32).tiny
    return (unknown & (horizon > 0) & (upper >= threshold))


def project_dcut_boundaries(hidden, project, budget, history, step_rates):
    """Certify this step's retained tokens and the dense D-Cut budget for the next.

    The native planner stages this step's probabilities to price the next K.
    Simply zeroing unseen tails can change that decision. Bound the objective
    for every budget and certify the top-H prefix, where H also covers every
    budget that could still win. Ties trigger conservative extra work.
    """
    batch, depth, width = hidden.shape
    n = batch * depth
    if history.shape != (batch,) or not 0 <= budget <= n:
        raise ValueError("invalid boundary probe budget or request history")
    if step_rates.shape != (n + 1,):
        raise ValueError("expected native step rates for every candidate budget")
    flat = hidden.reshape(n, width)
    if budget == n:
        return project_prefixes(hidden, project, budget, 0, history)

    seed = boundary_probe_rows(history, budget, depth)
    if seed.numel() == n:
        return project_prefixes(hidden, project, budget, 0, history)

    ids = torch.zeros(n, dtype=torch.long, device=hidden.device)
    q = torch.full((n,), -1., dtype=torch.float32, device=hidden.device)
    def evaluate(rows):
        tokens, probs = project(flat.index_select(0, rows))
        ids.index_copy_(0, rows, tokens)
        q.index_copy_(0, rows, probs)

    evaluate(seed)
    observed = q.view(batch, depth)
    budgets = torch.arange(n + 1, device=hidden.device)
    def unresolved(*, certify):
        mask = unresolved_boundary_mask(observed, budget, batch, step_rates, budgets, certify=certify)
        return mask.flatten().nonzero().flatten()

    # Fill uncertain rows in the optimistic winner before asking for a
    # certificate. A lower cutoff based on the pilot alone can be zero.
    repair = unresolved(certify=False)
    repaired = repair.numel()
    if repaired:
        evaluate(repair)
        if seed.numel() + repaired < n:
            final = unresolved(certify=True)
            if final.numel():
                evaluate(final)
                repaired += final.numel()
    evaluated = seed.numel() + repaired
    stats = empty_counts()
    stats.update(steps=1, active_steps=1, available_rows=n, dense_reference_rows=n,
                 projected_rows=evaluated, evaluated_rows=evaluated, repair_rows=repaired)
    return ids.view(batch, depth), observed.clamp_min_(0), stats
