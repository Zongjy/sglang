"""Shared chain-ranking and throughput-optimal verify budget selection core."""

from __future__ import annotations

import math
from bisect import bisect_right


def interpolate(points, x):
    """Linear interpolation; nonnegative slope extrapolation outside probes."""
    points = sorted(points)
    if len(points) == 1:
        return points[0][1]
    hi = min(max(bisect_right([p[0] for p in points], x), 1), len(points) - 1)
    (x0, y0), (x1, y1) = points[hi - 1 : hi + 1]
    slope = (y1 - y0) / (x1 - x0)
    if x < points[0][0] or x > points[-1][0]:
        slope = max(0, slope)
    return max(0.001, y0 + slope * (x - x0))


def axis_interpolate(keys, x, value):
    """Evaluate only adjacent knots, preserving interpolate's clamp order."""
    if len(keys) == 1:
        return value(keys[0])
    hi = min(max(bisect_right(keys, x), 1), len(keys) - 1)
    x0, x1 = keys[hi - 1 : hi + 1]
    y0, y1 = value(x0), value(x1)
    slope = (y1 - y0) / (x1 - x0)
    if x < keys[0] or x > keys[-1]:
        slope = max(0, slope)
    return max(0.001, y0 + slope * (x - x0))


def rank_chain(confidence, limits, survival=None):
    """Rank prefix-closed (request, depth) candidates by descending survival probability."""
    if survival is None and hasattr(confidence, "ndim") and confidence.ndim == 2:
        import numpy as np

        arr = np.asarray(confidence, dtype=np.float64)
        bs, width = arr.shape
        if not np.isfinite(arr).all() or (arr < 0.0).any() or (arr > 1.0).any():
            raise ValueError("invalid draft confidence")
        cum = np.cumprod(arr, axis=1)
        depths = np.arange(1, width + 1, dtype=np.int64)[None, :]
        lim = np.asarray(limits, dtype=np.int64)[:, None]
        mask = depths < lim
        req_idx, col_idx = np.nonzero(mask)
        if req_idx.size == 0:
            return []
        depth_vals = col_idx + 1
        neg_cum = -cum[req_idx, col_idx]
        order = np.lexsort((req_idx, depth_vals, neg_cum))
        return list(zip(neg_cum[order].tolist(), depth_vals[order].tolist(), req_idx[order].tolist()))
    width = len(confidence[0])
    ranked = []
    for i, row in enumerate(confidence):
        if len(row) != width:
            raise ValueError("inconsistent confidence shape")
        cumulative = 1.0
        if survival is not None and len(survival[i]) != width:
            raise ValueError("invalid survival shape")
        for depth, probability in enumerate(row, 1):
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("invalid draft confidence")
            if survival is None:
                cumulative *= probability
            else:
                value = survival[i][depth - 1]
                if not math.isfinite(value) or not 0 <= value <= cumulative:
                    raise ValueError("survival must be nonincreasing probabilities")
                cumulative = value
            if depth < limits[i]:
                ranked.append((-cumulative, depth, i))
    ranked.sort()  # Depth makes ties prefix-closed.
    return ranked


def ranked_gains(ranked, batch_size):
    """Cumulative expected accepted tokens G(k) = B + sum_{j<=k} S_(j)."""
    gains = [float(batch_size)]
    for negative, _, _ in ranked:
        gains.append(gains[-1] - negative)
    return gains


def earliest_tie(gains, batch_size, lo, hi, denominator):
    """Return earliest budget in [lo, hi] achieving the same score as hi."""
    score = gains[hi] / batch_size / denominator
    while lo < hi:
        mid = (lo + hi) // 2
        if gains[mid] / batch_size / denominator < score:
            lo = mid + 1
        else:
            hi = mid
    return lo


def best_period_budget(gains, batch_size, verify_periods):
    """Select the budget index and bucket maximizing expected MAT / period."""
    best_score = -math.inf
    lo = 0
    for bucket, (hi, period) in enumerate(verify_periods):
        score = gains[hi] / batch_size / period
        if score > best_score:
            best_score = score
            winner = lo, hi, period, bucket
        lo = hi + 1
    lo, hi, period, bucket = winner
    return earliest_tie(gains, batch_size, lo, hi, period), bucket


def chain_keep(ranked, batch_size, budget):
    """Convert top-budget ranked draft entries into per-request verify lengths (>= 1)."""
    keep = [1] * batch_size
    for _, _, request in ranked[:budget]:
        keep[request] += 1
    return keep


# Private-name aliases preserved for psd_tbo.dcut compatibility
_axis = axis_interpolate
_rank_chain = rank_chain
_ranked_gains = ranked_gains
_earliest_tie = earliest_tie
_best_period_budget = best_period_budget
_chain_keep = chain_keep
