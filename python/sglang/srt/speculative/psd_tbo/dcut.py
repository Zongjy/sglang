"""Measured cross-host costs and confidence-based PSD budget selection (CPU)."""

import math
import statistics
import time
from bisect import bisect_left, bisect_right

PROFILE_FORMAT = "psd_tbo_dcut_cost"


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


def _axis(keys, x, value):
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


def _rank_chain(confidence, limits, survival):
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


def _ranked_gains(ranked, batch_size):
    gains = [float(batch_size)]
    for negative, _, _ in ranked:
        gains.append(gains[-1] - negative)
    return gains


def _earliest_tie(gains, batch_size, lo, hi, denominator):
    # Compare final scores to preserve exact rounding and zero-tail tie behavior.
    score = gains[hi] / batch_size / denominator
    while lo < hi:
        mid = (lo + hi) // 2
        if gains[mid] / batch_size / denominator < score:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _best_period_budget(gains, batch_size, verify_periods):
    best_score = -math.inf
    lo = 0
    for bucket, (hi, period) in enumerate(verify_periods):
        score = gains[hi] / batch_size / period
        if score > best_score:
            best_score = score
            winner = lo, hi, period, bucket
        lo = hi + 1
    lo, hi, period, bucket = winner
    return _earliest_tie(gains, batch_size, lo, hi, period), bucket


def _chain_keep(ranked, batch_size, budget):
    keep = [1] * batch_size
    for _, _, request in ranked[:budget]:
        keep[request] += 1
    return keep


class CostModel:
    def __init__(self, profile):
        if profile.get("format") != PROFILE_FORMAT:
            raise ValueError(
                "auto requires a PSD stage-cost profile"
            )
        self.profile = profile
        self.scales = {}
        self.head_fractions = {}
        self.aux_post_ms = 0.0
        self.draft_head_ms = {}
        grid = profile.get("verify_graph_tokens", [])
        if grid != sorted(set(grid)) or any(type(n) is not int or n <= 0 for n in grid):
            raise ValueError("invalid verify graph grid")
        kinds = ["verify", "draft", "overlap_draft"]
        if "serial_verify" in profile:
            kinds.append("serial_verify")
        for kind in kinds:
            if not profile.get(kind):
                raise ValueError(f"empty {kind} cost profile")
            keys = set()
            for row in profile[kind]:
                key = (row["batch_size"], row["context"], row["length"])
                if key in keys or any(
                    not math.isfinite(x) or x <= 0 for x in (*key, row["milliseconds"])
                ):
                    raise ValueError("invalid or duplicate cost profile sample")
                keys.add(key)

        self._tables, self._knots, self._buckets, self._bounds = {}, {}, {}, {}
        for kind in kinds:
            table = {}
            for r in profile[kind]:
                table.setdefault(r["batch_size"], {}).setdefault(r["context"], {})[
                    r["length"]
                ] = r["milliseconds"]
            self._tables[kind] = table
            self._knots[kind] = (
                sorted(table),
                {b: sorted(cs) for b, cs in table.items()},
                {(b, c): sorted(ls) for b, cs in table.items() for c, ls in cs.items()},
            )
            # Keep the original set iteration order, including nearest-knot ties.
            self._buckets[kind] = (
                tuple({r["batch_size"] for r in profile[kind]}),
                tuple({r["context"] for r in profile[kind]}),
            )
            self._bounds[kind] = [
                (min(r[f] for r in profile[kind]), max(r[f] for r in profile[kind]))
                for f in ("batch_size", "context", "length")
            ]

        if "serial_verify" not in profile:
            # Seed unmeasured serial costs from the same verify graph grid.
            # Timing feedback remains separate for the two execution modes.
            for lookup in (self._tables, self._knots, self._buckets, self._bounds):
                lookup["serial_verify"] = lookup["verify"]

    def max_profiled_batch(self, kind):
        return self._knots[kind][0][-1]

    @staticmethod
    def executed_positions_for_grid(positions, grid):
        if not grid:
            return positions
        index = bisect_left(grid, positions)
        if index == len(grid):
            raise ValueError("verify budget exceeds captured graph capacity")
        return grid[index]

    def executed_positions(self, positions):
        return self.executed_positions_for_grid(
            positions, self.profile.get("verify_graph_tokens", [])
        )

    def raw(self, kind, batch_size, context, length):
        table = self._tables[kind]
        batches, contexts, lengths = self._knots[kind]
        return _axis(
            batches,
            batch_size,
            lambda b: _axis(
                contexts[b],
                context,
                lambda c: _axis(lengths[b, c], length, table[b][c].__getitem__),
            ),
        )

    def bucket(self, kind, batch_size, context):
        batches, contexts = self._buckets[kind]
        return (
            kind,
            min(batches, key=lambda b: abs(b - batch_size)),
            min(contexts, key=lambda c: abs(c - context)),
        )

    def predict(self, kind, batch_size, context, length):
        return self.raw(kind, batch_size, context, length) * self.scales.get(
            self.bucket(kind, batch_size, context), 1.0
        )

    def observe(self, kind, batch_size, context, length, milliseconds):
        if not math.isfinite(milliseconds) or milliseconds <= 0:
            raise ValueError("invalid measured stage time")
        key = self.bucket(kind, batch_size, context)
        observed = milliseconds / self.raw(kind, batch_size, context, length)
        previous = self.scales.get(key, 1.0)
        # Bound individual outliers; keep following sustained context/shape drift.
        observed = min(previous * 2, max(previous / 2, observed))
        self.scales[key] = 0.9 * previous + 0.1 * observed

    def head_fraction(self, batch_size, context):
        return self.head_fractions.get(self.bucket("draft", batch_size, context), 0.5)

    def predict_draft(self, batch_size, context, length, *, row_ratio=1.0, include_aux=False):
        dense = self.predict("draft", batch_size, context, length)
        r = min(1.0, max(0.0, float(row_ratio)))
        if r < 1.0:
            h = self.head_fraction(batch_size, context)
            ms = max(0.001, dense * ((1.0 - h) + h * r))
        else:
            ms = dense
        return ms + (self.aux_post_ms if include_aux else 0.0)

    def observe_draft_cut(self, batch_size, context, length, row_ratio, milliseconds):
        if not math.isfinite(milliseconds) or milliseconds <= 0:
            raise ValueError("invalid measured cut-draft time")
        r = float(row_ratio)
        if not (0.0 < r < 0.98):
            return
        dense = self.predict("draft", batch_size, context, length)
        if dense <= 0:
            return
        implied_h = min(0.85, max(0.0, (1.0 - milliseconds / dense) / (1.0 - r)))
        key = self.bucket("draft", batch_size, context)
        previous = self.head_fractions.get(key, 0.5)
        self.head_fractions[key] = 0.85 * previous + 0.15 * implied_h

    def observe_aux_post(self, milliseconds):
        if not math.isfinite(milliseconds) or milliseconds < 0:
            return
        if self.aux_post_ms == 0.0:
            self.aux_post_ms = float(milliseconds)
        else:
            self.aux_post_ms = 0.8 * self.aux_post_ms + 0.2 * float(milliseconds)

    def set_draft_head_ms(self, head_ms):
        self.draft_head_ms = {int(k): float(v) for k, v in head_ms.items() if float(v) > 0}

    def predict_head_ms(self, batch_size, context, length, rows, dense_rows):
        if rows <= 0:
            return 0.0
        if self.draft_head_ms:
            keys = sorted(self.draft_head_ms)
            idx = bisect_left(keys, rows)
            if idx < len(keys):
                return self.draft_head_ms[keys[idx]]
            return self.draft_head_ms[keys[-1]]
        dense = self.predict("draft", batch_size, context, length)
        h = self.head_fraction(batch_size, context)
        return max(0.001, dense * h * (rows / max(1, dense_rows)))

    def select_repair_budget(
        self,
        swap_stats,
        *,
        batch_size,
        context,
        committed,
        pilot_rows,
        dense_rows,
        peer_verify_ms=0.0,
        quantum=32,
        include_aux=True,
    ):
        """Choose R* in {0, q, 2q, ...} maximizing (G_1 + Delta_G(R)) / T(R)."""
        demand = int(swap_stats.get("repair_demand", 0))
        cum_gains = swap_stats.get("cum_gains") or []
        base_gain = float(swap_stats.get("base_gain", batch_size))
        if demand <= 0 or not cum_gains or dense_rows <= pilot_rows:
            return 0
        aux = self.aux_post_ms if include_aux else 0.0
        stage1_ms = self.predict_draft(
            batch_size, context, committed, row_ratio=pilot_rows / dense_rows
        )
        max_room = max(0, dense_rows - quantum - pilot_rows)

        def cycle_ms(repair_rows):
            d_ms = stage1_ms + (
                self.predict_head_ms(batch_size, context, committed, repair_rows, dense_rows)
                if repair_rows > 0
                else 0.0
            ) + aux
            return max(peer_verify_ms, d_ms) if peer_verify_ms > 0 else d_ms

        best_r = 0
        best_score = base_gain / max(1e-6, cycle_ms(0))
        for idx, delta_g in enumerate(cum_gains):
            cap = (idx + 1) * quantum
            if cap > max_room:
                break
            score = (base_gain + float(delta_g)) / max(1e-6, cycle_ms(cap))
            if score > best_score:
                best_score = score
                best_r = cap
            if cap >= demand:
                break
        return best_r

    def outside_profile(self, kind, batch_size, context, length):
        return any(
            value < low or value > high
            for value, (low, high) in zip(
                (batch_size, context, length), self._bounds[kind]
            )
        )

    def _graph_costs(self, bs, context, legal_budget, peer, window, objective, base_draft):
        grid = self.profile.get("verify_graph_tokens", ())
        if not grid:
            return {}
        first = bisect_left(grid, bs)
        last = bisect_left(grid, bs + legal_budget)
        if last == len(grid):
            raise ValueError("verify budget exceeds captured graph capacity")
        reference_draft = self.predict(
            "draft", bs, context, self.profile.get("overlap_committed", min(4, window))
        )
        costs = {}
        for positions in grid[first:last + 1]:
            length = positions / bs
            draft_ms = base_draft
            if objective != "period" and peer is not None:
                draft_ms = max(
                    base_draft, base_draft + self.predict("overlap_draft", bs, context, length)
                    - reference_draft,
                )
            costs[positions] = self.predict("verify", bs, context, length), draft_ms
        return costs

    def select(
        self,
        confidence,
        limits,
        context,
        peer,
        margin=1.0,
        *,
        survival=None,
        objective="tbo_period",
        overhead_ms=0.0,
        slo=None,
        slo_max_tokens=0,
        slo_reserve_ratio=0.02,
        slo_rescue_max=8,
        slo_rescue_extra=2,
        cut_policy="cut-greedy",
        peer_draft_row_ratio=1.0,
        peer_aux_ms=0.0,
    ):
        """Maximize expected MAT/max(V,D) using TBO contention costs by default.

        Each budget selects the globally highest prefix-survival probabilities.
        Limits cap verification BEFORE scoring, including final request rounds.
        SBO uses 'period': maximize MAT/(max(V,D)+overhead) without imposing
        V>=D. D is the independent RPC at the current feature count. Target
        receive waits are already hidden under V; only residual cycle overhead
        belongs outside max(V,D). 'verify' is retained only as an internal
        historical reference: maximize MAT/V subject to V>=margin*D.
        TBO's standard 'tbo_period' uses the SAME contention model but has
        no V>=D feasibility restriction.
        """
        selection_started = time.perf_counter() if slo is not None else None
        bs = len(confidence)
        if (
            objective not in ("verify", "tbo_period", "period")
            or not math.isfinite(overhead_ms)
            or overhead_ms < 0
        ):
            raise ValueError("invalid auto objective or overhead")
        if objective == "period" and peer is None:
            raise ValueError("pipeline period requires a draft geometry")
        if survival is not None and len(survival) != bs:
            raise ValueError("invalid survival rows")
        if not bs or len(limits) != bs or any(n < 1 for n in limits):
            raise ValueError("invalid request lengths for auto")
        if slo is not None and (len(slo) != bs or objective != "tbo_period"):
            raise ValueError("SLO allocation requires matching chain TBO request states")
        if slo is not None and cut_policy not in (
                "cut-adaserve", "cut-greedy", "cut-feedback", "cut-goodput"):
            raise ValueError("SLO allocation requires a SLO CUT policy")
        window = len(confidence[0]) + 1
        ranked = _rank_chain(confidence, limits, survival)
        base_draft = (
            self.predict_draft(*peer, row_ratio=peer_draft_row_ratio) + peer_aux_ms
            if peer is not None
            else 0.0
        )
        graph_costs = self._graph_costs(
            bs, context, len(ranked), peer, window, objective, base_draft
        )
        if not graph_costs:
            verify_curve = [
                (k, self.predict("verify", bs, context, k)) for k in range(1, window + 1)
            ]
            reference_draft = self.predict(
                "draft", bs, context, self.profile.get("overlap_committed", min(4, window))
            )

            def draft_cost(length):
                if objective == "period" or peer is None:
                    return base_draft
                return max(
                    base_draft,
                    base_draft + self.predict("overlap_draft", bs, context, length)
                    - reference_draft,
                )

            draft_curve = [(k, draft_cost(k)) for k in range(1, window + 1)]
        gains = _ranked_gains(ranked, bs)
        best, best_period = None, None
        plans = [] if slo is not None and cut_policy == "cut-greedy" else None

        def period_cost(verify_ms, draft_ms):
            return max(verify_ms, draft_ms) + overhead_ms

        def candidate(index, executed, verify_ms, draft_ms):
            gain = gains[index]
            return dict(
                verify_positions=bs + index,
                verify_graph_tokens=executed,
                expected_mat=gain / bs,
                estimated_verify_ms=verify_ms,
                estimated_draft_ms=draft_ms,
                objective_mat_per_ms=gain / bs / verify_ms,
                estimated_period_ms=period_cost(verify_ms, draft_ms),
                feasible=verify_ms >= margin * draft_ms,
            )

        if graph_costs and objective == "tbo_period" and slo is None:
            periods = [
                (min(len(ranked), executed - bs), period_cost(verify_ms, draft_ms))
                for executed, (verify_ms, draft_ms) in graph_costs.items()
            ]
            index, bucket = _best_period_budget(gains, bs, periods)
            executed = list(graph_costs)[bucket]
            best_period = candidate(index, executed, *graph_costs[executed])
        elif graph_costs:
            # All positions in one captured graph bucket have identical V/D.
            # Nonnegative prefix gains attain the maximum at its last legal K.
            lo = 0
            for executed, (verify_ms, draft_ms) in graph_costs.items():
                hi = min(len(ranked), executed - bs)
                period = period_cost(verify_ms, draft_ms)
                if verify_ms >= margin * draft_ms:
                    c = candidate(
                        _earliest_tie(gains, bs, lo, hi, verify_ms), executed, verify_ms, draft_ms
                    )
                    if (
                        best is None
                        or c["objective_mat_per_ms"] > best["objective_mat_per_ms"]
                    ):
                        best = c
                c = candidate(
                    _earliest_tie(gains, bs, lo, hi, period), executed, verify_ms, draft_ms
                )
                if plans is not None:
                    plans.append(c)
                if (
                    best_period is None
                    or c["expected_mat"] / period
                    > best_period["expected_mat"] / best_period["estimated_period_ms"]
                ):
                    best_period = c
                lo = hi + 1
        else:
            # Eager execution has a different cost at each budget.
            for index in range(len(ranked) + 1):
                positions = bs + index
                executed = self.executed_positions(positions)
                if graph_costs:
                    verify_ms, draft_ms = graph_costs[executed]
                else:
                    verify_ms = interpolate(verify_curve, positions / bs)
                    draft_ms = (
                        interpolate(draft_curve, positions / bs)
                        if peer is not None
                        else 0.0
                    )
                c = candidate(index, executed, verify_ms, draft_ms)
                if plans is not None:
                    plans.append(c)
                if c["feasible"] and (
                    best is None
                    or c["objective_mat_per_ms"] > best["objective_mat_per_ms"]
                ):
                    best = c
                if (
                    best_period is None
                    or c["expected_mat"] / c["estimated_period_ms"]
                    > best_period["expected_mat"] / best_period["estimated_period_ms"]
                ):
                    best_period = c
        if objective in ("period", "tbo_period"):
            selected = best_period
            reason = ("max_mat_per_tbo_period" if objective == "tbo_period"
                      else "max_mat_per_period")
        else:
            selected = best or best_period
            reason = (
                "no_peer"
                if peer is None
                else "feasible" if best is not None else "no_feasible_budget"
            )
        keep = _chain_keep(ranked, bs, selected["verify_positions"] - bs)
        if slo is not None and cut_policy == "cut-adaserve":
            from .slo_cut import allocate_adaserve

            request_gains = [[0., 1.] for _ in range(bs)]
            for negative, _, request in ranked:
                request_gains[request].append(request_gains[request][-1] - negative)
            keep = allocate_adaserve(
                ranked, request_gains, slo, selected["verify_positions"],
                selected["estimated_verify_ms"] + (time.perf_counter() - selection_started) * 1000,
                slo_max_tokens,
            )
            # AdaServe can stop before spending B on very low-probability nodes.
            # Charge the actual graph bucket, including padding, rather than the
            # original throughput budget. These fields also drive online costs.
            allocation_budget = selected["verify_positions"]
            positions = sum(keep)
            executed = self.executed_positions(positions)
            verify_ms = self.predict("verify", bs, context, executed / bs)
            draft_ms = draft_cost(executed / bs)
            selected = candidate(positions - bs, executed, verify_ms, draft_ms)
            selected["allocation_budget"] = allocation_budget
            selected["expected_mat"] = sum(row[k] for row, k in zip(request_gains, keep)) / bs
            selected["objective_mat_per_ms"] = selected["expected_mat"] / verify_ms
            reason = "cut-adaserve"
        elif (slo is not None and cut_policy == "cut-feedback"
              and any(state is not None for state in slo)):
            from .slo_cut import allocate_feedback

            request_gains = [[0., 1.] for _ in range(bs)]
            for negative, _, request in ranked:
                request_gains[request].append(request_gains[request][-1] - negative)
            planning_ms = (time.perf_counter() - selection_started) * 1000
            keep, feedback = allocate_feedback(
                request_gains, slo, keep,
                selected["estimated_verify_ms"] + planning_ms,
                selected["estimated_period_ms"],
                2, slo_max_tokens,
            )
            selected["feedback"] = feedback
            selected["expected_mat"] = sum(row[k] for row, k in zip(request_gains, keep)) / bs
            selected["objective_mat_per_ms"] = selected["expected_mat"] / selected["estimated_verify_ms"]
            reason = "cut-feedback"
        elif (slo is not None and cut_policy == "cut-goodput"
              and any(state is not None for state in slo)):
            from .slo_cut import allocate_goodput

            request_gains = [[0., 1.] for _ in range(bs)]
            for negative, _, request in ranked:
                request_gains[request].append(request_gains[request][-1] - negative)
            planning_ms = (time.perf_counter() - selection_started) * 1000
            keep, goodput = allocate_goodput(
                request_gains, slo, keep,
                selected["estimated_verify_ms"] + planning_ms,
                selected["estimated_period_ms"],
                2, slo_max_tokens,
                reserve_ratio=slo_reserve_ratio,
                max_rescue=slo_rescue_max,
                max_extra=slo_rescue_extra,
            )
            selected["goodput"] = goodput
            selected["expected_mat"] = sum(row[k] for row, k in zip(request_gains, keep)) / bs
            selected["objective_mat_per_ms"] = selected["expected_mat"] / selected["estimated_verify_ms"]
            reason = "cut-goodput"
        elif slo is not None and any(state is not None for state in slo):
            from .slo_cut import MAX_DONOR_LOSS, MAX_RATE_LOSS, allocate_greedy, requirements, score

            request_gains = [[0., 1.] for _ in range(bs)]
            for negative, _, request in ranked:
                request_gains[request].append(request_gains[request][-1] - negative)
            planning_ms = (time.perf_counter() - selection_started) * 1000
            lanes = 2
            targets, cycles = requirements(
                request_gains, slo, selected["estimated_verify_ms"] + planning_ms,
                selected["estimated_period_ms"], lanes,
            )
            reference_rates = [row[k] / cycle for row, k, cycle in zip(request_gains, keep, cycles)]
            rate_floor = (1 - MAX_RATE_LOSS) * selected["expected_mat"] / selected["estimated_period_ms"]
            eligible = [p for p in plans if p["expected_mat"] / p["estimated_period_ms"] >= rate_floor]
            # Search actual execution buckets: throughput optimum, lowest delay,
            # and most progress within the capacity bound. At most three plans.
            candidates = {p["verify_positions"]: p for p in (
                selected, min(eligible, key=lambda p: p["estimated_period_ms"]),
                max(eligible, key=lambda p: p["expected_mat"]),
            )}
            rate = selected["expected_mat"] / selected["estimated_period_ms"]
            best_score = (score(request_gains, slo, keep, targets) * rate, rate)
            for plan in candidates.values():
                initial = [1] * bs
                for _, _, request in ranked[: plan["verify_positions"] - bs]:
                    initial[request] += 1
                targets, cycles = requirements(
                    request_gains, slo, plan["estimated_verify_ms"] + planning_ms,
                    plan["estimated_period_ms"], lanes,
                )
                revised, gain = allocate_greedy(
                    request_gains, slo, initial, targets,
                    rate_floor * bs * plan["estimated_period_ms"], slo_max_tokens,
                )
                if any(row[k] / cycle + 1e-10 < (1 - MAX_DONOR_LOSS) * reference
                       for row, k, cycle, reference in zip(request_gains, revised, cycles, reference_rates)):
                    continue
                rate = gain / bs / plan["estimated_period_ms"]
                candidate_score = (score(request_gains, slo, revised, targets) * rate, rate)
                if (candidate_score[0] > best_score[0]
                        or (candidate_score[0] == best_score[0]
                            and candidate_score[1] > best_score[1] * (1 + 1e-12))):
                    selected, keep, best_score = dict(plan), revised, candidate_score
                    selected["expected_mat"] = gain / bs
            selected["objective_mat_per_ms"] = selected["expected_mat"] / selected["estimated_verify_ms"]
            reason = "cut-greedy"
        selected["keep"] = keep
        selected.update(
            reason=reason,
            overlap_margin=margin,
            selected_ratio=selected["verify_positions"] / (bs * window),
            draft_outside_profile=peer is not None
            and self.outside_profile("draft", *peer),
            verify_outside_profile=self.outside_profile(
                "verify", bs, context, selected["verify_graph_tokens"] / bs
            ),
            candidate_count=len(ranked) + 1,
            objective=objective,
            estimated_overhead_ms=overhead_ms,
            objective_mat_per_period_ms=selected["expected_mat"]
            / selected["estimated_period_ms"],
        )
        selected.update(
            estimated_unblocked_draft_ms=base_draft,
            peer_geometry=peer,
            verify_context=context,
        )
        if objective == "period":
            selected["draft_time_basis"] = "unblocked_rpc"
        return selected


def measured_row(batch_size, context, length, samples):
    return dict(
        batch_size=batch_size,
        context=context,
        length=length,
        milliseconds=statistics.median(samples),
        samples_ms=samples,
    )
