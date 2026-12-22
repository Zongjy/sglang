"""Measured cross-host costs and confidence-based PSD budget selection (CPU)."""

import math
import statistics
import time
from bisect import bisect_left, bisect_right

PROFILE_FORMAT = "psd_tbo_dcut_cost"


from ..block_cut.verify_budget import (
    _axis,
    _best_period_budget,
    _chain_keep,
    _earliest_tie,
    _rank_chain,
    _ranked_gains,
    interpolate,
)


class CostModel:
    def __init__(self, profile):
        if profile.get("format") != PROFILE_FORMAT:
            raise ValueError(
                "auto requires a PSD stage-cost profile"
            )
        self.profile = profile
        self.scales = {}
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

    def predict_draft_plan(self, batch_size, context, length, plan, *, include_aux=False):
        """Predict draft RPC latency for a discrete (pilot, repair) plan; (0, 0) is dense."""
        dense = self.predict("draft", batch_size, context, length)
        pilot, repair = int(plan[0]), int(plan[1])
        if pilot <= 0 and repair <= 0:
            ms = dense
        else:
            depth = max(1, int(self.profile.get("block_size", 16)) - 1)
            dense_rows = max(1, int(batch_size) * depth)
            if self.draft_head_ms:
                dense_head = self.predict_head_ms(
                    batch_size, context, length, dense_rows, dense_rows
                )
                proj_head = (
                    self.predict_head_ms(batch_size, context, length, pilot, dense_rows)
                    + (
                        self.predict_head_ms(batch_size, context, length, repair, dense_rows)
                        if repair > 0
                        else 0.0
                    )
                )
                ms = max(0.001, dense - dense_head + proj_head)
            else:
                r = min(1.0, max(0.0, (pilot + repair) / dense_rows))
                ms = max(0.001, dense * (0.5 + 0.5 * r))
        return ms + (self.aux_post_ms if include_aux else 0.0)

    def predict_draft(
        self, batch_size, context, length, *, row_ratio=1.0, draft_plan=None, include_aux=False
    ):
        if draft_plan is not None:
            return self.predict_draft_plan(
                batch_size, context, length, draft_plan, include_aux=include_aux
            )
        dense = self.predict("draft", batch_size, context, length)
        r = min(1.0, max(0.0, float(row_ratio)))
        if r < 1.0:
            if self.draft_head_ms:
                depth = max(1, int(self.profile.get("block_size", 16)) - 1)
                dense_rows = max(1, int(batch_size) * depth)
                proj_rows = max(0, int(round(dense_rows * r)))
                dense_head = self.predict_head_ms(batch_size, context, length, dense_rows, dense_rows)
                proj_head = self.predict_head_ms(batch_size, context, length, proj_rows, dense_rows)
                saved = max(0.0, dense_head - proj_head)
                ms = max(0.001, dense - saved)
            else:
                ms = max(0.001, dense * (0.5 + 0.5 * r))
        else:
            ms = dense
        return ms + (self.aux_post_ms if include_aux else 0.0)

    def verify_grid_costs(self, batch_size, context, legal_budget, *, paired=True):
        """Return [(k_candidates, verify_ms, overlap_delta_ms), ...] for joint planning."""
        bs = int(batch_size)
        legal = max(0, int(legal_budget))
        if bs <= 0 or legal <= 0:
            return []
        window = max(2, int(self.profile.get("block_size", 16)))
        verify_kind = (
            "serial_verify"
            if (not paired) and bs <= self.max_profiled_batch("serial_verify")
            else "verify"
        )
        reference_draft = (
            self.predict("draft", bs, context, self.profile.get("overlap_committed", min(4, window)))
            if paired
            else 0.0
        )
        grid = self.profile.get("verify_graph_tokens", ())
        result = []
        seen_k = set()
        if grid:
            first = bisect_left(grid, bs)
            last = bisect_left(grid, bs + legal)
            end = min(len(grid) - 1, last)
            for positions in grid[first:end + 1]:
                k = min(legal, max(0, int(positions) - bs))
                if k <= 0 or k in seen_k:
                    continue
                seen_k.add(k)
                length = positions / bs
                v_ms = float(self.predict(verify_kind, bs, context, length))
                ov_delta = (
                    max(0.0, float(self.predict("overlap_draft", bs, context, length)) - float(reference_draft))
                    if paired
                    else 0.0
                )
                result.append((k, v_ms, ov_delta))
        if not result:
            for length in range(2, window + 1):
                k = min(legal, bs * (length - 1))
                if k <= 0 or k in seen_k:
                    continue
                seen_k.add(k)
                v_ms = float(self.predict(verify_kind, bs, context, length))
                ov_delta = (
                    max(0.0, float(self.predict("overlap_draft", bs, context, length)) - float(reference_draft))
                    if paired
                    else 0.0
                )
                result.append((k, v_ms, ov_delta))
                if k >= legal:
                    break
        return result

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
        return max(0.001, dense * 0.5 * (rows / max(1, dense_rows)))

    def outside_profile(self, kind, batch_size, context, length):
        return any(
            value < low or value > high
            for value, (low, high) in zip(
                (batch_size, context, length), self._bounds[kind]
            )
        )

    def _graph_costs(
        self,
        bs,
        context,
        legal_budget,
        peer,
        window,
        objective,
        base_draft,
        *,
        verify_kind="verify",
    ):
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
            costs[positions] = self.predict(verify_kind, bs, context, length), draft_ms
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
        peer_draft_row_ratio=1.0,
        peer_draft_plan=None,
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
        window = len(confidence[0]) + 1
        ranked = _rank_chain(confidence, limits, survival)
        base_draft = (
            self.predict_draft(
                *peer,
                row_ratio=peer_draft_row_ratio,
                draft_plan=peer_draft_plan,
            ) + peer_aux_ms
            if peer is not None
            else 0.0
        )
        verify_kind = (
            "serial_verify"
            if peer is None and bs <= self.max_profiled_batch("serial_verify")
            else "verify"
        )
        graph_costs = self._graph_costs(
            bs,
            context,
            len(ranked),
            peer,
            window,
            objective,
            base_draft,
            verify_kind=verify_kind,
        )
        if not graph_costs:
            verify_curve = [
                (k, self.predict(verify_kind, bs, context, k)) for k in range(1, window + 1)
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

        if graph_costs and objective == "tbo_period":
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
        selected["keep"] = keep
        selected.update(
            reason=reason,
            overlap_margin=margin,
            selected_ratio=selected["verify_positions"] / (bs * window),
            draft_outside_profile=peer is not None
            and self.outside_profile("draft", *peer),
            verify_outside_profile=self.outside_profile(
                verify_kind, bs, context, selected["verify_graph_tokens"] / bs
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
