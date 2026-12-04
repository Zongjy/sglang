"""Plan cost-aware two-stage DFlash projection graphs for paired TBO decode."""

from collections import OrderedDict

_DENSE = (0, 0)
_CONTROL_INTERVAL = 16
_MAX_CONTEXTS = 128


class BoundedDraftCut:
    def __init__(self, block_size, row_quantum=32, *, control_interval=_CONTROL_INTERVAL):
        if block_size < 2 or row_quantum < 1 or control_interval < 1:
            raise ValueError("invalid bounded draft-cut settings")
        self.depth = block_size - 1
        self.quantum = row_quantum
        self.control_interval = control_interval
        self._picks = OrderedDict()
        self._lane_picks = {}

    def _ceil(self, rows):
        return (rows + self.quantum - 1) // self.quantum * self.quantum

    def choose(
        self, batch_size, candidate_limits, estimated_k, *, context, paired,
        peer_batch_size=None, repair_budget=None, lane=None,
        dense_draft_ms=None, peer_verify_ms=None, overlap_margin=0.95,
    ):
        """Return (pilot_rows, repair_rows), or (0, 0) for a full dense head.

        Stage 1 (pilot) probes estimated_k + nonempty rows (predicted prefix + 1
        boundary token per active request). Stage 2 (repair) uses the lagged
        cost-optimal bucket repair_budget selected by the throughput objective
        (G_1 + Delta_G(R)) / T(R), eliminating hardcoded repair caps.
        """
        if not paired or batch_size < 1 or estimated_k is None or estimated_k < 1:
            return _DENSE
        if (
            dense_draft_ms is not None
            and peer_verify_ms is not None
            and peer_verify_ms > 0
            and dense_draft_ms <= overlap_margin * peer_verify_ms
        ):
            return _DENSE
        if len(candidate_limits) != batch_size or any(
            not 0 <= n <= self.depth for n in candidate_limits
        ):
            raise ValueError("invalid draft candidate limits")

        legal = sum(candidate_limits)
        nonempty = sum(n > 0 for n in candidate_limits)
        budget = min(legal, int(estimated_k))
        upper = min(legal, batch_size * self.depth - 1) // self.quantum * self.quantum
        if max(self._ceil(nonempty), self._ceil(budget)) > upper:
            return _DENSE

        if lane is not None:
            # Steady-state lane cadence immune to batch_size jitter (e.g. 64->63->62).
            picks = self._lane_picks.get(lane, 0) + 1
            self._lane_picks[lane] = picks
        else:
            # Keep separate control cadences for similar request depths and contexts.
            key = (
                batch_size, peer_batch_size,
                (budget + batch_size // 2) // batch_size,
                (legal + batch_size // 2) // batch_size,
                max(0, int(context)).bit_length(),
            )
            picks = self._picks.get(key, 0) + 1
            self._picks[key] = picks
            self._picks.move_to_end(key)
            if len(self._picks) > _MAX_CONTEXTS:
                self._picks.popitem(last=False)

        seed = min(legal, budget + nonempty)
        pilot_rows = self._ceil(seed)
        if repair_budget is None:
            # Bootstrap first sparse step with one quantum per batch before swap stats arrive.
            raw_repair = min(max(0, legal - seed), batch_size)
        else:
            raw_repair = min(max(0, legal - seed), max(0, int(repair_budget)))
        repair_rows = self._ceil(raw_repair) if raw_repair > 0 else 0
        # Never exceed dense capacity; cap repair to fit below upper if needed.
        if pilot_rows + repair_rows > upper:
            room = max(0, upper - pilot_rows)
            repair_rows = room // self.quantum * self.quantum
        # A periodic full proposal refreshes the historical VC forecast.
        if pilot_rows <= upper and pilot_rows + repair_rows <= upper and picks % self.control_interval:
            return pilot_rows, repair_rows
        return _DENSE
