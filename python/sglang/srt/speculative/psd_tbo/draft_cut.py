"""Plan bounded DFlash projection graphs for paired TBO decode."""

from collections import OrderedDict

from ..dflash_draft_probe import BOUNDED_REPAIR_BATCH_MULTIPLIER

_DENSE = (0, 0)
_CONTROL_INTERVAL = 8
_MAX_CONTEXTS = 128


class BoundedDraftCut:
    def __init__(self, block_size, row_quantum=32):
        if block_size < 2 or row_quantum < 1:
            raise ValueError("invalid bounded draft-cut settings")
        self.depth = block_size - 1
        self.quantum = row_quantum
        self._picks = OrderedDict()

    def _ceil(self, rows):
        return (rows + self.quantum - 1) // self.quantum * self.quantum

    def choose(
        self, batch_size, candidate_limits, estimated_k, *, context, paired,
        peer_batch_size=None,
    ):
        """Return the pilot and repair graph capacities, or the full-head plan."""
        if not paired or batch_size < 1 or estimated_k is None or estimated_k < 1:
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
        repair = min(legal - budget, BOUNDED_REPAIR_BATCH_MULTIPLIER * batch_size)
        pilot_rows, repair_rows = self._ceil(seed), self._ceil(repair)
        # A periodic full proposal refreshes the historical VC forecast.
        if pilot_rows + repair_rows <= upper and picks % _CONTROL_INTERVAL:
            return pilot_rows, repair_rows
        return _DENSE
