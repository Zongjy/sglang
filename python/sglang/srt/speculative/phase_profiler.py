"""CUDA-event per-phase timing for speculative decode iterations.

Enabled by ``SGLANG_SPEC_PHASE_PROF=1``. Each instrumented phase records a
start/end CUDA-event pair around its GPU work, so the measured elapsed stream
time includes inter-kernel gaps (wall-clock semantics; CUDA-graph replays are
stream-ordered and therefore timed correctly).

The hot path records two events per phase and nothing else — pending pairs
are drained with a single device synchronize only when the pending count hits
a threshold or ``collect()`` is called (e.g. from the scheduler internal-state
endpoint). ``collect()`` returns cumulative per-phase stats and resets them,
which lets an offline harness bracket a measurement window exactly.

Phases (one scheduler tick = one verify round):
    draft        - draft model forwards (+ draft planning)
    draft_extend - EAGLE-family draft-extend forward; counted as draft
    verify       - target verify forward + accept/commit
"""

from __future__ import annotations

import contextlib
import logging
from collections import deque

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Pending event pairs are drained (with one synchronize) at this depth so the
# deque stays bounded on long runs.
_DRAIN_THRESHOLD = 4096

_NULL_CTX = contextlib.nullcontext()


class SpecPhaseProfiler:
    def __init__(self):
        self._pending: dict[str, deque] = {}
        self._totals: dict[str, dict[str, float]] = {}

    def enabled(self) -> bool:
        return envs.SGLANG_SPEC_PHASE_PROF.get()

    def record(self, name: str):
        """Context manager timing one phase occurrence."""
        if not self.enabled() or not torch.cuda.is_available():
            return _NULL_CTX
        return self._record_ctx(name)

    @contextlib.contextmanager
    def _record_ctx(self, name: str):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            pending = self._pending.setdefault(name, deque())
            pending.append((start, end))
            if len(pending) >= _DRAIN_THRESHOLD:
                self._drain()

    def begin(self, name: str) -> None:
        """Explicit start marker; pair with ``spec_phase_end(name)``."""
        if not self.enabled() or not torch.cuda.is_available():
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self._pending.setdefault(name, deque()).append((event, None))

    def end(self, name: str) -> None:
        """Close the newest open ``begin(name)`` in this process."""
        if not self.enabled() or not torch.cuda.is_available():
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        pending = self._pending.setdefault(name, deque())
        for i in range(len(pending) - 1, -1, -1):
            if pending[i][1] is None:
                pending[i] = (pending[i][0], event)
                break
        if len(pending) >= _DRAIN_THRESHOLD * 2:
            self._drain()

    def _drain(self) -> None:
        if not any(
            end is not None for pairs in self._pending.values() for _, end in pairs
        ):
            return
        torch.cuda.synchronize()
        for name, pairs in self._pending.items():
            acc = self._totals.setdefault(name, {"ms": 0.0, "n": 0})
            while pairs and pairs[0][1] is not None:
                start, end = pairs.popleft()
                acc["ms"] += start.elapsed_time(end)
                acc["n"] += 1
            if len(pairs) > _DRAIN_THRESHOLD:
                # Unpaired begin markers piling up: drop them (misuse guard).
                logger.warning(
                    "spec phase profiler: dropping %d unpaired %r begin events",
                    len(pairs),
                    name,
                )
                pairs.clear()

    def collect(self) -> dict | None:
        """Drain pending events, return cumulative per-phase stats, and reset.

        Returns None when profiling is disabled, otherwise a mapping
        ``{phase: {"total_ms": float, "count": int}}`` ({} if nothing ran).
        """
        if not self.enabled():
            return None
        try:
            self._drain()
        except Exception:
            logger.exception("spec phase profiler drain failed")
            return None
        totals = self._totals
        self._totals = {}
        return {
            name: {"total_ms": v["ms"], "count": int(v["n"])}
            for name, v in totals.items()
        }


spec_phase_profiler = SpecPhaseProfiler()


def spec_phase_record(name: str):
    return spec_phase_profiler.record(name)


def spec_phase_begin(name: str) -> None:
    spec_phase_profiler.begin(name)


def spec_phase_end(name: str) -> None:
    spec_phase_profiler.end(name)
