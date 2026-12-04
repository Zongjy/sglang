# SPDX-License-Identifier: Apache-2.0
# Same online logistic/arrowhead update as speculative/online_acceptance_calibration.py,
# adapted from vLLM acceptance_estimator.py (3eaf6923e803b297bfaf6818240b90c165cb103f).
"""Calibrate the host-resident remote-draft confidence used by the CPU CUT planner.

Observe accepted drafts and the first verified rejection, matching SGLang
PR #46187 at 2ea17935a93d4a0443d47ee44626ab5accc6ffe6. Omitted boundary
tokens remain scheduler diagnostics, not estimator labels. A prediction is
paired with its own verification before the batch can be reordered or released.
"""

import time
from threading import Lock

import numpy as np


class OnlineAcceptanceCalibrator:
    REFIT_INTERVAL = 100

    def __init__(self, gamma):
        if gamma < 1:
            raise ValueError("gamma must be positive")
        self.gamma = gamma
        self.slope = 0.5
        self.intercepts = np.full(gamma, -0.2, dtype=np.float64)
        self.stats = np.zeros((gamma, 6), dtype=np.float64)
        self.steps = self.refits = 0
        self._pending = {}
        self._lock = Lock()
        self.reset_metrics()

    def reset_metrics(self):
        # Preserve learning and the refit phase across the benchmark warmup reset.
        if self._pending:
            raise RuntimeError("cannot reset during verification")
        self.start_steps, self.start_refits = self.steps, self.refits
        self.start_slope = self.slope
        self.start_intercepts = self.intercepts.tolist()
        self.elapsed_ms = 0.0
        self.label_counts = np.zeros(self.gamma, dtype=np.int64)
        self.boundary_labels = 0

    def predict(self, confidence, *, lane=0):
        with self._lock:
            return self._predict(confidence, lane)

    def _predict(self, confidence, lane):
        start = time.perf_counter()
        if lane in self._pending:
            raise RuntimeError("prediction has no matching verification")
        q = np.asarray(confidence, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != self.gamma or not len(q):
            raise ValueError("expected nonempty [batch, gamma] confidence")
        if not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
            raise ValueError("confidence must be finite probabilities")
        with np.errstate(divide="ignore"):
            features = np.clip(np.log(q) - np.log1p(-q), -40.0, 40.0)
        logits = np.clip(self.slope * features + self.intercepts, -700.0, 700.0)
        predictions = 1.0 / (1.0 + np.exp(-logits))
        self._pending[lane] = features, predictions
        result = predictions.tolist()
        self.elapsed_ms += (time.perf_counter() - start) * 1000
        return result

    def observe(self, advances, verify_lens, *, lane=0):
        with self._lock:
            self._observe(advances, verify_lens, lane)

    def _observe(self, advances, verify_lens, lane):
        start = time.perf_counter()
        if lane not in self._pending:
            raise RuntimeError("observation has no matching prediction")
        features, predictions = self._pending[lane]
        correct = np.asarray(advances, dtype=np.int64)[:, None] - 1
        cap = np.asarray(verify_lens, dtype=np.int64)[:, None] - 1
        if (correct.shape != (len(features), 1) or cap.shape != correct.shape
                or np.any(correct < 0) or np.any(correct > cap)
                or np.any(cap > self.gamma) or np.any(cap < 0)):
            raise ValueError("invalid paired verification lengths")
        # Counts exclude the anchor/bonus, as in the upstream estimator.
        # Truncated tails and positions after the first rejection are censored.
        pos = np.arange(self.gamma)[None, :]
        observed = (pos < cap) & (pos <= correct)
        weight = np.where(observed, predictions * (1.0 - predictions), 0.0)
        resid = np.where(observed, (pos < correct) - predictions, 0.0)
        counts = observed.sum(axis=0)
        self.stats += np.stack((
            (weight * features * features).sum(axis=0),
            (weight * features).sum(axis=0), weight.sum(axis=0),
            (resid * features).sum(axis=0), resid.sum(axis=0), counts,
        ), axis=1)
        self.label_counts += counts
        del self._pending[lane]
        self.steps += 1
        if self.steps % self.REFIT_INTERVAL == 0:
            self._refit()
            self.refits += 1
        self.elapsed_ms += (time.perf_counter() - start) * 1000

    def _refit(self):
        a = self.stats[:, 0].sum() + 1e-3
        b, c = self.stats[:, 1], self.stats[:, 2] + 1e-3
        g0, g1, n = self.stats[:, 3].sum(), self.stats[:, 4], self.stats[:, 5]
        dw = (g0 - (b * g1 / c).sum()) / (a - (b * b / c).sum())
        dw *= n.sum() / (n.sum() + 50.0)
        for _ in range(8):
            if self.slope + dw > 0.0:
                break
            dw *= 0.5
        if not np.isfinite(dw) or self.slope + dw <= 0.0:
            dw = 0.0
        db = (g1 - b * dw) / c * n / (n + 50.0)
        self.slope += float(dw)
        self.intercepts += np.where(np.isfinite(db), db, 0.0)
        self.stats.fill(0.0)

    def metrics(self):
        with self._lock:
            return self._metrics()

    def _metrics(self):
        return dict(
            enabled=True, steps=self.steps - self.start_steps,
            refits=self.refits - self.start_refits, total_refits=self.refits,
            refit_interval=self.REFIT_INTERVAL, label_counts=self.label_counts.tolist(),
            boundary_labels=self.boundary_labels,
            start_slope=self.start_slope, start_intercepts=self.start_intercepts,
            slope=self.slope, intercepts=self.intercepts.tolist(),
            wall_ms=self.elapsed_ms, feature="logit(remote qmax probability)",
            labels="accepted drafts and first verified rejection",
        )


HostOnlineAcceptanceCalibrator = OnlineAcceptanceCalibrator


def get_gpu_calibrator_cls():
    """Lazy accessor for the Triton/GPU online acceptance calibrator."""
    from ..online_acceptance_calibration import (
        OnlineAcceptanceCalibrator as GpuOnlineAcceptanceCalibrator,
    )

    return GpuOnlineAcceptanceCalibrator
