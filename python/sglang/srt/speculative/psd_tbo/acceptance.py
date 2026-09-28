"""Calibrate greedy prefix acceptance for position-rebased DFlash proposals."""

import math


class AcceptanceCalibration:
    """Conditional hit counts: never label positions after the first rejection.

    DFlash softmax confidence is not a calibrated acceptance probability after
    rebasing. Small bins pool observations by mismatch, shift, depth and score;
    a modest prior keeps unseen bins usable during client warmup.
    """

    def __init__(self, records=(), prior=8.0):
        self.prior = prior
        self.bins = {}
        for record in records:
            hits, trials = record["hits"], record["trials"]
            if not 0 <= hits <= trials or not math.isfinite(trials):
                raise ValueError("invalid acceptance calibration counts")
            self.bins[tuple(record["key"])] = [float(hits), float(trials)]

    @staticmethod
    def key(window, depth, probability):
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("invalid proposal confidence")
        shift = min(4, (window.offset + 1) // 2)
        return (
            int(window.repaired),
            shift,
            min(depth, 4),
            min(4, int(probability * 5)),
        )

    def survival(self, window):
        result, survival = [], 1.0
        for depth, probability in enumerate(window.confidence, 1):
            hits, trials = self.bins.get(self.key(window, depth, probability), (0, 0))
            conditional = (hits + self.prior * probability) / (trials + self.prior)
            survival *= conditional
            result.append(survival)
        return result

    def observe(self, window, kept, committed):
        if not 1 <= committed <= kept <= len(window.tokens):
            raise ValueError("invalid verification observation")
        # committed = accepted proposals + one new target bonus.
        for depth in range(1, min(kept - 1, committed) + 1):
            key = self.key(window, depth, window.confidence[depth - 1])
            counts = self.bins.setdefault(key, [0.0, 0.0])
            counts[0] += int(depth < committed)
            counts[1] += 1

    def records(self):
        return [
            dict(key=list(key), hits=hits, trials=trials)
            for key, (hits, trials) in sorted(self.bins.items())
        ]
