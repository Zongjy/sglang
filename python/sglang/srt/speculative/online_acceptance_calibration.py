# SPDX-License-Identifier: Apache-2.0
# Online logistic calibration and the arrowhead Newton update follow vLLM's
# acceptance_estimator.py, commit 3eaf6923e803b297bfaf6818240b90c165cb103f.
# Copyright contributors to the vLLM project; adapted for SGLang's same-step
# draft/verify lifecycle (no persistent request-slot or delayed-label mapping).
"""Shared-slope, per-position online calibration of draft log probabilities.

Only accepted drafts and the first *verified* rejection are observations.
Prediction and observation are paired within one worker decode, before the
next proposal can overwrite its buffers. No labels cross request reordering.

Refit semantics match SGLang PR #46187 at
2ea17935a93d4a0443d47ee44626ab5accc6ffe6 (eight slope halvings).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["numel"])
def _predict(
    log_q,
    features,
    predictions,
    slope,
    bias,
    numel,
    GAMMA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lq = tl.minimum(tl.load(log_q + x, x < numel, other=-1.0), 0.0)
    # logit(exp(lq)), without first rounding a near-one probability to one.
    complement = -tl.extra.cuda.libdevice.expm1(lq)
    feature = tl.minimum(tl.maximum(lq - tl.log(complement), -40.0), 40.0)
    prob = tl.sigmoid(tl.load(slope) * feature + tl.load(bias + x % GAMMA))
    tl.store(features + x, feature, x < numel)
    tl.store(predictions + x, prob, x < numel)


@triton.jit(do_not_specialize=["bs"])
def _accumulate(
    features,
    predictions,
    correct,
    verify_lens,
    stats,
    bs,
    GAMMA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pos = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    aa = tl.full((BLOCK,), 0, tl.float32)
    bb = tl.full((BLOCK,), 0, tl.float32)
    cc = tl.full((BLOCK,), 0, tl.float32)
    gg0 = tl.full((BLOCK,), 0, tl.float32)
    gg1 = tl.full((BLOCK,), 0, tl.float32)
    nn = tl.full((BLOCK,), 0, tl.float32)
    # Fixed launch shape avoids recompilation as continuous batches grow/drain.
    for start in range(0, bs, BLOCK):
        r = start + rows
        accepted = tl.load(correct + r, r < bs, other=0)
        cap = tl.load(verify_lens + r, r < bs, other=1) - 1
        observed = (r < bs) & (pos < cap) & (pos <= accepted)
        f = tl.load(features + r * GAMMA + pos, observed, other=0)
        p = tl.load(predictions + r * GAMMA + pos, observed, other=0)
        weight = tl.where(observed, p * (1.0 - p), 0.0)
        resid = tl.where(observed, (pos < accepted).to(tl.float32) - p, 0.0)
        aa += weight * f * f
        bb += weight * f
        cc += weight
        gg0 += resid * f
        gg1 += resid
        nn += observed.to(tl.float32)
    for col in tl.static_range(6):
        value = (
            aa
            if col == 0
            else bb
            if col == 1
            else cc
            if col == 2
            else gg0
            if col == 3
            else gg1
            if col == 4
            else nn
        )
        address = stats + pos * 6 + col
        tl.store(address, tl.load(address) + tl.sum(value, 0))


@triton.jit
def _refit(slope, bias, stats, GAMMA: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.arange(0, BLOCK)
    valid = pos < GAMMA
    a = tl.sum(tl.load(stats + pos * 6, valid, 0), 0) + 1e-3
    b = tl.load(stats + pos * 6 + 1, valid, 0)
    c = tl.load(stats + pos * 6 + 2, valid, 0) + 1e-3
    g0 = tl.sum(tl.load(stats + pos * 6 + 3, valid, 0), 0)
    g1 = tl.load(stats + pos * 6 + 4, valid, 0)
    n = tl.load(stats + pos * 6 + 5, valid, 0)
    w = tl.load(slope)
    dw = (g0 - tl.sum(b * g1 / c, 0)) / (a - tl.sum(b * b / c, 0))
    total = tl.sum(n, 0)
    dw *= total / (total + 50.0)
    # Match upstream: saturated fits can overshoot zero on every refit.
    # Keep the largest positive-slope step reachable in at most eight halvings.
    for _ in tl.static_range(8):
        dw = tl.where(w + dw > 0.0, dw, dw * 0.5)
    dw = tl.where((tl.abs(dw) < float("inf")) & (w + dw > 0.0), dw, 0.0)
    db = (g1 - b * dw) / c
    db *= n / (n + 50.0)
    db = tl.where(tl.abs(db) < float("inf"), db, 0.0)
    tl.store(slope, w + dw)
    tl.store(bias + pos, tl.load(bias + pos, valid, 0) + db, valid)
    for col in tl.static_range(6):
        tl.store(stats + pos * 6 + col, 0.0, valid)


class OnlineAcceptanceCalibrator:
    """vLLM defaults; all prediction/statistics/refit arithmetic stays on GPU."""

    REFIT_INTERVAL = 100

    def __init__(self, gamma: int, device):
        if gamma < 1 or torch.device(device).type != "cuda":
            raise ValueError(
                "Online acceptance calibration requires CUDA and gamma >= 1"
            )
        self.gamma = gamma
        self.slope = torch.full((1,), 0.5, dtype=torch.float32, device=device)
        self.intercepts = torch.full((gamma,), -0.2, dtype=torch.float32, device=device)
        self.stats = torch.zeros((gamma, 6), dtype=torch.float32, device=device)
        self.steps = self.refits = 0
        self._pending = None
        # Compile all three kernels at startup, before benchmark timing. These
        # zero-observation calls leave the coefficients and statistics intact.
        self.predict(torch.full((1, gamma), -1.0, device=device))
        self.observe(
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.int32, device=device),
        )
        self._refit()
        self.steps = 0
        logger.info(
            "DFlash online calibration enabled: shared slope=0.5, bias=-0.2, "
            "gamma=%d, refit_interval=100, damping=50, ridge=0.001",
            gamma,
        )

    def predict(self, log_prob: torch.Tensor) -> torch.Tensor:
        if self._pending is not None:
            raise RuntimeError(
                "Online calibration prediction has no matching verification"
            )
        if log_prob.ndim != 2 or log_prob.shape[1] != self.gamma:
            raise ValueError("Expected [batch, gamma] draft log probabilities")
        if not log_prob.shape[0]:
            return log_prob
        features = torch.empty_like(
            log_prob, dtype=torch.float32, memory_format=torch.contiguous_format
        )
        predictions = torch.empty_like(features)
        _predict[(triton.cdiv(log_prob.numel(), 256),)](
            log_prob.contiguous(),
            features,
            predictions,
            self.slope,
            self.intercepts,
            log_prob.numel(),
            self.gamma,
            256,
        )
        self._pending = (features, predictions)
        return predictions

    def observe(self, correct: torch.Tensor, verify_lens: torch.Tensor) -> None:
        if self._pending is None:
            return  # The partial-draft path can have zero drafted requests.
        features, predictions = self._pending
        bs = features.shape[0]
        if correct.numel() < bs or verify_lens.numel() < bs:
            raise ValueError("Calibration labels must cover every drafted request")
        _accumulate[(self.gamma,)](
            features,
            predictions,
            correct.contiguous(),
            verify_lens.contiguous(),
            self.stats,
            bs,
            self.gamma,
            128,
        )
        self._pending = None
        self.steps += 1
        if self.steps % self.REFIT_INTERVAL == 0:
            self._refit()
            self.refits += 1
            if self.refits == 1 or self.refits % 10 == 0:
                logger.info(
                    "DFlash online calibration refit=%d after %d decode steps",
                    self.refits,
                    self.steps,
                )

    def _refit(self):
        _refit[(1,)](
            self.slope,
            self.intercepts,
            self.stats,
            self.gamma,
            triton.next_power_of_2(self.gamma),
        )
