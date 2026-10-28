"""Optional, bounded-memory metrics for *observed conditional* accept labels.

Scores are recorded before fitting on their labels. No token ids, random draws,
or metrics feed back into the pruning policy. CPU copies happen only on export.
ROC-AUC uses a fixed histogram; its worst-case quantization error is exported.
"""

import torch
import triton
import triton.language as tl

AUC_BINS = 1024
ECE_BINS = 32


@triton.jit(do_not_specialize=["bs"])
def _record(
    raw,
    score,
    correct,
    lens,
    hist,
    prob_sums,
    losses,
    bs,
    GAMMA: tl.constexpr,
    SOURCES: tl.constexpr,
    RAW_LOG: tl.constexpr,
    BINS: tl.constexpr,
    EBINS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    source, pos = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, BLOCK)
    bins = tl.arange(0, 2 * BINS)
    ebins = tl.arange(0, EBINS)
    counts = tl.full((2 * BINS,), 0, tl.int32)
    sums = tl.full((EBINS,), 0, tl.float32)
    loss = tl.full((BLOCK,), 0, tl.float32)
    invalid = tl.full((BLOCK,), 0, tl.int32)
    for start in range(0, bs, BLOCK):
        r = start + rows
        accepted = tl.load(correct + r, r < bs, 0)
        cap = tl.load(lens + r, r < bs, 1) - 1
        observed = (r < bs) & (pos < cap) & (pos <= accepted)
        if source == 0:
            p = tl.load(raw + r * GAMMA + pos, r < bs, 0)
            if RAW_LOG:
                p = tl.exp(p)
        else:
            p = tl.load(score + r * GAMMA + pos, r < bs, 0)
        valid = (p == p) & (p >= 0) & (p <= 1)
        invalid += (observed & ~valid).to(tl.int32)
        observed &= valid
        y = (pos < accepted).to(tl.int32)
        p = tl.minimum(tl.maximum(p, 0.0), 1.0)
        bucket = tl.minimum((p * BINS).to(tl.int32), BINS - 1)
        index = y * BINS + bucket
        counts += tl.histogram(index, 2 * BINS, mask=observed)
        ebin = bucket // (BINS // EBINS)
        sums += tl.sum(
            tl.where(
                observed[None, :] & (ebin[None, :] == ebins[:, None]), p[None, :], 0.0
            ),
            1,
        )
        clipped = tl.minimum(tl.maximum(p, 1e-7), 1.0 - 1e-7)
        loss += tl.where(
            observed, -tl.where(y != 0, tl.log(clipped), tl.log(1.0 - clipped)), 0.0
        )
    offset = source * GAMMA + pos
    ptr = hist + offset * 2 * BINS + bins
    tl.store(ptr, tl.load(ptr) + counts.to(tl.int64))
    ptr = prob_sums + offset * EBINS + ebins
    tl.store(ptr, tl.load(ptr) + sums)
    ptr = losses + offset * 2
    tl.store(ptr, tl.load(ptr) + tl.sum(loss, 0))
    tl.store(ptr + 1, tl.load(ptr + 1) + tl.sum(invalid, 0))


def summarize_histogram(hist, prob_sums, loss):
    """CPU reduction, also usable independently in tests/offline analysis."""
    import numpy as np

    hist = np.asarray(hist, dtype=np.float64)
    negative, positive = hist
    npos, nneg = positive.sum(), negative.sum()
    n = npos + nneg
    below = np.cumsum(negative) - negative
    ties = float(np.dot(positive, negative))
    pairs = npos * nneg
    counts = hist.sum(0).reshape(ECE_BINS, -1).sum(1)
    positives = positive.reshape(ECE_BINS, -1).sum(1)
    sums = np.asarray(prob_sums, dtype=np.float64)
    return {
        "observed": int(n),
        "accepted": int(npos),
        "rejected": int(nneg),
        "invalid_scores": int(loss[1]),
        "roc_auc": (
            float((np.dot(positive, below) + 0.5 * ties) / pairs) if pairs else None
        ),
        "auc_quantization_error_bound": float(0.5 * ties / pairs) if pairs else None,
        "ece": float(np.abs(sums - positives).sum() / n) if n else None,
        "log_loss": float(loss[0] / n) if n else None,
        "reliability": [
            {
                "count": int(c),
                "mean_prediction": float(s / c) if c else None,
                "acceptance_rate": float(y / c) if c else None,
            }
            for c, s, y in zip(counts, sums, positives)
        ],
    }


class CutMetrics:
    def __init__(self, gamma, device, *, sources=("raw",), raw_log=False):
        self.gamma, self.sources, self.raw_log = gamma, tuple(sources), raw_log
        shape = (len(sources), gamma)
        self.hist = torch.zeros((*shape, 2, AUC_BINS), dtype=torch.int64, device=device)
        self.prob_sums = torch.zeros(
            (*shape, ECE_BINS), dtype=torch.float32, device=device
        )
        self.losses = torch.zeros((*shape, 2), dtype=torch.float32, device=device)
        self.steps = 0
        self.reset_count = 0
        # Compile before timed serving; no observed labels, hence no statistics.
        raw = torch.zeros((1, gamma), device=device)
        self.observe(
            raw,
            raw,
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.int32, device=device),
        )
        self.steps = 0

    def observe(self, raw, score, correct, verify_lens):
        bs = raw.shape[0]
        if not bs:
            return
        _record[(len(self.sources), self.gamma)](
            raw.contiguous(),
            score.contiguous(),
            correct.contiguous(),
            verify_lens.contiguous(),
            self.hist,
            self.prob_sums,
            self.losses,
            bs,
            self.gamma,
            len(self.sources),
            self.raw_log,
            AUC_BINS,
            ECE_BINS,
            128,
            num_warps=4,
        )
        self.steps += 1

    def reset(self):
        """Start a new measurement window; caller must ensure the server is idle."""
        self.hist.zero_()
        self.prob_sums.zero_()
        self.losses.zero_()
        self.steps = 0
        self.reset_count += 1

    def export(self):
        hist = self.hist.cpu().numpy()
        sums = self.prob_sums.cpu().numpy()
        losses = self.losses.cpu().numpy()
        return {
            "scope": "observed conditional acceptance; accepted prefix + first verified rejection",
            "censoring": "trimmed positions and positions after first rejection excluded",
            "population": "on-policy verified samples; not a full-window/unbiased quality estimate",
            "auc_method": "uniform histogram, half credit for ties; not exact ROC-AUC",
            "auc_bins": AUC_BINS,
            "ece_bins": ECE_BINS,
            "log_loss_clip": 1e-7,
            "decode_steps": self.steps,
            "includes_warmup": self.reset_count == 0,
            "reset_count": self.reset_count,
            "sources": {
                name: {
                    "overall": summarize_histogram(
                        hist[i].sum(0), sums[i].sum(0), losses[i].sum(0)
                    ),
                    "per_position": [
                        summarize_histogram(hist[i, j], sums[i, j], losses[i, j])
                        for j in range(self.gamma)
                    ],
                }
                for i, name in enumerate(self.sources)
            },
        }
