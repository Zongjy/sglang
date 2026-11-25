"""Distribution-only confidence; no sampled token or RNG is an input."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(
    logits,
    temperatures,
    greedy,
    partial_max,
    partial_lse,
    indices,
    WITH_IDS: tl.constexpr,
    V: tl.constexpr,
    STRIDE: tl.constexpr,
    GAMMA: tl.constexpr,
    TILES: tl.constexpr,
    TEMPERED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(logits + row * STRIDE + col, col < V, -float("inf")).to(tl.float32)
    if TEMPERED:
        req = row // GAMMA
        temp = tl.where(tl.load(greedy + req), 1.0, tl.load(temperatures + req))
        x *= 1.0 / tl.maximum(temp, 1e-5)
    m = tl.max(x, 0)
    if WITH_IDS:
        # Negative codes rank NaNs first, as in torch.argmax. Break all
        # other ties by the lowest real vocabulary index.
        code = tl.where(x != x, col - V, tl.where((col < V) & (x == m), col, V))
        tl.store(indices + row * TILES + tile, tl.min(code, 0))
    safe_m = tl.where(m > -float("inf"), m, 0.0)
    weights = tl.exp(x - safe_m)
    mass = tl.sum(weights, 0)
    lse = safe_m + tl.log(mass)
    tl.store(partial_max + row * TILES + tile, m)
    tl.store(partial_lse + row * TILES + tile, lse)


@triton.jit
def _finish(
    maxima, lses, output, indices, tokens,
    V: tl.constexpr, WITH_IDS: tl.constexpr,
    TILES: tl.constexpr, LOG_PROB: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    t = tl.arange(0, BLOCK)
    maxima = tl.load(maxima + row * TILES + t, t < TILES, -float("inf"))
    lses = tl.load(lses + row * TILES + t, t < TILES, -float("inf"))
    peak = tl.max(lses, 0)
    normalizer = peak + tl.log(tl.sum(tl.exp(lses - peak), 0))
    maximum = tl.max(maxima, 0)
    if WITH_IDS:
        ix = tl.load(indices + row * TILES + t, t < TILES, V)
        best = tl.min(tl.where((ix < 0) | (maxima == maximum), ix, V), 0)
        tl.store(tokens + row, tl.where(best < 0, best + V, best))
    logp = tl.minimum(maximum - normalizer, 0.0)
    if LOG_PROB:
        result = logp
    else:
        result = tl.exp(logp)
    tl.store(output + row, result)


def max_probability(
    logits, *, gamma, temperatures=None, greedy_mask=None, log_prob=False
):
    """For greedy rows, untempered confidence retains information (not a delta).

    For sampling rows, scores the tempered distribution, never the sampled id.
    Scales in registers; no full-vocabulary fp32/division intermediate.
    """
    return _reduce(logits, gamma, temperatures, greedy_mask, log_prob, False)[1]


def greedy_tokens_and_confidence(logits):
    """Compute greedy token IDs and their probabilities in one vocabulary read."""
    return _reduce(logits, 1, None, None, False, True)


def _reduce(logits, gamma, temperatures, greedy_mask, log_prob, with_ids):
    rows, vocab = logits.shape
    if logits.stride(1) != 1 or (temperatures is not None and greedy_mask is None):
        raise ValueError("Expected contiguous vocabulary and matching sampling flags")
    tiles = triton.cdiv(vocab, 4096)
    maxima = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
    lses = torch.empty_like(maxima)
    output = torch.empty(rows, dtype=torch.float32, device=logits.device)
    indices = torch.empty_like(maxima, dtype=torch.int32) if with_ids else None
    tokens = torch.empty(rows, dtype=torch.long, device=logits.device) if with_ids else None
    if rows:
        _partials[(rows, tiles)](
            logits,
            temperatures,
            greedy_mask,
            maxima,
            lses,
            indices,
            with_ids,
            vocab,
            logits.stride(0),
            gamma,
            tiles,
            temperatures is not None,
            4096,
        )
        _finish[(rows,)](
            maxima, lses, output, indices, tokens, vocab, with_ids, tiles, bool(log_prob), triton.next_power_of_2(tiles)
        )
    return tokens, output
