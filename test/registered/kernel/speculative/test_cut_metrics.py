import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    path = ROOT / "python/sglang/srt/speculative" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = load("cut_metrics")
distribution = load("draft_distribution_confidence")


def test_reset_starts_a_new_measurement_window():
    raw = torch.tensor([[0.8, 0.7, 0.6], [0.2, 0.3, 0.4]], device="cuda")
    correct = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    lens = torch.tensor([4, 3], device="cuda", dtype=torch.int32)
    collector = metrics.CutMetrics(3, "cuda")
    collector.observe(raw, raw, correct, lens)
    assert collector.export()["includes_warmup"] is True
    collector.reset()
    cleared = collector.export()
    assert cleared["decode_steps"] == 0
    assert cleared["includes_warmup"] is False
    assert cleared["sources"]["raw"]["overall"]["observed"] == 0
    assert cleared["sources"]["raw"]["overall"]["roc_auc"] is None
    # The new window must equal a fresh collector, including bin sums/losses.
    correct.zero_()
    collector.observe(raw, raw, correct, lens)
    fresh = metrics.CutMetrics(3, "cuda")
    fresh.observe(raw, raw, correct, lens)
    assert collector.export()["sources"] == fresh.export()["sources"]
    assert collector.export()["decode_steps"] == 1


def test_metrics_censoring_and_cpu_reference():
    torch.manual_seed(4)
    bs, gamma = 173, 15
    raw = torch.rand(bs, gamma, device="cuda")
    score = 0.1 + 0.8 * raw
    correct = torch.randint(0, gamma + 1, (bs,), device="cuda", dtype=torch.int32)
    lens = torch.randint(1, gamma + 2, (bs,), device="cuda", dtype=torch.int32)
    correct = torch.minimum(correct, lens - 1)
    collector = metrics.CutMetrics(
        gamma, "cuda", sources=("raw", "calibrated"), raw_log=True
    )
    collector.observe(raw.log(), score, correct, lens)
    result = collector.export()
    observed = (torch.arange(gamma, device="cuda")[None, :] < lens[:, None] - 1) & (
        torch.arange(gamma, device="cuda")[None, :] <= correct[:, None]
    )
    y = (
        (torch.arange(gamma, device="cuda")[None, :] < correct[:, None])[observed]
        .cpu()
        .numpy()
    )
    for name, x in (("raw", raw), ("calibrated", score)):
        p = x[observed].cpu().double().numpy()
        report = result["sources"][name]["overall"]
        assert report["observed"] == y.size
        assert report["accepted"] == int(y.sum())
        expected_loss = -(
            y * np.log(p.clip(1e-7, 1 - 1e-7))
            + (1 - y) * np.log((1 - p).clip(1e-7, 1 - 1e-7))
        ).mean()
        assert report["log_loss"] == pytest.approx(expected_loss, abs=2e-6)
        bucket = np.minimum((p * metrics.ECE_BINS).astype(int), metrics.ECE_BINS - 1)
        ece = sum(
            abs((p[bucket == i] - y[bucket == i]).sum())
            for i in range(metrics.ECE_BINS)
        ) / len(p)
        assert report["ece"] == pytest.approx(ece, abs=2e-6)
        positive, negative = p[y], p[~y]
        exact_auc = (positive[:, None] > negative).mean() + 0.5 * (
            positive[:, None] == negative
        ).mean()
        assert (
            abs(report["roc_auc"] - exact_auc)
            <= report["auc_quantization_error_bound"] + 1e-12
        )


def test_empty_extreme_and_repeat_metrics():
    c = metrics.CutMetrics(2, "cuda")
    assert c.export()["sources"]["raw"]["overall"]["roc_auc"] is None
    p = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device="cuda")
    a = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    cap = torch.tensor([3, 3], device="cuda", dtype=torch.int32)
    c.observe(p, p, a, cap)
    first = c.export()["sources"]["raw"]["overall"]
    c.observe(p, p, a, cap)
    second = c.export()["sources"]["raw"]["overall"]
    assert first["observed"] == 3  # first rejected row's second position is unobserved
    assert second["observed"] == 6
    for key in ("ece", "log_loss", "roc_auc"):
        assert second[key] == pytest.approx(first[key])


@pytest.mark.parametrize("vocab", [8193, 151936])
def test_distribution_confidence_temperatures_and_graph(vocab):
    torch.manual_seed(5)
    gamma, bs = 7, 5
    logits = torch.randn(bs * gamma, vocab, device="cuda", dtype=torch.bfloat16)
    temperatures = torch.tensor([0.0, 0.2, 0.7, 1.0, 1.4], device="cuda")
    greedy = temperatures == 0
    scale = torch.where(greedy, 1.0, temperatures).repeat_interleave(gamma)
    reference = torch.log_softmax(logits.float() / scale[:, None], -1).amax(-1)
    fn = lambda: distribution.max_probability(
        logits,
        gamma=gamma,
        temperatures=temperatures,
        greedy_mask=greedy,
        log_prob=True,
    )
    actual = fn()
    torch.testing.assert_close(actual, reference, atol=4e-6, rtol=2e-6)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fn()
    graph.replay()
    torch.testing.assert_close(captured, reference, atol=4e-6, rtol=2e-6)
    state = torch.cuda.get_rng_state()
    fn()
    assert torch.equal(torch.cuda.get_rng_state(), state)
