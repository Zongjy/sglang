"""CPU estimator regression coverage for the upstream IRLS contract."""

import numpy as np
import pytest

from sglang.srt.speculative.psd_tbo.online_calibration import OnlineAcceptanceCalibrator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_verified_labels_only_and_warmup_reset():
    c = OnlineAcceptanceCalibrator(4)
    c.predict([[0.5] * 4] * 4)
    # Anchor-only; two verified accepts; rejection at zero; two then rejection.
    c.observe([1, 3, 1, 3], [1, 3, 5, 5])
    np.testing.assert_array_equal(c.label_counts, [3, 2, 1, 0])
    assert c.metrics()["boundary_labels"] == 0
    stats = c.stats.copy()
    c.reset_metrics()
    np.testing.assert_array_equal(c.stats, stats)
    assert c.steps == 1
    np.testing.assert_array_equal(c.label_counts, 0)


@pytest.mark.parametrize("gradient,expected", [(-2., .25), (-1.e6, .5),
                                              (float("inf"), .5), (float("nan"), .5)])
def test_slope_backtracking_and_invalid_steps(gradient, expected):
    c = OnlineAcceptanceCalibrator(1)
    # Damped slope step = gradient/2; zero slopes must be halved again.
    c.stats[:] = [[.999, 0., .999, gradient, .2, 50.]]
    with np.errstate(invalid="ignore"):
        c._refit()
    assert c.slope == pytest.approx(expected)
    np.testing.assert_allclose(c.intercepts, [-.1])
    np.testing.assert_array_equal(c.stats, 0)


def test_nonfinite_intercept_is_ignored():
    c = OnlineAcceptanceCalibrator(1)
    c.stats[:] = [[.999, 0., .999, 0., float("inf"), 50.]]
    with np.errstate(invalid="ignore"):
        c._refit()
    assert c.slope == .5
    np.testing.assert_array_equal(c.intercepts, [-.2])


def test_saturated_fit_recovers():
    rng = np.random.default_rng(41)
    c = OnlineAcceptanceCalibrator(1)
    c.slope = 3.
    c.REFIT_INTERVAL = 1
    for _ in range(10):
        features = rng.normal(size=(4096, 1)) * 2
        q = 1 / (1 + np.exp(-features))
        labels = rng.random(4096) < (1 / (1 + np.exp(-features[:, 0] + .2)))
        c.predict(q)
        c.observe(1 + labels.astype(int), np.full(4096, 2))
    assert abs(c.slope - 1.) < .15
    assert c.refits == 10


def test_refit_cadence_and_pairing():
    c = OnlineAcceptanceCalibrator(2)
    for step in range(100):
        c.predict([[.8, .8]])
        c.observe([1], [3])
        assert c.refits == int(step == 99)
    np.testing.assert_array_equal(c.stats, 0)
    c.predict([[.8, .8]])
    with pytest.raises(RuntimeError, match="matching verification"):
        c.predict([[.8, .8]])
