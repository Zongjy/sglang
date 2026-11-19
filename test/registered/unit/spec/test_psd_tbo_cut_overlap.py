"""Regression tests for planning a completed draft during the other lane's verify."""

from types import SimpleNamespace

import numpy as np
import pytest

from sglang.srt.speculative.psd_tbo.dcut import PROFILE_FORMAT, CostModel
from sglang.srt.speculative.psd_tbo.online_calibration import OnlineAcceptanceCalibrator
from sglang.srt.speculative.psd_tbo.scheduler import TwoMicroBatchScheduler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_draft_response_uses_its_own_confidence_and_dispatch_costs():
    samples = [dict(batch_size=2, context=20, length=1, milliseconds=1)]
    cost = CostModel(dict(
        format=PROFILE_FORMAT, verify=samples, draft=samples, overlap_draft=samples
    ))
    scheduler = TwoMicroBatchScheduler.__new__(TwoMicroBatchScheduler)
    scheduler.args = SimpleNamespace(block_size=3, auto_overlap_margin=1.0)
    scheduler.batches = [None, dict(ids=[8, 2], prefix=[16, 24], output=[[3], [5]])]
    scheduler.members = {8: {"limit": 3}, 2: {"limit": 4}}
    scheduler.cost = cost
    scheduler.cut_policy = "cut"
    scheduler.slo_max_tokens = scheduler.slo_reserve_ratio = 0
    scheduler.slo_rescue_max = scheduler.slo_rescue_extra = 1
    scheduler.online_calibrator = None
    peer = (2, 20, 1)
    args = ([[1., 1.], [0., 0.]], [2, 3], 20, peer, 1.0)
    expected = cost.select(*args, objective="tbo_period")
    planner = scheduler._make_cut_planner(1, peer)
    cost.observe("verify", 2, 20, 1, 2)
    result = planner({"confidence": args[0]})
    assert result["keep"] == expected["keep"] == [2, 1]
    assert result["estimated_verify_ms"] == expected["estimated_verify_ms"]
    assert planner({"confidence": [[0., 0.], [1., 1.]]})["keep"] == [1, 3]


def test_interleaved_predictions_pair_with_their_own_lane():
    overlapping, serial = (OnlineAcceptanceCalibrator(2) for _ in range(2))
    a, b = [[0.8, 0.6]], [[0.2, 0.1], [0.7, 0.9]]
    overlapping.predict(a, lane=0)
    overlapping.predict(b, lane=1)
    with pytest.raises(RuntimeError, match="cannot reset"):
        overlapping.reset_metrics()
    overlapping.observe([1], [3], lane=0)
    overlapping.observe([2, 3], [3, 3], lane=1)
    serial.predict(a)
    serial.observe([1], [3])
    serial.predict(b)
    serial.observe([2, 3], [3, 3])
    np.testing.assert_allclose(overlapping.stats, serial.stats)
    np.testing.assert_array_equal(overlapping.label_counts, serial.label_counts)
    overlapping.reset_metrics()
