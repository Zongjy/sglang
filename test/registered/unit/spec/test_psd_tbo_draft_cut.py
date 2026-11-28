"""Exercise the TBO bounded projection policy without CUDA."""

from sglang.srt.speculative.psd_tbo.draft_cut import BoundedDraftCut
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_DENSE = (0, 0)
_GEOMETRY = (64, [15] * 64, 576)
_CONTEXT = dict(context=640, paired=True, peer_batch_size=62)


def test_bounded_plan_uses_forecast_plus_probe_and_one_capped_repair():
    policy = BoundedDraftCut(16)
    plans = [policy.choose(*_GEOMETRY, **_CONTEXT) for _ in range(24)]
    # One successor per active request, up to two repair rows per request.
    assert plans == ([(640, 128)] * 7 + [_DENSE]) * 3


def test_bounded_plan_keeps_separate_periodic_controls_by_geometry():
    policy = BoundedDraftCut(16)
    for _ in range(7):
        assert policy.choose(*_GEOMETRY, **_CONTEXT) == (640, 128)
    alternate = dict(_CONTEXT, peer_batch_size=61)
    assert policy.choose(*_GEOMETRY, **alternate) == (640, 128)
    assert policy.choose(*_GEOMETRY, **_CONTEXT) == _DENSE
    assert policy.choose(*_GEOMETRY, **_CONTEXT) == (640, 128)


def test_bounded_plan_respects_ragged_capacity_and_graph_quantum():
    policy = BoundedDraftCut(16, row_quantum=4)
    shape = (6, [15, 10, 0, 10, 7, 3], 19)
    assert policy.choose(*shape, **_CONTEXT) == (24, 12)
    assert policy.choose(*shape, **dict(_CONTEXT, paired=False)) == _DENSE
    assert policy.choose(6, [0] * 6, 0, **_CONTEXT) == _DENSE

    policy = BoundedDraftCut(16)
    # There are 120 dense rows. The first case needs 128 padded rows
    # including repair, and the second case needs a pilot of 128 rows.
    for estimated_k in (65, 97):
        assert policy.choose(8, [15] * 8, estimated_k, **_CONTEXT) == _DENSE
