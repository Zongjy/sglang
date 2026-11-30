"""Check steady decode scoring from stream events."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmark/spec_dec"))
from benchmark_client import (
    FixedBatchWindow,
    score_fixed_batch,
    score_steady_concurrency,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def row(index, dispatch, observations):
    return {
        "request_index": index,
        "dispatch_offset_s": dispatch,
        "token_events": [(time - dispatch, count) for time, count in observations],
        "completion_tokens": observations[-1][1],
        "completion_offset_s": observations[-1][0],
        "error": None,
    }


def test_fixed_batch_counts_whole_timestamp_groups():
    observations = [(0.5, 32), (1, 129), (3, 386), (5, 1024)]
    cohort = [row(0, 0, observations), row(1, 0.25, observations)]
    assert score_fixed_batch(cohort, 2, 1024) == FixedBatchWindow(1, 3, 514)


def test_fixed_batch_rejects_a_request_still_ramping_up():
    cohort = [
        row(0, 0, [(1, 256), (3, 386), (5, 1024)]),
        row(1, 0.25, [(2, 32), (3, 386), (5, 1024)]),
    ]
    with pytest.raises(ValueError, match="still ramping up"):
        score_fixed_batch(cohort, 2, 1024)


def test_fixed_batch_rejects_completion_at_the_window_end():
    cohort = [
        row(0, 0, [(1, 128), (2, 1024)]),
        row(1, 0.25, [(1, 128), (4, 1024)]),
    ]
    with pytest.raises(ValueError, match="not active"):
        score_fixed_batch(cohort, 2, 1024)


def steady_rows():
    return [
        row(0, 0, [(1, 1), (2, 3), (3, 5)]),
        row(1, 0.25, [(2, 4), (3, 6), (4, 8)]),
        row(2, 3, [(3.25, 1), (4, 3), (5, 8)]),
        row(3, 4, [(4.25, 2), (5, 5)]),
    ]


def test_steady_concurrency_excludes_initial_boundary_and_includes_final_boundary():
    assert score_steady_concurrency(steady_rows()[::-1], 2) == FixedBatchWindow(2, 4, 9)


def test_steady_concurrency_rejects_final_dispatch_before_start():
    cohort = [
        row(0, 0, [(1, 1), (2, 2)]),
        row(1, 0.25, [(3, 1), (4, 2)]),
        row(2, 2.5, [(3.5, 1), (4.5, 2)]),
    ]
    with pytest.raises(ValueError, match="final dispatch precedes"):
        score_steady_concurrency(cohort, 2)


def test_steady_concurrency_rejects_decreasing_output_count():
    cohort = steady_rows()
    cohort[0]["token_events"] = [(1, 2), (2, 1), (3, 5)]
    with pytest.raises(ValueError, match="non-monotonic token events"):
        score_steady_concurrency(cohort, 2)
