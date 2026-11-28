"""Check steady decode scoring from stream events."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmark/spec_dec"))
from benchmark_client import (
    FixedBatchWindow,
    score_fixed_batch,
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
