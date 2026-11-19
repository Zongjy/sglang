"""Coverage for sparse accept-boundary planning and selection."""

import pytest

from sglang.srt.speculative.psd_tbo.pre_draft import select_branch, top_boundaries
from sglang.srt.speculative.psd_tbo.pre_draft_budget import branch_grid, largest_fitting_budget
from sglang.srt.speculative.psd_tbo.sbo_spectre_draft import anchor_layout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_top_boundaries_fold_unverified_probability_into_final_exit():
    survival = [.8, .7, .55, .1, .05]
    assert top_boundaries(survival, 6, 2) == [4, 1]
    assert top_boundaries(survival, 3, 2) == [3, 1]
    assert top_boundaries([], 1, 2) == [1]


def test_sparse_branches_cannot_read_other_branches_or_rejected_anchors():
    prefix, anchor_cap, masks = 4, 4, 2
    plan = anchor_layout([prefix], [3], anchor_cap, masks, boundaries=[[3, 1]])
    mask = plan["custom_mask"].view(8, 12)
    assert mask[:, :prefix].all()
    assert plan["positions"][0].tolist() == [4, 5, 6, 7, 7, 8, 5, 6]
    assert mask[0, prefix:].nonzero().flatten().tolist() == [0]
    assert mask[1, prefix:].nonzero().flatten().tolist() == [0, 1]
    for row in mask[4:6]:
        assert row[prefix:].nonzero().flatten().tolist() == [0, 1, 2, 4, 5]
    for row in mask[6:]:
        assert row[prefix:].nonzero().flatten().tolist() == [0, 6, 7]


@pytest.mark.parametrize("committed, bonus, expected, repaired", [
    (1, 11, (11, 12, 13), False),
    (3, 99, (99, 32, 33), True),
])
def test_select_by_boundary_id_and_install_true_bonus(committed, bonus, expected, repaired):
    proposed = [[31, 32, 33], [11, 12, 13]]
    scores = [[.5, .6], [.1, .2]]
    boundaries = [3, 1]
    selected = select_branch(proposed, scores, boundaries, committed, bonus)
    assert selected.tokens == expected
    assert selected.confidence == tuple(scores[boundaries.index(committed)])
    assert selected.repaired is repaired
    assert select_branch(proposed, scores, boundaries, 2, 21) is None


def test_overlap_uses_largest_fitting_executable_shape():
    costs = {1: 4, 2: 5, 4: 7, 8: 10, 16: 18}
    assert branch_grid(16, "auto") == list(costs)
    assert branch_grid(16, 3) == [3]
    assert largest_fitting_budget(costs, 16, 8, 1.1) == (4, 4)
    assert largest_fitting_budget(costs, 3, 20, 1.1) == (3, 4)
    assert largest_fitting_budget(costs, 3, 6, 1.1) == (2, 2)
    assert largest_fitting_budget(costs, 16, 4, 1.1) == (0, None)
