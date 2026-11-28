from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.psd_tbo.cuda_graph import project_bounded_draft_cut
from sglang.srt.speculative.psd_tbo.model import RemoteDraftExecutor


def test_worker_reports_actual_dense_arm_if_budget_exceeds_remaining_output():
    device = torch.device("cpu")
    worker = SimpleNamespace(
        device=device, window=16, mask=0, embedding=torch.zeros(16, 2),
        bounded_head=SimpleNamespace(supports=lambda *_: True), bounded_graph=object(),
        dense_graph=object(), runner=SimpleNamespace(decode_cuda_graph_runner=None),
        last_graph=False,
        forward=lambda **_: SimpleNamespace(hidden_states=torch.zeros(64, 2)),
        draft_head=SimpleNamespace(compute=lambda _: (
            torch.ones(4, 15, dtype=torch.int64), torch.ones(4, 15),
        )),
    )
    response, output = RemoteDraftExecutor.propose(
        worker, list(range(4)), [0] * 4, torch.zeros(4, dtype=torch.int64),
        draft_cut_budget=[32, 32], draft_cut_k=24, probe_limits=[12] * 4, probe_history=[0] * 4,
    )
    assert response["draft_cut_budget"] == [0, 0]
    assert response["draft_candidate_limits"] == [12] * 4
    assert response["confidence"] == [[1] * 15] * 4
    assert response["draft_cut_counts"]["projected_rows"] == 60
    assert output["candidates"].shape == (4, 16)


@pytest.mark.parametrize(
    "confidence, budget, expected_repairs",
    [(0.0, 4, 10), (0.5, 4, 0), (0.5, 0, 0)],
)
def test_threshold_repair_keeps_only_legal_prefixes_and_ignores_padding(
    confidence, budget, expected_repairs
):
    # A legal cap of 0 represents an anchor-only request near its output limit.
    limits = torch.tensor([0, 15, 14, 12, 10])
    history = torch.tensor([15, 13, 0, 11, 4])
    rows = torch.arange(1, 76).view(5, 15)
    pilot, repair = 32, 32
    projected = []

    def head(hidden):
        ids = hidden.squeeze(1)
        projected.append(ids.clone())
        scores = torch.full(ids.shape, confidence, dtype=torch.float32)
        # A dummy head output must never leak into the response.
        scores[ids == 0] = 1.0
        return torch.where(ids == 0, 1000, ids), scores

    tokens, scores, lengths, repairs = project_bounded_draft_cut(
        rows[..., None], head, limits, history, budget, pilot, repair
    )

    assert [part.numel() for part in projected] == [pilot, repair]
    real_seed = projected[0][projected[0] != 0]
    # Each nonempty request has room for the first successor to its seed.
    assert real_seed.numel() == budget + 4
    assert len(set(real_seed.tolist())) == real_seed.numel()
    real_repairs = projected[1][projected[1] != 0]
    assert real_repairs.numel() == expected_repairs <= 2 * len(limits)
    assert len(set(real_repairs.tolist())) == expected_repairs
    assert set(real_seed.tolist()).isdisjoint(real_repairs.tolist())
    assert repairs.tolist() == torch.bincount(
        (real_repairs - 1) // rows.shape[1], minlength=len(limits)
    ).tolist()
    assert lengths.sum().item() == real_seed.numel() + expected_repairs
    assert bool(torch.all(lengths <= limits))
    known = torch.arange(rows.shape[1])[None, :] < lengths[:, None]
    assert torch.equal(tokens[known], rows[known])
    torch.testing.assert_close(scores[known], torch.full_like(scores[known], confidence))
    assert not tokens[~known].any()
    assert not scores[~known].any()
