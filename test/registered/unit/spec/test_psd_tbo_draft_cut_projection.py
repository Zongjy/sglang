from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.psd_tbo.cuda_graph import project_draft_cut
from sglang.srt.speculative.psd_tbo.model import RemoteDraftExecutor


@pytest.mark.parametrize("pilot,repair", [(3, 0), (2, 5), (4, 11), (12, 20)])
def test_bounded_projection_returns_unique_complete_prefixes(pilot, repair):
    limits = torch.tensor([0, 8, 15, 3, 8])
    history = torch.tensor([15, 4, 0, 15, 3])
    rows = torch.arange(1, 76).reshape(5, 15)
    confidence = (torch.arange(76) % 4) / 3
    projected = []

    def head(hidden):
        ids = hidden.squeeze(1)
        projected.append(ids.tolist())
        return ids, confidence[ids]

    tokens, scores, lengths = project_draft_cut(
        rows[..., None], head, limits, history, pilot, repair,
    )
    assert [len(part) for part in projected] == ([pilot, repair] if repair else [pilot])
    chosen = [n for part in projected for n in part]
    assert len(chosen) == len(set(chosen))
    assert sorted(chosen) == sorted(rows[tokens != 0].tolist())
    assert (lengths <= limits).all()
    known = torch.arange(rows.shape[1])[None, :] < lengths[:, None]
    torch.testing.assert_close(tokens[known], rows[known])
    torch.testing.assert_close(scores[known], confidence[rows[known]])
    assert not tokens[~known].any()
    assert not scores[~known].any()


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
        draft_cut_budget=[32, 32], probe_limits=[12] * 4, probe_history=[0] * 4,
    )
    assert response["draft_cut_budget"] == [0, 0]
    assert response["draft_candidate_limits"] == [12] * 4
    assert response["confidence"] == [[1] * 15] * 4
    assert response["draft_cut_counts"]["projected_rows"] == 60
    assert output["candidates"].shape == (4, 16)
