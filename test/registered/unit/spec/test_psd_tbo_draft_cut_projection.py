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


def test_active_frontier_repair_prunes_dead_suffixes_and_repairs_bursty_request():
    # Request 0 has legal=0 (anchor only).
    # Request 1 is bursty: history=0 (Stage 1 probes 1 row) with confidence=0.98.
    # Requests 2, 3, 4 are hard: history=3 with confidence=0.3 -> dead boundary (< threshold).
    limits = torch.tensor([0, 10, 10, 10, 10])
    history = torch.tensor([0, 0, 3, 3, 3])
    rows = torch.arange(1, 51).view(5, 10)
    # Construct row-specific confidence: req 1 gets 0.98, others get 0.30.
    req_conf = torch.tensor([0.0, 0.98, 0.30, 0.30, 0.30])
    projected = []

    def head(hidden):
        ids = hidden.squeeze(1)
        projected.append(ids.clone())
        real = ids > 0
        req_idx = ((ids - 1) // 10).clamp(0, 4)
        scores = torch.where(real, req_conf[req_idx], torch.ones_like(req_idx, dtype=torch.float32))
        return torch.where(real, ids, torch.full_like(ids, 1000)), scores

    tokens, scores, lengths, repairs, swap_stats = project_bounded_draft_cut(
        rows[..., None], head, limits, history, budget=6, pilot=16, repair=8, return_swap_stats=True,
    )
    assert [part.numel() for part in projected] == [16, 8]
    # Request 1 should receive repairs (high frontier survival > weakest top-6 entries from hard reqs).
    assert repairs[1].item() > 0
    # Hard requests (2, 3, 4) have boundary survival 0.3^3 = 0.027 << threshold -> certifiably pruned (0 repairs)!
    assert repairs[2].item() == 0 and repairs[3].item() == 0 and repairs[4].item() == 0
    assert lengths[0].item() == 0
    assert bool(torch.all(lengths <= limits))
    base_gain, demand, _ = swap_stats
    assert demand.item() >= repairs[1].item()
    assert base_gain.item() > 4.0
