import unittest

import torch


class NativeBoundaryProbeTest(unittest.TestCase):
    def test_boundary_rows_follow_current_k_and_membership(self):
        from sglang.srt.speculative.dflash_draft_probe import boundary_probe_rows

        def counts(prior, k, d=5):
            rows = boundary_probe_rows(torch.tensor(prior, dtype=torch.long), k, d)
            return torch.bincount(rows // d, minlength=len(prior)).tolist()

        self.assertEqual(counts([5, 1, 0], 6), [5, 2, 1])
        self.assertEqual(counts([2, 2, 2], 6), [3, 3, 3])
        self.assertEqual(counts([-1, -1, -1], 2), [2, 2, 1])
        self.assertEqual(counts([0, 1, 5], 6), [1, 2, 5])
        self.assertEqual(counts([5, 1, 0], 0), [1, 1, 1])


class CertifiedActiveFrontierProbeTest(unittest.TestCase):
    def test_active_frontier_stays_prefix_closed_and_positive_swap_only(self):
        from sglang.srt.speculative.dflash_draft_probe import (
            boundary_probe_rows,
            impute_tail_confidence,
            project_bounded_boundaries,
        )

        batch, depth = 9, 15
        hidden = torch.arange(batch * depth).reshape(batch, depth, 1)
        generator = torch.Generator().manual_seed(78)
        history = torch.randint(-1, depth + 1, (batch,), generator=generator)
        for confidence in (
            torch.zeros(batch * depth),
            torch.ones(batch * depth),
            torch.rand(batch * depth, generator=generator),
        ):
            for budget in (None, 0, 1, batch, 5 * batch, batch * depth - 1, batch * depth):
                calls = []

                def project(rows):
                    calls.append(rows.shape[0])
                    row_ids = rows[:, 0]
                    return row_ids + 1, confidence[row_ids]

                ids, measured, counts = project_bounded_boundaries(
                    hidden, project, budget, history,
                )
                known = measured >= 0
                minimum = batch * depth if budget is None else budget
                self.assertGreaterEqual(known.sum().item(), minimum)
                self.assertFalse((known[:, 1:] & ~known[:, :-1]).any())
                self.assertTrue(torch.equal(ids[known], (hidden[:, :, 0] + 1)[known]))
                self.assertLessEqual(len(calls), 2)
                self.assertEqual(sum(calls), counts["evaluated_rows"])
                forecast = impute_tail_confidence(measured, known)
                self.assertTrue(torch.equal(forecast[known], measured[known]))
                if counts["active_steps"]:
                    seed = boundary_probe_rows(history, budget, depth).numel()
                    self.assertEqual(counts["evaluated_rows"], seed + counts["repair_rows"])

    def test_cost_aware_repair_skips_when_head_cost_exceeds_gain(self):
        from sglang.srt.speculative.dflash_draft_probe import project_bounded_boundaries

        batch, depth = 4, 8
        hidden = torch.arange(batch * depth).reshape(batch, depth, 1)
        history = torch.tensor([0, 3, 3, 3], dtype=torch.long)
        # Req 0 is bursty (0.98), reqs 1..3 are weak (0.2) -> positive swap gain exists!
        conf = torch.tensor([0.98] * depth + [0.2] * (3 * depth))

        def project(rows):
            ids = rows[:, 0]
            return ids + 1, conf[ids]

        # Expensive head (100ms vs 10ms step) -> cost model skips Stage 2 (R* = 0)!
        _, _, counts_skip = project_bounded_boundaries(
            hidden, project, 6, history,
            head_cost_fn=lambda r: 100.0, step_time_ms=10.0, capacities=(4, 8, 16),
        )
        self.assertEqual(counts_skip["repair_rows"], 0)

        # Cheap head (0.1ms vs 10ms step) -> cost model runs Stage 2 (R* > 0)!
        _, _, counts_run = project_bounded_boundaries(
            hidden, project, 6, history,
            head_cost_fn=lambda r: 0.1, step_time_ms=10.0, capacities=(4, 8, 16),
        )
        self.assertGreater(counts_run["repair_rows"], 0)

    def test_unprojected_zero_confidence_cannot_win_ties(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.srt.speculative.dflash_dcut import DFlashDcutPlanner

        with patch(
            "sglang.srt.speculative.dflash_dcut.load_sps_table_from_path",
            return_value=object(),
        ):
            planner = DFlashDcutPlanner(mode="auto", window=5, table_path="test")
        confidence = torch.zeros(2, 4)
        forecast = torch.tensor([[0.0] * 4, [0.0, 0.2, 0.2, 0.2]])
        layout = planner.plan(
            confidence=confidence,
            model_runner=SimpleNamespace(decode_cuda_graph_runner=None),
            staged_budget=4,
            projected_lens=torch.tensor([4, 1]),
            staging_confidence=forecast,
        )
        self.assertEqual(layout.verify_lens.tolist(), [4, 2])
        self.assertEqual(layout.total_verify_tokens, 6)
        torch.testing.assert_close(planner._staged_confidence, forecast)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA graph replay")
class NativeBoundaryGraphTest(unittest.TestCase):
    def test_fused_ids_and_confidence(self):
        from sglang.srt.speculative.draft_distribution_confidence import (
            greedy_tokens_and_confidence, max_probability,
        )
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            x = torch.randn(11, 8205, device="cuda", dtype=dtype)[:, :-2]
            x[0].fill_(1)
            x[1, [7, 4097]] = 100
            x[2, [4100, 8200]] = torch.nan
            x[3].fill_(-torch.inf)
            x[4, [4098, 8100]] = torch.inf
            ids, q = greedy_tokens_and_confidence(x)
            self.assertTrue(torch.equal(ids, x.argmax(-1)))
            torch.testing.assert_close(q, max_probability(x, gamma=1),
                                       rtol=0, atol=0, equal_nan=True)

    def test_bounded_graph_matches_eager(self):
        from sglang.srt.speculative.dflash_draft_probe import project_bounded_boundaries
        from sglang.srt.speculative.dflash_probe_graph import DFlashProbeGraphs
        from sglang.srt.speculative.draft_distribution_confidence import (
            greedy_tokens_and_confidence,
        )

        class IdentityHead:
            def compute_base_logits(self, hidden):
                return hidden, None

        depth, width = 7, 32
        graphs = DFlashProbeGraphs(
            IdentityHead(), 9, depth, (8, 16, 32, 48, 63), width,
            torch.float32, "cuda",
        )
        self.assertTrue(all(ms > 0 for ms in graphs.head_ms.values()))
        for batch in (9, 3, 1, 7, 9):
            hidden = torch.randn(batch, depth + 1, width, device="cuda")[:, 1:]
            hidden[::3].fill_(0)
            history = torch.randint(-1, depth + 1, (batch,), device="cuda")
            for budget in (None, 0, 1, 3 * batch, batch * depth - 1, batch * depth):
                eager_ids, eager_q, _ = project_bounded_boundaries(
                    hidden, greedy_tokens_and_confidence, budget, history,
                )
                graph_ids, graph_q, counts = graphs.project(hidden, budget, history)
                torch.testing.assert_close(graph_q, eager_q, rtol=0, atol=0)
                known = eager_q >= 0
                self.assertTrue(torch.equal(graph_ids[known], eager_ids[known]))
                self.assertGreaterEqual(counts["projected_rows"], counts["evaluated_rows"])
                self.assertEqual(counts["evaluated_rows"], known.sum().item())
                saved = graph_q.clone()
                graphs.project(hidden, None, history)
                self.assertTrue(torch.equal(graph_q, saved))
