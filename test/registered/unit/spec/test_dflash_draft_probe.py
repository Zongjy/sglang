import unittest

import torch




class CertifiedActiveFrontierProbeTest(unittest.TestCase):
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
