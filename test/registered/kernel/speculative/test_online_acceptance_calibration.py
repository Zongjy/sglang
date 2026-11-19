"""CUDA checks against independent dense, float64 logistic calculations.

Run with pytest on one free GPU; the serving smoke test separately exercises TP2.
"""

import unittest

import torch

from sglang.srt.speculative.online_acceptance_calibration import (
    OnlineAcceptanceCalibrator,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestOnlineAcceptanceCalibration(unittest.TestCase):
    def test_tempered_and_sharded_logits_match_full_distribution(self):
        from sglang.srt.speculative.dflash_dcut import MaxProbConfidence
        from sglang.srt.speculative.dflash_worker_v2 import reduce_draft_lm_head

        torch.manual_seed(19)
        hidden = torch.randn(3, 4, device="cuda")
        weight = torch.randn(18, 4, device="cuda")
        temp = torch.tensor([1.0, 0.7, 1.3], device="cuda")
        sampled = torch.tensor([False, True, True], device="cuda")
        source = MaxProbConfidence(log_prob=True)
        aux = []
        for shard in weight.chunk(2):
            _, _, amax, lse = reduce_draft_lm_head(
                hidden,
                shard,
                chunk=5,
                with_logsumexp=True,
                temperatures=temp,
                gumbel_mask=sampled,
                gumbel_noise=torch.full((3, 9), 0.5, device="cuda"),
                temper_confidence=True,
            )
            aux.append(torch.cat((amax, lse)))
        expected = (hidden @ weight.T / temp[:, None]).log_softmax(-1).amax(-1)
        torch.testing.assert_close(source.finalize(torch.cat(aux), 3), expected)
        raw = hidden @ weight.T
        legacy = MaxProbConfidence()
        torch.testing.assert_close(
            legacy.finalize(legacy.local(None, raw), 3), raw.softmax(-1).amax(-1)
        )

    def test_log_odds_and_censored_labels(self):
        c = OnlineAcceptanceCalibrator(4, "cuda")
        q = torch.tensor([[0.2, 0.5, 0.9, 1.0]] * 4, device="cuda")
        p = c.predict(q.log())
        expected = torch.sigmoid(
            0.5 * torch.tensor([-1.38629436, 0, 2.19722458, 40], device="cuda") - 0.2
        )
        torch.testing.assert_close(p, expected.expand_as(p), atol=1e-6, rtol=1e-6)
        # Anchor-only; all admitted drafts accepted; first rejection at zero;
        # two accepts then a verified rejection. Later positions are unobserved.
        c.observe(
            torch.tensor([0, 2, 0, 2], device="cuda", dtype=torch.int32),
            torch.tensor([1, 3, 5, 5], device="cuda", dtype=torch.int32),
        )
        torch.testing.assert_close(
            c.stats[:, 5], torch.tensor([3.0, 2.0, 1.0, 0.0], device="cuda")
        )
        self.assertEqual(c.steps, 1)
        self.assertEqual(c.refits, 0)

    def test_newton_update_matches_dense_reference(self):
        torch.manual_seed(42)
        gamma, bs = 7, 137  # Also exercises the second accumulation tile.
        c = OnlineAcceptanceCalibrator(gamma, "cuda")
        c.REFIT_INTERVAL = 1
        q = torch.sigmoid(torch.randn(bs, gamma, device="cuda"))
        p = c.predict(q.log())
        f = c._pending[0].double().cpu()
        pred = p.double().cpu()
        cap = torch.randint(0, gamma + 1, (bs,))
        accepted = torch.minimum(torch.randint(0, gamma + 1, (bs,)), cap)
        design, labels, probs = [], [], []
        counts = torch.zeros(gamma, dtype=torch.float64)
        for i in range(bs):
            for j in range(min(int(cap[i]), int(accepted[i]) + 1)):
                row = torch.zeros(gamma + 1, dtype=torch.float64)
                row[0], row[j + 1] = f[i, j], 1
                design.append(row)
                labels.append(float(j < accepted[i]))
                probs.append(pred[i, j])
                counts[j] += 1
        x = torch.stack(design)
        pp = torch.tensor(probs, dtype=torch.float64)
        residual = torch.tensor(labels, dtype=torch.float64) - pp
        h = x.T @ ((pp * (1 - pp))[:, None] * x) + 1e-3 * torch.eye(
            gamma + 1, dtype=torch.float64
        )
        g = x.T @ residual
        full_step = torch.linalg.solve(h, g)
        dw = full_step[0] * counts.sum() / (counts.sum() + 50)
        for _ in range(8):
            if 0.5 + dw > 0:
                break
            dw *= 0.5
        if not torch.isfinite(dw) or 0.5 + dw <= 0:
            dw = torch.tensor(0.0, dtype=torch.float64)
        db = (g[1:] - h[1:, 0] * dw) / h.diag()[1:]
        db *= counts / (counts + 50)
        c.observe(
            accepted.to(device="cuda", dtype=torch.int32),
            (cap + 1).to(device="cuda", dtype=torch.int32),
        )
        torch.testing.assert_close(
            c.slope.cpu().double(), (0.5 + dw).reshape(1), atol=3e-5, rtol=3e-5
        )
        torch.testing.assert_close(
            c.intercepts.cpu().double(), -0.2 + db, atol=3e-5, rtol=3e-5
        )
        self.assertEqual(c.refits, 1)
        self.assertEqual(torch.count_nonzero(c.stats).item(), 0)

    def test_refit_at_100_steps_and_no_request_history_leak(self):
        c = OnlineAcceptanceCalibrator(3, "cuda")
        original = c.intercepts.clone()
        for step in range(100):
            # Each prediction belongs to its current batch; reordering or
            # replacing requests between iterations cannot reuse older labels.
            bs = 1 + step % 4
            c.predict(torch.full((bs, 3), -0.1, device="cuda"))
            c.observe(
                torch.zeros(bs, device="cuda", dtype=torch.int32),
                torch.full((bs,), 4, device="cuda", dtype=torch.int32),
            )
            if step < 99:
                torch.testing.assert_close(c.intercepts, original)
        self.assertEqual(c.refits, 1)
        self.assertLess(c.intercepts[0].item(), original[0].item())
        torch.testing.assert_close(c.intercepts[1:], original[1:])
        c.predict(torch.zeros((1, 3), device="cuda"))
        with self.assertRaisesRegex(RuntimeError, "matching verification"):
            c.predict(torch.zeros((1, 3), device="cuda"))
        c.observe(
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.ones(1, dtype=torch.int32, device="cuda"),
        )

    def test_cpu_gpu_backtracking_and_nonfinite_steps_agree(self):
        import numpy as np
        from sglang.srt.speculative.psd_tbo.online_calibration import (
            OnlineAcceptanceCalibrator as CPUCalibrator,
        )

        for gradient, expected in [(-2., .25), (-1.e6, .5),
                                   (float("inf"), .5), (float("nan"), .5)]:
            cpu = CPUCalibrator(1)
            gpu = OnlineAcceptanceCalibrator(1, "cuda")
            cpu.stats[:] = [[.999, 0., .999, gradient, .2, 50.]]
            gpu.stats.copy_(torch.tensor(cpu.stats, device="cuda", dtype=torch.float32))
            with np.errstate(invalid="ignore"):
                cpu._refit()
            gpu._refit()
            self.assertAlmostEqual(cpu.slope, expected)
            self.assertAlmostEqual(gpu.slope.item(), expected, places=5)
            torch.testing.assert_close(
                gpu.intercepts.cpu(), torch.tensor(cpu.intercepts, dtype=torch.float32)
            )
            self.assertEqual(torch.count_nonzero(gpu.stats).item(), 0)

    def test_cpu_gpu_saturated_fit_recovers(self):
        import numpy as np
        from sglang.srt.speculative.psd_tbo.online_calibration import (
            OnlineAcceptanceCalibrator as CPUCalibrator,
        )

        cpu = CPUCalibrator(1)
        gpu = OnlineAcceptanceCalibrator(1, "cuda")
        cpu.slope = 3.
        gpu.slope.fill_(3.)
        cpu.REFIT_INTERVAL = gpu.REFIT_INTERVAL = 1
        rng = np.random.default_rng(41)
        for _ in range(10):
            x = rng.normal(size=(4096, 1)) * 2
            q = 1 / (1 + np.exp(-x))
            accepted = (rng.random(4096) < 1 / (1 + np.exp(-x[:, 0] + .2))).astype(int)
            cpu.predict(q)
            gpu.predict(torch.tensor(np.log(q), device="cuda", dtype=torch.float32))
            cpu.observe(accepted + 1, np.full(4096, 2))
            gpu.observe(torch.tensor(accepted, device="cuda", dtype=torch.int32),
                        torch.full((4096,), 2, device="cuda", dtype=torch.int32))
            self.assertAlmostEqual(gpu.slope.item(), cpu.slope, places=4)
        self.assertLess(abs(gpu.slope.item() - 1.), .15)

    def test_unobserved_features_do_not_contaminate_statistics(self):
        c = OnlineAcceptanceCalibrator(3, "cuda")
        c.predict(torch.zeros((1, 3), device="cuda"))
        c._pending[0].fill_(float("nan"))
        c._pending[1].fill_(float("nan"))
        c.observe(torch.zeros(1, device="cuda", dtype=torch.int32),
                  torch.ones(1, device="cuda", dtype=torch.int32))
        self.assertEqual(torch.count_nonzero(c.stats).item(), 0)

    def test_empty_and_extreme_probabilities_are_finite(self):
        c = OnlineAcceptanceCalibrator(3, "cuda")
        self.assertEqual(c.predict(torch.empty((0, 3), device="cuda")).numel(), 0)
        p = c.predict(torch.tensor([[float("-inf"), -1e-8, 0]], device="cuda"))
        self.assertTrue(torch.isfinite(p).all().item())
        self.assertTrue(((p >= 0) & (p <= 1)).all().item())
        c.observe(
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.ones(1, dtype=torch.int32, device="cuda"),
        )
        self.assertEqual(torch.count_nonzero(c.stats).item(), 0)


if __name__ == "__main__":
    unittest.main()
