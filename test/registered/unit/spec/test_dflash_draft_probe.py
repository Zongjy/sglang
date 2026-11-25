import unittest

import torch

from sglang.srt.speculative.dflash_draft_probe import (
    probe_plan, project_prefixes,
)


def selected(q, limits, k, precision):
    scores = q.to(precision).cumprod(1)
    legal = torch.arange(q.shape[1])[None, :] < torch.tensor(limits)[:, None]
    return scores.masked_fill(~legal, -1).T.flatten().argsort(descending=True, stable=True)[:k]


class DraftProbeTest(unittest.TestCase):
    def test_certification_and_accounting(self):
        batch, depth = 43, 15
        n = batch * depth
        ix = torch.arange(n).reshape(batch, depth, 1)
        gen = torch.Generator().manual_seed(13)
        history = torch.randint(0, depth + 1, (batch,), generator=gen)
        for tp in (torch.float32, torch.float64):
            for prob in (torch.rand(n, generator=gen), torch.ones(n), torch.zeros(n)):
                for limits in ([15] * batch, [i % 16 for i in range(batch)], [0] * batch):
                    k = min(4 * batch, sum(limits))
                    projected = []
                    def head(rows):
                        projected.append(len(rows))
                        return rows[:, 0] + 7, prob[rows[:, 0]]
                    ids, q, counts = project_prefixes(
                        ix, head, k, 6, history, limits=limits,
                        native_fp32=tp == torch.float32)
                    expected = selected(prob.view(batch, depth), limits, k, tp)
                    actual = selected(q, limits, k, tp)
                    self.assertTrue(torch.equal(expected, actual))
                    self.assertTrue(torch.equal(ids.T.flatten()[actual], (ix[:, :, 0]+7).T.flatten()[actual]))
                    self.assertTrue(torch.equal(prob.view(batch, depth).T.flatten()[actual], q.T.flatten()[actual]))
                    self.assertEqual(counts["projected_rows"], sum(projected))
                    self.assertLessEqual(counts["evaluated_rows"], n)

    def test_plans(self):
        self.assertEqual(probe_plan("4:6", 15), (4, 6))
        for spec in ("0:1", "8:4", "16:16", "-1:0", "auto"):
            with self.assertRaises(ValueError):
                probe_plan(spec, 15)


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

    def test_current_allocation_and_next_native_budget(self):
        from sglang.srt.speculative.dflash_draft_probe import project_dcut_boundaries

        gen = torch.Generator().manual_seed(933)
        for b,d in [(1, 5), (7, 8), (19, 15), (64, 15)]:
            n = b*d
            hidden = torch.arange(n).reshape(b,d,1)
            history = torch.randint(-1, d+1, (b,), generator=gen)
            qvals = [torch.rand(n, generator=gen), torch.rand(n, generator=gen).round(),
                     torch.rand(n, generator=gen)*.1+.899, torch.zeros(n), torch.ones(n)]
            rates = [torch.ones(n+1, dtype=torch.float64),
                     1/(1+torch.arange(n+1, dtype=torch.float64).div(b,rounding_mode="floor")*.4),
                     1/(1+torch.rand(n+1, generator=gen, dtype=torch.float64))]
            def next_budget(q, rate):
                scores = q.float().cumprod(1).flatten().double().sort(descending=True).values
                return int(((b+torch.nn.functional.pad(scores.cumsum(0), (1,0))) * rate).argmax())
            for q in qvals:
                gold = q.reshape(b,d)
                for rate in rates:
                    for k in {0, 1, b, n//2, n-1, n}:
                        calls = []
                        def project(rows):
                            calls.append(len(rows))
                            return rows[:,0]+9, q[rows[:,0]]
                        ids, measured, st = project_dcut_boundaries(hidden,project,k,history,rate)
                        ix = selected(gold, [d]*b, k, torch.float32)
                        self.assertTrue(torch.equal(ix, selected(measured, [d]*b, k, torch.float32)))
                        self.assertTrue(torch.equal((hidden[:,:,0]+9).T.flatten()[ix], ids.T.flatten()[ix]))
                        self.assertTrue(torch.equal(gold.T.flatten()[ix], measured.T.flatten()[ix]))
                        self.assertEqual(next_budget(gold,rate),next_budget(measured,rate))
                        self.assertEqual(sum(calls),st["projected_rows"])
                        self.assertLessEqual(sum(calls),n)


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

    def test_graph_reuse_across_shapes_and_histories(self):
        from sglang.srt.speculative.dflash_probe_graph import DFlashProbeGraphs
        from sglang.srt.speculative.draft_distribution_confidence import max_probability
        from sglang.srt.speculative.dflash_draft_probe import boundary_probe_rows
        from sglang.srt.speculative.dflash_dcut import ScheduleVerifyLensTopk
        from sglang.srt.speculative.dspark_components.dspark_planner import DSparkScheduleConfig

        class IdentityHead:
            def compute_base_logits(self, hidden):
                return hidden, None

        d = 7
        cfg = DSparkScheduleConfig(gamma=d, survival_eps=0)
        graphs = DFlashProbeGraphs(IdentityHead(), 17, d, (8, 16, 32, 48, 64, 96, 119),
                                   33, torch.float32, "cuda")
        for b in (17, 9, 1, 12, 17):
            n = b*d
            hidden = torch.randn(b, d+1, 33, device="cuda")[:, 1:]
            hidden[::3].fill_(0)
            ids = hidden.argmax(-1)
            gold = max_probability(hidden.reshape(n, 33), gamma=1).view(b, d)
            rates = (torch.rand(n+1, dtype=torch.float64, device="cuda")+1).reciprocal()
            hist = torch.randint(-1, d+1, (b,), device="cuda")
            def price(q):
                ranked = q.cumprod(1).flatten().sort(descending=True).values
                return ((torch.nn.functional.pad(ranked.double().cumsum(0), (1,0))+b)*rates).argmax()
            for k in (None, 0, b, n//2, n-1, n):
                out, q, st = graphs.project(hidden, k, hist, rates)
                if k is None or k == n:
                    self.assertTrue(torch.equal(out, ids))
                    self.assertTrue(torch.equal(q, gold))
                else:
                    lens = ScheduleVerifyLensTopk.torch(confidence=gold, budget=k, cfg=cfg)
                    mask = torch.arange(1,d+1,device="cuda")[None,:] < lens[:,None]
                    self.assertTrue(torch.equal(lens, ScheduleVerifyLensTopk.torch(
                        confidence=q, budget=k, cfg=cfg)))
                    self.assertTrue(torch.equal(out[mask], ids[mask]))
                    self.assertTrue(torch.equal(q[mask], gold[mask]))
                    self.assertEqual(st["evaluated_rows"]-st["repair_rows"],
                                     boundary_probe_rows(hist,k,d).numel())
                self.assertEqual(price(q).item(), price(gold).item())
                self.assertLessEqual(st["evaluated_rows"], n)
                self.assertGreaterEqual(st["projected_rows"], st["evaluated_rows"])
                saved = q.clone()
                graphs.project(hidden, n, hist, rates)
                self.assertTrue(torch.equal(saved, q))
