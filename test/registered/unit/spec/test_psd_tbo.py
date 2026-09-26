"""Decision tests use known costs, independent of model execution."""

import math
import unittest

from sglang.srt.speculative.psd_tbo.dcut import PROFILE_FORMAT, CostModel


def costs(draft_ms=2.4):
    return dict(
        format=PROFILE_FORMAT,
        verify=[
            dict(batch_size=1, context=100, length=k, milliseconds=k)
            for k in range(1, 5)
        ],
        draft=[
            dict(batch_size=1, context=100, length=k, milliseconds=draft_ms)
            for k in [1, 4]
        ],
        overlap_draft=[
            dict(batch_size=1, context=100, length=k, milliseconds=draft_ms)
            for k in [1, 4]
        ],
    )


class PSDAutoTest(unittest.TestCase):
    def test_interpolates_batch_context_and_verification_length(self):
        rows = [
            dict(batch_size=b, context=c, length=k, milliseconds=b + c * 0.01 + k * 0.5)
            for b in [2, 4]
            for c in [100, 300]
            for k in [1, 4]
        ]
        model = CostModel(
            dict(format=PROFILE_FORMAT, verify=rows, draft=rows, overlap_draft=rows)
        )
        self.assertAlmostEqual(model.predict("verify", 3, 200, 2.5), 6.25)

    def test_maximizes_mat_per_verify_with_overlap_constraint(self):
        choice = CostModel(costs()).select(
            [[0.9, 0.8, 0.7]], [4], 100, (1, 100, 1), margin=1
        )
        # k=2 has better MAT/V but cannot cover D=2.4. k=3 beats k=4.
        self.assertEqual(choice["keep"], [3])
        self.assertTrue(choice["feasible"])
        self.assertAlmostEqual(choice["expected_mat"], 1 + 0.9 + 0.9 * 0.8)
        self.assertEqual(choice["reason"], "feasible")

    def test_infeasible_is_explicit_and_uses_pipeline_period(self):
        choice = CostModel(costs(10)).select([[0.9, 0.8, 0.7]], [4], 100, (1, 100, 1))
        self.assertEqual(choice["keep"], [4])
        self.assertFalse(choice["feasible"])
        self.assertEqual(choice["reason"], "no_feasible_budget")

    def test_rpc_cost_tracks_candidate_verify_instead_of_full_window(self):
        profile = costs(1.5)
        profile["overlap_draft"] = [
            dict(batch_size=1, context=100, length=k, milliseconds=k + 0.1)
            for k in range(1, 5)
        ]
        choice = CostModel(profile).select(
            [[0.9, 0.8, 0.7]], [4], 100, (1, 100, 1), margin=1
        )
        # All RPCs finish after verify, but k=2 has the best achievable rate.
        # Charging every budget the k=4 RPC time would incorrectly select k=4.
        self.assertEqual(choice["keep"], [2])
        self.assertEqual(choice["reason"], "no_feasible_budget")
        self.assertAlmostEqual(choice["estimated_draft_ms"], 2.1)

    def test_no_peer_does_not_impose_fictitious_overlap(self):
        choice = CostModel(costs()).select([[0.9, 0.8, 0.7]], [4], 100, None)
        self.assertEqual(choice["keep"], [1])
        self.assertEqual(choice["estimated_draft_ms"], 0)
        self.assertEqual(choice["reason"], "no_peer")

    def test_final_token_limits_and_prefix_closed_ties(self):
        choice = CostModel(costs(10)).select(
            [[1, 1, 1], [1, 1, 1]], [1, 3], 100, (2, 100, 1)
        )
        self.assertEqual(choice["keep"], [1, 3])
        self.assertEqual(choice["candidate_count"], 3)
        self.assertEqual(choice["expected_mat"], 2)

    def test_real_observations_update_cost_not_mat(self):
        model = CostModel(costs())
        before = model.predict("verify", 1, 100, 2)
        model.observe("verify", 1, 100, 2, 4)
        self.assertGreater(model.predict("verify", 1, 100, 2), before)
        self.assertAlmostEqual(model.predict("draft", 1, 100, 2), 2.4)
        self.assertTrue(model.outside_profile("draft", 1, 100, 2048))

    def test_graph_costs_charge_padding_and_fill_the_same_bucket(self):
        profile = costs(0.5)
        profile["verify_graph_tokens"] = [2, 4]
        model = CostModel(profile)
        choice = model.select([[0.9, 0.01, 0.01]], [4], 100, None)
        self.assertEqual(choice["keep"], [2])
        self.assertEqual(choice["verify_graph_tokens"], 2)
        self.assertEqual(choice["estimated_verify_ms"], 2)
        # A final one-token request still executes two graph positions.
        last = model.select([[0.9, 0.8, 0.7]], [1], 100, None)
        self.assertEqual(last["keep"], [1])
        self.assertEqual(last["verify_graph_tokens"], 2)
        with self.assertRaisesRegex(ValueError, "capacity"):
            model.executed_positions(5)

    def test_rejects_serial_sps_table_and_invalid_measurements(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            CostModel(dict(bias_seconds=0.001))
        invalid = costs()
        invalid["verify"][0]["milliseconds"] = math.nan
        with self.assertRaises(ValueError):
            CostModel(invalid)
        with self.assertRaises(ValueError):
            CostModel(costs()).select([[math.nan, 0.5, 0.5]], [4], 100, None)


import unittest
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from sglang.srt.speculative.psd_tbo.model import NativeExecutor, TargetExecutor
from sglang.srt.speculative.psd_tbo.scheduler import (
    TwoMicroBatchScheduler,
    merge_batches,
    select_batch,
)


def batch(ids, counts, values):
    bonus = torch.tensor([10 + i for i in ids])
    return dict(
        ids=ids,
        prefix=list(counts),
        output=[[int(t)] for t in bonus],
        bonus=bonus,
        packet=dict(op="draft", request_ids=ids, starts=[0] * len(ids), counts=counts),
        tensors=dict(features=torch.tensor(values).reshape(-1, 1), bonus=bonus),
    )


class OnlineDFlashTest(unittest.TestCase):
    def test_other_microbatch_is_dispatched_before_verify_for_each_dcut_mode(self):
        for mode in ("off", "fixed", "auto"):
            with self.subTest(dcut=mode):
                client = MagicMock()
                executor = SimpleNamespace(request_count=2, device="cpu")
                scheduler = TwoMicroBatchScheduler(
                    executor,
                    client,
                    SimpleNamespace(
                        block_size=4, dcut=mode, dcut_ratio=0.5, auto_overlap_margin=1
                    ),
                    0,
                    Queue(),
                )
                scheduler.batches = [batch([0], [2], [1, 2]), batch([1], [2], [3, 4])]
                scheduler.members = {
                    i: dict(
                        rid=str(i),
                        limit=100,
                        tokens=[1, 2],
                        verify_ct=0,
                        correct=0,
                        kept=0,
                    )
                    for i in range(2)
                }
                if mode == "auto":
                    scheduler.cost = CostModel(costs())
                self.assertTrue(scheduler.dispatch())
                self.assertEqual(scheduler.pending_lane, 0)
                scheduler.accept_ready(
                    (
                        dict(
                            confidence=[[0.9, 0.8, 0.7]],
                            target_rpc_start_ns=0,
                            target_rpc_end_ns=2400000,
                        ),
                        [[10, 11, 12, 13]],
                    )
                )
                self.assertTrue(scheduler.dispatch())

                def verify(lane, keep, candidates):
                    self.assertEqual(scheduler.pending_lane, 1)
                    self.assertEqual(client.submit.call_count, 2)
                    self.assertEqual(lane["ids"], [0])
                    if mode == "off":
                        self.assertEqual(keep, [4])
                    elif mode == "fixed":
                        self.assertEqual(keep, [2])
                    return dict(
                        verify_wall_ms=3,
                        verify_graph_tokens=sum(keep),
                        per_request_commits=[1],
                        per_request_keep=keep,
                    )

                executor.verify = verify
                with patch(
                    "sglang.srt.speculative.psd_tbo.scheduler.shared",
                    side_effect=lambda value, rank: value,
                ):
                    self.assertTrue(scheduler.verify())
                self.assertEqual(scheduler.turn, 1)
                self.assertIsNone(scheduler.ready[0])

    def test_kv_grows_and_recycles_within_smaller_physical_pool(self):
        class Allocator:
            def __init__(self):
                self.free_ids = set(range(1, 193))

            def alloc(self, count):
                if count > len(self.free_ids):
                    return None
                ids = sorted(self.free_ids)[:count]
                self.free_ids.difference_update(ids)
                return torch.tensor(ids)

            def free(self, ids):
                values = ids.tolist()
                assert not self.free_ids.intersection(values)
                self.free_ids.update(values)

            def available_size(self):
                return len(self.free_ids)

        allocator = Allocator()
        executor = NativeExecutor.__new__(NativeExecutor)
        executor.capacity, executor.rows = 128, [0, 1]
        executor.mapping = torch.empty((2, 128), dtype=torch.int64)
        executor.allocation_lengths = [0, 0]
        table = torch.zeros((2, 128), dtype=torch.int32)
        executor.runner = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            req_to_token_pool=SimpleNamespace(req_to_token=table),
        )
        executor.ensure_capacity([0, 1], [10, 65])
        prefix = table[0, :10].clone()
        self.assertEqual(executor.allocation_lengths, [64, 128])
        with self.assertRaisesRegex(RuntimeError, "KV pool exhausted"):
            executor.ensure_capacity([0], [90])
        executor.release([1])
        executor.ensure_capacity([0], [90])
        self.assertTrue(torch.equal(prefix, table[0, :10]))
        self.assertEqual(executor.allocation_lengths, [128, 0])
        executor.release([0, 1])
        self.assertEqual(allocator.available_size(), 192)

    def test_remove_and_admit_preserves_feature_segments(self):
        original = batch([0, 1, 2], [2, 3, 1], [10, 11, 20, 21, 22, 30])
        selected = select_batch(original, [2, 0])
        self.assertEqual(selected["ids"], [2, 0])
        self.assertEqual(
            selected["tensors"]["features"].flatten().tolist(), [30, 10, 11]
        )
        merged = merge_batches(selected, batch([1], [2], [40, 41]))
        self.assertEqual(merged["packet"]["request_ids"], [2, 0, 1])
        self.assertEqual(merged["packet"]["counts"], [1, 2, 2])
        self.assertEqual(
            merged["tensors"]["features"].flatten().tolist(), [30, 10, 11, 40, 41]
        )

    def test_single_token_requests_release_slots_without_draft(self):
        executor = SimpleNamespace(request_count=3)
        executor.release = MagicMock()
        executor.prefill = lambda ids, prompts: batch(
            ids, [len(p) for p in prompts], [t for p in prompts for t in p]
        )
        events = Queue()
        scheduler = TwoMicroBatchScheduler(
            executor, None, SimpleNamespace(block_size=4), 0, events
        )
        for wave in range(2):
            scheduler.controls(
                [
                    dict(type="request", rid=f"{wave}-{i}", tokens=[3, 4], limit=1)
                    for i in range(5)
                ]
            )
            while scheduler.prefill():
                self.assertFalse(scheduler.dispatch())
            self.assertFalse(scheduler.members)
            self.assertEqual(sorted(scheduler.free[0] + scheduler.free[1]), [0, 1, 2])
        self.assertEqual(events.qsize(), 10)
        for _ in range(10):
            event = events.get_nowait()
            self.assertEqual(len(event["output_ids"]), 1)
            self.assertEqual(event["meta_info"]["finish_reason"]["length"], 1)

    def test_draft_host_plan_includes_window_but_device_keeps_prefix(self):
        executor = TargetExecutor.__new__(TargetExecutor)
        executor.window, executor.device = 16, "cpu"
        executor.graph_enabled = False
        executor.geometry = MagicMock(
            return_value=(torch.tensor([1, 2]), torch.arange(32), torch.arange(32))
        )
        executor.runner = SimpleNamespace(
            forward=MagicMock(
                return_value=SimpleNamespace(
                    can_run_graph=False, logits_output=SimpleNamespace()
                )
            )
        )
        executor.forward(
            ids=[0, 1],
            starts=[512, 1023],
            counts=[16, 16],
            tokens=torch.zeros(32, dtype=torch.int64),
            draft=True,
        )
        batch = executor.runner.forward.call_args.args[0]
        self.assertEqual(batch.seq_lens.tolist(), [512, 1023])
        self.assertEqual(batch.seq_lens_cpu.tolist(), [528, 1039])
        self.assertEqual(batch.seq_lens_sum, 1567)

    def test_verify_grid_accepts_native_eager_runner(self):
        executor = TargetExecutor.__new__(TargetExecutor)
        executor.runner = SimpleNamespace(decode_cuda_graph_runner=SimpleNamespace())
        self.assertEqual(executor.verify_graph_grid(), [])
        executor.runner.decode_cuda_graph_runner = None
        self.assertEqual(executor.verify_graph_grid(), [])
        executor.runner.decode_cuda_graph_runner = SimpleNamespace(
            capture_num_tokens=[16, 32]
        )
        self.assertEqual(executor.verify_graph_grid(), [16, 32])

    def test_verify_clamps_each_request_before_forward(self):
        executor = TargetExecutor.__new__(TargetExecutor)
        executor.window, executor.device = 4, "cpu"
        executor.last_graph, executor.last_graph_tokens = False, 4
        lane = batch([0, 1], [2, 3], [1, 2, 3, 4, 5])
        lane["output"] = [[10], [11, 21]]
        lane["bonus"] = torch.tensor([10, 21])
        lane["output_limits"] = [2, 5]  # Different remaining lengths in one batch.
        predictions = torch.tensor([11, 22, 23, 24])
        executor.forward = MagicMock(
            return_value=SimpleNamespace(
                next_token_logits=torch.nn.functional.one_hot(predictions, 30).float(),
                hidden_states=torch.arange(8).reshape(4, 2),
            )
        )
        with patch("torch.cuda.current_stream"):
            trace = executor.verify(
                lane, [4, 4], torch.tensor([[10, 11, 12, 13], [21, 22, 23, 24]])
            )
        self.assertEqual(executor.forward.call_args.kwargs["counts"], [1, 3])
        self.assertEqual(lane["output"], [[10, 11], [11, 21, 22, 23, 24]])
        self.assertEqual(lane["prefix"], [3, 6])
        self.assertEqual(trace["per_request_commits"], [1, 3])


if __name__ == "__main__":
    unittest.main()
