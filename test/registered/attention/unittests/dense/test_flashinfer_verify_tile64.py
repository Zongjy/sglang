"""Tile64 planning must remain correct across ragged CUDA Graph replays."""

import pytest
import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper
from sglang.srt.layers.attention.flashinfer_verify_tile64 import VerifyTile64Wrapper


@pytest.mark.parametrize("batch_size", [16, 32, 48, 64, 96, 128])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_tile64_ragged_replay(batch_size, graph_mode):
    torch.manual_seed(123)
    device = "cuda"
    stride = 640
    kv = torch.randn(
        batch_size * stride, 2, 1, 4, 128, device=device, dtype=torch.bfloat16
    )
    q = torch.randn(batch_size * 8, 16, 128, device=device, dtype=torch.bfloat16)
    wrappers = []
    for cls in (BatchPrefillWithPagedKVCacheWrapper, VerifyTile64Wrapper):
        kwargs = {}
        if graph_mode:
            kwargs = {
                "use_cuda_graph": True,
                "qo_indptr_buf": torch.zeros(
                    batch_size + 1, dtype=torch.int32, device=device
                ),
                "paged_kv_indptr_buf": torch.zeros(
                    batch_size + 1, dtype=torch.int32, device=device
                ),
                "paged_kv_indices_buf": torch.zeros(
                    batch_size * stride, dtype=torch.int32, device=device
                ),
                "paged_kv_last_page_len_buf": torch.ones(
                    batch_size, dtype=torch.int32, device=device
                ),
            }
        wrappers.append(
            cls(
                torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device),
                "NHD",
                backend="fa2",
                **kwargs,
            )
        )

    def plan(wrapper, lens):
        prefixes = [256 + (i % 16) * 8 for i in range(batch_size)]
        kv_lens = [p + n for p, n in zip(prefixes, lens)]
        qo_indptr = torch.tensor([0] + lens, dtype=torch.int32).cumsum(0).int()
        kv_indptr = torch.tensor([0] + kv_lens, dtype=torch.int32).cumsum(0).int()
        indices = torch.cat(
            [
                torch.arange(i * stride, i * stride + n, dtype=torch.int32)
                for i, n in enumerate(kv_lens)
            ]
        ).cuda()
        wrapper.plan(
            qo_indptr,
            kv_indptr,
            indices,
            torch.ones(batch_size, dtype=torch.int32),
            16,
            4,
            128,
            1,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        return prefixes

    # Same graph token bucket, different per-request lengths. The third layout
    # covers padding rows that exceed the real request window of 16.
    patterns = [
        [8] * batch_size,
        [1, 15] * (batch_size // 2),
        ([31, 1] + [7] * 12 + [6] * 2) * (batch_size // 16),
        [0, 16] * (batch_size // 2),
    ]
    stock, tile64 = wrappers
    plan(tile64, patterns[0])
    tile64.run(q, kv)
    if graph_mode:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            tile64.run(q, kv)
            tile64.run(q, kv)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = tile64.run(q, kv)
        torch.cuda.current_stream().wait_stream(stream)

    for lens in patterns:
        prefixes = plan(stock, lens)
        plan(tile64, lens)
        assert int(tile64._plan_info[3]) == 64
        if graph_mode:
            assert int(stock._plan_info[3]) == 128  # No process-global patch.
            graph.replay()
        else:
            output = tile64.run(q, kv)
        reference = stock.run(q, kv)
        torch.testing.assert_close(output, reference, atol=2e-3, rtol=1e-2)

        # Independent dense FP32 oracle for a nonempty request, including a
        # >16-row query. Causal alignment uses the existing prefix length.
        idx = next(i for i, n in enumerate(lens) if n)
        n, prefix = lens[idx], prefixes[idx]
        offset = sum(lens[:idx])
        query = q[offset : offset + n].float().transpose(0, 1)
        cache = kv[idx * stride : idx * stride + prefix + n]
        key = cache[:, 0, 0].float().repeat_interleave(4, dim=1).transpose(0, 1)
        value = cache[:, 1, 0].float().repeat_interleave(4, dim=1).transpose(0, 1)
        scores = query @ key.transpose(-2, -1) / 128**0.5
        mask = torch.arange(prefix + n, device=device)[None, :] > (
            prefix + torch.arange(n, device=device)[:, None]
        )
        dense = (scores.masked_fill(mask, -torch.inf).softmax(-1) @ value).transpose(
            0, 1
        )
        torch.testing.assert_close(
            output[offset : offset + n].float(), dense, atol=2e-3, rtol=1e-2
        )
