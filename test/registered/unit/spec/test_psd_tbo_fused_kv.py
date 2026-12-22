"""Verify PSD TBO DraftExecutor integration with native FusedKVMaterializeHelper."""

import gc
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.speculative.psd_tbo.cuda_graph import ContextKVGraphs
from sglang.srt.speculative.psd_tbo.draft_executor import RemoteDraftExecutor


class _FakeRMSNorm:
    def __init__(self, head_dim: int, device: torch.device, eps: float = 1e-6):
        self.weight = torch.randn(head_dim, device=device, dtype=torch.bfloat16) * 0.1 + 1.0
        self.variance_epsilon = eps

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x_f * inv * self.weight.float()).to(x.dtype)


class _FakeRotaryEmb:
    def __init__(self, max_pos: int, rotary_dim: int, device: torch.device, is_neox_style: bool = True):
        self.rotary_dim = rotary_dim
        self.is_neox_style = is_neox_style
        half = rotary_dim // 2
        angles = torch.randn(max_pos, half, device=device, dtype=torch.float32)
        self.cos_sin_cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    def apply(self, positions: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # k: [T, H, D]
        half = self.rotary_dim // 2
        cs = self.cos_sin_cache[positions.long()]  # [T, rotary_dim]
        cos = cs[:, :half].unsqueeze(1)
        sin = cs[:, half:].unsqueeze(1)
        k_rot = k[..., : self.rotary_dim].float()
        x1 = k_rot[..., :half]
        x2 = k_rot[..., half:]
        out_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(k.dtype)
        if self.rotary_dim == k.shape[-1]:
            return out_rot
        return torch.cat([out_rot, k[..., self.rotary_dim :]], dim=-1)


class _FakeQKVProj:
    def __init__(self, hidden_size: int, q_size: int, kv_size: int, device: torch.device, bias=None):
        self.weight = (
            torch.randn(q_size + 2 * kv_size, hidden_size, device=device, dtype=torch.bfloat16)
            * 0.05
        )
        self.bias = bias
        self.quant_method = UnquantizedLinearMethod()


class _FakeSelfAttn:
    def __init__(
        self,
        layer_id: int,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_emb: _FakeRotaryEmb,
        device: torch.device,
        k_scale=None,
        v_scale=None,
        has_k_norm: bool = True,
    ):
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_q_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.qkv_proj = _FakeQKVProj(hidden_size, self.q_size, self.kv_size, device)
        self.k_norm = _FakeRMSNorm(head_dim, device) if has_k_norm else None
        self.rotary_emb = rotary_emb
        self.attn = NS(layer_id=layer_id, k_scale=k_scale, v_scale=v_scale)

    def kv_proj_only(self, hidden: torch.Tensor):
        w_kv = self.qkv_proj.weight[self.q_size : self.q_size + 2 * self.kv_size]
        kv = torch.nn.functional.linear(hidden, w_kv)
        return kv[:, : self.kv_size], kv[:, self.kv_size :]

    def apply_k_norm(self, k: torch.Tensor) -> torch.Tensor:
        return self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(-1, self.kv_size)

    def apply_k_rope(self, positions: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        k3 = k.view(-1, self.num_kv_heads, self.head_dim)
        return self.rotary_emb.apply(positions, k3).view(-1, self.kv_size)


class _FakeKVPool:
    def __init__(self, n_layers: int, capacity: int, num_kv_heads: int, head_dim: int, device: torch.device):
        self.k = torch.zeros(n_layers, capacity, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)
        self.v = torch.zeros(n_layers, capacity, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16)

    def set_kv_buffer(self, attn, loc, cache_k, cache_v, k_scale=None, v_scale=None):
        self.k[attn.layer_id, loc] = cache_k
        self.v[attn.layer_id, loc] = cache_v


def _make_executor(
    device: torch.device,
    *,
    n_layers: int = 3,
    hidden_size: int = 64,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    rotary_dim: int = 32,
    capacity: int = 512,
    window: int = 16,
    microbatch: int = 4,
    supports_fused: bool = True,
    k_scale=None,
    is_neox_style: bool = True,
    has_k_norm: bool = True,
):
    torch.manual_seed(1234)
    rotary = _FakeRotaryEmb(capacity + window + 8, rotary_dim, device, is_neox_style=is_neox_style)
    layers = [
        NS(
            self_attn=_FakeSelfAttn(
                i,
                hidden_size,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary,
                device,
                k_scale=k_scale,
                has_k_norm=has_k_norm,
            )
        )
        for i in range(n_layers)
    ]
    model = NS(
        fc=NS(in_features=hidden_size * 2, out_features=hidden_size),
        layers=layers,
        supports_fused_context_kv=supports_fused,
        prepare_context_hidden_for_kv=lambda layer, h: h,
        project_target_hidden=lambda f: f[:, :hidden_size].contiguous(),
    )
    pool = _FakeKVPool(n_layers, capacity, num_kv_heads, head_dim, device)
    ex = RemoteDraftExecutor.__new__(RemoteDraftExecutor)
    ex.device = device
    ex.capacity = capacity
    ex.window = window
    ex.args = NS(microbatch=microbatch)
    ex.model = model
    ex.runner = NS(token_to_kv_pool=pool)
    ex._fused_kv_helper = ex._init_fused_kv_helper()
    return ex, pool


def test_init_fused_kv_helper_eligibility_and_fallback():
    # Ineligible model configs disable fused helper cleanly.
    ex_nosup, _ = _make_executor(torch.device("cpu"), supports_fused=False)
    assert ex_nosup._fused_kv_helper is None
    ex_scale, _ = _make_executor(torch.device("cpu"), k_scale=0.5)
    assert ex_scale._fused_kv_helper is None
    ex_neox, _ = _make_executor(torch.device("cpu"), is_neox_style=False)
    assert ex_neox._fused_kv_helper is None
    ex_nonorm, _ = _make_executor(torch.device("cpu"), has_k_norm=False)
    assert ex_nonorm._fused_kv_helper is None

    # Runtime failure in helper.materialize falls back cleanly to sequential path.
    ex_fb, pool_fb = _make_executor(torch.device("cpu"))
    called = []

    class _BrokenHelper:
        def materialize(self, **kwargs):
            called.append(True)
            raise RuntimeError("boom")

    ex_fb._fused_kv_helper = _BrokenHelper()
    feats = torch.randn(4, 64, dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int64)
    loc = torch.arange(4, dtype=torch.int64)
    ex_fb.materialize_context(feats, pos, loc)
    assert called == [True]
    assert ex_fb._fused_kv_helper is None
    assert pool_fb.k[:, :4].abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for Triton fused KV kernel")
def test_cuda_fused_kv_matches_sequential_and_survives_graph_plus_eager_growth():
    device = torch.device("cuda:0")

    # Eligible CUDA executor enables FusedKVMaterializeHelper.
    ex_fused, pool_fused = _make_executor(device, microbatch=4, window=16, capacity=512)
    ex_seq, pool_seq = _make_executor(device, microbatch=4, window=16, capacity=512)
    ex_seq._fused_kv_helper = None
    assert ex_fused._fused_kv_helper is not None

    # 1. Capture ContextKVGraphs (maximum = 4 * 16 = 64 tokens).
    graphs = ContextKVGraphs(ex_fused, feature_width=64)
    assert graphs._captured_fused_workspaces is not None
    captured_proj_ptr = graphs._captured_fused_workspaces[0].data_ptr()

    # 2. Trigger eager path with 200 > 64 tokens, forcing helper workspace reallocation.
    big_feats = torch.randn(200, 64, device=device, dtype=torch.bfloat16)
    big_pos = torch.arange(200, device=device, dtype=torch.int64)
    big_loc = torch.arange(200, device=device, dtype=torch.int64)
    assert graphs.run(big_feats, big_pos, big_loc) is False
    assert ex_fused._fused_kv_helper._proj_workspace.data_ptr() != captured_proj_ptr
    ex_seq.materialize_context(big_feats, big_pos, big_loc)
    torch.cuda.synchronize(device)
    assert torch.allclose(pool_fused.k[:, :200], pool_seq.k[:, :200], atol=2e-2, rtol=2e-2)
    assert torch.allclose(pool_fused.v[:, :200], pool_seq.v[:, :200], atol=2e-2, rtol=2e-2)

    # 3. Force GC + allocator cache flush, then replay captured CUDA graph and check accuracy.
    gc.collect()
    torch.cuda.empty_cache()
    small_feats = torch.randn(30, 64, device=device, dtype=torch.bfloat16)
    small_pos = torch.arange(10, 40, device=device, dtype=torch.int64)
    small_loc = torch.arange(300, 330, device=device, dtype=torch.int64)
    assert graphs.run(small_feats, small_pos, small_loc) is True
    ex_seq.materialize_context(small_feats, small_pos, small_loc)
    torch.cuda.synchronize(device)
    assert torch.allclose(pool_fused.k[:, 300:330], pool_seq.k[:, 300:330], atol=2e-2, rtol=2e-2)
    assert torch.allclose(pool_fused.v[:, 300:330], pool_seq.v[:, 300:330], atol=2e-2, rtol=2e-2)
