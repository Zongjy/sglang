"""Fixed-shape block-draft trees shared by native and disaggregated workers.

``node_budget`` includes the already sampled anchor; ``gamma`` is the independent
backbone horizon.  They are deliberately separate.  Proposal and verification
use tensor operations only: no host heap, token reads, or data-dependent Python
loops.  The fixed loops can be captured by CUDA graphs.  This is a greedy-only
initial implementation; speculative rejection sampling is not implemented.
"""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Union

import torch


@dataclass
class TreeDraftOutput:
    tokens: torch.Tensor  # [B, N], root-inclusive; padding is zero
    parents: torch.Tensor  # [B, N], root/padding parent is -1
    depths: torch.Tensor  # [B, N], logical position offset from the anchor
    survival: torch.Tensor  # [B, N], cumulative calibrated path probability
    node_lens: torch.Tensor  # [B], number of valid root-inclusive nodes
    gamma: int
    preserve_chain: bool = False

    @property
    def node_tokens(self):
        return self.tokens

    @property
    def scores(self):
        return self.survival

    @property
    def valid_lens(self):
        return self.node_lens

    def prefix(self, node_budget: int):
        """Physically narrow a uniform verification budget, preserving ancestors."""
        n = int(node_budget)
        if not 1 <= n <= self.tokens.shape[1]:
            raise ValueError("tree prefix budget must be in [1, tree width]")
        return TreeDraftOutput(
            self.tokens[:, :n].contiguous(),
            self.parents[:, :n].contiguous(),
            self.depths[:, :n].contiguous(),
            self.survival[:, :n].contiguous(),
            self.node_lens.clamp(max=n),
            self.gamma,
            self.preserve_chain and n >= self.gamma + 1,
        )


@dataclass
class TreeVerifyOutput:
    accepted_indices: torch.Tensor  # [B, gamma+1], includes root, -1 padding
    commit_lens: torch.Tensor  # [B], includes root, equals new output count
    bonus_tokens: torch.Tensor  # [B], first target token absent from tree
    output_tokens: torch.Tensor  # [B, gamma+1], matched drafts + bonus (NO root)


class BlockTreeCudaGraph:
    """Capture only tree construction after backbone/LM-head logits are ready.

    Capture keys include batch shape, device, and logits dtype.  Call ``warmup``
    for every serving bucket before timing; an unseen shape otherwise captures
    lazily.  No LM head or tensor-parallel collective enters the captured graph.
    CPU inputs follow the same eager builder for tests and reference execution.

    By default results are cloned because the captured output buffers are reused
    on the next replay.  ``clone_outputs=False`` is an opt-in for callers that
    finish consuming the tree before the next same-shape call.  Instances are
    owned by one worker and are not intended for concurrent host-thread calls.
    """

    def __init__(
        self,
        *,
        node_budget: int,
        branch_topk: Optional[int] = None,
        markov_head=None,
        preserve_chain: bool = False,
        calibration_a: float = 1.0,
        calibration_b: float = 0.0,
        clone_outputs: bool = True,
        max_cached_graphs: int = 16,
    ):
        if max_cached_graphs < 1:
            raise ValueError("max_cached_graphs must be positive")
        self.options = dict(
            node_budget=node_budget,
            branch_topk=branch_topk,
            markov_head=markov_head,
            preserve_chain=preserve_chain,
            calibration_a=calibration_a,
            calibration_b=calibration_b,
        )
        self.clone_outputs = bool(clone_outputs)
        self.max_cached_graphs = int(max_cached_graphs)
        self._graphs = OrderedDict()

    @property
    def num_graphs(self):
        return len(self._graphs)

    def _key(self, base_logits):
        return (base_logits.device, tuple(base_logits.shape), base_logits.dtype)

    @torch.no_grad()
    def warmup(self, base_logits: torch.Tensor, anchors: torch.Tensor) -> None:
        if base_logits.device.type != "cuda" or base_logits.shape[0] == 0:
            return
        key = self._key(base_logits)
        if key in self._graphs:
            return
        if base_logits.ndim != 3 or anchors.numel() != base_logits.shape[0]:
            raise ValueError("expected logits [B,gamma,V] and B anchors")
        if anchors.device != base_logits.device:
            raise ValueError("anchors and logits must share a device")
        with torch.cuda.device(base_logits.device):
            logits_buffer = torch.empty_like(base_logits)
            anchor_buffer = torch.empty(
                base_logits.shape[0], dtype=torch.long, device=base_logits.device
            )
            logits_buffer.copy_(base_logits)
            anchor_buffer.copy_(anchors.reshape(-1))
            current = torch.cuda.current_stream(base_logits.device)
            stream = torch.cuda.Stream(device=base_logits.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                # Warm native Markov GEMMs, top-k, and allocator before capture.
                for _ in range(3):
                    build_block_tree(logits_buffer, anchor_buffer, **self.options)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = build_block_tree(logits_buffer, anchor_buffer, **self.options)
            current.wait_stream(stream)
        self._graphs[key] = (logits_buffer, anchor_buffer, graph, output)
        if len(self._graphs) > self.max_cached_graphs:
            self._graphs.popitem(last=False)

    @torch.no_grad()
    def __call__(
        self, base_logits: torch.Tensor, anchors: torch.Tensor
    ) -> TreeDraftOutput:
        if base_logits.device.type != "cuda" or base_logits.shape[0] == 0:
            return build_block_tree(base_logits, anchors, **self.options)
        self.warmup(base_logits, anchors)
        key = self._key(base_logits)
        logits_buffer, anchor_buffer, graph, output = self._graphs[key]
        self._graphs.move_to_end(key)
        if (
            anchors.numel() != base_logits.shape[0]
            or anchors.device != base_logits.device
        ):
            raise ValueError("anchors must contain B tokens on logits device")
        logits_buffer.copy_(base_logits)
        anchor_buffer.copy_(anchors.reshape(-1))
        graph.replay()
        if not self.clone_outputs:
            return output
        return TreeDraftOutput(
            output.tokens.clone(),
            output.parents.clone(),
            output.depths.clone(),
            output.survival.clone(),
            output.node_lens.clone(),
            output.gamma,
            output.preserve_chain,
        )


def _calibrated_log_probs(log_probs, a, b):
    if a == 1.0 and b == 0.0:
        return log_probs
    # logit(p) = log(p) - log(1-p), clamped only to avoid infinities.
    p = log_probs.exp().clamp(1e-7, 1.0 - 1e-7)
    return torch.nn.functional.logsigmoid(
        float(a) * (p.log() - torch.log1p(-p)) + float(b)
    )


@torch.no_grad()
def build_block_tree(
    base_logits: torch.Tensor,
    anchors: torch.Tensor,
    *,
    node_budget: int,
    branch_topk: Optional[int] = None,
    markov_head=None,
    preserve_chain: bool = False,
    calibration_a: float = 1.0,
    calibration_b: float = 0.0,
) -> TreeDraftOutput:
    """Build batched best-first trees from DFlash U or native DSpark U.

    Native VanillaMarkov's ``apply_step_logits`` conditions each expansion on
    its concrete parent token.  IndependentDraftHead and None use U directly.
    A limited ``branch_topk`` is an explicit branching approximation; its default
    N-1 suffices for exact best-first selection within the N-1 draft-node budget.
    ``preserve_chain`` reserves the full native greedy chain before side branches.
    Calibration changes priorities, never the greedy sibling token order.
    """
    if base_logits.ndim != 3:
        raise ValueError("base_logits must have shape [batch, gamma, vocabulary]")
    bs, gamma, vocab = base_logits.shape
    n = int(node_budget)
    if n < 1 or vocab < 1:
        raise ValueError("node_budget and vocabulary size must be positive")
    if anchors.numel() != bs or anchors.device != base_logits.device:
        raise ValueError(
            "anchors must contain one token per batch row on logits device"
        )
    if preserve_chain and n < gamma + 1:
        raise ValueError("preserve_chain requires node_budget >= gamma + 1")
    if calibration_a <= 0:
        raise ValueError("calibration_a must be positive to preserve sibling ranking")
    head_type = getattr(markov_head, "markov_head_type", None)
    independent = markov_head is None or head_type == "independent"
    if not independent and head_type != "vanilla":
        raise NotImplementedError(
            "block trees support IndependentDraftHead and VanillaMarkov only"
        )

    device = base_logits.device
    tokens = torch.zeros((bs, n), dtype=torch.long, device=device)
    parents = torch.full_like(tokens, -1)
    depths = torch.zeros_like(tokens)
    survival = torch.zeros((bs, n), dtype=torch.float32, device=device)
    tokens[:, 0] = anchors.reshape(bs).long()
    survival[:, 0] = 1.0
    node_lens = torch.ones(bs, dtype=torch.long, device=device)
    result = TreeDraftOutput(
        tokens, parents, depths, survival, node_lens, gamma, preserve_chain
    )
    if n == 1 or gamma == 0 or bs == 0:
        return result
    k = min(n - 1 if branch_topk is None else int(branch_topk), vocab)
    if k < 1:
        raise ValueError("branch_topk must be positive")

    # Every inserted node reserves K frontier slots, so insertion never resizes.
    frontier_size = n * k
    frontier_logp = torch.full((bs, frontier_size), -torch.inf, device=device)
    frontier_tokens = torch.zeros((bs, frontier_size), dtype=torch.long, device=device)
    frontier_parents = torch.zeros_like(frontier_tokens)
    frontier_depths = torch.zeros_like(frontier_tokens)
    rows = torch.arange(bs, device=device)
    if independent:
        top_logits, top_tokens = base_logits.float().topk(k, dim=-1)
        top_logp = top_logits - torch.logsumexp(
            base_logits.float(), dim=-1, keepdim=True
        )
        top_logp = _calibrated_log_probs(top_logp, calibration_a, calibration_b)

    def expand(parent_tokens, parent_depths, parent_logp, live):
        # Input row d predicts a child at logical depth d+1.
        d = parent_depths.clamp(max=gamma - 1)
        if independent:
            child_tokens, child_logp = top_tokens[rows, d], top_logp[rows, d]
        else:
            logits = markov_head.apply_step_logits(
                base_logits[rows, d], token_ids=parent_tokens, hidden_states=None
            ).float()
            values, child_tokens = logits.topk(k, dim=-1)
            child_logp = values - torch.logsumexp(logits, dim=-1, keepdim=True)
            child_logp = _calibrated_log_probs(child_logp, calibration_a, calibration_b)
        child_logp = child_logp + parent_logp[:, None]
        child_logp = child_logp.masked_fill(
            ~(live & (parent_depths < gamma))[:, None], -torch.inf
        )
        return child_tokens, child_logp

    root_depth = torch.zeros(bs, dtype=torch.long, device=device)
    root_logp = torch.zeros(bs, dtype=torch.float32, device=device)
    initial_tokens, initial_logp = expand(
        tokens[:, 0], root_depth, root_logp, node_lens.bool()
    )
    frontier_tokens[:, :k] = initial_tokens
    frontier_logp[:, :k] = initial_logp
    frontier_depths[:, :k] = 1
    chain_slot = torch.zeros(bs, dtype=torch.long, device=device)

    for index in range(1, n):
        selected = (
            chain_slot
            if preserve_chain and index <= gamma
            else frontier_logp.argmax(dim=-1)
        )
        selected_logp = frontier_logp.gather(1, selected[:, None]).squeeze(1)
        live = torch.isfinite(selected_logp)
        selected_tokens = frontier_tokens.gather(1, selected[:, None]).squeeze(1)
        selected_parents = frontier_parents.gather(1, selected[:, None]).squeeze(1)
        selected_depths = frontier_depths.gather(1, selected[:, None]).squeeze(1)
        tokens[:, index] = torch.where(live, selected_tokens, 0)
        parents[:, index] = torch.where(live, selected_parents, -1)
        depths[:, index] = torch.where(live, selected_depths, 0)
        survival[:, index] = torch.where(live, selected_logp.exp(), 0.0)
        node_lens.add_(live.long())
        frontier_logp.scatter_(1, selected[:, None], -torch.inf)
        if index < n - 1:
            child_tokens, child_logp = expand(
                selected_tokens, selected_depths, selected_logp, live
            )
            slot = index * k
            frontier_tokens[:, slot : slot + k] = child_tokens
            frontier_logp[:, slot : slot + k] = child_logp
            frontier_parents[:, slot : slot + k] = index
            frontier_depths[:, slot : slot + k] = selected_depths[:, None] + 1
            chain_slot = torch.full_like(chain_slot, slot)
    return result


def tree_ancestor_mask(tree: TreeDraftOutput) -> torch.Tensor:
    """Return [B,N,N] visibility: self plus ancestors; all padding is masked."""
    bs, n = tree.tokens.shape
    ids = torch.arange(n, device=tree.tokens.device)
    valid = ids[None, :] < tree.node_lens[:, None]
    mask = (
        torch.eye(n, dtype=torch.bool, device=tree.tokens.device)[None]
        .expand(bs, -1, -1)
        .clone()
    )
    cursor = tree.parents
    for _ in range(tree.gamma):
        ancestor = cursor.clamp(min=0)
        mask.scatter_(
            2,
            ancestor[:, :, None],
            (cursor >= 0)[:, :, None] | mask.gather(2, ancestor[:, :, None]),
        )
        cursor = tree.parents.gather(1, ancestor)
        cursor = torch.where(cursor >= 0, cursor, -1)
    return mask & valid[:, :, None] & valid[:, None, :]


def prune_block_tree(
    tree: TreeDraftOutput,
    node_budgets: Union[int, torch.Tensor],
    *,
    preserve_chain: bool = False,
) -> TreeDraftOutput:
    """Keep parent-before-child prefixes with a root-inclusive cap per request.

    Shapes remain unchanged for graph capture.  ``tree.prefix(k)`` additionally
    narrows tensors when the serving executor chooses one uniform cap.
    """
    if preserve_chain and not tree.preserve_chain:
        raise ValueError("preserve_chain pruning requires a chain-preserving proposal")
    caps = torch.as_tensor(node_budgets, dtype=torch.long, device=tree.tokens.device)
    if caps.ndim == 0:
        caps = caps.expand(tree.tokens.shape[0])
    if caps.shape != tree.node_lens.shape:
        raise ValueError("node_budgets must be scalar or shape [batch]")
    lower = tree.gamma + 1 if preserve_chain else 1
    lens = torch.minimum(
        caps.clamp(min=lower, max=tree.tokens.shape[1]), tree.node_lens
    )
    keep = (
        torch.arange(tree.tokens.shape[1], device=tree.tokens.device)[None, :]
        < lens[:, None]
    )
    return TreeDraftOutput(
        tree.tokens.masked_fill(~keep, 0),
        tree.parents.masked_fill(~keep, -1),
        tree.depths.masked_fill(~keep, 0),
        tree.survival.masked_fill(~keep, 0),
        lens,
        tree.gamma,
        preserve_chain,
    )


@torch.no_grad()
def greedy_verify_tree(
    tree: TreeDraftOutput,
    target_tokens: torch.Tensor,
    *,
    temperature: float = 0.0,
    max_depth: Optional[int] = None,
) -> TreeVerifyOutput:
    """Follow target argmax tokens and return path indices and new output tokens.

    Input can be integer target next-tokens [B,N] or target logits [B,N,V].
    Accepted indices include the old root for KV/hidden commitment; output tokens
    exclude it and contain the matched draft continuation followed by one bonus.
    Every valid output has exactly ``commit_lens`` tokens, at native gamma+1 stride.
    """
    if temperature != 0.0:
        raise NotImplementedError(
            "tree rejection sampling is unsupported; use greedy temperature=0"
        )
    if target_tokens.ndim == 3:
        target_tokens = target_tokens.argmax(dim=-1)
    if target_tokens.shape != tree.tokens.shape:
        raise ValueError(
            "target tokens must have the same [batch, nodes] shape as tree tokens"
        )
    gamma = tree.gamma if max_depth is None else int(max_depth)
    if gamma < tree.gamma:
        raise ValueError("max_depth must cover the proposal gamma")
    bs, n = tree.tokens.shape
    device = tree.tokens.device
    indices = torch.full((bs, gamma + 1), -1, dtype=torch.long, device=device)
    output = torch.zeros_like(indices)
    indices[:, 0] = 0
    current = torch.zeros(bs, dtype=torch.long, device=device)
    lens = torch.ones_like(current)
    active = torch.ones(bs, dtype=torch.bool, device=device)
    node_ids = torch.arange(n, device=device)[None, :]
    valid = node_ids < tree.node_lens[:, None]
    for depth in range(1, gamma + 1):
        next_token = target_tokens.gather(1, current[:, None]).squeeze(1)
        matches = (
            valid
            & (tree.parents == current[:, None])
            & (tree.tokens == next_token[:, None])
        )
        found = matches.any(dim=-1) & active
        child = matches.long().argmax(dim=-1)
        indices[:, depth] = torch.where(found, child, -1)
        output[:, depth - 1] = torch.where(found, next_token, 0)
        current = torch.where(found, child, current)
        lens.add_(found.long())
        active = found
    bonus = target_tokens.gather(1, current[:, None]).squeeze(1)
    output.scatter_(1, (lens - 1)[:, None], bonus[:, None])
    return TreeVerifyOutput(indices, lens, bonus, output)
