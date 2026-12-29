"""Bridge SGLang's FCFS, no-radix prefill planner to PSD's fixed request slots."""

from array import array
from dataclasses import dataclass, field

from sglang.srt.managers.min_free_slots_delayer import (
    MinFreeSlotsDelayer,
    resolve_min_free_slots,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.chunk_cache import ChunkCache, SWAChunkCache
from sglang.srt.sampling.sampling_params import SamplingParams


def build_min_free_slots_delayer(
    user_value,
    max_running_requests: int,
    *,
    is_dflash_family: bool = False,
):
    """Reuse SGLang's native MinFreeSlotsDelayer for per-lane prefill batching."""
    threshold = resolve_min_free_slots(
        user_value,
        max_running_requests,
        is_dflash_family=is_dflash_family,
    )
    if threshold is None:
        return None, None
    return threshold, MinFreeSlotsDelayer(min_free_slots=threshold)


@dataclass
class PartialPrompt:
    slot: int
    lane: int
    req: Req
    features: list = field(default_factory=list)


class PrefillAdmission:
    """PSD reserves each admitted request through its entire output limit.

    The live allocator accounts for materialized KV. PSD checks the remaining
    lifetime reservations and packet capacity separately, before admission.
    No radix hits, preemption or mixed decode tokens in this executor.
    """

    def __init__(self, runner, chunk_size, max_prefill_tokens, max_requests=None):
        self.allocator = runner.token_to_kv_pool_allocator
        cache_params = CacheInitParams(
            disable=True,
            req_to_token_pool=runner.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator,
            page_size=1,
            sliding_window_size=getattr(runner, "sliding_window_size", None),
            chunked_prefill_size=chunk_size,
        )
        if isinstance(self.allocator, SWATokenToKVPoolAllocator):
            self.cache = SWAChunkCache(cache_params)
        else:
            self.cache = ChunkCache(cache_params)
        self.chunk_size = chunk_size
        self.max_prefill_tokens = max_prefill_tokens
        self.max_requests = max_requests

    def begin(self, partial, waiting):
        adder = PrefillAdder(
            page_size=1,
            tree_cache=self.cache,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=self.max_prefill_tokens,
            rem_chunk_tokens=self.chunk_size,
            prefill_max_requests=self.max_requests,
            waiting_queue_len=waiting,
        )
        if partial is not None:
            req = partial.req
            req.init_next_round_input()
            adder.new_chunked_req = adder.add_chunked_req(req)
        return adder

    @staticmethod
    def offer(adder, request):
        """Only the queue head is offered. A rejected head stays in the queue."""
        if adder.new_chunked_req is not None or adder.budget_state() != AddReqResult.CONTINUE:
            return None
        req = Req(
            rid=request["rid"],
            origin_input_text="",
            origin_input_ids=array("q", request["tokens"]),
            sampling_params=SamplingParams(
                max_new_tokens=request["limit"], ignore_eos=request["ignore_eos"]
            ),
        )
        req.init_next_round_input()
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        if not adder.can_run_list or adder.can_run_list[-1] is not req:
            return None
        return req
