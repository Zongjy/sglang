"""GPU greedy commit for causal, ragged PSD windows.

Scratch buffers belong to one executor stream. Returned bonus, features and
input tokens own storage: another microbatch/graph replay cannot overwrite an
in-flight RPC packet. Only the compact streaming/commit record crosses to CPU.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _flatten_candidates(Candidates, Metadata, Output, STRIDE: tl.constexpr,
                        COLUMN_STRIDE: tl.constexpr,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, BLOCK)
    count = tl.load(Metadata + row * 2)
    offset = tl.load(Metadata + row * 2 + 1)
    value = tl.load(Candidates + row * STRIDE + pos * COLUMN_STRIDE, pos < count, other=0)
    tl.store(Output + offset + pos, value, pos < count)


@triton.jit
def _greedy_commit(Candidates, Predictions, ExpectedBonus, Metadata, Record,
                   Bonus, WINDOW: tl.constexpr, STRIDE: tl.constexpr,
                   COLUMN_STRIDE: tl.constexpr, BONUS_STRIDE: tl.constexpr,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, BLOCK)
    count = tl.load(Metadata + row * 2)
    offset = tl.load(Metadata + row * 2 + 1)
    prediction = tl.load(Predictions + offset + pos, pos < count, other=0)
    candidate = tl.load(Candidates + row * STRIDE + (pos + 1) * COLUMN_STRIDE,
                        pos < count - 1, other=0)
    mismatch = (pos < count - 1) & (candidate != prediction)
    first = tl.min(tl.where(mismatch, pos, count - 1), axis=0)
    committed = first + 1
    bonus = tl.load(Predictions + offset + first)
    anchor = tl.load(Candidates + row * STRIDE)
    valid = anchor == tl.load(ExpectedBonus + row * BONUS_STRIDE)
    record = Record + row * (WINDOW + 3)
    tl.store(record, committed)
    tl.store(record + 1, valid.to(tl.int64))
    generated = tl.where(pos == first, bonus, candidate)
    tl.store(record + 2 + pos, tl.where(pos < committed, generated, 0), pos < WINDOW)
    # The last target prediction also grades the first omitted draft token.
    # This gives the exact +1-prefix gain without another target forward.
    next_candidate = tl.load(Candidates + row * STRIDE + count * COLUMN_STRIDE,
                             count < WINDOW, other=0)
    tl.store(record + WINDOW + 2,
             (committed == count) & (count < WINDOW) & (bonus == next_candidate))
    tl.store(Bonus + row, bonus)


@triton.jit
def _pack_accepted(Source, Metadata, Record, CommitEnds, Output,
                   WINDOW: tl.constexpr, WIDTH: tl.constexpr,
                   SOURCE_ROW_STRIDE: tl.constexpr, SOURCE_COL_STRIDE: tl.constexpr,
                   CANDIDATE_SOURCE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    flat = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    committed = tl.load(Record + row * (WINDOW + 3))
    end = tl.load(CommitEnds + row)
    destination = (end - committed) * WIDTH + flat
    query, feature = flat // WIDTH, flat % WIDTH
    if CANDIDATE_SOURCE:
        source = row * SOURCE_ROW_STRIDE + query * SOURCE_COL_STRIDE
    else:
        offset = tl.load(Metadata + row * 2 + 1)
        source = (offset + query) * SOURCE_ROW_STRIDE + feature * SOURCE_COL_STRIDE
    mask = flat < committed * WIDTH
    value = tl.load(Source + source, mask, other=0)
    tl.store(Output + destination, value, mask)


class VerifyWorkspace:
    def __init__(self, device, max_batch, window):
        self.device, self.window = device, window
        self.host_metadata = torch.empty((max_batch, 2), dtype=torch.int32,
                                         pin_memory=True)
        self._host_meta_np = self.host_metadata.numpy()
        self.metadata = torch.empty((max_batch, 2), dtype=torch.int32, device=device)
        self.record = torch.empty((max_batch, window + 3), dtype=torch.int64,
                                  device=device)
        self.host_record = torch.empty_like(self.record, device="cpu", pin_memory=True)
        self.ready = torch.cuda.Event()

    def prepare(self, candidates, keep):
        batch = len(keep)
        offset = 0
        host_np = self._host_meta_np
        for idx, count in enumerate(keep):
            host_np[idx, 0] = count
            host_np[idx, 1] = offset
            offset += count
        self.metadata[:batch].copy_(self.host_metadata[:batch], non_blocking=True)
        tokens = torch.empty(offset, device=self.device, dtype=torch.int64)
        _flatten_candidates[(batch,)](
            candidates, self.metadata, tokens, candidates.stride(0),
            candidates.stride(1),
            triton.next_power_of_2(self.window), num_warps=1,
        )
        return tokens

    def finish(self, candidates, predictions, expected_bonus, hidden, keep,
               *, return_input_tokens=False, commit_state=None):
        batch, capacity = len(keep), sum(keep)
        record = self.record[:batch]
        bonus = torch.empty(batch, dtype=torch.int64, device=self.device)
        _greedy_commit[(batch,)](
            candidates, predictions, expected_bonus, self.metadata, record, bonus,
            self.window, candidates.stride(0), candidates.stride(1),
            expected_bonus.stride(0), triton.next_power_of_2(self.window),
            num_warps=1,
        )
        # One pinned-memory copy contains lengths, anchor validity and output.
        self.host_record[:batch].copy_(record, non_blocking=True)
        if commit_state is not None:
            # The same completion event covers accepted GDN state rollback.
            # An invalid anchor must not advance its recurrent checkpoint.
            commit_state(torch.where(record[:, 1] != 0, record[:, 0], 0))
        self.ready.record(torch.cuda.current_stream(self.device))
        ends = record[:, 0].cumsum(0)
        width = hidden.shape[1] if hidden is not None else 0
        features = torch.empty((capacity, width), dtype=torch.bfloat16,
                               device=self.device)
        if width:
            _pack_accepted[(batch, triton.cdiv(max(keep) * width, 1024))](
                hidden, self.metadata, record, ends, features, self.window, width,
                hidden.stride(0), hidden.stride(1), False, 1024,
            )
        inputs = None
        if return_input_tokens:
            inputs = torch.empty(capacity, dtype=torch.int64, device=self.device)
            _pack_accepted[(batch, 1)](
                candidates, self.metadata, record, ends, inputs, self.window, 1,
                candidates.stride(0), candidates.stride(1), True,
                triton.next_power_of_2(self.window), num_warps=1,
            )
        # Wait for the CPU record only; feature packing may overlap host work.
        # RemoteDraftClient.submit records the producer event after all packing.
        self.ready.synchronize()
        rows = self.host_record[:batch].tolist()
        if any(not row[1] for row in rows):
            raise RuntimeError("draft anchor differs from committed bonus")
        commits = [row[0] for row in rows]
        outputs = [row[2:2 + row[0]] for row in rows]
        total = sum(commits)
        return commits, outputs, bonus, features[:total], (
            inputs[:total] if inputs is not None else None
        ), [int(row[self.window + 2]) for row in rows]


@triton.jit
def _geometry(Metadata, Mapping, RequestRows, Rows, Positions, Locations,
              MAPPING_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, BLOCK)
    slot = tl.load(Metadata + row * 4)
    start = tl.load(Metadata + row * 4 + 1)
    count = tl.load(Metadata + row * 4 + 2)
    offset = tl.load(Metadata + row * 4 + 3)
    location = tl.load(Mapping + slot * MAPPING_STRIDE + start + pos,
                       pos < count, other=0)
    tl.store(Positions + offset + pos, start + pos, pos < count)
    tl.store(Locations + offset + pos, location, pos < count)
    tl.store(Rows + row, tl.load(RequestRows + slot))


class GeometryWorkspace:
    """Ring-buffered metadata upload and kernel without per-request syncs or allocations."""

    _SLOTS = 4

    def __init__(self, device, request_rows, mapping):
        self.device, self.mapping = device, mapping
        maximum = len(request_rows)
        self.request_rows = torch.tensor(list(request_rows), device=device,
                                         dtype=torch.int64)
        self.host_metadata = [
            torch.empty((maximum, 4), dtype=torch.int32, pin_memory=True)
            for _ in range(self._SLOTS)
        ]
        self._host_np = [buf.numpy() for buf in self.host_metadata]
        self.metadata = [
            torch.empty((maximum, 4), dtype=torch.int32, device=device)
            for _ in range(self._SLOTS)
        ]
        self.rows = torch.empty(maximum, device=device, dtype=torch.int64)
        self.positions = torch.empty(0, device=device, dtype=torch.int64)
        self.locations = torch.empty_like(self.positions)
        self.uploaded = [torch.cuda.Event() for _ in range(self._SLOTS)]
        self.has_upload = [False] * self._SLOTS
        self._ring = 0

    def prepare(self, ids, starts, counts):
        slot_idx = self._ring
        self._ring = (slot_idx + 1) % self._SLOTS
        if self.has_upload[slot_idx] and not self.uploaded[slot_idx].query():
            self.uploaded[slot_idx].synchronize()
        batch = len(ids)
        host_np = self._host_np[slot_idx]
        offset = 0
        for idx in range(batch):
            c = counts[idx]
            host_np[idx, 0] = ids[idx]
            host_np[idx, 1] = starts[idx]
            host_np[idx, 2] = c
            host_np[idx, 3] = offset
            offset += c
        if offset > self.positions.numel():
            capacity = triton.next_power_of_2(offset)
            self.positions = torch.empty(capacity, device=self.device, dtype=torch.int64)
            self.locations = torch.empty_like(self.positions)
        meta_dev = self.metadata[slot_idx]
        meta_dev[:batch].copy_(self.host_metadata[slot_idx][:batch], non_blocking=True)
        self.uploaded[slot_idx].record(torch.cuda.current_stream(self.device))
        self.has_upload[slot_idx] = True
        _geometry[(batch,)](
            meta_dev, self.mapping, self.request_rows, self.rows,
            self.positions, self.locations, self.mapping.stride(0),
            triton.next_power_of_2(max(counts)),
        )
        return self.rows[:batch], self.positions[:offset], self.locations[:offset]
