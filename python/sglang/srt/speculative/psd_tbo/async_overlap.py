"""Synchronization for the explicit exposed-work ablation on a pair of decode lanes."""

from concurrent.futures import Future
from threading import Event
from time import monotonic_ns

import torch


class TargetGate:
    def __init__(self, timeout):
        self.timeout = timeout
        self.prepared = Future()
        self.completed = Future()
        self.launch = Event()
        self.release = Event()
        self.peer_wait_ms = 0.0

    def propagate_failure(self, rpc):
        error = rpc.exception()
        if error is not None:
            for phase in (self.prepared, self.completed):
                if not phase.done():
                    phase.set_exception(error)

    def before(self):
        self.launch.set()

    def after(self):
        begin = monotonic_ns()
        self.completed.result(self.timeout)
        self.peer_wait_ms = (monotonic_ns() - begin) / 1e6

    def exchange(self, socket):
        # The RPC thread owns the REQ socket throughout the transaction.
        for stage, phase, permission in (
            ("prepared", self.prepared, self.launch),
            ("completed", self.completed, self.release),
        ):
            check_stage(socket.recv_json(), stage)
            phase.set_result(None)
            if not permission.wait(self.timeout):
                raise TimeoutError(f"target did not release draft at {stage}")
            socket.send_json({"continue": stage})


class DraftGate:
    def __init__(self, socket):
        self.socket = socket
        self.wait_ms = 0.0
        self.include_vocab_output = False

    def rendezvous(self, stage):
        begin = monotonic_ns()
        self.socket.send_json({"aux_stage": stage})
        if self.socket.recv_json().get("continue") != stage:
            raise RuntimeError(f"invalid target acknowledgement at {stage}")
        self.wait_ms += (monotonic_ns() - begin) / 1e6

    def before(self):
        self.rendezvous("prepared")

    def after(self):
        if not self.include_vocab_output:
            self.rendezvous("completed")

    def finish_vocab_output(self):
        # Probe output runs after backbone replay, but remains part of Draft_B
        # in the exposed-aux ablation just like the captured dense LM head.
        torch.cuda.current_stream().synchronize()
        self.rendezvous("completed")


def check_stage(message, expected):
    if message.get("aux_stage") != expected:
        raise RuntimeError(f"expected draft {expected}, received {message}")


def gated_forward(runner, batch, gate):
    """Keep graph input loading and output processing outside the paired replays."""
    backend = runner.decode_cuda_graph_runner.backend
    replay = backend.replay
    previous_override = vars(backend).get("replay")
    invoked = False

    def paired_replay(*args, **kwargs):
        nonlocal invoked
        invoked = True
        stream = torch.cuda.current_stream()
        stream.synchronize()
        gate.before()
        output = replay(*args, **kwargs)
        stream.synchronize()
        gate.after()
        return output

    # Each PSD model runner has one compute thread. Scope the hook to this
    # instance and this forward, including exception recovery.
    backend.replay = paired_replay
    try:
        result = runner.forward(batch)
        if not invoked:
            raise RuntimeError("exposed TBO auxiliary scheduling requires graph replay")
        return result
    finally:
        if previous_override is None:
            del backend.replay
        else:
            backend.replay = previous_override
