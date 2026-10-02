"""JSON control plane and an independent two-rank NCCL tensor channel.

The NCCL group is NOT the SGLang WORLD/TP group. Only target TP rank 0 and
the remote TP1 drafter participate. A single I/O thread owns the target's
ZMQ socket and CUDA stream; the main thread can execute target TP collectives
while a draft transaction is in progress. NCCL_NET=IB can require RDMA rather
than silently accepting NCCL's socket fallback.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import torch
import torch.distributed as dist
import zmq

DTYPES = {
    str(d).removeprefix("torch."): d
    for d in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.int64,
        torch.int32,
        torch.uint8,
        torch.bool,
    )
}
MAX_PACKET_BYTES = 2 * 1024**3


class TensorChannel:
    def __init__(self, host, port, rank, device, timeout=120):
        self.rank = rank
        self.peer = 1 - rank
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.store = dist.TCPStore(
            host, port, 2, rank == 0, timeout=timedelta(seconds=timeout)
        )
        self.group = dist.ProcessGroupNCCL(
            dist.PrefixStore("psd-tbo", self.store),
            rank,
            2,
            timeout=timedelta(seconds=timeout),
        )
        self.stream = torch.cuda.Stream(device=self.device)

    @staticmethod
    def descriptors(tensors):
        return [
            dict(name=k, shape=list(v.shape), dtype=str(v.dtype).removeprefix("torch."))
            for k, v in tensors.items()
        ]

    def send(self, tensors):
        work = []
        for tensor in tensors.values():
            if tensor.device != self.device:
                raise ValueError(
                    "tensor channel accepts tensors on its local CUDA device only"
                )
            value = tensor.contiguous()
            value.record_stream(self.stream)
            if value.numel():
                work.append(self.group.send([value], self.peer, 0))
        for operation in work:
            operation.wait()

    def recv(self, descriptors):
        result, total = {}, 0
        work = []
        for item in descriptors:
            name, shape = item["name"], item["shape"]
            if name in result or item["dtype"] not in DTYPES or len(shape) > 4:
                raise ValueError("invalid tensor descriptor")
            elements = 1
            for size in shape:
                if not isinstance(size, int) or size < 0:
                    raise ValueError("invalid tensor shape")
                elements *= size
            dtype = DTYPES[item["dtype"]]
            total += elements * torch.empty((), dtype=dtype).element_size()
            if total > MAX_PACKET_BYTES:
                raise ValueError("remote DFlash packet exceeds transfer limit")
            value = torch.empty(shape, device=self.device, dtype=dtype)
            if elements:
                work.append(self.group.recv([value], self.peer, 0))
            result[name] = value
        for operation in work:
            operation.wait()
        return result

    def close(self):
        self.stream.synchronize()
        self.group.shutdown()


class RemoteDraftClient:
    def __init__(self, *, host, port, device="cuda:0", timeout=120):
        # host is the target's address; the draft connects to these listeners.
        self.host, self.port, self.timeout = host, port, timeout
        self.channel = TensorChannel(host, port, 0, device, timeout)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="psd-tbo")
        self.context = zmq.Context()
        self.socket = None
        self.closed = False

    def submit(self, metadata, tensors):
        if self.closed:
            raise RuntimeError("remote drafter client is closed")
        # The caller owns/must retain an immutable packet until completion.
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.channel.device))
        return self.executor.submit(self._exchange, metadata, tensors, ready)

    def _exchange(self, metadata, tensors, ready):
        torch.cuda.set_device(self.channel.device)
        if self.socket is None:
            self.socket = self.context.socket(zmq.REQ)
            self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.setsockopt(zmq.RCVTIMEO, int(self.timeout * 1000))
            self.socket.setsockopt(zmq.SNDTIMEO, int(self.timeout * 1000))
            self.socket.bind(f"tcp://{self.host}:{self.port + 1}")
        start = time.monotonic_ns()
        header = dict(metadata, tensors=self.channel.descriptors(tensors))
        with torch.inference_mode(), torch.cuda.stream(self.channel.stream):
            self.channel.stream.wait_event(ready)
            self.socket.send_json(header)
            self.channel.send(tensors)
            response = self.socket.recv_json()
            if "error" in response:
                raise RuntimeError(f"remote drafter: {response['error']}")
            values = self.channel.recv(response["tensors"])
            # Publish a future only when its tensors are ready on this device.
            # Intermediate send/receive dependencies stay on the CUDA stream.
            self.channel.stream.synchronize()
        response["target_rpc_start_ns"] = start
        response["target_rpc_end_ns"] = time.monotonic_ns()
        return response, values

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.executor.shutdown(wait=True)
        if self.socket is not None:
            self.socket.close()
        self.context.term()
        self.channel.close()


def serve_drafter(*, host, port, handler, device="cuda:0", timeout=120):
    channel = TensorChannel(host, port, 1, device, timeout)
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, int(timeout * 1000))
    socket.setsockopt(zmq.SNDTIMEO, int(timeout * 1000))
    socket.connect(f"tcp://{host}:{port + 1}")
    try:
        while True:
            message = socket.recv_json()
            with torch.inference_mode(), torch.cuda.stream(channel.stream):
                # Receive input before invoking the model.
                values = channel.recv(message["tensors"])
                try:
                    if message["op"] == "close":
                        metadata, output = {}, {}
                    else:
                        metadata, output = handler(message, values)
                    socket.send_json(
                        dict(metadata, tensors=channel.descriptors(output))
                    )
                    channel.send(output)
                except Exception as exc:
                    socket.send_json(dict(error=f"{type(exc).__name__}: {exc}"))
                    raise
            if message["op"] == "close":
                break
    finally:
        socket.close()
        context.term()
        channel.close()
