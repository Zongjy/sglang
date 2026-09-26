"""Start one side of psd_tbo. The benchmark script starts both hosts."""

import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["target", "draft"], required=True)
    parser.add_argument("--host", required=True, help="target's RDMA address")
    parser.add_argument("--port", type=int, default=32580)
    parser.add_argument("--local-port", type=int, default=32600)
    parser.add_argument("--http-port", type=int, default=31000)
    parser.add_argument("--target-tp", type=int, default=2)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-running-requests", type=int, required=True)
    parser.add_argument("--dcut", choices=["off", "fixed", "auto"], default="off")
    parser.add_argument("--dcut-ratio", type=float, default=1.0)
    parser.add_argument("--context-capacity", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--mem-fraction-static", type=float, default=0.7)
    parser.add_argument("--disable-draft-cuda-graph", action="store_true")
    parser.add_argument("--disable-target-cuda-graph", action="store_true")
    parser.add_argument(
        "--auto-profile-contexts",
        type=lambda s: [int(x) for x in s.split(",")],
        default="128,512,2048",
    )
    parser.add_argument("--auto-profile-samples", type=int, default=3)
    parser.add_argument("--auto-overlap-margin", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.max_running_requests < 1 or args.block_size < 2:
        parser.error("require positive concurrency and block-size >= 2")
    if not 0 < args.dcut_ratio <= 1:
        parser.error("dcut-ratio must be in (0, 1]")
    args.microbatch = (args.max_running_requests + 1) // 2
    return args


def main():
    args = parse_args()
    os.environ["SGLANG_RAGGED_VERIFY_MODE"] = "compact"
    os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "0"
    import torch

    from .model import RemoteDraftExecutor, resolve_checkpoint
    from .transport import serve_drafter

    torch.set_grad_enabled(False)
    if args.role == "draft":
        handler = RemoteDraftExecutor(args)
        try:
            serve_drafter(
                host=args.host, port=args.port, handler=handler, timeout=args.timeout
            )
        finally:
            from sglang.srt.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        return

    import torch.multiprocessing as mp
    import uvicorn
    from transformers import AutoTokenizer

    from .scheduler import engine_main
    from .serving import Frontend

    context = mp.get_context("spawn")
    commands, events = context.Queue(), context.Queue()
    tokenizer = AutoTokenizer.from_pretrained(str(resolve_checkpoint(args.model)))
    args.profile_tokens = tokenizer.encode(
        "Explain how parallel speculative decoding works.", add_special_tokens=False
    )
    processes = mp.spawn(
        engine_main, args=(args, commands, events), nprocs=args.target_tp, join=False
    )
    frontend = Frontend(args, tokenizer, commands, events, processes.processes)
    try:
        uvicorn.run(
            frontend.app(), host="127.0.0.1", port=args.http_port, log_level="warning"
        )
    finally:
        commands.put(dict(type="stop"))
        for process in processes.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
        commands.close()
        events.close()


if __name__ == "__main__":
    main()
