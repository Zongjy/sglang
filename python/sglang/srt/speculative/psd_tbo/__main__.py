"""Start a target or draft worker for parallel speculative decoding (PSD TBO)."""

import argparse
import math
import os


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["target", "draft"], required=True)
    parser.add_argument("--execution-mode", choices=["psd_tbo"], default="psd_tbo")
    parser.add_argument("--host", required=True, help="target's RDMA/TCP address")
    parser.add_argument("--port", type=int, default=32580)
    parser.add_argument("--local-port", type=int, default=32600)
    parser.add_argument("--http-port", type=int, default=31000)
    parser.add_argument(
        "--draft-cut", choices=("off", "on"), default="off",
        help="Enable Joint Budget Allocator post-backbone DFlash draft cut.",
    )
    parser.add_argument("--draft-head", choices=("torch", "fused"),
                        help="Vocabulary reduction for remote DFlash drafting (chain TBO defaults to fused)")
    parser.add_argument("--profile-temperature", type=float, default=0.0)
    parser.add_argument("--profile-top-p", type=float, default=1.0)
    parser.add_argument("--target-tp", type=int, default=2)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model")
    parser.add_argument("--draft-algorithm", choices=["dflash", "dflash2"], default="dflash")
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--max-running-requests", type=int, required=True)
    parser.add_argument("--async_overlap", "--async-overlap", choices=("off", "on"), nargs="?", const="on")
    parser.add_argument("--verify-cut", choices=["off", "auto"])
    parser.add_argument("--cost-profile", help="reuse a matching remote verify-cut cost profile")
    parser.add_argument("--tbo-verify-cut-objective", dest="tbo_cut_objective",
                        choices=["period"], default="period")
    parser.add_argument("--auto-overlap-margin", type=float, default=1.0)
    parser.add_argument("--auto-profile-contexts", type=lambda s: [int(x) for x in s.split(",")],
                        default=[128, 512, 1024, 1536])
    parser.add_argument("--auto-profile-samples", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--context-capacity", type=int, default=2048)
    parser.add_argument("--prefill-token-budget", type=int, default=2048)
    parser.add_argument("--pending-packet-mib", type=float, default=256.0)
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    parser.add_argument("--target-kv-offload-fraction", type=float, default=0.0)
    parser.add_argument("--target-kv-offload-cpu-gb", type=float, default=32.0)
    parser.add_argument("--target-kv-offload-mode", choices=["request", "layerwise"], default="request")
    parser.add_argument("--target-kv-offload-buffer-mib", type=int, default=512)
    parser.add_argument("--target-kv-offload-pin-layers", type=int, default=0)
    parser.add_argument("--target-kv-offload-prefetch-depth", type=int, default=1)
    parser.add_argument("--disable-draft-cuda-graph", action="store_true")
    parser.add_argument("--disable-target-cuda-graph", action="store_true")
    parser.add_argument("--disable-rpc-profile", action="store_true")
    parser.add_argument("--gdn-replayssm", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--profile-output")
    parser.add_argument("--min-free-slots-delay", type=int, default=None)
    args = parser.parse_args(argv)

    from ..block_proposer.protocol import capabilities_for

    caps = capabilities_for(args.draft_algorithm)
    if args.draft_model is None:
        args.draft_model = (
            "z-lab/Qwen3-8B-DFlash-b16" if args.draft_algorithm == "dflash" else None
        )
    if args.block_size is None:
        args.block_size = 16
    if args.verify_cut is None:
        args.verify_cut = "off"
    if args.draft_head == "fused" and not caps.is_dflash_family:
        parser.error("fused draft head requires DFlash psd_tbo")
    if args.draft_head is None:
        args.draft_head = "fused" if caps.is_dflash_family else "torch"
    if not math.isfinite(args.profile_temperature) or not 0 <= args.profile_temperature <= 3.4028234663852886e38:
        parser.error("--profile-temperature must be finite and nonnegative in FP32")
    if not 0 < args.profile_top_p <= 1:
        parser.error("--profile-top-p must be in (0, 1]")
    supports_async_overlap = (
        args.verify_cut == "auto"
        and caps.supports_async_overlap
        and args.target_tp in (1, 2)
        and not args.target_kv_offload_fraction
        and not args.disable_draft_cuda_graph
        and not args.disable_target_cuda_graph
    )
    if supports_async_overlap and args.async_overlap is None:
        args.async_overlap = "off"
    elif not supports_async_overlap and args.async_overlap is not None:
        parser.error("--async_overlap requires TP1/TP2 chain DFlash psd_tbo with --verify-cut auto and CUDA graphs")
    if args.draft_cut == "on" and (not supports_async_overlap or args.block_size < 2):
        parser.error("--draft-cut on requires TP1/TP2 DFlash chain TBO with verify cut and CUDA graphs")
    if args.max_running_requests < 1 or args.block_size < 2:
        parser.error("require positive concurrency and block-size >= 2")
    if args.cost_profile and args.verify_cut != "auto":
        parser.error("cost-profile requires --verify-cut auto")
    if args.profile_only and args.role != "target":
        parser.error("profile-only runs on the target worker")
    if args.profile_only and not args.profile_output:
        parser.error("profile-only requires --profile-output")
    if args.prefill_token_budget < 1 or not (0 < args.pending_packet_mib <= 1024):
        parser.error("prefill token budget and pending packet MiB must be positive")
    if args.min_free_slots_delay is not None and args.min_free_slots_delay < 1:
        parser.error("--min-free-slots-delay must be >= 1")
    args.microbatch = (args.max_running_requests + 1) // 2
    return args


def main():
    args = parse_args()
    os.environ["SGLANG_RAGGED_VERIFY_MODE"] = "compact"
    os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "0"
    import torch

    from .draft_executor import RemoteDraftExecutor
    from .executor_base import resolve_checkpoint
    from .transport import serve_drafter

    torch.set_grad_enabled(False)
    if args.role == "draft":
        handler = RemoteDraftExecutor(args)
        try:
            serve_drafter(host=args.host, port=args.port, handler=handler, timeout=args.timeout)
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
        uvicorn.run(frontend.app(), host="127.0.0.1", port=args.http_port, log_level="warning")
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
