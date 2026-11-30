"""Start a target or draft worker for parallel speculative decoding."""

import argparse
import math
import os


def parse_args(argv=None):
    from .pre_draft_budget import branch_grid, parse_branch_setting

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["target", "draft"], required=True)
    parser.add_argument(
        "--execution-mode",
        choices=["psd_tbo", "pre_draft", "sbo_spectre"],
        default="psd_tbo",
    )
    parser.add_argument("--host", required=True, help="target's RDMA address")
    parser.add_argument("--port", type=int, default=32580)
    parser.add_argument("--local-port", type=int, default=32600)
    parser.add_argument("--http-port", type=int, default=31000)
    parser.add_argument(
        "--draft-cut", choices=("off", "on"), default="off",
        help="Enable bounded post-backbone DFlash draft cut.",
    )
    parser.add_argument("--tail-merge", action="store_true",
                        help="Allow the chain DFlash TBO target to merge undersized verify lanes")
    parser.add_argument("--draft-head", choices=("torch", "fused"),
                        help="Vocabulary reduction for remote DFlash drafting (chain TBO defaults to fused)")
    parser.add_argument("--profile-temperature", type=float, default=0.0,
                        help="Nominal temperature for synthetic chain TBO timing probes")
    parser.add_argument("--profile-top-p", type=float, default=1.0,
                        help="Nominal target top-p for synthetic chain TBO timing probes")
    parser.add_argument("--target-tp", type=int, default=2)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model")
    parser.add_argument(
        "--draft-algorithm",
        choices=["dflash", "dspark", "standalone", "eagle3"],
        default="dflash",
    )
    parser.add_argument("--block-size", type=int)
    parser.add_argument(
        "--tree-budget",
        type=int,
        default=0,
        help="root-inclusive tree verify nodes; 0 keeps chain drafting",
    )
    parser.add_argument("--tree-branch-cap", type=int, default=None)
    parser.add_argument(
        "--tree-policy",
        choices=["best-first", "chain-preserving"],
        default="best-first",
    )
    parser.add_argument("--tree-preserve-chain", action="store_true")
    parser.add_argument("--tree-build-cuda-graph", action="store_true")
    parser.add_argument(
        "--tree-cut-policy",
        choices=["uniform-prefix", "global"],
        default="uniform-prefix",
    )
    parser.add_argument("--tree-calibration-a", type=float, default=1.0)
    parser.add_argument("--tree-calibration-b", type=float, default=0.0)
    parser.add_argument("--max-running-requests", type=int, required=True)
    parser.add_argument(
        "--async_overlap", "--async-overlap", choices=("off", "on"), nargs="?", const="on",
        help="Overlap auxiliary work around paired DFlash TBO with verify cut. "
             "Defaults to off when auxiliary overlap is supported.",
    )
    parser.add_argument("--verify-cut", choices=["off", "auto"])
    parser.add_argument("--verify-cut-policy", dest="cut_policy",
                        choices=["cut", "cut-adaserve", "cut-greedy", "cut-feedback",
                                 "cut-goodput"],
                        default="cut")
    parser.add_argument("--slo-max-tokens", type=int, default=0,
                        help="root-inclusive SLO-phase cap; 0 uses the policy default "
                             "(AdaServe: 1 + floor(1.2 B/n) positions)")
    parser.add_argument("--slo-reserve-ratio", type=float, default=0.02,
                        help="fraction of each step's verify positions held for goodput rescues")
    parser.add_argument("--slo-rescue-max", type=int, default=8,
                        help="maximum concurrent goodput rescue plans")
    parser.add_argument("--slo-rescue-extra", type=int, default=2,
                        help="maximum extra positions a rescue plan holds per visit")
    parser.add_argument("--online-calibration", action="store_true",
                        help="online calibration of chain CUT acceptance probabilities")
    parser.add_argument("--cost-profile", help="reuse a matching remote verify-cut cost profile")
    parser.add_argument("--tbo-verify-cut-objective", dest="tbo_cut_objective", choices=["period"],
                        help="Compatibility flag: chain TBO verify cut defaults to G/max(V,D) with TBO contention costs")
    parser.add_argument("--context-capacity", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--prefill-token-budget", type=int, default=8192,
                        help="Token budget per prefill batch; a single full prompt may exceed it")
    parser.add_argument("--pending-packet-mib", type=int, default=1024,
                        help="Maximum buffered context features per lane, in MiB")
    parser.add_argument("--mem-fraction-static", type=float, default=0.7)
    parser.add_argument("--target-kv-offload-fraction", type=float, default=0.,
                        help="CPU-back the oldest fraction of committed target KV in chain TBO; "
                             "0 disables the prototype; weights and draft KV remain resident")
    parser.add_argument("--target-kv-offload-mode", choices=["batch", "layer"], default="batch",
                        help="layer: share cold slots between A/B with native per-layer copies in the full-model CUDA graph")
    parser.add_argument("--disable-draft-cuda-graph", action="store_true")
    parser.add_argument("--disable-target-cuda-graph", action="store_true")
    parser.add_argument(
        "--auto-profile-contexts",
        type=lambda s: [int(x) for x in s.split(",")],
        default="128,512,2048",
    )
    parser.add_argument("--auto-profile-samples", type=int, default=3)
    parser.add_argument("--auto-overlap-margin", type=float, default=1.0)
    parser.add_argument(
        "--sbo-spectre-retry-fail-ratio",
        default="auto",
        help="auto: measured block-cost threshold; or a fixed ratio in [0,1]",
    )
    parser.add_argument(
        "--sbo-spectre-retry-min-count",
        type=int,
        default=4,
        help="retry only above this batch size, matching SBO-spectre's code",
    )
    parser.add_argument(
        "--sbo-spectre-eagle-feature-policy",
        choices=["rollback", "confirmed"],
        default="rollback",
        help="EAGLE3: keep matching predicted-feature KV, or update confirmed target features every round",
    )
    parser.add_argument(
        "--pre-draft-branches",
        type=parse_branch_setting,
        help="auto fits the most branches into verify time (default); an integer fixes the branch count",
    )
    parser.add_argument(
        "--acceptance-profile",
        help="quality JSON used to initialize online acceptance calibration",
    )
    parser.add_argument("--quality-datasets", type=lambda s: s.split(","))
    parser.add_argument("--quality-prompts", type=int, default=16)
    parser.add_argument("--quality-steps", type=int, default=8)
    parser.add_argument("--quality-cut", type=int, default=3)
    parser.add_argument("--quality-prompt-max-tokens", type=int, default=256)
    parser.add_argument("--quality-output")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)
    import math

    if args.prefill_token_budget < 1:
        parser.error("prefill token budget must be positive")
    if not 1 <= args.pending_packet_mib <= 1024:
        parser.error("pending packet budget must be in [1, 1024] MiB")

    if not math.isfinite(args.target_kv_offload_fraction) or not 0 <= args.target_kv_offload_fraction <= 1:
        parser.error("target KV offload fraction must be finite and in [0, 1]")
    if args.target_kv_offload_fraction and (
        args.role != "target" or args.execution_mode != "psd_tbo"
        or args.tree_budget or args.draft_algorithm not in ("dflash", "dspark")
        or os.getenv("SGLANG_PSD_EXECUTOR_LEGACY", "0") == "1"
    ):
        parser.error("target KV offload requires target-role optimized chain psd_tbo")
    if args.target_kv_offload_mode == "layer" and args.target_kv_offload_fraction <= 0:
        parser.error("layer KV offload requires a positive --target-kv-offload-fraction")
    args.draft_model = (
        args.draft_model
        or {
            "dflash": "z-lab/Qwen3-8B-DFlash-b16",
            "standalone": "Qwen/Qwen3-0.6B",
            "dspark": "deepseek-ai/dspark_qwen3_8b_block7",
            "eagle3": "AngelSlim/Qwen3-8B_eagle3",
        }[args.draft_algorithm]
    )
    args.block_size = (
        args.block_size
        if args.block_size is not None
        else (
            16
            if args.draft_algorithm == "dflash"
            else 8
            if args.draft_algorithm == "dspark"
            else 4
        )
    )
    if args.draft_algorithm == "dspark" and args.execution_mode != "psd_tbo":
        parser.error("DeepSpec remote block drafters support psd_tbo")
    if args.draft_algorithm not in ("dflash", "dspark") and (
        args.execution_mode != "sbo_spectre" or args.verify_cut not in (None, "off")
    ):
        parser.error("AR drafters currently support SBO-spectre with --verify-cut off only")
    if args.tree_preserve_chain:
        args.tree_policy = "chain-preserving"
    if args.tree_budget:
        import math

        if (
            args.tree_budget < 1
            or args.draft_algorithm != "dspark"
            or args.execution_mode != "psd_tbo"
        ):
            parser.error(
                "tree requires --draft-algorithm dspark and --execution-mode psd_tbo; budget includes root"
            )
        if args.tree_branch_cap is not None and args.tree_branch_cap < 1:
            parser.error("tree branch cap must be positive")
        if (
            not math.isfinite(args.tree_calibration_a)
            or args.tree_calibration_a <= 0
            or not math.isfinite(args.tree_calibration_b)
        ):
            parser.error("tree calibration requires finite a > 0 and finite b")
        if (
            args.tree_policy == "chain-preserving"
            and args.tree_budget < args.block_size
        ):
            parser.error(
                "chain-preserving tree budget must cover the checkpoint chain including root"
            )
        if args.context_capacity <= args.tree_budget:
            parser.error("context capacity must exceed the root-inclusive tree budget")
    elif args.tree_budget < 0:
        parser.error("tree budget must be nonnegative")
    args.verify_cut = args.verify_cut or "off"
    chain_dflash = (
        args.execution_mode == "psd_tbo" and args.draft_algorithm == "dflash"
        and not args.tree_budget
    )
    if args.draft_head == "fused" and not chain_dflash:
        parser.error("fused draft head requires chain DFlash psd_tbo")
    if args.draft_head is None:
        args.draft_head = "fused" if chain_dflash else "torch"
    if not math.isfinite(args.profile_temperature) or not 0 <= args.profile_temperature <= 3.4028234663852886e38:
        parser.error("--profile-temperature must be finite and nonnegative in FP32")
    if not 0 < args.profile_top_p <= 1:
        parser.error("--profile-top-p must be in (0, 1]")
    if args.profile_temperature >= 1e-6 and not chain_dflash:
        parser.error("random sampling calibration requires chain DFlash TBO")
    supports_async_overlap = (
        args.execution_mode == "psd_tbo" and args.verify_cut == "auto" and not args.tree_budget
        and args.draft_algorithm == "dflash" and args.target_tp in (1, 2)
        and not args.target_kv_offload_fraction and not args.disable_draft_cuda_graph
        and not args.disable_target_cuda_graph
        and os.getenv("SGLANG_PSD_EXECUTOR_LEGACY", "0") != "1"
    )
    if supports_async_overlap and args.async_overlap is None:
        args.async_overlap = "off"
    elif not supports_async_overlap and args.async_overlap is not None:
        parser.error("--async_overlap requires optimized TP1/TP2 chain DFlash psd_tbo "
                     "with --verify-cut auto, CUDA graphs and resident target KV")
    if args.tail_merge and (args.role != "target" or not supports_async_overlap):
        parser.error("--tail-merge requires an optimized TP1/TP2 chain DFlash psd_tbo target "
                     "with --verify-cut auto, CUDA graphs and resident target KV")
    if args.draft_cut == "on":
        if (not supports_async_overlap or args.block_size != 16
                or args.online_calibration or args.cut_policy != "cut"):
            parser.error("--draft-cut on requires TP1/TP2 DFlash B16 chain TBO with raw "
                         "confidence verify cut, CUDA graphs and resident target KV")
    if args.cut_policy == "cut-feedback":
        args.online_calibration = True
    if args.slo_max_tokens < 0:
        parser.error("SLO max-tokens must be nonnegative")
    if not 0. <= args.slo_reserve_ratio <= 1.:
        parser.error("SLO reserve ratio must be in [0, 1]")
    if args.slo_rescue_max < 1 or args.slo_rescue_extra < 1:
        parser.error("SLO rescue plans and extra positions must be positive")
    if args.cut_policy != "cut" and (
        args.execution_mode != "psd_tbo"
        or args.verify_cut != "auto" or args.tree_budget
    ):
        parser.error("SLO policy requires chain psd_tbo with --verify-cut auto")
    if args.tbo_cut_objective == "period" and (
        args.execution_mode != "psd_tbo" or args.verify_cut != "auto" or args.tree_budget
    ):
        parser.error("TBO period objective requires chain psd_tbo with --verify-cut auto")
    if args.execution_mode == "psd_tbo" and args.verify_cut == "auto" and not args.tree_budget:
        args.tbo_cut_objective = "period"
    if args.online_calibration and (
        args.execution_mode != "psd_tbo"
        or args.verify_cut != "auto" or args.tree_budget
    ):
        parser.error("online calibration requires chain psd_tbo with --verify-cut auto")
    if args.execution_mode == "sbo_spectre":
        from .sbo_spectre import retry_threshold

        try:
            args.sbo_spectre_retry_fail_ratio = retry_threshold(
                args.sbo_spectre_retry_fail_ratio
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.verify_cut not in ("off", "auto"):
            parser.error("sbo_spectre supports --verify-cut off (full block) or auto")
        if args.sbo_spectre_retry_min_count < 0:
            parser.error("sbo_spectre retry minimum batch size must be nonnegative")
    if args.max_running_requests < 1 or args.block_size < 2:
        parser.error("require positive concurrency and block-size >= 2")
    if args.execution_mode == "pre_draft":
        if args.pre_draft_branches is None:
            args.pre_draft_branches = "auto"
        try:
            args.pre_draft_branch_grid = branch_grid(args.block_size, args.pre_draft_branches)
        except ValueError as exc:
            parser.error(str(exc))
        args.pre_draft_query_width = args.block_size * (1 + args.pre_draft_branch_grid[-1])
        if args.context_capacity <= args.pre_draft_query_width:
            parser.error("context capacity must exceed the pre_draft query width")
    elif args.pre_draft_branches is not None or args.acceptance_profile:
        parser.error("pre_draft branches and acceptance profile require pre_draft")
    pre_draft_auto = args.execution_mode == "pre_draft" and args.pre_draft_branches == "auto"
    if args.cost_profile and (
        args.execution_mode not in ("psd_tbo", "pre_draft") or args.tree_budget
        or (args.verify_cut != "auto" and not pre_draft_auto)
    ):
        parser.error("cost-profile requires chain auto CUT or pre_draft with automatic branches")
    if args.quality_datasets and (
        args.execution_mode != "pre_draft"
        or min(args.quality_prompts, args.quality_steps, args.quality_prompt_max_tokens)
        < 1
        or not 1 <= args.quality_cut <= args.block_size
    ):
        parser.error("invalid pre_draft quality probe configuration")
    args.microbatch = (
        args.max_running_requests
        if args.execution_mode in ("pre_draft", "sbo_spectre")
        else (args.max_running_requests + 1) // 2
    )
    return args


def main():
    args = parse_args()
    os.environ["SGLANG_RAGGED_VERIFY_MODE"] = "compact"
    os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "0"
    import torch

    from .model import (
        RemoteDraftExecutor,
        RemoteDSparkDraftExecutor,
        resolve_checkpoint,
    )
    from .transport import serve_drafter

    torch.set_grad_enabled(False)
    if args.role == "draft":
        if args.draft_algorithm == "dspark":
            handler = RemoteDSparkDraftExecutor(args)
        elif args.draft_algorithm == "dflash":
            handler = RemoteDraftExecutor(args)
        else:
            from .sbo_spectre_ar import ARDraftExecutor

            handler = ARDraftExecutor(args)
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
    if args.quality_datasets:
        from .quality import load_prompts

        args.quality_prompts = load_prompts(
            args.quality_datasets,
            tokenizer,
            args.quality_prompts,
            args.quality_prompt_max_tokens,
            0,
        )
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
