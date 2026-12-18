# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare KV-only UVM allocation with vLLM CPU prefix-cache offloading."""

import argparse
import gc
import json
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--allocator", choices=["native", "device", "managed"], default="native"
    )
    parser.add_argument(
        "--library", type=Path, default=Path("benchmarks/uvm_allocator.so")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kv-cache-gib", type=float, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--cpu-offload-gib", type=float, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="KV block size in tokens; omit to use vLLM's default",
    )
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--input-tokens", type=int, default=1024)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--require-oversubscription", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.kv_cache_gib,
            args.batch_size,
            args.num_prompts,
            args.input_tokens,
            args.output_tokens,
            args.repeats,
        )
        <= 0
    ):
        parser.error(
            "cache size, batch size, prompt count, tokens and repeats must be > 0"
        )
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("GPU memory utilization must be in (0, 1]")
    if args.input_tokens < 32:
        parser.error("input tokens must be >= 32 to make distinct prefixes")
    if args.block_size is not None and args.block_size <= 0:
        parser.error("block size must be positive")
    if args.cpu_offload_gib < 0:
        parser.error("CPU offload size must be non-negative")
    if args.cpu_offload_gib and args.allocator != "native":
        parser.error("run CPU offloading with the native allocator separately from UVM")
    if args.require_oversubscription and args.allocator != "managed":
        parser.error("--require-oversubscription requires --allocator managed")
    return args


def main():
    args = parse_args()
    # Allocation contexts are thread-local, so keep the engine in process.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_SIMPLE_KV_OFFLOAD"] = "0"
    import torch
    from long_context_engine import allocator_context

    from vllm import LLM, SamplingParams
    from vllm.v1.worker.gpu_worker import Worker

    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("this experiment requires an NVIDIA CUDA GPU")
    if torch.cuda.memory.get_allocator_backend() != "native":
        raise RuntimeError(
            "use PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False"
        )
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")

    llm = None
    with allocator_context(args, Worker) as state:
        allocation_info = state["allocation"]
        library = state["library"]
        try:
            start = time.perf_counter()
            llm = LLM(
                model=args.model,
                dtype="half",
                kv_cache_dtype="auto",
                block_size=args.block_size,
                distributed_executor_backend="uni",
                tensor_parallel_size=1,
                enforce_eager=True,
                enable_sleep_mode=False,
                enable_cumem_allocator=False,
                enable_prefix_caching=True,
                kv_cache_memory_bytes=int(args.kv_cache_gib * 2**30),
                gpu_memory_utilization=getattr(args, "gpu_memory_utilization", 0.4),
                kv_offloading_size=args.cpu_offload_gib or None,
                kv_offloading_backend="native",
                max_model_len=args.input_tokens + args.output_tokens,
                max_num_seqs=args.batch_size,
                max_num_batched_tokens=min(
                    2048, args.batch_size * (args.input_tokens + args.output_tokens)
                ),
                enable_chunked_prefill=True,
                disable_log_stats=False,
                seed=0,
            )
            torch.cuda.synchronize()
            load_seconds = time.perf_counter() - start
            if library and not allocation_info.get("kv_pointer_type_verified"):
                raise RuntimeError("KV allocation hook was not reached")

            tokenizer = llm.get_tokenizer()
            pattern = tokenizer.encode(
                "Virtual memory maps logical addresses to physical memory. ",
                add_special_tokens=False,
            )
            prompts = []
            for index in range(args.num_prompts):
                prefix = tokenizer.encode(
                    f"Document {index}: ", add_special_tokens=False
                )
                if len(prefix) >= args.input_tokens:
                    raise RuntimeError("input token budget is too small for the prefix")
                tokens = prefix + pattern * (args.input_tokens // len(pattern) + 1)
                prompts.append({"prompt_token_ids": tokens[: args.input_tokens]})
            sampling = SamplingParams(
                temperature=0, max_tokens=args.output_tokens, ignore_eos=True
            )
            rounds = []
            # First pass is cold. Later passes revisit the same documents in order.
            for repeat in range(args.repeats):
                outputs = []
                start = time.perf_counter()
                for offset in range(0, len(prompts), args.batch_size):
                    outputs.extend(
                        llm.generate(
                            prompts[offset : offset + args.batch_size],
                            sampling,
                            use_tqdm=False,
                        )
                    )
                torch.cuda.synchronize()
                duration = time.perf_counter() - start
                tokens = [list(item.outputs[0].token_ids) for item in outputs]
                rounds.append(
                    {
                        "pass": repeat,
                        "seconds": duration,
                        "output_tokens_per_second": sum(map(len, tokens)) / duration,
                        "cached_prompt_tokens": sum(
                            item.num_cached_tokens or 0 for item in outputs
                        ),
                        "token_ids": tokens,
                        "metrics": [asdict(metric) for metric in llm.get_metrics()],
                    }
                )
                print(
                    json.dumps(
                        {
                            k: v
                            for k, v in rounds[-1].items()
                            if k not in ("token_ids", "metrics")
                        }
                    )
                )

            import vllm

            result = {
                **{
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                "gpu": torch.cuda.get_device_name(),
                "device_total_bytes": torch.cuda.mem_get_info()[1],
                "torch": torch.__version__,
                "vllm": vllm.__version__,
                "cuda": torch.version.cuda,
                "load_seconds": load_seconds,
                "median_revisit_tokens_per_second": (
                    statistics.median(
                        item["output_tokens_per_second"] for item in rounds[1:]
                    )
                    if len(rounds) > 1
                    else None
                ),
                "allocation": allocation_info,
                "pool_cumulative_allocated_bytes": (
                    library.experiment_allocated_bytes() if library else None
                ),
                "rounds": rounds,
            }
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        finally:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()
                del llm
            gc.collect()
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
