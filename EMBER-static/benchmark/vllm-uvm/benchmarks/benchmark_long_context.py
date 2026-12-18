# SPDX-License-Identifier: Apache-2.0
"""Offline LongBench/NIAH replay using the experimental KV allocator hook."""

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from long_context_sources import (
    LONGBENCH_ALL_TASKS,
    LONGBENCH_E_TASKS,
    LONGBENCH_TASKS,
    load_longbench,
    official_score,
    render_prompt,
    task_config,
)
from long_context_workloads import (
    encode,
    locality,
    make_niah,
    read_manifest,
    save_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(finite_json(data), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )


def command_output(command):
    try:
        return subprocess.check_output(
            command, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def csv_values(value, cast=int):
    return [cast(x.strip()) for x in value.split(",") if x.strip()]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--benchmark", choices=["longbench", "niah", "ruler"], default="niah"
    )
    p.add_argument("--mode", choices=["accuracy", "performance"], default="performance")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--revision", default="main")
    p.add_argument("--backends", default="vllm")
    p.add_argument("--allocator", choices=["native", "device", "managed"])
    p.add_argument("--library", type=Path, default=ROOT / "benchmarks/uvm_allocator.so")
    p.add_argument("--kv-cache-gib", type=float, default=12)
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.92,
        help="vLLM startup memory fraction; explicit KV GiB determines cache size",
    )
    p.add_argument("--cpu-offload-gib", type=float, default=12)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument(
        "--attention-backend", help="vLLM attention backend override, e.g. TRITON_ATTN"
    )
    p.add_argument(
        "--disable-flashinfer-autotune",
        action="store_true",
        help="disable optional FlashInfer startup autotuning",
    )
    p.add_argument("--batch-sizes", default="1,2,4,8,16,24,32")
    p.add_argument("--context-lengths", default="4096,8192,16384,32768")
    p.add_argument("--output-lengths", default="256")
    p.add_argument("--needle-depths", default="0,10,20,30,40,50,60,70,80,90,100")
    p.add_argument(
        "--num-prompts",
        type=int,
        default=32,
        help="per task, or per needle depth; 0 means all LongBench rows",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tasks", default=",".join(LONGBENCH_TASKS))
    p.add_argument("--extended", action="store_true")
    p.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--chat", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "benchmarks/data/longbench")
    p.add_argument(
        "--longbench-repo", type=Path, default=ROOT / "benchmarks/vendor/LongBench"
    )
    p.add_argument("--ruler-repo", type=Path, default=ROOT / "benchmarks/vendor/RULER")
    p.add_argument("--ruler-data", type=Path)
    p.add_argument(
        "--haystack",
        type=Path,
        default=(
            ROOT
            / "benchmarks/vendor/needle-in-a-haystack"
            / "needlehaystack/PaulGrahamEssays"
        ),
    )
    p.add_argument("--min-input-tokens", type=int, default=0)
    p.add_argument("--prefix-count", type=int, default=0)
    p.add_argument("--prefix-reuse-probability", type=float, default=0.8)
    p.add_argument(
        "--locality",
        choices=["sequential", "uniform", "zipf", "hotset"],
        default="sequential",
    )
    p.add_argument("--cache-state", choices=["cold", "warm"], default="cold")
    p.add_argument("--request-rate", type=float, default=math.inf)
    p.add_argument(
        "--max-concurrency",
        type=int,
        help="unsupported offline; use --batch-sizes for fixed batches",
    )
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--workload-dir",
        type=Path,
        help="reuse manifests from a prior run's workloads directory",
    )
    p.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    return p


def build_workload(args, tokenizer, context, output):
    rows = []
    decode_reserve = (
        max(csv_values(args.output_lengths)) if args.mode == "performance" else 128
    )
    if args.benchmark == "longbench":
        available = LONGBENCH_E_TASKS if args.extended else LONGBENCH_ALL_TASKS
        tasks = available if args.tasks == "all" else csv_values(args.tasks, str)
        for task in tasks:
            if task not in available:
                raise ValueError(f"{task} is not available in this LongBench split")
            cfg = task_config(task, repo=args.longbench_repo, extended=args.extended)
            for i, row in enumerate(
                load_longbench(
                    task,
                    extended=args.extended,
                    data_dir=args.data_dir,
                )
            ):
                prompt = render_prompt(task, row, repo=args.longbench_repo)
                tokens = encode(tokenizer, prompt, task, args.chat)
                # Context limits filter performance data only. Accuracy never truncates.
                if args.mode == "performance" and not (
                    max(args.min_input_tokens, context // 2)
                    <= len(tokens)
                    <= context - decode_reserve - (64 if args.prefix_count else 0)
                ):
                    continue
                rows.append(
                    {
                        **row,
                        "id": f"{task}-{i}",
                        "task": task,
                        "prompt": prompt,
                        "prompt_token_ids": tokens,
                        "context_length": len(tokens),
                        "max_tokens": cfg["max_gen"],
                    }
                )
                if (
                    args.num_prompts
                    and sum(r["task"] == task for r in rows) >= args.num_prompts
                ):
                    break
    elif args.benchmark == "niah":
        paths = (
            sorted(args.haystack.rglob("*.txt"))
            if args.haystack.is_dir()
            else [args.haystack]
        )
        corpus = "\n".join(p.read_text() for p in paths)
        rows = make_niah(
            tokenizer,
            context - decode_reserve - (64 if args.prefix_count else 0),
            csv_values(args.needle_depths),
            args.num_prompts,
            args.seed,
            corpus,
            args.chat,
        )
    else:
        if args.ruler_data is None:
            raise ValueError("--ruler-data must contain official prepared RULER JSONL")
        directory = args.ruler_data / str(context)
        if not directory.is_dir():
            raise ValueError(f"missing RULER context directory {directory}")
        for path in sorted(directory.rglob("*.jsonl")):
            if not path.parent.name.startswith("niah_"):
                raise ValueError("only official RULER niah_* tasks are supported")
            sidecar = path.with_suffix(".config.json")
            if not sidecar.exists():
                raise ValueError(f"missing RULER preparation metadata: {sidecar}")
            preparation = json.loads(sidecar.read_text())
            for key, expected in (
                ("model", args.model),
                ("model_revision", args.revision),
                ("seed", args.seed),
                ("context", context),
            ):
                if preparation.get(key) != expected:
                    raise ValueError(
                        f"RULER preparation {key} differs from requested setting"
                    )
            lines = path.read_text().strip().split("\n")
            if args.num_prompts and len(lines) < args.num_prompts:
                raise ValueError(
                    f"{path} has fewer than {args.num_prompts} requested prompts"
                )
            for i, line in enumerate(lines):
                if args.num_prompts and i >= args.num_prompts:
                    break
                row = json.loads(line)
                tokens = encode(tokenizer, row["input"], "ruler", False)
                rows.append(
                    {
                        **row,
                        "preparation": preparation,
                        "id": f"{path.parent.name}-{i}",
                        "task": path.parent.name,
                        "prompt": row["input"],
                        "prompt_token_ids": tokens,
                        "context_length": len(tokens),
                        "answers": row["outputs"],
                        "max_tokens": 128,
                    }
                )
    if args.prefix_count:
        if args.mode != "performance":
            raise ValueError("prefix trace modifications require performance mode")
        rows = locality(
            rows,
            tokenizer,
            count=args.prefix_count,
            probability=args.prefix_reuse_probability,
            policy=args.locality,
            seed=args.seed,
        )
    if args.prefix_count and any(
        len(r["prompt_token_ids"]) + decode_reserve > context for r in rows
    ):
        raise ValueError(
            "prefix trace exceeds context budget; prepare shorter RULER "
            "inputs or reduce output length"
        )
    if not rows:
        raise ValueError("no prompts selected by the workload configuration")
    return rows


def score_requests(args, requests):
    scores = {}
    if args.benchmark == "longbench":
        for task in sorted({r["task"] for r in requests}):
            rows = [r for r in requests if r["task"] == task]
            for row in rows:
                row["score"] = official_score(
                    task,
                    [row["prediction"]],
                    [row["answers"]],
                    row.get("all_classes", []),
                    repo=args.longbench_repo,
                )
            scores[task] = official_score(
                task,
                [r["prediction"] for r in rows],
                [r["answers"] for r in rows],
                rows[0].get("all_classes", []),
                repo=args.longbench_repo,
                extended=args.extended,
                lengths=[r["length"] for r in rows],
            )
    else:
        # Apply RULER's published substring retrieval metric to both its own
        # multi-needle tasks and the original single-needle task.
        sys.path.insert(0, str(args.ruler_repo / "scripts/eval"))
        try:
            from synthetic.constants import string_match_all

            for row in requests:
                row["score"] = string_match_all([row["prediction"]], [row["answers"]])
        finally:
            sys.path.pop(0)
    if args.benchmark != "longbench":
        for task in sorted({r["task"] for r in requests}):
            values = [r["score"] for r in requests if r["task"] == task]
            scores[task] = sum(values) / len(values)
    return finite_json(scores)


def cleanup_worker(llm, stack, result):
    """Preserve the original failure if CUDA cleanup raises another exception."""
    callbacks = []
    if llm is not None:
        callbacks.append(("engine_shutdown", llm.llm_engine.engine_core.shutdown))
    callbacks.append(("allocator_cleanup", stack.close))
    for stage, callback in callbacks:
        try:
            callback()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            result.setdefault("cleanup_errors", []).append(
                {
                    "stage": stage,
                    "error": error,
                    "traceback": traceback.format_exc(),
                }
            )
            if result["status"] == "success":
                result.update(
                    status="failed",
                    error=error,
                    failure_stage=stage,
                    traceback=traceback.format_exc(),
                )
            print(f"{stage} failed: {error}", file=sys.stderr, flush=True)


def worker(config_path):
    cfg = json.loads(config_path.read_text())
    args = argparse.Namespace(**cfg)
    for key in ("library", "longbench_repo", "ruler_repo"):
        setattr(args, key, Path(getattr(args, key)))
    destination = Path(args.result_dir)
    result = {"config": cfg, "status": "failed", "aggregate": {}, "requests": []}
    llm = None
    stack = ExitStack()
    stage = "initialization"
    try:
        if args.backend == "ember" and os.environ.get("EMBER_EXTERNAL") != "1":
            result["status"] = "unsupported"
            raise ValueError("set EMBER_EXTERNAL=1 after configuring EMBER externally")
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["VLLM_USE_SIMPLE_KV_OFFLOAD"] = "0"
        import torch
        from long_context_engine import allocator_context
        from long_context_metrics import memory_sampler

        from vllm import LLM, SamplingParams
        from vllm.v1.worker.gpu_worker import Worker

        result["environment"] = {
            "vllm": version("vllm"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_home": os.environ.get("CUDA_HOME"),
            "cuda_path": os.environ.get("CUDA_PATH"),
            "nvcc": command_output(["nvcc", "--version"]),
            "gpu": torch.cuda.get_device_name(),
            "device_capability": list(torch.cuda.get_device_capability()),
        }
        manifest = read_manifest(Path(args.manifest))
        result["workload_sha256"] = manifest["sha256"]
        rows = manifest["requests"]
        stage = "allocator_setup"
        state = stack.enter_context(allocator_context(args, Worker))
        scheduler_token_budget = min(2048, args.batch_size * args.max_model_len)
        stage = "engine_initialization"
        llm = LLM(
            model=args.model,
            revision=args.revision,
            tokenizer_revision=args.revision,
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
            gpu_memory_utilization=getattr(args, "gpu_memory_utilization", 0.8),
            kv_offloading_size=args.cpu_offload_gib
            if args.backend == "offload"
            else None,
            kv_offloading_backend="native",
            max_model_len=args.max_model_len,
            max_num_seqs=args.batch_size,
            max_num_batched_tokens=scheduler_token_budget,
            attention_config={"backend": args.attention_backend}
            if getattr(args, "attention_backend", None)
            else {},
            kernel_config={"enable_flashinfer_autotune": False}
            if getattr(args, "disable_flashinfer_autotune", False)
            else {},
            enable_chunked_prefill=True,
            disable_log_stats=False,
            seed=args.seed,
        )
        stage = "post_initialization_synchronize"
        torch.cuda.synchronize()
        if args.allocator != "native" and not state["allocation"].get(
            "kv_pointer_type_verified"
        ):
            raise RuntimeError("KV allocator hook was not reached")
        params = []
        tokenizer = llm.get_tokenizer()
        for row in rows:
            stop_ids = None
            if args.mode == "accuracy" and row["task"] == "samsum":
                stop_ids = [tokenizer.encode("\n", add_special_tokens=False)[-1]]
            params.append(
                SamplingParams(
                    temperature=0,
                    seed=args.seed,
                    max_tokens=row["max_tokens"]
                    if args.mode == "accuracy"
                    else args.output_tokens,
                    ignore_eos=args.ignore_eos if args.mode == "performance" else False,
                    stop_token_ids=stop_ids,
                    min_tokens=1 if stop_ids else 0,
                )
            )
        prompts = [{"prompt_token_ids": r["prompt_token_ids"]} for r in rows]
        stage = "warm_cache_pass"
        if args.cache_state == "warm":
            for start in range(0, len(rows), args.batch_size):
                llm.generate(
                    prompts[start : start + args.batch_size],
                    params[start : start + args.batch_size],
                    use_tqdm=False,
                )
        before = [vars(m) for m in llm.get_metrics()]
        torch.cuda.synchronize()
        stage = "measured_inference"
        with memory_sampler() as memory:
            start_time = time.perf_counter()
            outputs = []
            for start in range(0, len(rows), args.batch_size):
                outputs.extend(
                    llm.generate(
                        prompts[start : start + args.batch_size],
                        params[start : start + args.batch_size],
                        use_tqdm=False,
                    )
                )
            torch.cuda.synchronize()
            duration = time.perf_counter() - start_time
        stage = "collecting_results"
        if len(outputs) != len(rows):
            raise RuntimeError("engine returned an unexpected request count")
        for row, output, param in zip(rows, outputs, params):
            completion = output.outputs[0]
            n = len(completion.token_ids)
            stats = output.metrics
            ttft = getattr(stats, "first_token_latency", None)
            first = getattr(stats, "first_token_ts", 0)
            last = getattr(stats, "last_token_ts", 0)
            decode = last - first if first and last else None
            result["requests"].append(
                {
                    **{k: v for k, v in row.items() if k != "prompt_token_ids"},
                    "prediction": completion.text,
                    "output_token_ids": list(completion.token_ids),
                    "finish_reason": completion.finish_reason,
                    "actual_output_tokens": n,
                    "requested_output_tokens": param.max_tokens,
                    "cached_prompt_tokens": output.num_cached_tokens,
                    "ttft": ttft,
                    "tpot": decode / (n - 1) if decode is not None and n > 1 else None,
                    "latency": ttft + decode
                    if ttft is not None and decode is not None
                    else None,
                    "itl": None,
                    "preemptions": getattr(stats, "num_preemptions", None),
                }
            )
        inp = sum(len(p["prompt_token_ids"]) for p in prompts)
        out = sum(r["actual_output_tokens"] for r in result["requests"])
        aggregate = {
            "seconds": duration,
            "output_tokens_per_second": out / duration,
            "actual_mean_input_tokens": inp / len(rows),
            "actual_max_input_tokens": max(len(p["prompt_token_ids"]) for p in prompts),
            "requested_max_total_tokens": max(
                len(r["prompt_token_ids"]) + p.max_tokens for r, p in zip(rows, params)
            ),
            "actual_max_total_tokens": max(
                len(r["prompt_token_ids"]) + len(o.outputs[0].token_ids)
                for r, o in zip(rows, outputs)
            ),
            "cached_prompt_tokens": sum(o.num_cached_tokens or 0 for o in outputs),
            "input_tokens_per_second": inp / duration,
            "total_tokens_per_second": (inp + out) / duration,
            "requests_per_second": len(rows) / duration,
            **memory,
        }
        for key in ("ttft", "tpot", "latency"):
            values = sorted(r[key] for r in result["requests"] if r[key] is not None)
            for label, fraction in (
                ("mean", None),
                ("median", 0.5),
                ("p95", 0.95),
                ("p99", 0.99),
            ):
                aggregate[f"{key}_{label}"] = (
                    (
                        sum(values) / len(values)
                        if fraction is None
                        else values[round((len(values) - 1) * fraction)]
                    )
                    if values
                    else None
                )
        # FP16 full-attention estimate only; no guess for hybrid/sliding caches.
        model = llm.llm_engine.vllm_config.model_config.hf_config
        text = model.get_text_config() if hasattr(model, "get_text_config") else model
        kv_per_token = None
        if getattr(text, "model_type", None) in {"qwen2", "llama"} and not getattr(
            text, "use_sliding_window", False
        ):
            kv_per_token = (
                2
                * text.num_hidden_layers
                * text.num_key_value_heads
                * getattr(
                    text, "head_dim", text.hidden_size // text.num_attention_heads
                )
                * 2
            )
        max_active_tokens = max(
            sum(
                math.ceil((len(r["prompt_token_ids"]) + p.max_tokens) / args.block_size)
                * args.block_size
                for r, p in zip(
                    rows[i : i + args.batch_size], params[i : i + args.batch_size]
                )
            )
            for i in range(0, len(rows), args.batch_size)
        )
        free = state["allocation"].get("free_device_bytes_before_kv")
        offered = max_active_tokens * kv_per_token if kv_per_token else None
        aggregate.update(
            {
                "estimated_offered_active_kv_bytes": offered,
                "offered_oversubscription_ratio": offered / free
                if offered is not None and free
                else None,
                "actual_admitted_active_kv_bytes": None,
                "resident_kv_bytes": None,
                "uvm_page_faults": None,
                "pcie_transfer_bytes": None,
                "prefetched_bytes": None,
                "useful_prefetched_bytes": None,
                "unused_prefetched_bytes": None,
            }
        )
        state["allocation"]["engine_num_gpu_blocks"] = (
            llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
        )
        if state["library"] is not None:
            state["allocation"]["pool_cumulative_allocated_bytes"] = state[
                "library"
            ].experiment_allocated_bytes()
        result.update(
            accuracy_scope="full selected tasks" if args.num_prompts == 0 else "subset",
            status="success",
            aggregate=aggregate,
            allocation=state["allocation"],
            metrics_before=before,
            metrics_after=[vars(m) for m in llm.get_metrics()],
        )
        if args.mode == "accuracy":
            stage = "accuracy_scoring"
            result["accuracy"] = score_requests(args, result["requests"])
        result["environment"].update(
            {
                "vllm": version("vllm"),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(),
                "model_revision": args.revision,
                "allocator_library": str(args.library),
                "ember_external": os.environ.get("EMBER_EXTERNAL"),
                "scheduler": {
                    "max_num_seqs": args.batch_size,
                    "max_num_batched_tokens": scheduler_token_budget,
                    "chunked_prefill": True,
                    "eager": True,
                },
                "driver": command_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=driver_version",
                        "--format=csv,noheader",
                    ]
                ),
                "kv_cache_dtype": "FP16 (auto with half model)",
            }
        )
    except Exception as exc:
        if result["status"] != "unsupported":
            result["status"] = (
                "oom" if "out of memory" in str(exc).lower() else "failed"
            )
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        result["failure_stage"] = stage
        print(result["traceback"], file=sys.stderr, flush=True)
    finally:
        dump(destination / "result.json", result)
        cleanup_worker(llm, stack, result)
        dump(destination / "result.json", result)
    return 0 if result["status"] == "success" else 1


def run(args):
    if args.request_rate != math.inf or args.max_concurrency is not None:
        raise ValueError(
            "offline fixed batches do not implement arrival rates or API concurrency"
        )
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("GPU memory utilization must be in (0, 1]")
    backends = csv_values(args.backends, str)
    if not set(backends) <= {"vllm", "offload", "uvm", "ember"}:
        raise ValueError("unknown backend")
    if args.allocator and any(
        b != "ember" and args.allocator != ("managed" if b == "uvm" else "native")
        for b in backends
    ):
        raise ValueError(
            "ALLOCATOR override conflicts with backend; use ember for external setup"
        )
    if args.extended and args.tasks == ",".join(LONGBENCH_TASKS):
        args.tasks = ",".join(t for t in LONGBENCH_TASKS if t in LONGBENCH_E_TASKS)
    contexts = csv_values(args.context_lengths)
    outputs = csv_values(args.output_lengths)
    batches = csv_values(args.batch_sizes)
    for name, values in (
        ("backends", backends),
        ("contexts", contexts),
        ("outputs", outputs),
        ("batches", batches),
    ):
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{name} must be nonempty and contain no duplicates")
    if (
        min(contexts + outputs + batches + [args.repeats, args.block_size]) <= 0
        or args.num_prompts < 0
    ):
        raise ValueError("lengths, batches, repeats and block size must be positive")
    if args.kv_cache_gib <= 0 or args.cpu_offload_gib < 0 or args.timeout <= 0:
        raise ValueError("invalid memory budget or timeout")
    if args.benchmark == "niah" and args.num_prompts == 0:
        raise ValueError("NIAH requires a positive prompt count")
    root = args.output_dir or ROOT / "results" / datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )
    if (root / "config.json").exists():
        raise FileExistsError(f"refusing to overwrite existing run {root}")
    root.mkdir(parents=True, exist_ok=True)
    args.output_dir = root
    configuration = {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
    }
    configuration["request_rate"] = "inf"
    configuration["cuda_launch_blocking"] = os.environ.get("CUDA_LAUNCH_BLOCKING")
    configuration["flashinfer_sampler"] = os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")
    configuration["repository_commit"] = command_output(["git", "rev-parse", "HEAD"])
    configuration["vllm_version"] = version("vllm")
    files = [Path(__file__), *Path(__file__).parent.glob("long_context_*.py")]
    configuration["benchmark_code_sha256"] = hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted(files))
    ).hexdigest()
    configuration["library_sha256"] = (
        hashlib.sha256(args.library.read_bytes()).hexdigest()
        if args.library.is_file()
        else None
    )
    dump(root / "config.json", configuration)
    dump(
        root / "environment.json",
        {
            "commit": command_output(["git", "rev-parse", "HEAD"]),
            "dirty": command_output(["git", "status", "--short"]),
            "python": sys.version,
            "vllm_installed_version": version("vllm"),
            "dependencies": {
                d.metadata["Name"]: d.version
                for d in importlib.metadata.distributions()
            },
            "dataset_source": json.loads((args.data_dir / "source.json").read_text())
            if (args.data_dir / "source.json").exists()
            else None,
            "source_commits": {
                name: command_output(["git", "-C", str(path), "rev-parse", "HEAD"])
                for name, path in (
                    ("longbench", args.longbench_repo),
                    ("ruler", args.ruler_repo),
                )
            },
        },
    )
    from transformers import AutoConfig, AutoTokenizer

    model = AutoConfig.from_pretrained(args.model, revision=args.revision)
    resolved = getattr(model, "_commit_hash", None) or args.revision
    args.revision = resolved
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=resolved)
    supported = getattr(model, "max_position_embeddings", None)
    if not isinstance(supported, int):
        raise ValueError("cannot determine supported model context window")
    manifests = []
    workload_parameters = {
        key: configuration[key]
        for key in (
            "seed",
            "benchmark",
            "mode",
            "chat",
            "tasks",
            "extended",
            "num_prompts",
            "needle_depths",
            "prefix_count",
            "prefix_reuse_probability",
            "locality",
            "min_input_tokens",
            "output_lengths",
        )
    }
    # Accuracy is independent of the performance length sweep.
    for context, output in itertools.product(
        [max(contexts)]
        if args.mode == "accuracy" and args.benchmark == "longbench"
        else contexts,
        [outputs[0]] if args.mode == "accuracy" else outputs,
    ):
        path = (
            args.workload_dir or root / "workloads"
        ) / f"{args.benchmark}-{args.mode}-{context}-{output}.json"
        if path.exists():
            manifest = read_manifest(path)
            if any(
                manifest["config"].get(key) != value
                for key, value in {
                    "model": args.model,
                    "model_revision": resolved,
                    "context_length": context,
                    "output_tokens": output,
                }.items()
            ):
                raise ValueError(
                    "manifest model/context/output identity differs from this run"
                )
            if manifest["config"].get("parameters") != workload_parameters:
                raise ValueError("manifest workload parameters differ from this run")
        else:
            if args.workload_dir:
                raise FileNotFoundError(path)
            preparation_error = None
            try:
                rows = build_workload(args, tokenizer, context, output)
            except (ValueError, FileNotFoundError) as exc:
                rows = []
                preparation_error = str(exc)
            manifest = save_manifest(
                path,
                {
                    "parameters": workload_parameters,
                    "preparation_error": preparation_error,
                    "model": args.model,
                    "model_revision": resolved,
                    "seed": args.seed,
                    "benchmark": args.benchmark,
                    "mode": args.mode,
                    "context_length": context,
                    "output_tokens": output,
                    "chat": args.chat,
                },
                rows,
            )
        rows = manifest["requests"]
        needed = max(
            (
                len(r["prompt_token_ids"])
                + (r["max_tokens"] if args.mode == "accuracy" else output)
                for r in rows
            ),
            default=0,
        )
        manifests.append((context, output, path, needed))
    dump(root / "workload_manifest.json", {"manifests": [str(x[2]) for x in manifests]})
    configuration["workload_suite_sha256"] = hashlib.sha256(
        "".join(read_manifest(x[2])["sha256"] for x in manifests).encode()
    ).hexdigest()
    dump(root / "config.json", configuration)
    if args.prepare_only:
        errors = [
            read_manifest(x[2])["config"].get("preparation_error") for x in manifests
        ]
        for error in errors:
            if error:
                print(f"Unsupported workload: {error}", file=sys.stderr)
        print(root)
        return int(any(errors))
    summaries = []
    backends = csv_values(args.backends, str)
    if not set(backends) <= {"vllm", "offload", "uvm", "ember"}:
        raise ValueError("unknown backend")
    for context, output, manifest, needed in manifests:
        for batch, repeat, backend in itertools.product(
            batches, range(args.repeats), backends
        ):
            destination = (
                root
                / args.benchmark
                / backend
                / f"c{context}-b{batch}-o{output}-r{repeat}"
            )
            if (destination / "result.json").exists():
                raise FileExistsError(f"refusing to overwrite {destination}")
            cfg = {
                **configuration,
                "backend": backend,
                "context_length": context,
                "batch_size": batch,
                "output_tokens": output,
                "repeat": repeat,
                "manifest": str(manifest.resolve()),
                "result_dir": str(destination.resolve()),
                "max_model_len": needed,
                "revision": resolved,
                "allocator": args.allocator
                or ("managed" if backend == "uvm" else "native"),
                "preparation_error": read_manifest(manifest)["config"].get(
                    "preparation_error"
                ),
                "require_oversubscription": False,
                "batch_semantics": "offline fixed batches; not API concurrency",
                "context_semantics": (
                    "RULER preparation sequence budget with 128-token answer reserve"
                    if args.benchmark == "ruler"
                    else "total sequence budget / LongBench token-length bin ceiling"
                ),
            }
            if backend == "offload" and cfg["allocator"] != "native":
                raise ValueError("CPU offload must use native allocator")
            dump(destination / "config.json", cfg)
            if needed > supported or cfg["preparation_error"]:
                dump(
                    destination / "result.json",
                    {
                        "config": cfg,
                        "status": "unsupported",
                        "error": cfg["preparation_error"]
                        or (
                            f"needs {needed} tokens; model supports {supported}; "
                            "no truncation performed"
                        ),
                    },
                )
            with (destination / "run.log").open("w") as log:
                try:
                    if (destination / "result.json").exists():
                        child = None
                    else:
                        child = subprocess.run(
                            [
                                sys.executable,
                                str(Path(__file__).resolve()),
                                "--worker-config",
                                str(destination / "config.json"),
                            ],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=args.timeout,
                        )
                    if (
                        child is not None
                        and child.returncode
                        and (destination / "result.json").exists()
                    ):
                        existing = json.loads((destination / "result.json").read_text())
                        if existing.get("status") == "success":
                            existing.update(
                                status="failed",
                                error=(
                                    f"worker cleanup exited {child.returncode}; "
                                    "see run.log"
                                ),
                            )
                            dump(destination / "result.json", existing)
                    if not (destination / "result.json").exists():
                        dump(
                            destination / "result.json",
                            {
                                "config": cfg,
                                "status": "failed",
                                "error": f"worker exit {child.returncode}; see run.log",
                            },
                        )
                except subprocess.TimeoutExpired:
                    dump(
                        destination / "result.json",
                        {"config": cfg, "status": "timeout"},
                    )
            result = json.loads((destination / "result.json").read_text())
            summaries.append(
                {
                    "backend": backend,
                    "benchmark": args.benchmark,
                    "mode": args.mode,
                    "context_length": context,
                    "batch_size": batch,
                    "output_tokens": output,
                    "repeat": repeat,
                    "status": result["status"],
                    **result.get("aggregate", {}),
                }
            )
            print(
                f"{backend} context={context} batch={batch} output={output} "
                f"repeat={repeat}: {result['status']}",
                flush=True,
            )
            keys = list(dict.fromkeys(k for row in summaries for k in row))
            with (root / "summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=keys)
                writer.writeheader()
                writer.writerows(summaries)
    print(root)
    return int(any(r["status"] != "success" for r in summaries))


if __name__ == "__main__":
    arguments = parser().parse_args()
    sys.exit(
        worker(arguments.worker_config) if arguments.worker_config else run(arguments)
    )
