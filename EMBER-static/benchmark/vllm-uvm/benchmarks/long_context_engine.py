# SPDX-License-Identifier: Apache-2.0
"""Shared vLLM engine setup for long-context KV-cache experiments.

The helper deliberately uses the same CUDA pluggable allocator and worker hook
as ``benchmark_uvm.py``.  It does not invent allocator names: ``native`` is
the regular PyTorch allocator, while ``device`` and ``managed`` are the
allocator entry points exported by the experiment library.
"""

import ctypes
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch


@contextmanager
def allocator_context(args, worker_cls):
    """Install the selected KV allocator while an engine is constructed.

    Args:
        args: Namespace with ``allocator``, ``library``, ``kv_cache_gib`` and
            optional ``require_oversubscription`` attributes.
        worker_cls: ``vllm.v1.worker.gpu_worker.Worker`` class to patch.

    Yields:
        A dictionary containing allocation checks and the loaded allocator
        library.  The dictionary is populated after the KV cache is created.

    """
    import torch

    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("this experiment requires an NVIDIA CUDA GPU")
    if torch.cuda.memory.get_allocator_backend() != "native":
        raise RuntimeError(
            "use PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False"
        )
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")

    info = {}
    library = None
    pool = None
    hook = nullcontext()
    allocator_name = getattr(args, "allocator", "native")
    if allocator_name != "native":
        path = str(Path(args.library).resolve())
        library = ctypes.CDLL(path)
        library.experiment_allocated_bytes.restype = ctypes.c_ulonglong
        library.experiment_is_managed.argtypes = [ctypes.c_void_p]
        if (
            allocator_name == "managed"
            and library.experiment_concurrent_managed_access() != 1
        ):
            raise RuntimeError("GPU/driver does not support managed oversubscription")
        allocator = torch.cuda.memory.CUDAPluggableAllocator(
            path, f"{allocator_name}_malloc", "experiment_free"
        )
        pool = torch.cuda.MemPool(allocator.allocator())

        @contextmanager
        def kv_context(worker):
            torch.cuda.synchronize()
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            info["free_device_bytes_before_kv"] = free_bytes
            info["device_total_bytes"] = total_bytes
            info["kv_budget_bytes"] = int(args.kv_cache_gib * 2**30)
            info["kv_budget_exceeds_free_device_memory"] = (
                info["kv_budget_bytes"] > free_bytes
            )
            if (
                getattr(args, "require_oversubscription", False)
                and not info["kv_budget_exceeds_free_device_memory"]
            ):
                raise RuntimeError("KV budget fits in free VRAM; increase cache size")
            parameters = list(worker.model_runner.get_model().parameters())
            if any(
                library.experiment_is_managed(p.data_ptr()) != 0 for p in parameters
            ):
                raise RuntimeError("model weights must remain ordinary device memory")
            info["ordinary_device_weight_tensors_checked"] = len(parameters)
            with torch.cuda.use_mem_pool(pool):
                yield
            torch.cuda.synchronize()
            segments = pool.snapshot()
            expected = int(allocator_name == "managed")
            if not segments or any(
                library.experiment_is_managed(segment["address"]) != expected
                for segment in segments
            ):
                raise RuntimeError("KV backing allocation has unexpected pointer type")
            info["kv_pointer_type_verified"] = True

        original_context = worker_cls._maybe_get_memory_pool_context

        def memory_context(worker, tag):
            if tag == "kv_cache":
                return kv_context(worker)
            return original_context(worker, tag)

        hook = patch.object(
            worker_cls, "_maybe_get_memory_pool_context", memory_context
        )
    else:
        # Record memory immediately before vLLM allocates the KV cache.  Doing
        # this at helper entry would include model loading and is misleading.
        original_context = worker_cls._maybe_get_memory_pool_context

        @contextmanager
        def kv_context(worker):
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            info.update(
                free_device_bytes_before_kv=free_bytes,
                device_total_bytes=total_bytes,
                kv_budget_bytes=int(args.kv_cache_gib * 2**30),
                kv_budget_exceeds_free_device_memory=(
                    int(args.kv_cache_gib * 2**30) > free_bytes
                ),
            )
            with original_context(worker, "kv_cache"):
                yield

        def memory_context(worker, tag):
            if tag == "kv_cache":
                return kv_context(worker)
            return original_context(worker, tag)

        hook = patch.object(
            worker_cls, "_maybe_get_memory_pool_context", memory_context
        )

    with hook:
        yield {"allocation": info, "library": library}
