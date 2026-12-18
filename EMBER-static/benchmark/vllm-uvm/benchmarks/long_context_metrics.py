# SPDX-License-Identifier: Apache-2.0
"""Optional process and GPU memory sampling for benchmark workloads."""

import os
import threading
from contextlib import contextmanager, suppress


def _nvml_handle():
    try:
        import pynvml
        import torch
    except ImportError:
        return None, None
    try:
        pynvml.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            device_uuid = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(device_uuid, bytes):
                device_uuid = device_uuid.decode()
            if device_uuid == uuid:
                return pynvml, handle
    except (pynvml.NVMLError, OSError, RuntimeError, AttributeError):
        pass
    with suppress(pynvml.NVMLError):
        pynvml.nvmlShutdown()
    return None, None


@contextmanager
def memory_sampler(interval=0.1):
    """Yield a result populated with peak RSS and device memory on exit."""
    result = {"peak_host_ram_bytes": None, "peak_device_used_bytes": None}
    stop = threading.Event()
    samples = {"host": [], "device": []}
    try:
        import psutil

        process = psutil.Process(os.getpid())
    except ImportError:
        process = None
    pynvml, handle = _nvml_handle()

    def sample():
        while not stop.is_set():
            if process is not None:
                with suppress(OSError, RuntimeError):
                    samples["host"].append(process.memory_info().rss)
            if pynvml is not None:
                with suppress(pynvml.NVMLError):
                    samples["device"].append(
                        pynvml.nvmlDeviceGetMemoryInfo(handle).used
                    )
            stop.wait(interval)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield result
    finally:
        stop.set()
        thread.join(timeout=max(1.0, 2 * interval))
        result["peak_host_ram_bytes"] = max(samples["host"], default=None)
        result["peak_device_used_bytes"] = max(samples["device"], default=None)
        if pynvml is not None:
            with suppress(pynvml.NVMLError):
                pynvml.nvmlShutdown()
