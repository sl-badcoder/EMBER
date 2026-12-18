# Experimental KV-only CUDA unified memory

Pass `--block-size 16` to `benchmarks/benchmark_uvm.py` to set the KV block size
in tokens. Omitting the option preserves vLLM's default. Supported sizes depend
on the model and attention backend; vLLM validates compatibility at startup.
The requested size is recorded in the benchmark JSON. Use the same block size
for native CPU-offload and managed-cache comparisons.

`benchmarks/benchmark_uvm.py` compares a KV cache backed by `cudaMallocManaged`
with vLLM's native CPU prefix-cache offloading. It is an opt-in standalone
experiment on the `experiment/cuda-uvm-allocator` branch. Normal vLLM allocation
is unchanged. Run the following on the **target NVIDIA GPU machine**, from
this checkout with a working CUDA vLLM environment.

## Requirements and build

Use Linux, a GPU/driver reporting `concurrentManagedAccess=1`, a CUDA toolkit
with `nvcc`, and sufficient free host RAM. The managed mode checks the device
capability before loading the model. A 16 GiB GPU with at least 32 GiB of system
RAM is a starting configuration; actual available RAM and other processes
matter. Avoid OS swapping, which introduces a separate storage bottleneck.

Build the standalone callback library; no vLLM C++ rebuild is required:

```bash
nvcc -shared -Xcompiler -fPIC benchmarks/uvm_allocator.cu -o benchmarks/uvm_allocator.so
export PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False
```

The script uses one GPU, the in-process executor, eager execution, FP16 weights
and FP16 KV, prefix caching, and chunked prefill with a step budget of up to 2048 tokens, capped at
`max_num_seqs * max_model_len` so startup dummy requests fit their context.
It disables sleep mode and the separate CuMem allocator. CUDA graphs,
distributed execution and SSD offloading are outside this experiment.

## A 16 GiB GPU example

Use `Qwen/Qwen2.5-3B-Instruct`. Its weights require roughly 6 GiB in FP16,
leaving space for a conventional GPU-resident model and its temporary tensors.
The [model configuration](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/config.json)
has 36 layers, 2 KV heads, and a 128-element head dimension. For full attention
with FP16 KV, the unpadded KV footprint per token is:

```text
2 (K and V) × 36 layers × 2 KV heads × 128 elements × 2 bytes = 36 KiB/token
32 documents × 10,240 tokens × 36 KiB = 11.25 GiB of prompt KV
4 active documents × 10,240 tokens × 36 KiB = 1.40625 GiB of prompt KV
```

Thus a 12 GiB logical KV cache can retain the document set, while only about
1.4 GiB is needed by the four active prompts at once, plus decode KV. Weights
plus the entire cache exceed 16 GiB, but weights plus the active subset fit.
This is a starting hypothesis to test, not a measured performance guarantee.

First establish the GPU-only baseline. These commands deliberately use a
conservative 6 GiB GPU KV budget; increase it toward the largest stable size
on your target before drawing performance conclusions:

```bash
.venv/bin/python benchmarks/benchmark_uvm.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --allocator native --kv-cache-gib 6 \
  --num-prompts 32 --batch-size 4 --input-tokens 10240 \
  --output-tokens 64 --repeats 3 --output /tmp/kv-gpu.json
```

Then run the native CPU-offload baseline with the same request trace:

```bash
.venv/bin/python benchmarks/benchmark_uvm.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --allocator native --kv-cache-gib 6 --cpu-offload-gib 12 \
  --num-prompts 32 --batch-size 4 --input-tokens 10240 \
  --output-tokens 64 --repeats 3 --output /tmp/kv-cpu-offload.json
```

Finally run the managed KV cache in a fresh process:

```bash
.venv/bin/python benchmarks/benchmark_uvm.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --allocator managed --kv-cache-gib 12 --require-oversubscription \
  --num-prompts 32 --batch-size 4 --input-tokens 10240 \
  --output-tokens 64 --repeats 3 --output /tmp/kv-uvm.json
```

The offload host budget is intentionally large enough to hold the full prefix
trace. Some GPU blocks also have CPU copies, so GPU and CPU cache sizes cannot
simply be added to infer unique useful capacity. This recipe establishes that
both mechanisms work; it does **not** enforce equal GPU residency or equal host
consumption. For a system comparison, give both runs the same available machine
resources, tune the native GPU cache to use its available VRAM, and report
actual GPU/host usage. Sweep the CPU tier budget too, rather than treating this
one allocation as a matched-capacity experiment.

To isolate the custom-pool overhead without oversubscribing, also run
`--allocator device --kv-cache-gib 6` with the same other arguments. It uses
`cudaMalloc` through the same memory-pool interface as managed mode.

## What the experiment checks and measures

Only the context passed to vLLM's backing KV tensor allocation uses the custom
pool. Model weights and runtime temporaries keep the ordinary PyTorch allocator.
The script checks model parameter pointer types and the actual KV pool pointer
types. A missed hook fails explicitly. This uses a private worker method in
this checkout; it is not a general plugin supported across vLLM versions.

The KV allocation is explicitly sized with `kv_cache_memory_bytes`, bypassing
automatic cache-budget estimation. Before allocating KV,
`--require-oversubscription` checks that its budget exceeds currently free
VRAM. vLLM zero-initializes the backing KV buffer, touching its pages during
startup. Neither that check nor pointer type verifies steady-state migration;
use NVIDIA profiling tools to measure UVM faults and host/device transfers.
A large allocation alone, with a tiny accessed working set, is insufficient.

Each pass processes the same distinct tokenized documents in batches of four.
The first pass is cold and includes first-use effects. Subsequent passes revisit
the cached prefixes. JSON includes per-pass elapsed time and output throughput,
cached-token counts, cumulative vLLM metric snapshots (including available
latency, prefix-cache and offloading metrics), token IDs, startup time, versions,
and allocation checks. Use differences between metric snapshots for per-pass
counters. A cache hit count alone does not distinguish GPU from CPU hits; inspect
the external-cache/connector metrics as well. Compare token IDs across runs as a
correctness smoke check. This synthetic trace is not a model quality evaluation.

Run multiple fresh processes, alternating order. Inspect cold and revisit passes
separately. Downloads/filesystem caches affect startup. Pool cumulative bytes
are not live allocation size or GPU residency. The script uses no placement
hints or prefetch and does not enforce a hard residency cap on the managed KV.

## Capacity versus performance

[Native KV offloading](../features/kv_offloading_usage.md) saves completed
prefix-cache blocks and reloads them into GPU blocks on later hits. It does not
increase the scheduler's GPU block count or make active decode KV pageable.
UVM keeps a larger logical cache and lets CUDA migrate its pages. Logical
eviction by vLLM still destroys reuse even if those pages were managed.

Keep the active batch small initially. If active decode KV itself exceeds
available VRAM, full attention can revisit spilled pages at every token and
cause severe migration overhead. More cached documents with a small active
subset is the more useful first performance experiment. Increase batch size
later as a separate active-working-set stress test.

If model loading OOMs, choose a smaller model: KV-only UVM cannot rescue weights
that do not fit. If managed KV initialization OOMs, check capability and host
RAM. If the oversubscription check fails, increase the logical KV budget modestly
and enlarge the accessed document set accordingly. If ordinary allocations OOM
after KV initialization, reduce batch size or the prefill step budget. None of
these settings guarantees good migration performance on a PCIe GPU; measure it.

References: [PyTorch memory pools](https://docs.pytorch.org/docs/stable/notes/cuda.html#mixing-different-cuda-system-allocators-in-the-same-program),
[CUDA unified memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html).

## LongBench and needle retrieval workloads

The experimental offline runner `benchmarks/benchmark_long_context.py` extends
this allocator experiment with LongBench v1/LongBench-E prompts and needle
retrieval. Its launch scripts sweep fixed offline batch sizes, context budgets,
output lengths, and independent repetitions. The default is the native backend;
`BACKEND=offload` enables CPU prefix-cache offload and `BACKEND=uvm` uses the
verified managed KV allocator described above. Each configuration gets a fresh
engine, with model loading excluded from inference timing.

```bash
bash benchmarks/setup_benchmarks.sh
bash benchmarks/prepare_datasets.sh
BACKEND=vllm bash benchmarks/smoke_long_context.sh
BACKEND=uvm bash benchmarks/run_niah.sh
BACKEND=uvm BENCHMARK_MODE=accuracy NUM_PROMPTS=0 \
  LONG_BENCH_TASKS=all bash benchmarks/run_longbench.sh
```

Defaults are a 12 GiB KV allocation, block size 32, batch sizes
`1,2,4,8,16,24,32`, total context budgets `4096,8192,16384,32768`, 256 output
tokens, seed 42 and three fresh-process repetitions. Override these using
`KV_CACHE_GIB`, `BLOCK_SIZE`, `BATCH_SIZES`, `CONTEXT_LENGTHS`, `OUTPUT_LENGTHS`,
`SEED` and `REPEATS`. A native 12 GiB KV allocation may not fit your GPU.
NIAH reserves the answer inside the context budget. LongBench performance uses
real token-length bins; accuracy preserves the original prompts and records
unsupported context configurations instead of truncating them.

JSON/CSV results preserve failures and workload hashes. Raw vLLM metric snapshots
and sampled memory usage accompany available request latency measurements.
Offered active KV pressure is distinguished from scheduler admission and actual
managed-memory residency. Migration, page faults and EMBER prefetch counters
require separate instrumentation. `BACKEND=ember EMBER_EXTERNAL=1` only labels
an externally initialized EMBER environment; this checkout has no EMBER loader.

The repository's `benchmarks/README.md` documents dataset preparation, RULER
multi-key/value/query tasks, accuracy protocols, prefix traces, profiling,
manifest replay, plotting, and complete sweep commands. API request rates and
concurrency are unsupported in this offline runner.

For startup debugging, `ATTENTION_BACKEND=TRITON_ATTN FLASHINFER_AUTOTUNE=0`
selects explicit Triton attention and disables optional FlashInfer startup
autotuning. Defaults retain vLLM's automatic selection. Failed runs print and
persist the original traceback, record the failure stage and CUDA toolkit/runtime
metadata, and retain cleanup errors separately. A failure at the post-initialization
synchronization precedes benchmark requests; use the repository's CUDA core dump
guide to locate the faulting startup kernel.

`GPU_MEMORY_UTILIZATION` defaults to `0.92` in the long-context scripts. Set it
explicitly, for example `GPU_MEMORY_UTILIZATION=0.80 BACKEND=uvm bash
benchmarks/run_niah.sh`, if vLLM's startup free-memory fraction check rejects the
run. This passes `gpu_memory_utilization` to `LLM` without changing vLLM source.
The explicit `KV_CACHE_GIB` still determines logical KV capacity; the fraction
is not a residency cap or a guarantee against later OOMs. `benchmark_uvm.py`
provides the corresponding `--gpu-memory-utilization` argument.
