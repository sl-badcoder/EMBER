# Benchmarks

This directory used to contain vLLM's benchmark scripts and utilities for performance testing and evaluation.

## Contents

- **Serving benchmarks**: Scripts for testing online inference performance (latency, throughput)
- **Throughput benchmarks**: Scripts for testing offline batch inference performance
- **Specialized benchmarks**: Tools for testing specific features like structured output, prefix caching, long document QA, request prioritization, and multi-modal inference
- **Dataset utilities**: Framework for loading and sampling from various benchmark datasets (ShareGPT, HuggingFace datasets, synthetic data, etc.)

## Usage

For detailed usage instructions, examples, and dataset information, see the [Benchmark CLI documentation](https://docs.vllm.ai/en/latest/benchmarking/cli/#benchmark-cli).

For full CLI reference see:

- <https://docs.vllm.ai/en/latest/cli/bench/latency.html>
- <https://docs.vllm.ai/en/latest/cli/bench/serve.html>
- <https://docs.vllm.ai/en/latest/cli/bench/throughput.html>

## Long-context KV-cache experiments

The offline runner in `benchmark_long_context.py` evaluates LongBench v1,
LongBench-E, the original single-needle retrieval task, and NVIDIA RULER's
`niah_*` tasks. It uses the same KV-only allocator context as `benchmark_uvm.py`.
It runs one fresh process per backend, batch size, context budget, output length,
and repetition. Model loading and data preparation are outside inference timing.
No full experiment matrix runs during installation or preparation.

### Installation and data

Start with a working CUDA vLLM installation **from this checkout** using its
[development instructions](../docs/contributing/README.md). This runner depends
on private worker hooks in this branch; installing an unrelated upstream wheel
is insufficient. The setup script installs evaluation dependencies into `.venv`
using `uv`, with this checkout's Transformers constraint. It does not install or
rebuild vLLM.

```bash
bash benchmarks/setup_benchmarks.sh
bash benchmarks/prepare_datasets.sh
nvcc -shared -Xcompiler -fPIC benchmarks/uvm_allocator.cu \
  -o benchmarks/uvm_allocator.so
```

Preparation fetches pinned source commits under `benchmarks/vendor/` and the
[official LongBench v1 archive](https://huggingface.co/datasets/THUDM/LongBench)
under `benchmarks/data/longbench/`. The dataset archive's resolved revision and
SHA-256 are recorded in `source.json`. Source checkouts at an unexpected commit
are rejected rather than changed. Generated data and results are ignored by Git.
The [LongBench v1 scripts](https://github.com/THUDM/LongBench/tree/main/LongBench)
provide prompt templates, task generation limits, and scoring functions directly;
no LongBench accuracy metrics are copied into this runner.

Prepare the four initial RULER retrieval variants using NVIDIA's actual generator:

```bash
bash benchmarks/prepare_datasets.sh --sources-only --ruler
# Quick generator check:
bash benchmarks/prepare_datasets.sh --sources-only --ruler \
  --context-lengths 1024 --num-prompts 2 --ruler-tasks niah_single_1
```

This uses `scripts/data/prepare.py` with `--tokenizer_type hf` and the base model
template. The tasks are `niah_single_1`, `niah_multikey_1`, `niah_multivalue`, and
`niah_multiquery`. Output lives under `benchmarks/data/ruler/<context>/<task>/`, with preparation
sidecars checked against model, seed, context and requested sample count on replay.
NLTK data is downloaded under `benchmarks/data/nltk/`. The essay-based variants
use the pinned original NIAH essay corpus, serialized in RULER's required JSON
layout; this is a documented corpus adaptation, not paper-score equivalence.
To reproduce RULER's broader scraped corpus, prepare its upstream
`download_paulgraham_essay.py` output separately (requires `html2text` and
`beautifulsoup4`) and pass `--ruler-essays /path/to/PaulGrahamEssays.json`.
Corpus hashes and per-dataset settings prevent accidental reuse of a different
seed/model/corpus under an existing dataset directory. RULER reserves 128 answer
tokens in its input generation. Its `CONTEXT_LENGTHS` value denotes that original
preparation sequence budget; performance output lengths can change the actual
runtime total. JSON records `context_semantics` and requested/actual total token
counts, and RULER context plots label the preparation budget explicitly. For sustained performance decoding longer than
128 tokens, use a total context budget below the model limit or prepare shorter
RULER contexts. The runner never truncates imported prompts to make them fit.

### One script runs the complete configured sweep

```bash
BACKEND=uvm bash benchmarks/run_niah.sh
BACKEND=vllm bash benchmarks/run_longbench.sh
RULER_DATA=benchmarks/data/ruler bash benchmarks/run_ruler.sh
BENCHMARK=niah bash benchmarks/run_comparison.sh
```

`run_comparison.sh` defaults to `vllm,offload,uvm`. Add an externally configured
EMBER run explicitly when appropriate. All configurations use FP16 weights and
KV, eager single-GPU execution, prefix caching, chunked prefill, and a scheduler step budget of up to 2048 tokens
(capped at batch size times engine context length). Native CPU offload stores completed prefix blocks on CPU;
it does **not** extend the GPU scheduler's active block capacity.

Backend selection:

- `BACKEND=vllm`: native allocator, GPU KV cache.
- `BACKEND=offload`: native allocator, `CPU_OFFLOAD_GIB` host prefix-cache budget.
- `BACKEND=uvm`: verified KV-only `managed_malloc` from `uvm_allocator.so`.
- `BACKEND=ember`: **externally initialized** by you. Set `EMBER_EXTERNAL=1` to
  acknowledge that setup and optionally `ALLOCATOR=managed ALLOCATOR_LIBRARY=...`
  if your library implements the experiment's exact ABI. Otherwise the runner
  leaves allocation native so your external initialization can own it. This label
  alone does not activate or verify EMBER; inspect its own counters and startup
  log. The script does not reload drivers or manage your EMBER installation.

An allocator override conflicting with `vllm`, `offload`, or `uvm` is rejected to
prevent mislabeled results. `ALLOCATOR=device` is available with the external
label for deliberate control runs; record a separate output directory and do not
interpret its label as evidence of EMBER activation.

```bash
# After your own EMBER initialization:
EMBER_EXTERNAL=1 BACKEND=ember \
BATCH_SIZES=1,8,16,32 CONTEXT_LENGTHS=8192,16384,32768 \
OUTPUT_LENGTHS=256 REPEATS=3 bash benchmarks/run_niah.sh
```

The defaults are `MODEL=Qwen/Qwen2.5-3B-Instruct`, `KV_CACHE_GIB=12`,
`BLOCK_SIZE=32`, `BATCH_SIZES=1,2,4,8,16,24,32`,
`CONTEXT_LENGTHS=4096,8192,16384,32768`, `OUTPUT_LENGTHS=256`, `REPEATS=3`,
`SEED=42`, and `NUM_PROMPTS=32`. NIAH uses 11 depths from 0 to 100, with
`NUM_PROMPTS` examples **per depth**. To include the shorter requested NIAH
settings, set `CONTEXT_LENGTHS=1024,2048,4096,8192,16384,32768`.
Comma-separated values are passed intact and parsed by Python, not Bash splitting.
Use `--help` on the Python runner for every available argument.

Other environment controls are `MODEL_REVISION`, `ALLOCATOR_LIBRARY`,
`CPU_OFFLOAD_GIB`, `GPU_MEMORY_UTILIZATION`, `NEEDLE_DEPTHS`, `LONG_BENCH_TASKS`, `LONG_BENCH_E`,
`BENCHMARK_MODE`, `IGNORE_EOS`, `CHAT`, `CACHE_STATE`, `PREFIX_COUNT`,
`PREFIX_REUSE_PROBABILITY`, `LOCALITY`, `DATA_DIR`, `HAYSTACK`, `WORKLOAD_DIR`,
`TIMEOUT`, `OUTPUT_DIR`, and `PLOT_DIR`. Explicit trailing CLI options override
script defaults. `REQUEST_RATE=inf` is the only supported arrival rate;
`MAX_CONCURRENCY` is rejected. This is an offline **fixed-batch** experiment,
not an API load generator. A final partial batch can be smaller than requested.

### Accuracy and performance

```bash
# Full selected LongBench v1 tasks, not the default 32-example subsets:
BACKEND=vllm BENCHMARK_MODE=accuracy NUM_PROMPTS=0 \
LONG_BENCH_TASKS=all bash benchmarks/run_longbench.sh
# All 13 LongBench-E tasks:
BACKEND=vllm BENCHMARK_MODE=accuracy NUM_PROMPTS=0 LONG_BENCH_E=1 \
LONG_BENCH_TASKS=all bash benchmarks/run_longbench.sh
BACKEND=uvm BENCHMARK_MODE=accuracy bash benchmarks/run_niah.sh
BACKEND=uvm BENCHMARK_MODE=accuracy RULER_DATA=benchmarks/data/ruler \
  bash benchmarks/run_ruler.sh
```

Accuracy uses greedy decoding, EOS termination, official LongBench task output
limits and the samsum newline stop rule. Chat templates use the selected
Hugging Face tokenizer, with the upstream task-specific no-chat exceptions.
Qwen2.5 is an adaptation of the original model-specific LongBench wrappers, so
report the model/template and avoid claiming published-paper score equivalence.
All 21 v1 and 13 E tasks are selectable. E's default priority task list excludes
v1-only tasks. Scores on `NUM_PROMPTS>0` are explicitly labeled subsets. Empty
LongBench-E length buckets are JSON null. Dataset `length` determines official
E buckets; actual model token counts are recorded separately.

NIAH uses the original San Francisco / Dolores Park needle and the upstream
Paul Graham essay corpus. Insertion depth is a percentage of background tokens;
the final rendered prompt is measured with the model tokenizer. Its layout is
adapted to an exact token budget, and correctness uses NVIDIA RULER's published
`string_match_all` metric. It is **not** the original paid LLM-judge evaluation.
RULER imports the generated prompt unchanged and uses that same official metric
for its `niah_*` tasks. Other RULER tasks and LM Evaluation Harness integration
are outside this implementation.

Performance replays original task prompts and uses `OUTPUT_LENGTHS` instead of
official answer limits. `IGNORE_EOS=1` by default gives sustained decoding;
set `IGNORE_EOS=0` for natural termination. Performance results carry no accuracy
score. LongBench input lengths are filtered to `[ceiling/2, ceiling-max_output]`,
optionally tightened by `--min-input-tokens`. This is a real-data length bin,
not padded input. Actual per-request and mean input lengths are saved.
For NIAH, `CONTEXT_LENGTHS` is the **total input plus answer budget**: space for
template, question, the largest selected answer length, and optional locality
suffix is reserved. Holding this reserve fixed keeps input tokens identical
while output lengths vary. Final input
length may differ by a few BPE tokens; no character-count estimates are used.
Model config context limits are validated without automatically enabling RoPE
scaling. An overlong accuracy configuration is recorded unsupported, rather than
truncated or silently dropped. Use a model with a sufficient window for full
LongBench evaluation.

### Working-set pressure, prefix reuse, and decode sweeps

```bash
# Active KV pressure and decode-length sweep:
BATCH_SIZES=1,2,4,8,16,24,32 CONTEXT_LENGTHS=4096,8192,16384,32768 \
OUTPUT_LENGTHS=32,128,256,512,1024 REPEATS=3 \
  bash benchmarks/run_niah.sh
# Repeated long prefixes after intervening requests:
BACKEND=uvm PREFIX_COUNT=8 PREFIX_REUSE_PROBABILITY=0.9 LOCALITY=zipf \
NUM_PROMPTS=32 bash benchmarks/run_niah.sh
```

`PREFIX_COUNT=0` preserves the original workload. A positive count creates a
custom **performance-only** token trace from that many shared prefixes with
unique request suffixes. Policies are `sequential`, `uniform`, `zipf` (exponent
1), and `hotset` (switches hot halves midway). Probability zero puts a unique
prefix before each request to prevent long shared-prefix hits. The manifest
stores the actual tokens and chosen prefix IDs, identically across backends.
`CACHE_STATE=cold` means a fresh engine for each independent configuration;
reuse within the trace remains possible. `warm` runs one untimed identical pass
before measurement. Repetitions also use fresh engines.

Offered KV pressure is a block-rounded upper-bound estimate of the largest
submitted batch at its requested final decode length. For supported full-attention
Qwen2/Llama architectures it uses model layers, KV heads, head dimension and FP16
bytes. Other cache architectures report null. Shared blocks are not deduplicated
in this estimate. Its ratio divides by free VRAM measured **after weights and
before KV allocation**. It does not prove actual scheduler admission or GPU
residency. The logical allocation exceeding VRAM is separately recorded and
never sufficient to classify an active workload as oversubscribed.

### Reproducibility and results

Each invocation creates `results/<timestamp>/` unless `OUTPUT_DIR` is specified.
Existing run directories are rejected. Results include config/environment JSON,
hashed token manifests in `workloads/`, per-configuration `result.json` and
`run.log`, and `summary.csv`. Requests include predictions, references, token
counts, generated IDs, cached-token counts and available latency measurements.
Failures, OOMs, unsupported configurations, and timeouts remain visible; a sweep
continues after failed workers and exits nonzero if any configuration failed.
Preparation errors are also recorded as unsupported configurations.

`BACKENDS=vllm,offload,uvm` shares the same manifests within one run. For separate
external-backend launches, reuse the first run's workloads:

```bash
WORKLOAD_DIR=/absolute/path/to/baseline/workloads \
EMBER_EXTERNAL=1 BACKEND=ember bash benchmarks/run_niah.sh
```

Keep all workload/generation settings identical. Model weights and tokenizer use
the resolved HF revision. Manifests are hash-checked on read; replay rejects a
different model revision. Source commits, repository dirty state, runtime versions,
GPU/driver/CUDA information, memory budgets, allocator, and scheduler settings
are recorded. Capture your external EMBER configuration alongside the run.

### Metrics and profiling

Normal runs collect input/output/total token and request throughput, wall time,
per-request TTFT/TPOT/latency where exposed, mean/median/p95/p99 latency, raw
vLLM metric snapshots before/after the measured pass, cached tokens, sampled peak
process RSS, and sampled whole-device memory usage via NVML matched by GPU UUID.
Sampling is every 100 ms, so short spikes may be missed. GPU usage includes other
processes. PyTorch allocation statistics are not presented as UVM residency.
Raw metric snapshots expose available prefix-cache, offload, occupancy, eviction,
preemption and latency counters; cumulative counters require before/after deltas.
Exact per-token ITL, admitted working set, KV residency, recomputed tokens, UVM
faults, migration bytes and EMBER prefetch usefulness are null unless separately
instrumented. A missing metric is never substituted with zero.

Keep profiling separate from throughput runs. On the target GPU machine use
NVIDIA Nsight Systems around a tiny, single-configuration command, for example:

```bash
BATCH_SIZES=1 CONTEXT_LENGTHS=4096 NUM_PROMPTS=1 NEEDLE_DEPTHS=50 \
REPEATS=1 BACKEND=uvm OUTPUT_DIR=results/profile-only \
nsys profile --trace=cuda,nvtx --output=results/uvm-profile \
  bash benchmarks/run_niah.sh
```

Enable Unified Memory fault/transfer tracing using the options supported by your
installed `nsys profile --help`. Do not mix profiler timings into ordinary result
comparisons. Profiler counters are not automatically imported; plots for page
faults and PCIe volume are produced only when those aggregate metrics are supplied.

### Smoke tests and figures

```bash
# CPU behavior checks (after preparing sources):
.venv/bin/python benchmarks/test_long_context.py
# Real tokenizer/dataset preparation without model weights or CUDA:
PREPARE_ONLY=1 NUM_PROMPTS=1 CONTEXT_LENGTHS=1024 OUTPUT_LENGTHS=32 \
NEEDLE_DEPTHS=0,100 bash benchmarks/run_niah.sh
# Small CUDA inference + persistence + plotting run:
BACKEND=vllm bash benchmarks/smoke_long_context.sh
# Independent plot generation, PNG and PDF:
OUTPUT_DIR=results/<run> bash benchmarks/plot_results.sh
```

Figures include throughput versus batch/context/offered pressure, TTFT/TPOT,
matched speedups versus native vLLM and UVM, task accuracy and NIAH heatmaps.
Separate files fix other experimental dimensions. Error bars use repetition
standard deviation when available. Missing/failed points are omitted without
interpolation, and speedups require matching workload suites, code identity, manifests and
repetition IDs. Allocator/library variants are kept separate. Ambiguous duplicate
baselines are not paired automatically.

For a thesis evaluation, first run smoke tests for every backend, then the
accuracy commands above. Use `run_comparison.sh` for the pressure/decode sweep,
and repeat it separately for cold and warm prefix-locality policies. Sweep
`KV_CACHE_GIB` and CPU-tier budgets in separate invocations to distinguish
architectural differences. A 12 GiB native KV budget may OOM on smaller GPUs;
retain the failure and choose matched feasible budgets before interpreting
speedups. The complete default sweep can be expensive; reduce `NUM_PROMPTS` and
`NEEDLE_DEPTHS` for development.

### File inventory

- `benchmark_long_context.py`: workload preparation, sweep orchestration, isolated
  inference, accuracy evaluation and JSON/CSV persistence.
- `long_context_engine.py`: shared KV allocator context, extracted from
  `benchmark_uvm.py`; the existing synthetic benchmark reuses it.
- `long_context_sources.py`, `long_context_workloads.py`,
  `long_context_metrics.py`: official source adapters, token manifests/locality
  traces, and optional memory sampling.
- `prepare_long_context.py`, `prepare_datasets.sh`: pinned source and data preparation.
- `requirements-long-context.txt`, `setup_benchmarks.sh`: evaluation dependencies.
- `long_context_common.sh`, `run_longbench.sh`, `run_niah.sh`, `run_ruler.sh`,
  `run_comparison.sh`: environment configuration and complete sweep launchers.
- `plot_long_context.py`, `plot_results.sh`: independent PNG/PDF plots.
- `test_long_context.py`, `smoke_long_context.sh`: CPU behavior checks and the
  small CUDA smoke configuration.
- `README.md`, `../docs/benchmarking/uvm.md`: usage and rendered documentation.
  The repository `.gitignore` excludes downloaded sources/data and result artifacts.

### Diagnosing CUDA startup failures

The scheduler token budget is capped at batch size times engine context length.
This also bounds startup dummy requests: for a 1024-token, batch-one smoke run,
the budget is 1024 rather than 2048.

A failed worker prints its original traceback to `run.log` and records
`failure_stage` in `result.json`. Cleanup failures are stored separately under
`cleanup_errors`, preserving the original CUDA failure. Runtime GPU, PyTorch CUDA,
`CUDA_HOME`/`CUDA_PATH`, and `nvcc` information is recorded before engine creation.

For a diagnostic run with explicit Triton attention and FlashInfer startup
autotuning/sampling disabled:

```bash
CUDA_LAUNCH_BLOCKING=1 ATTENTION_BACKEND=TRITON_ATTN \
FLASHINFER_AUTOTUNE=0 VLLM_USE_FLASHINFER_SAMPLER=0 BACKEND=vllm \
  bash benchmarks/smoke_long_context.sh
```

These controls use the existing vLLM attention/kernel configuration. Defaults
are unchanged, and attention/autotuning choices remain separate in comparison
plots. Do not use launch-blocking diagnostic timings for performance conclusions.
A fault at `post_initialization_synchronize` happened before any benchmark request;
it points to engine startup work rather than the workload generator.

For SM 120, an old `nvcc` can be incompatible with JIT components even if
`torch.version.cuda` reports a newer CUDA runtime. Check the selected toolkit,
`CUDA_HOME`, `PATH`, and extension builds; do not infer the toolkit from the
CUDA version displayed by `nvidia-smi`. For kernel-level diagnosis follow the
[vLLM CUDA core dump guide](https://vllm.ai/blog/2025-08-11-cuda-debugging).

### Startup free-memory check with explicit KV capacity

`GPU_MEMORY_UTILIZATION` (default `0.92`) passes `gpu_memory_utilization`
to `LLM`. vLLM checks startup free VRAM against this fraction of total VRAM,
even when an explicit `KV_CACHE_GIB` will later bypass automatic KV sizing.
For example, free memory of 12.87/15.56 GiB fails the 0.92 threshold (14.31 GiB)
but exceeds the 0.80 threshold (12.45 GiB):

```bash
GPU_MEMORY_UTILIZATION=0.80 BACKEND=uvm \
BATCH_SIZES=1,2,4,8,16,24,32 CONTEXT_LENGTHS=4096 OUTPUT_LENGTHS=32 \
NEEDLE_DEPTHS=50 NUM_PROMPTS=32 REPEATS=1 \
  bash benchmarks/run_niah.sh
```

This only adjusts the startup check for these explicitly sized experiments.
`KV_CACHE_GIB=12` still requests a 12 GiB logical cache. It does not reserve
20% of VRAM, limit managed residency, or make a native 12 GiB allocation fit
alongside the model. Weights and temporary buffers must still fit, and UVM/EMBER
require enough host memory for spilled KV pages. Use the same setting across
backends when comparing results. The original allocator benchmark accepts the
same control as `--gpu-memory-utilization 0.80`.
