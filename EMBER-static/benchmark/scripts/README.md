# Combined benchmark runner

Run from any working directory (paths below assume the repository root):

```bash
# All nine benchmarks, 1 GiB, all feature configurations, three repeats.
./benchmark/scripts/run_bench.sh

# Larger workloads; continue after failed cases and report failure at the end.
./benchmark/scripts/run_bench.sh --sizes 8,16,24GiB --variants all \
  --repeats 3 --max-runtime 3600 --keep-going --out-dir results/comparison

# A subset and two configurations.
./benchmark/scripts/run_bench.sh --benchmarks cnn,kmeans,bitonic_sort,emogi \
  --sizes 1,2 --variants none,both

# Preview the complete matrix without compiling, downloading, or writing files.
./benchmark/scripts/run_bench.sh --dry-run

# Run UVM benchmarks across nvidia_uvm module-load parameter configs.
./benchmark/scripts/run_bench.sh --benchmarks cnn,kmeans --sizes 8 --variants both \
  --uvm-prefetch-chunk-mb 32,64,128

./benchmark/scripts/run_bench.sh --help
```

`--out-dir` must be new or empty. The default is a timestamped directory under
`benchmark/benchmark_runs/`. `summary.tsv` has one row per attempted case, with
benchmark, variant, requested size/model, repeat, status, exit code, and log path.
Numbered case directories contain commands and raw output. UVM also retains its
native summary and logs; llama stores stdout as `result.jsonl` and stderr in
`run.log`. `config.txt` records the configuration. Build failures, timeouts, and
run failures produce a nonzero final exit code, including with `--keep-going`.
UVM failures are checked in its summary even when its script returns zero.
Later cases are only attempted after an error if `--keep-going` is set.

## Sizes and variants

`--sizes` / `--gb-sizes` accepts positive integer GiB targets (suffixes `GB`,
`GiB`, and `G` are also treated as GiB). These are the arguments used by the
original programs, not a guarantee of identical peak GPU allocation. EMOGI's
size is the combined generated graph file size. The UVM runner uses its GiB
mode, including synthetic CNN data and `kmeans_standard`; the disabled legacy
kmeans point-count mode is not used.

| Shared variant | UVM | Bitonic defines | Thrust source | EMOGI |
| --- | --- | --- | --- | --- |
| `none` | `none` | neither | `TBN` | `none` |
| `memadvise` | `memadvise` | `ADVISE` | `memAdvise` | `advise` |
| `pref` | `pref` | `PREF` | `Prefetch` | `pref` |
| `both` | `both` | both | `memAdvisePrefetch` | `pref_advise` |

`--variants all` expands to these four configurations. `--feature-configs` and
`--configs` are aliases. Each size/configuration/repeat is an independent
invocation, including its build where the original runner builds per case.
Runs are sequential to avoid competing GPU workloads.

Llama runs once per selected model/variant/repeat, independently of `--sizes`.
The five default Hugging Face model/quantization entries match `run_llama.sh`.
Use `--llama-models repo:quant,repo:quant` to override them. Default llama
variants match that script: `default` (ordinary CUDA allocation), `managed`,
`prefetch` (managed plus prefetch), and `all` (managed plus advice and prefetch).
`--llama-variants` can select any subset and additionally supports `advise`
(managed plus advice). In this option, `all` is a single combined variant.
The shared `--variants` option applies to the other eight benchmarks.
Each llama process uses `-r 1`; `--repeats` controls independent process repeats.

## Builds and prerequisites

Run on a CUDA-capable machine with the projects' required CUDA toolkit, C/C++
toolchains, Make, and CMake. GNU `timeout` (or `gtimeout`) is needed unless
`--max-runtime 0` is supplied. The UVM Makefiles retain their original toolchain
requirements; for example, CNN uses `CUDA_DIR` (default `/usr/local/cuda-12.8`).
Bitonic retains its upstream CUDA architecture and x86 instruction flags.
Model downloads need Hugging Face access and sufficient cache space. EMOGI
needs space for its generated graphs in `--emogi-work-dir` (default `$TMPDIR`
or `/tmp`); its runner removes its temporary graph/build directory on exit.

Llama is configured with CMake and CUDA enabled, then `llama-bench` is built.
Use `--llama-bin /absolute/path/to/llama-bench` or `BENCH_BIN` to use an existing
binary and skip that build. `--jobs` controls bitonic and llama build parallelism.
Existing compiler environment options are inherited by the child runners.

The UVM and EMOGI scripts are invoked directly. Thrust and llama use the build
and execution commands from their runners so individual variants can be
selected and failures accurately recorded. Thrust builds a case-local source
copy because the pinned baseline correctly divides requested bytes by `8`
before allocating `uint32_t` elements for out-of-place radix sort, but then
prints only the input-array bytes. The copy preserves the allocation and reports
the logical input+output footprint so the printed byte count matches the
selected case size. Bitonic similarly runs
`./sort SIZE gpu unified`, but builds an isolated source copy in each case
directory: the pinned source unconditionally defines `PREF` and `ADVISE`, and
its Makefile does not consume the original runner's `PREF=1` / `ADVISE=1`
arguments. The copy removes those two unconditional definitions and controls
them through `NVCC_APPEND_FLAGS`. Submodule sources are not edited. Copies and
build artifacts remain in the result directories for inspection.

UVM sweep options reload `nvidia_uvm` before each selected benchmark case using
`scripts/load_optimized_eviction_module.sh`. The loader is executed from its own
directory, so its relative module paths resolve against the repository layout.
Use comma-separated lists such as `--uvm-prefetch-chunk-mb 32,64,128`. Multiple
UVM sweep options form a Cartesian product. The available sweep options are `--uvm-threshold`,
`--uvm-prefetch-chunk-mb`, `--uvm-batch-count`, `--uvm-high-watermark`, and
`--uvm-low-watermark`; generated labels are appended to the summary variant,
for example `both_chunk64mb`.

For exact named presets, `--uvm-module-configs` is also supported. The list is
semicolon-separated, and each entry is `name:key=value,...`; the name is
appended to the summary variant, for example `both_base`. Short keys are
`threshold`, `prefetch_chunk_mb`, `batch_count`, `high_watermark`, and
`low_watermark`. The full module parameter names are accepted too:
`uvm_perf_access_counter_threshold`,
`uvm_cpu_preferred_prefetch_chunk_mb`,
`uvm_perf_eager_eviction_batch_count`,
`uvm_perf_eager_eviction_high_watermark`, and
`uvm_perf_eager_eviction_low_watermark`.

Timeouts apply to each GPU execution. For EMOGI, the timeout wraps one
size/variant/repeat invocation of `run_bfs.sh`, so it also includes compilation
and graph generation. For llama, it includes any model download/load and both
prompt processing and generation. Other compilation steps have no timeout.

Run the CPU-only orchestration tests with:

```bash
python3 benchmark/scripts/test_run_bench.py
```

These use mock compilers and benchmark executables; they do not validate GPU
numerics, CUDA build compatibility, or the memory footprint of the workloads.

## Crystal SSB

```bash
./benchmark/scripts/run_bench.sh --benchmarks crystal --sizes 1,8,16 \
  --variants all --repeats 3 --crystal-queries q11,q21 --crystal-profile
```

Crystal defaults to all 13 SSB queries; `--crystal-queries q11` selects just
one query. Each query runs with `--t=1`, and `--repeats` controls independent
processes. A case log contains all selected queries; a query failure stops that
case. Each query execution receives its own `--max-runtime` timeout.

Every query writes the same labeled CSV timing record:

```csv
query_type,query_runtime_including_demand_migration_ms,explicit_prefetch_advise_runtime_ms,optimization_plus_query_runtime_ms
q13,3.380,499.000,502.380
```

Interpret the fields as follows:

- `query_runtime_including_demand_migration_ms` measures the query after all
  explicit memory operations have completed. Page migrations caused on demand
  by the query are therefore included here.
- `explicit_prefetch_advise_runtime_ms` is the `steady_clock` wall-clock sum of
  the explicit prefetch/advice section of every managed column load. Each
  prefetch is synchronized, so its completed transfer time is included. This is
  zero for `none`.
- `optimization_plus_query_runtime_ms` is calculated as
  `query_runtime_including_demand_migration_ms + explicit_prefetch_advise_runtime_ms`.
  Use this field to compare the cost/benefit of `none`, `memadvise`, `pref` and
  `both` without manually adding per-column values.

All timing fields are milliseconds. Dataset file reads, `cudaMallocManaged` and
the initial host `memcpy` are deliberately outside this comparison because they
are common data setup. Consequently, the last field is the benchmark's measured
optimization-plus-query time, not whole-process wall-clock time.

`--crystal-profile` adds an opt-in detailed CSV stream to each query log. It is
also possible to enable it when invoking a query binary directly with
`--profile` or `CRYSTAL_PROFILE=1`. The detailed records include:

- host timings for every column file read, managed allocation, host copy,
  memory-advice call and explicit prefetch;
- CUDA-event timings for hash-table initialization, every build/probe/scan
  kernel, result initialization and the result copy back to the host;
- bytes, rows, minimum logical column reads, GiB/s and rows/s for each measured
  step, plus query/s and fact-row/s summary records.

The profiler is dormant by default: it does not read clocks, create events or
record CUDA work. When enabled, event objects are allocated before data loading,
then timestamps are inserted into the existing default stream and resolved only
after the query's normal synchronization. There is no new synchronization or
event allocation between kernels. This provides much finer resolution for short
queries than periodic NVML/`nvidia-smi` sampling. Event recording still has a
small cost, so use unprofiled runs for final baseline numbers.

For kernel records, `bytes` and `minimum_logical_reads` describe the statically
known column scans. They exclude data-dependent hash probes and cache traffic.
For prefetch records, `bytes` is the number requested from
`cudaMemPrefetchAsync`, not proof that every byte physically migrated (already
resident pages may be skipped). Exact physical UVM migrations and hardware
load/store counters require a separate Nsight Systems/Compute or CUPTI run.

Sizes target the full columnar LINEORDER table (83 bytes per row), using
`SF = ceil(GiB * 2^30 / (6,000,000 * 83))`. Integer SSB scale factors make this
approximate; dimension tables add space, and individual queries load only a
subset of columns. This is not a GPU memory footprint target. SF >= 300 is
rejected because the upstream generator uses 32-bit order keys.

For reproducing older Crystal runs by their original SSB scale factor, use
`--crystal-scale-factors` instead of relying on the GiB-to-SF mapping:

```bash
./benchmark/scripts/run_bench.sh --benchmarks crystal --crystal-scale-factors 150 \
  --variants none,pref --crystal-queries q11,q21
```

This option affects Crystal only. Other benchmarks still use `--sizes`.
Exact-SF Crystal data is cached under `OUT_DIR/crystal_data/sf<SF>/`.

Python 3.8+, Linux, GCC, Make and CUDA are required. The runner builds dbgen and
the column converter, generates and converts the data, and derives table row
counts from the generated files. Data is reused across variants/repeats within
one invocation in `OUT_DIR/crystal_data/SIZEGiB/`; `dataset.json` records the
scale factor, row counts and actual columnar bytes. Allow additional temporary
disk space for text tables during generation; these are removed after success.
Generation and compilation are not subject to `--max-runtime`.

Each case builds a source copy with the dataset
path and measured row counts. `none` uses managed memory; `memadvise` enables
Crystal's `COPY` advice, `pref` enables `PREF`, and `both` enables both. The
converter copy disables inter-block headers to preserve Crystal's raw column
format for large datasets. Crystal builds for the GPU visible to `nvcc` by
default. Set `CUDA_ARCH` to a compute capability without a decimal point when
cross-compiling, for example `CUDA_ARCH=86` for an NVIDIA A40. Compiler
environment flags are inherited.
