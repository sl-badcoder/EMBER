# MIXTE-static microbenchmarks (RTX 5080)

Two standalone read-only CUDA microbenchmarks for Section 6.4. No modified
driver is needed. Use **stock NVIDIA UVM** (adaptive promotion/reclamation
disabled or absent) for all four variants; do not compare one variant on
a modified policy and another on stock UVM. Run on an otherwise idle GPU.

## Build and run

Requires Linux, an RTX 5080 (compute capability 12.0), CUDA Toolkit 12.8 or
newer that supports `sm_120`, a supported host compiler, Python 3, and
matplotlib for plotting. The runtime accommodates both CUDA 12 and CUDA 13 API
signatures. The driver-reported CUDA version is not the installed toolkit.

```bash
nvcc --version
nvidia-smi
make
python3 -m pip install matplotlib  # use a virtualenv if needed
python3 run.py drift --out results/drift
python3 plot.py results/drift/measurements.csv
python3 run.py hotcold --out results/hotcold
python3 plot.py results/hotcold/measurements.csv
```

If `nvcc` on PATH is the old 12.4 compiler, select your installed newer toolkit,
e.g. `make NVCC=/usr/local/cuda-13.0/bin/nvcc` (adjust to actual path).
If necessary, add a supported host compiler using
`make NVCC_FLAGS='-O3 -std=c++17 -ccbin /usr/bin/g++-13'`.
If changing compiler/flags, run `make clean` before rebuilding.
The runner records runtime and driver API versions for each success.

The output directory must be new (protects previous measurements). Each run
uses three independent processes per configuration by default. Change
`--reps 5` for the final sweep. `--timeout 1800` caps the **entire process**,
including initialization and cleanup, not just measured application runtime.
Timed-out or failed runs are recorded as such; they are never assigned
manufactured runtime values.

A quick functional smoke test with small allocations (not thesis data):

```bash
python3 run.py drift --out results/smoke-drift --total-mib 256 --window-mib 32 --drifts 0 100 --reps 1
python3 run.py hotcold --out results/smoke-hotcold --footprints-mib 256 512 --window-mib 128 --reps 1
```

## Experiment 1: Changing hot set (drift)

- One 24 GiB managed allocation, initialized on the CPU.
- One contiguous 3 GiB read window, eight phases. Each phase reads every word
  of the window once. The window moves forward by 0, 25, 50, 75 or 100% of its
  size between consecutive phases. At 100%, the last phase ends at the end of
  the allocation. Total GPU read traffic requested by the kernel is 24 GiB
  at every sweep point; duplicate reads count again.
- The initial placement is performed only once. There is no per-phase
  prefetching or mapping change initiated by the benchmark.
- Plots: execution time, one-time placement cost, and their sum vs. shift.
  The sum matters: do not claim initial placement amortizes based on the
  execution-only plot.

This preserves the original GH200 benchmark's eight-phase access sequence
but changes the allocation and window sizes to fit the RTX 5080 experiment.
The exact original GH200 kernel source was not supplied; this is a new,
coalesced read kernel, not an exact reproduction of that source.

## Experiment 2: Stable hot set under increasing memory pressure

- Fixed 8 GiB hot prefix, read eight times.
- Total footprint 12, 16, 20, or 24 GiB; cold suffix = 4, 8, 12, or 16 GiB.
- Between successive hot scans, read consecutive non-overlapping chunks of
  the cold suffix; in total read each cold word once. The last scan accesses
  the hot prefix after the entire cold suffix has been accessed.
- Plots: execution, one-time placement, and their sum vs. managed allocation
  size in GiB. Actual device capacity is in the raw data. Note that 16 GiB of
  allocation can exceed free capacity even on a nominal 16 GiB GPU.
- Increasing the cold suffix also increases the amount of work. Compare
  variants **at the same footprint**; do not interpret absolute runtime growth
  across footprints as pure memory-management overhead.

## Placement variants (same kernel and read sequence)

| Variant | Before first GPU scan |
|---|---|
| UVM | No placement hints or explicit prefetch. |
| Prefetch | Prefetch a capacity-limited leading prefix to the GPU; no placement advice. |
| UVM-mapped | CPU preferred location and GPU accessed-by advice for the full allocation; no GPU prefetch. |
| MIXTE-static | CPU preferred and GPU accessed-by advice for the full allocation; GPU preferred location for the capacity-limited leading prefix, followed by GPU prefetch of that prefix. |

The default prefix size for both Prefetch and MIXTE-static is
`min(allocation, floor((free_device_memory - headroom) / 2 MiB) * 2 MiB)`.
Free memory is measured after GPU context and scratch allocation and host
first-touch, before the placement operations. Headroom defaults to **256 MiB**
and is configurable (`--headroom-mib`); check your original MIXTE-static code
for its exact capacity calculation before final thesis measurements.
The 2 MiB rounding matches the maximum region size, not a requirement of
the CUDA API. Record the actual requested prefix size in the CSV; free memory
can differ slightly across processes. Check both variants prefetch comparable
amounts, and rerun if external GPU usage changes.

The MIXTE-static policy follows the confirmed Chapter 5 advice sequence.
The CUDA calls run on the **host**, not in a GPU kernel. They establish placement
preferences and request migration; these calls do not pin pages or prove that
every page stays resident throughout execution. `gpu_free_after_mib` is a
capacity sanity check, not an exact per-page residency measurement.

Alternative diagnostic flags (do not mix with the primary results):
- `--prefix-preferred host`: retain host preferred location for the promoted
  prefix rather than setting GPU preferred location.
- `--prefetch-scope hot` / `all`: alternative single-shot prefetch baseline
  (the hot window / entire allocation); default `fit` is the primary comparison.
- `--variants mixte mapped prefetch`: optionally omit stock UVM.
- `--headroom-mib 512`: if your original implementation reserves more space.

## Data and figures

Each sweep writes:
- `measurements.csv`: one row per attempt, including configuration, measured
  device capacity, requested prefetch size, host initialization, setup time,
  execution time, their sum, checksum, CUDA versions, and errors.
- `environment.json`: GPU status, software versions, UVM module parameters
  readable by the current user, and runner arguments.
- `summary.csv` (plot script): per-configuration medians, minima, maxima,
  successful and attempted repetition counts.
- `rtx5080_drift_runtime.pdf`, `rtx5080_drift_placement.pdf`,
  `rtx5080_drift_total.pdf` (or corresponding `hotcold` filenames).

PDFs are individual vector plots, suitable for LaTeX subfigures. Error bars
show minimum to maximum successful measurement, not confidence intervals.
Missing results are omitted and flagged in the summary; inspect incomplete
configurations before publishing.

Timing uses host monotonic wall time and explicit synchronization after
each scan, including any page-fault handling triggered during the scan.
Host first-touch initialization is excluded from all plotted timings.
The placement time includes advice, synchronous completion of prefetch, and
placement synchronization. The total is placement plus execution. Context
creation, warmup on a separate device allocation, allocation, validation and
cleanup are excluded. Read-only coalesced grid-stride GPU scans retain a
64-bit checksum; the program validates all scheduled reads after measurement.
The kernel does not write to the managed allocation. Thus this does not
evaluate dirty-page reclamation costs.

The runner checks available host RAM before each attempt (allocation plus
2 GiB by default); close other applications, especially for the 24 GiB sweep
on a 32 GB host. If this check fails, use a smaller footprint or free memory.
Don't reduce the guard just to obtain numbers under swapping. The check is
a guard, not a guarantee of no memory pressure. Check OS swap and memory
pressure during the runs. The benchmark does not measure actual migration
volume or per-page residency. If those are needed, run an independent
Nsight Systems/CUPTI profiling pass with UVM migration events enabled for
the installed version; do not mix profiled timings with unprofiled results.

## Single-run examples

```bash
./benchmark drift mixte --total-mib 24576 --window-mib 3072 --drift 50
./benchmark hotcold prefetch --total-mib 24576 --window-mib 8192 --hot-passes 8
```

GPU compile and execution require your RTX 5080 environment. No performance
numbers are included in this package.
