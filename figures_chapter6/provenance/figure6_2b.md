# Speculative prefetch × eager eviction

This package contains one interaction panel and its image and data exports.
It uses the same workload order and styling as the single-parameter panels.

## Data and normalization

`interaction_samples.csv` contains two successful 12 GiB repeats for each
combination and workload from `data/raw/20261215_132703_27373`. The legend lists
`uvm_perf_speculative_prefetch_limit_mb` first and
`uvm_perf_eager_eviction_batch_count` second in each pair. The four measured
combinations are 8 × 4, 8 × 32, 64 × 4, 64 × 32, in small/small, small/large, large/small,
and large/large order. The source log paths are relative to `data/raw`.

The provisional Base is **32 × 16**, the reference pair
recorded in the previous single-parameter sweeps. Base repeats come from
`data/raw/20261215_125417_3814` for k-means and
`data/raw/20261215_130223_25488` for radix-sort. Across these
uploads the logs match on the other recorded UVM settings, 12 GiB workload
size, and 8192 MiB GPU reservation. Base and the four interaction corners
come from separate experiment batches.

K-means uses the benchmark-reported runtime. Radix-sort durations are
converted from microseconds to seconds. Runtime speedup is mean Base
runtime divided by the mean at the plotted setting. Runtime whiskers show
±1 approximate standard error of this ratio, propagating independent
trial uncertainty from both settings. The dashed line marks 1×.

The vLLM interaction uses only pass 0 output throughput from four
successful runs in `data/raw/20261215_152055_7268`. The 32 MB × 16 Base
uses the one available matching pass 0 run from
`data/raw/20261215_134646_26831`. The logs match on GPU, benchmark
configuration, 2048 MiB GPU reservation, and other recorded UVM settings.
There is one pass 0 value per configuration, so vLLM has no whiskers.

Crystal interaction runs come from `data/raw/ /Users/senadlemesgalera/__ME__/University/TUM/Finish/thesis/plots/data/raw/20261215_163913_162892` (SF50 and 12288 MiB
GPU reservation). Each repeat averages the same 13 query runtimes including
demand migration. Bars use the mean of the run averages. Whiskers span
the two run averages converted to speedup using the mean Base runtime.
The two Crystal Base observations come from distinct runs in the earlier
`20261215_154914_39794` sweep (minimum residency 100 ms and sampling
interval 100 ms). Both logs match the full recorded UVM configuration
for the Base pair, including AC 128. Their repeat IDs in the input CSV
identify the two pooled observations.
The 64 MB × 4 second repeat failed to reload, so that bar has no whiskers.

Append later results to `interaction_samples.csv` and regenerate this
package in place. Use `runtime_s` for Crystal and
`output_token_throughput` in tokens/s for vLLM. vLLM speedup divides mean
throughput by Base throughput, with whiskers spanning the observed
normalized values when repeats are available. Each workload needs its
own Base rows.

## Rebuild

Requires Python 3.9 or newer and Matplotlib. From this package directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

From another directory, use absolute paths for the launcher and interpreter.

## Outputs

- `kmeans_prefetch_eviction_interaction_speedup.pdf`
- `kmeans_prefetch_eviction_interaction_speedup.svg`
- `kmeans_prefetch_eviction_interaction_speedup.png`
- `kmeans_prefetch_eviction_interaction_speedup.csv`
