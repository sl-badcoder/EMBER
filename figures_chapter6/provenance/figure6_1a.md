# Access counter threshold speedup

Grouped speedup bars for k-means, radix-sort, vLLM, and crystal. All export
formats and the plotted data share one generator. The light background,
serif type, and outlined blue bars follow the supplied design reference.

## Input and aggregation

`runtime_samples.csv` contains completed 16 GiB k-means runs from
`data/raw/20261215_103312_5934` and completed radix-sort runs from
`data/raw/20261215_104600_32806`. Both sweeps reserved 8192 MiB of GPU
memory and map `uvm1` through `uvm5` to thresholds 16, 32, 64, 128, and
256, respectively. vLLM output token throughput values were supplied
directly by the user, two values per threshold. The flagged threshold 128
measurement was excluded and replaced with two corrected readings.

The k-means runtime comes from the benchmark's “Plan A (scalable)
k-means took” line in seconds. The radix-sort logs report 12 GiB of
data and a sort duration in microseconds, as defined in the accompanying
`thrust_baseline.cu`. The duration is converted to seconds. For k-means, radix-sort, and crystal, speedup is mean runtime at
threshold 128 divided by mean runtime at the plotted threshold. For vLLM,
speedup is mean output token throughput at the plotted threshold divided
by mean output token throughput at 128. Use the `output_token_throughput`
column in tokens/s for vLLM and `runtime_s` in seconds for the other
workloads. Each measured workload needs a threshold 128 baseline.

Crystal data comes from `data/raw/20261215_114551_152184` (SF50,
12000 MiB GPU reservation). For each available successful repeat, the 13
query runtimes including demand migration are averaged with equal weight
and converted from milliseconds to seconds. The chart then averages
those repeat means. Available repeat counts by threshold are 16: 3, 32: 2, 64: 1, 128: 1, 256: 3.
Threshold 32 repeat 2 failed to reload. Successful runs with missing or
incomplete local logs are excluded. The threshold 128 baseline has one repeat, so Crystal has no
propagated standard error estimates.

For runtime workloads, error bars show ±1 approximate standard error of
the ratio. First-order propagation treats the threshold and baseline
trials as independent. For vLLM, whiskers span the two observed throughput
values divided by the mean throughput at threshold 128. The vLLM baseline
bar is 1× and its whiskers show the spread of the two baseline observations.
The dashed line marks 1×. Workloads without measurements are labeled “No data.”

## Rebuild

Requires Python 3.9 or newer and Matplotlib. From this package directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

The launcher also works from elsewhere. Use an absolute interpreter path
when launching it with an absolute package path from another directory.

## Outputs

- `access_counter_threshold_runtime.pdf`
- `access_counter_threshold_runtime.svg`
- `access_counter_threshold_runtime.png`
- `access_counter_threshold_runtime.csv` (absolute metric summaries, normalized speedup, and propagated standard error for runtime workloads, and whisker endpoints)
