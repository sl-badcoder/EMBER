# VAB residency × sampling interval

This package contains one interaction panel and its image and data exports.
It uses the same workload order and styling as the single-parameter panels.

## Data and normalization

`interaction_samples.csv` contains two successful repeats per combination
and workload from `data/raw/20261215_203401_4292`. Pairs are ordered as
minimum residency × sampling interval, both in milliseconds. The four
combinations are 25 × 50, 25 × 800, 400 × 50, and 400 × 800.

The retained **100 × 100 ms Base** uses two earlier observations per
workload. The new runs use AC 128. The existing k-means, radix-sort, and
vLLM Base runs use AC 16, so their ratios include the AC change. The
Crystal Base runs use AC 128. The input CSV records the source logs.

K-means uses benchmark-reported runtime. Radix-sort durations are converted
from microseconds to seconds. Crystal equally averages all 13 query runtimes
including demand migration within each repeat. Runtime speedup is mean Base
runtime divided by the mean at the plotted setting. K-means and radix-sort
whiskers show ±1 propagated standard error of the ratio. Crystal whiskers
span the two repeat averages converted to speedup.

vLLM uses pass 0 output throughput, matching the existing Base protocol.
Its speedup divides mean throughput by the Base mean. Whiskers span the
two normalized repeat observations. The dashed line marks 1×.

## Rebuild

Requires Python 3.9 or newer and Matplotlib. From this package directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

From another directory, use absolute paths for the launcher and interpreter.

## Outputs

- `kmeans_vab_residency_interval_interaction_speedup.pdf`
- `kmeans_vab_residency_interval_interaction_speedup.svg`
- `kmeans_vab_residency_interval_interaction_speedup.png`
- `kmeans_vab_residency_interval_interaction_speedup.csv`
