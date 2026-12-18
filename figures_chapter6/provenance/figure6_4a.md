# K-means ablation

One chart for K-means at 12 GiB on the RTX 5080, exported in three formats with its plotted data.

## Rebuild

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

From another working directory, use absolute paths for the script and any custom interpreter.

## Measurements

`run_measurements.csv` contains the plotting inputs extracted from
`data/raw/20261215_214826_3915`. The `source_file` column records paths
relative to that upload. The internal Plan A timing (`k-means took`) from each nested k-means log. The workload uses 32 clusters and two iterations.

Bars show speedup, calculated as the stock UVM mean runtime divided by each configuration’s mean runtime.
Means are arithmetic means across successful outer repeats. Capped error bars
span the minimum and maximum observed repeat speedups relative to the
stock UVM mean. The dashed line
marks 1×, and higher is better. To refresh the chart in place, update
`run_measurements.csv` and rerun `generate.sh`.

The module logs show a CPU-preferred prefetch chunk size of 0 MiB for
zero-copy and 16 MiB for the other three configurations.
`uvm_perf_prefetch_enable` is 0 throughout. Both eviction configurations
enable global oversubscription. Our eviction additionally enables eager
eviction and prefetch replacement and sets VAB mode to 3. The last bar
therefore tests that bundle of settings.

## Stock UVM

The two stock UVM measurements come from `20261216_103020_7626` and use the same metric as the custom configurations.
The two UVM w/o TBN measurements come from `20261216_105801_64304`. Without a stock UVM timing, the speedup panel is marked pending and the plotted CSV retains raw custom measurements with blank speedup fields.

Mapped, Population, and MIXTE use the original zero-copy, prefetch, and our eviction measurements, respectively.

## Outputs

- `ablation_kmeans.pdf`
- `ablation_kmeans.svg`
- `ablation_kmeans.png`
- `ablation_kmeans_plotted.csv` with raw measurements, configuration means, and plotted speedups.
