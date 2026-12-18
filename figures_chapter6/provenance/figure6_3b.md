# VAB minimum residency (ms) sweep

This package groups one panel and its image and data exports. It uses the
same styling and workload order as the access counter panel.

## Input and normalization

`sweep_samples.csv` contains both successful 12 GiB k-means repeats per
setting from `data/raw/20261215_125417_3814`. The runs reserved 8192 MiB of
GPU memory. The setting is `uvm_perf_vab_min_residency_ms`, verified in each run log.
Runtime in seconds comes from the benchmark's “Plan A (scalable) k-means
took” line. The four settings are 25, 50, 100, 200.

Radix-sort measurements come from `data/raw/20261215_130223_25488`.
Both successful repeats per setting used 12 GiB and an 8192 MiB GPU
reservation. The sort duration from `run.log` is reported in
microseconds by `thrust_baseline.cu` and converted to seconds.

vLLM measurements come from `data/raw/20261215_134646_26831`.
The runs use Qwen2.5-3B-Instruct, managed allocation, a 12 GiB KV cache,
batch size 24, and a 2048 MiB GPU reservation. Only pass 0's
`output_tokens_per_second` from successful runs is used. Usable repeat
counts by setting are 25: 2, 50: 2, 100: 2, 200: 1.
Setting 200 repeat 1 failed to reload. The successful 200 ms throughput
was supplied directly by the user.

Crystal data comes from `data/raw/ /Users/senadlemesgalera/__ME__/University/TUM/Finish/thesis/plots/data/raw/20261215_154914_39794` with a
12288 MiB GPU reservation. Each complete run averages the 13 query
runtimes including demand migration and converts milliseconds to seconds.
The bar uses the average of those run means. Crystal whiskers span the
two run means converted to speedup using the mean baseline runtime.
Settings with only one complete repeat have no whiskers. Available
repeat counts by setting are 25: 2, 50: 2, 100: 1, 200: 2.

This Crystal sweep mixes effective VAB sampling intervals of 100 and 200 ms, so the normalized comparison can reflect both settings.

The 400 ms k-means bar uses the user-selected runtime of 0.85 seconds
as a single input value. The 400 ms extension also includes two
user-supplied vLLM throughput values and two runs each for radix-sort
and Crystal from `data/raw/20261215_195723_6233`. The latter runs
used AC 128 and held the sampling interval at 100 ms. The radix-sort
reference used AC 16. Crystal's reference used AC 128.

The 1× reference is **100**, the value appearing in the logs when
other parameters are swept. Each runtime bar divides the mean baseline
runtime by the mean runtime at that setting. Error bars show ±1 approximate
standard error of the ratio, propagating both independent sample means.
The dashed line is 1×. The runtime baseline compares with itself and is fixed.

Append later results to `sweep_samples.csv` and regenerate the existing
outputs in this directory. Use `runtime_s` for radix-sort and Crystal.
Use `output_token_throughput` in tokens/s for vLLM. vLLM divides mean
throughput at each setting by its baseline mean, with whiskers spanning
the observed normalized values when repeats are available.

## Rebuild

Requires Python 3.9 or newer and Matplotlib. From this package directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

From another directory, use absolute paths for the launcher and interpreter.

## Outputs

- `kmeans_vab_minimum_residency_speedup.pdf`
- `kmeans_vab_minimum_residency_speedup.svg`
- `kmeans_vab_minimum_residency_speedup.png`
- `kmeans_vab_minimum_residency_speedup.csv`

The exported CSV includes metric summaries, speedup, and whisker bounds.
