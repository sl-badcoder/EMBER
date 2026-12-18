# vLLM ablation

One chart for vLLM at batch 24 on the RTX 5080, exported in three formats with its plotted data.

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
relative to that upload. The first and only round's `output_tokens_per_second` from each `result.json`. Qwen2.5-3B-Instruct uses managed allocation and a 12 GiB KV cache. Each timed round generates 8,192 output tokens across 32 prompts. Generated token IDs match across runs.

Bars show speedup, calculated as each configuration’s mean output throughput divided by the stock UVM mean output throughput.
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

The stock UVM bar and normalization use the arithmetic mean of three
measurements: two from `20261216_103020_7626` and the first uncached pass
from `data/raw/results-vllm/kv-uvm-batch-24.json`. The earlier run recorded
76.2736 tokens/s with the same model, batch size, and KV cache budget.
It reported a different device memory total and free memory before KV
allocation. The error bar spans all three measurements.
The two UVM w/o TBN measurements come from `20261216_105801_64304`. Without a stock UVM timing, the speedup panel is marked pending and the plotted CSV retains raw custom measurements with blank speedup fields.

Mapped, Population, and MIXTE use the original zero-copy, prefetch, and our eviction measurements, respectively.

## Outputs

- `ablation_vllm.pdf`
- `ablation_vllm.svg`
- `ablation_vllm.png`
- `ablation_vllm_plotted.csv` with raw measurements, configuration means, and plotted speedups.
