# MIXTE-adaptive speedup at 0.5× VRAM

The generator produces an RTX 5080 panel and a combined A40/H200 panel for
the same VRAM condition. Both use the same log scale and naive UVM baseline.

`source_results.csv` is a bundled snapshot of the published all-results CSV
from `rtx_a40_h200_mixte_adaptive_speedup_0_5x_vram_20260921_152353`. Speedups, SEM values, and original timeout conventions are
preserved. The original 0.5× run bundles all record an 8 GiB input, including A40 and H200. The plot preserves the source's condition label and measurements. Three CNN UVM-mapped timings use the recorded 1800 s substitution, marked with daggers.

Orange bars show RTX 5080 ARIADNE-like. The matched 8 GiB runs
from `20261216_205947_114016` are averaged and normalized to the existing
naive UVM runtime. Error bars propagate the runtime SEM with that baseline
held fixed. The bundled CSV includes the individual timings and provenance.

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

## RTX 5080 MIXTE-adaptive reruns

`rtx5080_adaptive_reruns.csv` bundles the two 8 GiB timings per updated
workload from `20261216_191425_334369`, with paths relative to `data/raw`.
Speedups divide the existing naive UVM runtime by the mean rerun runtime.
Error bars propagate the runtime SEM with the existing baseline held fixed.
The input configuration lists `load_sota.sh`. The logs do not establish its
effective module settings.

## Outputs

- `rtx5080_mixte_adaptive_speedup_0_5x_vram_20261216_142407.pdf`
- `rtx5080_mixte_adaptive_speedup_0_5x_vram_20261216_142407.svg`
- `rtx5080_mixte_adaptive_speedup_0_5x_vram_20261216_142407.png`
- `rtx5080_mixte_adaptive_speedup_0_5x_vram_20261216_142407_plotted.csv`
- `a40_h200_mixte_adaptive_speedup_0_5x_vram_20261216_142407.pdf`
- `a40_h200_mixte_adaptive_speedup_0_5x_vram_20261216_142407.svg`
- `a40_h200_mixte_adaptive_speedup_0_5x_vram_20261216_142407.png`
- `a40_h200_mixte_adaptive_speedup_0_5x_vram_20261216_142407_plotted.csv`
- `mixte_adaptive_shared_legend.pdf` for both VRAM conditions.
- `mixte_adaptive_legend_without_ariadne.pdf` with five entries and the label MIXTE-adaptive (w/o VAB).
