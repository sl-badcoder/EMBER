# MIXTE-adaptive speedup at 1.5× VRAM

The generator produces an RTX 5080 panel and a combined A40/H200 panel for
the same VRAM condition. Both use the same log scale and naive UVM baseline.

`source_results.csv` is a bundled snapshot of the published all-results CSV
from `rtx_a40_h200_mixte_adaptive_speedup_fig11_20260918_124959`. Speedups, SEM values, and original timeout conventions are
preserved. The original source's CNN winner daggers and RTX 5080 Radix winner dagger are preserved. These annotations mark timeout-related comparisons in the original plot.

Orange bars show RTX 5080 ARIADNE-like. The matched 22 GiB runs
from `20261216_205947_114016` are averaged and normalized to the existing
naive UVM runtime. Error bars propagate the runtime SEM with that baseline
held fixed. The bundled CSV includes the individual timings and provenance.
The 30 GiB Radix result uses the user-reported 1800 s timeout. Both it and the existing UVM baseline use the same timeout substitution, so the 1× orange bar is dagger-marked. The successful 22 GiB Radix timings belong to a different size.


Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

## RTX 5080 MIXTE-adaptive reruns

`rtx5080_adaptive_reruns.csv` bundles the two 22 GiB timings per non-Radix
workload from `20261216_191425_334369`, with paths relative to `data/raw`.
Speedups divide the existing naive UVM runtime by the mean rerun runtime.
Error bars propagate the runtime SEM with the existing baseline held fixed.
The input configuration lists `load_sota.sh`. The logs do not establish its
effective module settings.
Radix uses two 30 GiB timings from `20261216_194631_400230`, matching the original Radix group.

## Outputs

- `rtx5080_mixte_adaptive_speedup_1_5x_vram_20261216_142407.pdf`
- `rtx5080_mixte_adaptive_speedup_1_5x_vram_20261216_142407.svg`
- `rtx5080_mixte_adaptive_speedup_1_5x_vram_20261216_142407.png`
- `rtx5080_mixte_adaptive_speedup_1_5x_vram_20261216_142407_plotted.csv`
- `a40_h200_mixte_adaptive_speedup_1_5x_vram_20261216_142407.pdf`
- `a40_h200_mixte_adaptive_speedup_1_5x_vram_20261216_142407.svg`
- `a40_h200_mixte_adaptive_speedup_1_5x_vram_20261216_142407.png`
- `a40_h200_mixte_adaptive_speedup_1_5x_vram_20261216_142407_plotted.csv`
