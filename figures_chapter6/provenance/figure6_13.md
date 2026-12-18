# GH200 workload runtime

Reconstructs the plot in `gh200_bars()` from
`data/raw/results_michalis/make_figures.py` using the uploaded measurements.
The two panels share a logarithmic runtime axis and one legend.

- App runtimes come from the median-suffixed column in
  `GH200/reproduction_20260916/table7.csv` and
  `GH200/bitonic_bfs_20260917/table.csv`. The app working sets are 48 and
  142 GiB, labeled nominally 0.5× and 1.5× VRAM.
- LLM generation time is 128 divided by the recorded generation tokens/s.
  The q4_42 and f16_141 model sizes are about 0.41× and 1.37× of 96 GiB.
  Managed, prefetch, and all results came from job 20886, and advise came
  from job 20928 under `GH200/llm_repro_20260916`.
- Four CNN entries have no runtime and remain blank. The 142 GiB UVM CNN
  entry retains the source’s 2594.348945 s value, marked as capped in the
  plotted CSV as it is in the source table.
- Each original input read by the generator is bundled under `inputs/`.

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

## Outputs

- `gh200_workload_runtime.pdf`
- `gh200_workload_runtime.svg`
- `gh200_workload_runtime.png`
- `gh200_workload_runtime_plotted.csv`
