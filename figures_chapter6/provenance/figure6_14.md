# HELM versus MIXTE-adaptive on RTX 5080

One generator rebuilds both panels from the design and formulas in
`helm()` in `data/raw/results_michalis/make_figures.py` for PSIZE-130.

- `helm_profiled_source.csv` is the unchanged HELM input from
  `data/raw/results_michalis/ALL/helm_20260920/helm_profiled.csv`.
- `mixte_adaptive_updated.csv` records the four previously supplied non-CG runtimes in seconds.
- `mixte_adaptive_cg_repeats.csv` records four distinct December 17, 2026 CG
  runs at PSIZE-130 with the my-uvm-615 module and policy `mmmmmmmmm`.
  The pasted run summaries report 3.07, 2.39, 3.00, and 2.25 s in the
  Kernel Time column. All four report `ERROR` in the Iteration column,
  as did the historical CG inputs used in the original comparison.
  The figure uses the reported kernel times. The logs do not establish
  whether the numerical result was valid.
- The CG MIXTE-adaptive bar is the arithmetic mean. Error bars show
  ±1 sample standard deviation in seconds in the kernel panel and
  divided by the HELM phase total in the breakdown panel. The speedup
  is HELM kernel time divided by the mean CG MIXTE-adaptive kernel time.
- The breakdown follows the blueprint's denominator: HELM kernel runtime
  plus profiling, metrics processing, and policy selection. The separately
  recorded end-to-end wall-clock total is retained in the plotted CSV.
- The kernel panel shows absolute seconds on a logarithmic axis and labels
  HELM kernel runtime divided by MIXTE-adaptive runtime. HELM's TeaLeaf
  kernel value retains its original 1800 s cap.

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

## Outputs

- `helm_end_to_end_breakdown_cg_repeats.pdf`, `helm_end_to_end_breakdown_cg_repeats.svg`, and `helm_end_to_end_breakdown_cg_repeats.png`
- `helm_kernel_runtime_cg_repeats.pdf`, `helm_kernel_runtime_cg_repeats.svg`, and `helm_kernel_runtime_cg_repeats.png`
- `helm_mixte_plotted_cg_repeats.csv`
- `helm_shared_legend_cg_repeats.pdf` for both panels.
