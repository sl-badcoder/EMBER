# Footprint sweep runtime

Total footprint varies from 12 to 24 GiB. The hot window is fixed at 8 GiB. Both sweeps use eight phases and eight hot passes on an RTX 5080.

The bundled `hotcold_measurements.csv` and `hotcold_environment.json` come
from `data/raw/hotcold_drift/hotcold/`. The environment file records the run
configuration for provenance. Each point is the median of three successful
`total_s` measurements, which sum setup (including placement) and kernel
execution for each run. Host initialization is excluded. The original filenames
are retained for in-place updates.
The y-axis is logarithmic. Capped error bars span the observed minimum and
maximum runtime across repeats. The plotted CSV records the same bounds.
Prefetch and MIXTE can overlap where their measured times are nearly identical.

## Rebuild

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

## Outputs

- `hotcold_footprint_kernel_time.pdf`
- `hotcold_footprint_kernel_time.svg`
- `hotcold_footprint_kernel_time.png`
- `hotcold_footprint_kernel_time_plotted.csv`
- `hotcold_shared_legend.pdf` for both the footprint and drift plots.
