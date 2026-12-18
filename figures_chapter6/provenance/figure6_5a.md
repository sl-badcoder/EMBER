# Drift sweep runtime

Drift varies from 0% to 100%. The total footprint is fixed at 24 GiB and the window at 3 GiB. Both sweeps use eight phases and eight hot passes on an RTX 5080.

The bundled `drift_measurements.csv` and `drift_environment.json` come
from `data/raw/hotcold_drift/drift/`. The environment file records the run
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

- `hotcold_drift_kernel_time.pdf`
- `hotcold_drift_kernel_time.svg`
- `hotcold_drift_kernel_time.png`
- `hotcold_drift_kernel_time_plotted.csv`
