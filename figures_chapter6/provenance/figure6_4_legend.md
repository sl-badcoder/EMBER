# Shared ablation legend

The palette and labels match the K-means, vLLM, Crystal, and Thrust sort
ablation figures. The generator embeds the labels and swatches.

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

The sole output is `ablation_shared_legend.pdf`, a cropped vector legend
for placing once alongside the four workload plots.
