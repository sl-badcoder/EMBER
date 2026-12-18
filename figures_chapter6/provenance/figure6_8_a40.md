# A40 Llama speedup by phase

One generator produces a line chart for the 512-token prompt processing phase
and grouped bars for the 128-token generation phase. The 0.90× workload is
omitted from both panels and plotted CSVs. Each plotted value divides the method's
phase throughput by Naive UVM throughput for the same model and phase, equivalent
to dividing baseline runtime by method runtime for the fixed token count.
The plotted CSVs include the original throughputs and derived runtimes.

The working-set ratio divides measured model bytes by the source comparison's
16 GB decimal VRAM reference. The bundled CSV was copied from
`a40_llama_method_speedup_throughput_20260922_093629/inputs/llama_phase_measurements.csv` and records the source
dataset and artifact for each measurement. Each point uses the reported
aggregate throughput.

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

## Outputs

- `a40_llama_prompt_speedup_20261216_150040.pdf`
- `a40_llama_prompt_speedup_20261216_150040.svg`
- `a40_llama_prompt_speedup_20261216_150040.png`
- `a40_llama_prompt_speedup_20261216_150040_plotted.csv`
- `a40_llama_generation_speedup_20261216_150040.pdf`
- `a40_llama_generation_speedup_20261216_150040.svg`
- `a40_llama_generation_speedup_20261216_150040.png`
- `a40_llama_generation_speedup_20261216_150040_plotted.csv`
- `llama_phase_shared_legend.pdf` pairs each prompt-processing line style with its decoding bar swatch for A40 and H200.
