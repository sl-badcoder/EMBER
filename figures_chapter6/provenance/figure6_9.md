# RTX 5080 llama-bench oversubscription

One generator builds separate prompt-processing and decoding panels for
Qwen3-30B-A3B Q4_K_M. The bundled CSV captures the reported `avg_ts` for
512 prompt tokens and 128 generated tokens from each successful
`20261217_123056_392614` run. The source paths are relative to `data/raw`.
Managed runs are labeled Naive UVM and advise runs are labeled UVM-mapped.
MIXTE-adaptive uses the matching managed sweep from `20261217_124258_415941`.
ARIADNE-like uses the matching managed sweep from `20261217_125124_429320`.
There is one observation per method and reservation.

The x-axis divides the model size (18,550,716,416 bytes) by the nominal
VRAM remaining after each reservation, calculated as 15,933 MiB minus the
requested reservation. This ratio uses model bytes and does not include
KV-cache or scratch allocations. The prompt axis is linear and decoding
is logarithmic. Both panels use the separately exported legend.

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

## Outputs

- `rtx5080_llama_oversubscription_prompt.pdf`, `rtx5080_llama_oversubscription_prompt.svg`, and `rtx5080_llama_oversubscription_prompt.png`
- `rtx5080_llama_oversubscription_decoding.pdf`, `rtx5080_llama_oversubscription_decoding.svg`, and `rtx5080_llama_oversubscription_decoding.png`
- `rtx5080_llama_oversubscription_shared_legend.pdf`
- `rtx5080_llama_oversubscription_plotted.csv`
