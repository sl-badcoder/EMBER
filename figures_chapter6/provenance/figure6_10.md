# RTX 5080 vLLM pass-2 phase latency

One generator produces two warm-pass plots (zero-indexed pass 2).
The output throughput panel copies `output_tokens_per_second` from the
December 8 `rtx5080_vllm_uvm_mixte_ariadne_like_pass2_throughput_20261208_194545`
plotted CSV, bundled as `inputs/dec08_pass2_output_throughput.csv`. This is
whole-pass output throughput, including any prompt work. ARIADNE-like and MIXTE-adaptive use the raw pass-2 JSONs from
`20261217_111247_241087` and `20261217_114744_309476`, respectively,
for both panels. These take precedence over the December 8 values.

The prompt panel uses the raw `kv-uvm`, `kv-offload`, `kv-ariadne`, and
`kv-mixte` sweeps. It divides logical input tokens, including cached tokens, by the
sum of per-request prefill times. The sum comes from subtracting the pass-1
histogram snapshot from pass 2. This is effective throughput per summed
request time. Both y-axes are logarithmic. The export names are retained for existing links.

Workload: Qwen2.5-3B-Instruct, 32 requests, 10,240 prompt tokens and 256
output tokens per request. Naive UVM and MIXTE-adaptive use a 12 GiB managed KV
cache. Native vLLM uses 6 GiB GPU KV cache and 6 GiB CPU offload. Managed
runs reused 327,168 of 327,680 prompt tokens. Native vLLM reused none except
at batch 32, where it reused 31,392.

To add missing prompt measurements, place matching benchmark JSONs under `inputs/`
as `kv-mapped-batch-N.json` or `kv-ariadne-batch-N.json`. The generator plots
only available phase measurements and leaves gaps at missing batch sizes.

Use Python 3.10 or later. Run setup from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

## Outputs

- `vllm_pass2_prefill_latency.pdf`, `vllm_pass2_prefill_latency.svg`, and `vllm_pass2_prefill_latency.png`
- `vllm_pass2_generation_latency.pdf`, `vllm_pass2_generation_latency.svg`, and `vllm_pass2_generation_latency.png`
- `vllm_pass2_phase_latency_plotted.csv`
- `rtx5080_vllm_hot_pass2_throughput_shared_legend.pdf` covers the methods shown in either panel.
