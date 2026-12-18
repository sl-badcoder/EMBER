# A40 combined benchmark speedup — 1.5X VRAM

One self-contained generator combines the benchmark runs into the same log-scale grouped bar chart as `h200_combined_benchmark_speedup_log_1_5x_vram_20260907_121713`. The serif fonts, colors, legend, workload ordering, group headings, spacing, error bars, and MIXTE-static annotations use the reference generator's styling. Related PDF, SVG, PNG, and CSV exports belong together because they describe this one comparison.

## Rebuild

Requires Python 3.9 or later:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python ./generate.sh
```

The executable script resolves its own directory and works from any working directory. Use an absolute interpreter path when invoking from elsewhere. No repository installation, external inputs, network downloads, or existing generated outputs are required.

## Inputs and interpretation

Inputs are verbatim copies of the newly supplied files under repository `data/raw`:

- `inputs/A40_uvm_bench_20260907_131032/`: summary, configuration, and logs for Pathfinder, K-Means, Gram-Schmidt, and CNN. K-Means and CNN runtimes are seconds; Pathfinder microseconds are converted to seconds; Gram-Schmidt runtime is seconds. Matrix/dimension size conversion follows the reference generator.
- `inputs/A40_gpu_unified_memory_20260907_181758.txt`: Bitonic GPU Sort runtime in seconds, excluding wrapper wall time.
- `inputs/A40_scattered_access_thrust_20260907_172644_436511.txt`: radix-sort elapsed microseconds converted to seconds. The reported 12884901888 allocated bytes are retained in CSVs and are not interpreted as total memory including temporary storage.
- `inputs/A40_bfs_results_20260907_172219.txt`: BFS UVM_DIRECT average runtime in milliseconds, converted to seconds.

All supplied logs report nominal 24 GiB (including dimensions equivalent to approximately 24 GiB). All are selected directly as the user's designated 1.5X VRAM runs. The user's message also mentioned 16 GB; no source sizes are rewritten to 16 GB, no runtime scaling is applied, and no physical VRAM ratio is inferred. CSVs preserve the logged sizes and record `comparison_label=1.5X VRAM`.

Speedup is arithmetic mean naive UVM runtime divided by arithmetic mean method runtime. Error bars propagate independent sample standard errors from the baseline and method. Each supplied configuration has one run, so SEM is zero and does not measure variability. The naive baseline's speedup error is zero.

As in the requested H200 reference, recorded timeouts/failures use 1800 seconds and are explicitly flagged in the CSVs, with measured runtime left empty. CNN none/memadvise/pref and all four Gram-Schmidt configurations timed out. Consequently Gram-Schmidt's displayed 1× is a ratio of timeout substitutions, not evidence of equal measured runtime; CNN speedups involving timed-out baselines also depend on this convention. Missing files, malformed successful-run runtimes, and missing required series fail clearly. No absent measurements are invented.

The log axis retains major ticks at 1×, 10×, 100× and the reference's adaptive limits. Only black MIXTE-static bars receive rounded annotations; exact speedups remain in the CSV. Group labels and radix-sort display name are inherited from the reference.

## Outputs

- `a40_bitonic_log_processed_runs_20260907_185650.csv`
- `a40_bfs_log_processed_runs_20260907_185650.csv`
- `a40_thrust_log_processed_runs_20260907_185650.csv`
- `a40_combined_log_all_runs_20260907_185650.csv`
- `a40_combined_log_selected_runs_20260907_185650.csv`
- `a40_combined_speedup_log_1_5x_vram_updated_bitonic_20260907_185650_plot_data.csv`
- `a40_combined_speedup_log_1_5x_vram_updated_bitonic_20260907_185650.pdf`
- `a40_combined_speedup_log_1_5x_vram_updated_bitonic_20260907_185650.svg`
- `a40_combined_speedup_log_1_5x_vram_updated_bitonic_20260907_185650.png`

The generator checks every required series and verifies that all nine outputs exist and are nonempty. CSVs include provenance, runtime/timeout flags, means, SEM, and normalized speedups as applicable.

## Verification

Generated from `/private/tmp` using an explicit Python interpreter, then rebuilt a copied package outside the repository with no generated outputs present. All nine outputs were nonempty, all six CSVs matched exactly across rebuilds, and all 28 plotted series were verified. The PNG was visually reviewed.

## Updated bitonic input

This version replaces only the bitonic input with `A40_gpu_unified_memory_20260907_181758.txt`. Other raw inputs and all plotting styles and transformations are unchanged from `a40_combined_benchmark_speedup_log_1_5x_vram_20260907_180855`, which is preserved. All four new bitonic configurations succeeded at nominal 24 GiB.
