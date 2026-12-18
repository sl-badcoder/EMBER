#!/usr/bin/env python3
"""Rebuild the GH200 runtime bars from the uploaded benchmark results."""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullLocator

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_13"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
STEM = "gh200_workload_runtime"
INPUTS = PACKAGE / "data" / "figure6_13" / "inputs"
WORKLOADS = ("pathfinder", "kmeans", "cnn", "bitonic", "radix", "bfs", "LLM gen.")
COLORS = {"UVM": "#ffffff", "Prefetch": "#c4c4c4", "UVM-mapped": "#7f7f7f",
          "MIXTE-static": "#1f4e9e"}
APP_METHODS = {"UVM": "UVM", "Prefetch": "Prefetch", "Zero-copy": "UVM-mapped",
               "Mixte-static": "MIXTE-static"}
LLM_METHODS = {"managed": "UVM", "prefetch": "Prefetch", "advise": "UVM-mapped",
               "all": "MIXTE-static"}
CONDITIONS = {48: ("0.5×", "q4_42"), 142: ("1.5×", "f16_141")}


def load():
    results = {}
    for filename, workloads in (
        ("uvmbench_table7.csv", {"pathfinder", "kmeans", "cnn", "radix-sort"}),
        ("bitonic_bfs_table.csv", {"bitonic", "bfs"}),
    ):
        with (INPUTS / filename).open(newline="") as stream:
            for row in csv.DictReader(stream):
                size = int(row["size_gib"])
                workload = row["app"]
                if size not in CONDITIONS or workload not in workloads:
                    continue
                key = size, "radix" if workload == "radix-sort" else workload, APP_METHODS[row["variant"]]
                if key in results:
                    raise ValueError(f"Duplicate measurement: {key}")
                runtime = float(row["median_s"]) if row["median_s"] else None
                status = "missing_runtime" if runtime is None else (
                    "source_capped_timeout" if row.get("capped_timeout_s") else "source_median"
                )
                results[key] = (runtime, status, filename)
    for size, (_, model) in CONDITIONS.items():
        for method, label in LLM_METHODS.items():
            filename = f"{model}_{method}.jsonl"
            lines = (INPUTS / filename).read_text().splitlines()
            generation, = (row for row in map(json.loads, filter(str.strip, lines)) if row["n_gen"] > 0)
            if generation["n_gen"] != 128:
                raise ValueError(f"Expected 128 generation tokens in {filename}")
            results[size, "LLM gen.", label] = (128 / float(generation["avg_ts"]), "measured", filename)
    expected = {(size, workload, method) for size in CONDITIONS for workload in WORKLOADS for method in COLORS}
    if results.keys() != expected:
        raise ValueError(f"Unexpected coverage. Missing: {sorted(expected - results.keys())}")
    missing = {key for key, (runtime, _, _) in results.items() if runtime is None}
    expected_missing = {(48, "cnn", "UVM-mapped")} | {
        (142, "cnn", method) for method in COLORS if method != "UVM"
    }
    if missing != expected_missing:
        raise ValueError(f"Unexpected missing runtimes: {sorted(missing)}")
    if any(not math.isfinite(runtime) or runtime <= 0
           for runtime, _, _ in results.values() if runtime is not None):
        raise ValueError("Runtimes must be finite and positive")
    return results


def main():
    results = load()
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 13,
                         "pdf.fonttype": 42, "axes.linewidth": 1})
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.0), sharex=True, layout="constrained")
    width, floor = 0.19, 0.1
    for ax, (size, (condition, _)) in zip(axes, CONDITIONS.items()):
        for index, (method, color) in enumerate(COLORS.items()):
            positions, heights = [], []
            for position, workload in enumerate(WORKLOADS):
                runtime, _, _ = results[size, workload, method]
                if runtime is not None:
                    positions.append(position + (index - 1.5) * width)
                    heights.append(runtime - floor)
            ax.bar(positions, heights, width, bottom=floor, label=method, color=color,
                   edgecolor="#222222", linewidth=0.75, zorder=3)
        for boundary in (2.5, 3.5, 5.5):
            ax.axvline(boundary, color="#9a9a9a", linestyle=":", linewidth=0.85, zorder=1)
        if results[size, "cnn", "MIXTE-static"][0] is None:
            ax.text(2.16, 3, "timeout", ha="center", va="center",
                    fontsize=10, color="#666666", style="italic")
        ax.set_yscale("log")
        ax.set_ylim(floor, 8000)
        ax.set_yticks([1, 10, 100, 1000])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel(f"{condition}\nVRAM", labelpad=5)
        ax.set_xlim(-0.5, len(WORKLOADS) - 0.5)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xticks(range(len(WORKLOADS)), WORKLOADS, rotation=20, ha="right")
    fig.supylabel("Runtime [s]", fontsize=15)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=4,
                   frameon=False, handlelength=1.2, columnspacing=0.9)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{STEM}.{ext}", dpi=300)
    plt.close(fig)
    with (DATA_DIR / f"{STEM}_plotted.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["nominal_vram_multiple", "app_working_set_gib", "workload",
                         "method", "runtime_s", "status", "source_file"])
        for (size, workload, method), (runtime, status, filename) in results.items():
            writer.writerow([CONDITIONS[size][0], "" if workload == "LLM gen." else size,
                             workload, method, runtime, status, filename])


if __name__ == "__main__":
    main()
