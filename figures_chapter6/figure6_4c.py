#!/usr/bin/env python3
"""Build the workload ablation chart from the bundled measurements."""

import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_4c"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
STEM = "ablation_vllm"
METRIC = "output_tokens_per_second"
CONFIGURATIONS = {
    "uvm": ("UVM", "UVM", "#484848"),
    "uvm_without_tbn": ("-TBN", "UVM w/o TBN", "#8a8a8a"),
    "zero_copy": ("Mapped", "Mapped", "#d4e4f6"),
    "prefetch": ("+Pop.", "Population", "#a9c7e9"),
    "our_eviction": ("+VAB", "MIXTE", "#294b88"),
}
OPTIONAL_CONFIGURATIONS = {"uvm", "uvm_without_tbn"}


def main():
    measurements = PACKAGE / "data" / "figure6_4c" / "run_measurements.csv"
    runs = {configuration: {} for configuration in CONFIGURATIONS}
    range_only = set()
    with measurements.open(newline="") as source:
        reader = csv.DictReader(source)
        if not {"configuration", "repeat", METRIC}.issubset(reader.fieldnames or []):
            raise ValueError(f"{measurements.name} must contain configuration, repeat, and {METRIC}")
        for row in reader:
            configuration = row["configuration"]
            repeat = int(row["repeat"])
            value = float(row[METRIC])
            if configuration == "base_eviction":
                continue
            if configuration not in runs:
                raise ValueError(f"Unknown configuration: {configuration}")
            if repeat < 1 or repeat in runs[configuration]:
                raise ValueError(f"Invalid or duplicate repeat {repeat} for {configuration}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {METRIC} for {configuration}, repeat {repeat}")
            usage = row.get("usage", "mean_and_range")
            if usage == "range_only" and configuration == "uvm":
                range_only.add(repeat)
            elif usage != "mean_and_range":
                raise ValueError(f"Invalid usage for {configuration}, repeat {repeat}: {usage}")
            runs[configuration][repeat] = value

    missing = [configuration for configuration, repeats in runs.items() if not repeats and configuration not in OPTIONAL_CONFIGURATIONS]
    if missing:
        raise ValueError(f"Missing measurements for: {', '.join(missing)}")
    runs = {configuration: repeats for configuration, repeats in runs.items() if repeats}
    if len({frozenset(repeats) for configuration, repeats in runs.items()
            if configuration not in OPTIONAL_CONFIGURATIONS}) != 1:
        raise ValueError("Custom configurations must have the same repeat IDs")

    means = {
        key: mean(value for repeat, value in repeats.items() if key != "uvm" or repeat not in range_only)
        for key, repeats in runs.items()
    }
    baseline = means.get("uvm")

    def speedup(value):
        return value / baseline

    plotted = runs if baseline is not None else {}
    values = [speedup(means[key]) for key in plotted]
    run_speedups = [
        [speedup(repeats[repeat]) for repeat in sorted(repeats)]
        for repeats in plotted.values()
    ]
    plt.rcParams.update({"font.size": 16, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    ticks = range(len(CONFIGURATIONS))
    positions = [position for position, key in enumerate(CONFIGURATIONS) if key in plotted]
    bars = ax.bar(positions, values, width=0.62,
                  color=[CONFIGURATIONS[key][2] for key in plotted],
                  edgecolor="#232323", linewidth=1.2)
    lower_errors = [value - min(repeats) for value, repeats in zip(values, run_speedups)]
    upper_errors = [max(repeats) - value for value, repeats in zip(values, run_speedups)]
    ax.errorbar(positions, values, yerr=[lower_errors, upper_errors],
                fmt="none", ecolor="#232323", elinewidth=1.4, capsize=4, zorder=3)

    for bar, repeats, value in zip(bars, run_speedups, values):
        ax.annotate(f"{value:.2f}×", (bar.get_x() + bar.get_width() / 2, max(repeats)),
                    xytext=(0, 7), textcoords="offset points", ha="center", va="bottom")
    ax.set_xticks(ticks, [tick for tick, _, _ in CONFIGURATIONS.values()], fontsize=16)
    ax.set_xlim(-0.55, len(CONFIGURATIONS) - 0.45)
    ax.axvline(1.5, color="#777777", linestyle=":", linewidth=1.4)
    if baseline is None:
        ax.text(0.5, 0.50, "UVM timing pending", transform=ax.transAxes,
                ha="center", va="center", color="#595959")
        ax.set_yticks([])
    else:
        for position, configuration in enumerate(CONFIGURATIONS):
            if configuration not in runs:
                ax.annotate("Pending", (position, 0), xytext=(0, 7),
                            textcoords="offset points", ha="center", color="#595959", fontsize=16)
        ax.set_ylim(0, 1.22 * max(max(repeats) for repeats in run_speedups))
        ax.axhline(1, color="#777777", linestyle="--", linewidth=1.2, zorder=2)
    ax.set_ylabel("Speedup")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.23)

    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{STEM}.{extension}", dpi=300)
    plt.close(fig)
    with (DATA_DIR / f"{STEM}_plotted.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["configuration", "repeat", METRIC, f"mean_{METRIC}",
                         "repeat_speedup", "bar_speedup", "usage"])
        for configuration, repeats in runs.items():
            average = means[configuration]
            value = speedup(average) if baseline is not None else ""
            for repeat in sorted(repeats):
                measurement = repeats[repeat]
                writer.writerow([configuration, repeat, measurement, average,
                                 speedup(measurement) if baseline is not None else "", value,
                                 "range_only" if configuration == "uvm" and repeat in range_only
                                 else "mean_and_range"])


if __name__ == "__main__":
    main()
