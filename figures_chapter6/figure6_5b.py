#!/usr/bin/env python3
"""Build a runtime plot from the bundled benchmark measurements."""

import csv
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_5b"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
BENCHMARK = "hotcold"
STEM = "hotcold_footprint_kernel_time"
X_VALUES = (12, 16, 20, 24)
STYLES = {
    "uvm": ("UVM", "#a2a2a2", "D", "-", 8, 2),
    "prefetch": ("Prefetch", "#6b6b6b", "^", ":", 6, 5),
    "mapped": ("Mapped", "#3a3a3a", "o", "--", 7, 3),
    "mixte": ("MIXTE-static", "#2c4d9a", "s", "-", 9, 4),
}


def main():
    samples = {}
    with (PACKAGE / "data" / "figure6_5b" / f"{BENCHMARK}_measurements.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"benchmark", "variant", "rep", "status", "total_s",
                    "total_mib", "drift_pct", "window_mib", "phases", "hot_passes"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            if row["benchmark"] != BENCHMARK:
                raise ValueError(f"Unexpected benchmark: {row['benchmark']}")
            if (row["window_mib"], row["drift_pct"], row["phases"], row["hot_passes"]) != ("8192", "0", "8", "8"):
                raise ValueError("Unexpected workload dimensions")
            x = int(row["total_mib"]) / 1024
            variant = row["variant"]
            if variant not in STYLES or x not in X_VALUES:
                raise ValueError(f"Unexpected sample: {variant}, {x}")
            if row["status"] != "ok":
                raise ValueError(f"Unsuccessful run: {variant}, {x}, repeat {row['rep']}")
            seconds = float(row["total_s"])
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Invalid total runtime: {variant}, {x}, repeat {row['rep']}")
            key = (variant, x, int(row["rep"]))
            if key in samples:
                raise ValueError(f"Duplicate measurement: {key}")
            samples[key] = seconds

    expected = {(variant, x, rep) for variant in STYLES for x in X_VALUES for rep in (1, 2, 3)}
    if samples.keys() != expected:
        raise ValueError(f"Unexpected repeat coverage. Missing: {sorted(expected - samples.keys())}")

    plt.rcParams.update({
        "font.family": "STIXGeneral", "font.size": 22,
        "pdf.fonttype": 42, "svg.fonttype": "path",
    })
    fig, ax = plt.subplots(figsize=(6.0, 3.75), layout="constrained")
    results = []
    for variant, (label, color, marker, linestyle, size, order) in STYLES.items():
        times, lower, upper = [], [], []
        for x in X_VALUES:
            repeats = [samples[variant, x, rep] for rep in (1, 2, 3)]
            value = median(repeats)
            times.append(value)
            low, high = min(repeats), max(repeats)
            lower.append(value - low)
            upper.append(high - value)
            results.append((variant, x, len(repeats), value, low, high))
        ax.errorbar(X_VALUES, times, yerr=[lower, upper], capsize=3, elinewidth=1.1,
                    label=label, color=color, marker=marker,
                    linestyle=linestyle, markersize=size, zorder=order,
                    linewidth=3 if variant == "mixte" else 2.4,
                    markerfacecolor="white" if variant == "mapped" else color,
                    markeredgewidth=1.8 if variant == "mapped" else 1)

    ax.set_yscale("log")
    ax.set_ylim(min(samples.values()) / 1.35, max(samples.values()) * 1.35)
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g} s"))
    ax.tick_params(axis="y", which="minor", length=0)
    ax.set_xticks(X_VALUES)
    ax.set_xlabel("Footprint (GiB)")
    ax.set_ylabel("Runtime")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e5e5", linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(1.2)
    ax.tick_params(axis="both", which="major", length=4, width=1.2)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{STEM}.{extension}", dpi=300)
    handles, labels = ax.get_legend_handles_labels()
    legend_figure = plt.figure(figsize=(10, 0.9))
    legend = legend_figure.legend(handles, labels, loc="center", ncols=len(labels),
                                  frameon=False, handlelength=1.8, handletextpad=0.4,
                                  columnspacing=0.9)
    legend_figure.canvas.draw()
    bounds = legend.get_window_extent().transformed(legend_figure.dpi_scale_trans.inverted())
    legend_figure.savefig(ATTACHMENTS / "hotcold_shared_legend.pdf", bbox_inches=bounds.padded(0.06))
    plt.close(legend_figure)
    plt.close(fig)
    with (DATA_DIR / f"{STEM}_plotted.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "footprint_gib", "repeats", "median_runtime_s",
                         "min_runtime_s", "max_runtime_s"])
        writer.writerows(results)


if __name__ == "__main__":
    main()
