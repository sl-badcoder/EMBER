#!/usr/bin/env python3
"""Generate the standalone RTX Mixte static-versus-adaptive throughput figure."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PACKAGE_DIR = Path(__file__).resolve().parent
STATIC_DATA = PACKAGE_DIR / "rtx_mixte_static_throughput_samples.csv"
ADAPTIVE_DATA = PACKAGE_DIR / "rtx_mixte_adaptive_throughput_samples.csv"
OUTPUT_BASENAME = "rtx_mixte_static_vs_adaptive_throughout_20260906_140750"
OUTPUT_FORMATS = ("pdf", "svg", "png")


def load_continuous_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read samples and join timestamp-reset runs into one continuous timeline."""
    if not path.is_file():
        raise FileNotFoundError(f"Required input data is missing: {path}")

    samples: list[tuple[float, float]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row_number, row in enumerate(csv.reader(handle), start=1):
            if len(row) < 2:
                continue
            try:
                samples.append((float(row[0]), float(row[1])))
            except ValueError:
                # This intentionally permits headers between concatenated runs.
                continue

    if not samples:
        raise ValueError(
            f"{path.name} contains no numeric time_s, throughput_GiB_s samples."
        )

    continuous_times: list[float] = []
    throughputs: list[float] = []
    offset = 0.0
    previous_raw: float | None = None
    previous_continuous: float | None = None
    for raw_time, throughput in samples:
        if previous_raw is not None and raw_time < previous_raw:
            offset = float(previous_continuous)
        current_time = raw_time + offset
        continuous_times.append(current_time)
        throughputs.append(throughput)
        previous_raw = raw_time
        previous_continuous = current_time

    return np.asarray(continuous_times), np.asarray(throughputs)


def interpolate(times: np.ndarray, values: np.ndarray, step_s: float = 0.01):
    """Linearly interpolate samples onto a fine grid for a smooth stroke."""
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    sorted_values = values[order]
    fine_times = np.arange(sorted_times[0], sorted_times[-1], step_s)
    fine_times = np.append(fine_times, sorted_times[-1])
    return fine_times, np.interp(fine_times, sorted_times, sorted_values)


def generate() -> list[Path]:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "font.family": "sans-serif",
            "axes.linewidth": 0.8,
            "savefig.transparent": False,
        }
    )

    series = (
        ("Mixte Static", STATIC_DATA, "#1f77b4"),
        ("Mixte Adaptive", ADAPTIVE_DATA, "#d62728"),
    )
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    for label, path, color in series:
        times, values = load_continuous_series(path)
        plot_times, plot_values = interpolate(times, values)
        ax.plot(plot_times, plot_values, color=color, linewidth=2.4, label=label)

    ax.set_xlabel("Time [s]", fontsize=28, fontweight="bold")
    ax.set_ylabel("Throughput [GiB/s]", fontsize=28, fontweight="bold")
    ax.set_xlim(left=1.0)
    ax.tick_params(axis="both", labelsize=24)
    for tick_label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        tick_label.set_fontweight("bold")
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.legend(
        frameon=True,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        prop={"size": 21, "weight": "bold"},
        columnspacing=1.0,
        handlelength=2.0,
        borderpad=0.35,
    )

    outputs: list[Path] = []
    for output_format in OUTPUT_FORMATS:
        output_path = PACKAGE_DIR / f"{OUTPUT_BASENAME}.{output_format}"
        kwargs = {"bbox_inches": "tight"}
        if output_format == "png":
            kwargs["dpi"] = 300
        fig.savefig(output_path, **kwargs)
        outputs.append(output_path)
    plt.close(fig)
    return outputs


if __name__ == "__main__":
    for written_path in generate():
        print(f"Wrote {written_path}")

