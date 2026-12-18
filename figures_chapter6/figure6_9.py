#!/usr/bin/env python3
"""Plot llama-bench throughput across the RTX 5080 VRAM reservation sweep."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, StrMethodFormatter

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_9"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
RESERVATIONS = (0, 7000, 11500, 13000, 14200)
METHODS = {
    "managed": ("Naive UVM", "#353535", "D", "-", "#ffffff"),
    "advise": ("UVM-mapped", "#818181", "o", "--", "#818181"),
    "adaptive": ("MIXTE-adaptive", "#7da5e0", "P", "-", "#7da5e0"),
    "ariadne": ("ARIADNE-like", "#cf711f", "s", "-", "#cf711f"),
}
PHASES = {
    "prompt_tok_s": ("Prompt processing (tokens/s)", "prompt"),
    "generation_tok_s": ("Token generation (tokens/s)", "decoding"),
}


def read_results():
    measurements = {}
    factors = {}
    with (PACKAGE / "data" / "figure6_9" / "llama_phase_measurements.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            reserve = int(row["reserved_mib"])
            total = int(row["total_vram_mib"])
            model = int(row["model_size_bytes"])
            if method not in METHODS or reserve not in RESERVATIONS or (method, reserve) in measurements:
                raise ValueError(f"Unknown or duplicate result: {method}, {reserve}")
            if total != 15933 or model != 18550716416:
                raise ValueError("Expected the same RTX 5080 capacity and Qwen3 model size at each point")
            for metric in PHASES:
                value = float(row[metric])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid {metric} for {method}, reserve {reserve}")
            factor = model / ((total - reserve) * 1024**2)
            factors[reserve] = factor
            measurements[method, reserve] = {**row, "working_set_multiple_of_vram": factor}
    required = {(method, reserve) for method in ("managed", "advise") for reserve in RESERVATIONS}
    if not required.issubset(measurements):
        raise ValueError(f"Missing measured baseline rows: {sorted(required - measurements.keys())}")
    return measurements, factors


def save_panel(measurements, factors, metric, ylabel, phase):
    fig, ax = plt.subplots(figsize=(7.1, 3.45), layout="constrained")
    x = [factors[reserve] for reserve in RESERVATIONS]
    for method, (_, color, marker, linestyle, fill) in METHODS.items():
        if not any((method, reserve) in measurements for reserve in RESERVATIONS):
            continue
        values = [float(measurements[method, reserve][metric])
                  if (method, reserve) in measurements else math.nan for reserve in RESERVATIONS]
        ax.plot(x, values, color=color, marker=marker, linestyle=linestyle,
                markerfacecolor=fill, markersize=7, linewidth=2)
    ax.set_xticks(x, [f"{value:.2f}×" for value in x], fontsize=13)
    ax.set_xlabel("Working set (multiple of available VRAM)")
    ax.set_ylabel(ylabel)
    if phase == "decoding":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300, 1000]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.tick_params(axis="y", which="minor", length=0)
    else:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.85)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"rtx5080_llama_oversubscription_{phase}.{extension}", dpi=300)
    plt.close(fig)


def save_legend(measurements):
    present = {method for method, _ in measurements}
    handles = [
        Line2D([], [], label=label, color=color, marker=marker, linestyle=linestyle,
               markerfacecolor=fill, markersize=7, linewidth=2)
        for method, (label, color, marker, linestyle, fill) in METHODS.items() if method in present
    ]
    fig = plt.figure(figsize=(8, 0.75))
    legend = fig.legend(handles=handles, loc="center", ncols=len(handles), frameon=False,
                        fontsize=14, columnspacing=1.0, handlelength=1.6, handletextpad=0.45)
    fig.canvas.draw()
    bounds = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(ATTACHMENTS / "rtx5080_llama_oversubscription_shared_legend.pdf",
                bbox_inches=bounds.padded(0.06))
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 16,
                         "pdf.fonttype": 42, "axes.linewidth": 1.15})
    measurements, factors = read_results()
    for metric, (ylabel, phase) in PHASES.items():
        save_panel(measurements, factors, metric, ylabel, phase)
    save_legend(measurements)
    with (DATA_DIR / "rtx5080_llama_oversubscription_plotted.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(measurements.values()))))
        writer.writeheader()
        writer.writerows(measurements.values())


if __name__ == "__main__":
    main()
