#!/usr/bin/env python3
"""Reconstruct the two HELM comparison panels as individual figures."""

import csv
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_14"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
BENCHMARKS = ("cg", "sgemm", "tealeaf", "bfs-worst", "GRAMSCHM")
PHASES = {
    "helm_kernel_runtime_s": ("run", "#8c8c8c"),
    "helm_profiling_s": ("profiling", "#b3b3b3"),
    "helm_metrics_s": ("metrics", "#d1d1d1"),
    "helm_policy_s": ("selection", "#ededed"),
}
MIXTE = "#6fa6e4"


def load_table(filename, benchmarks=BENCHMARKS):
    with (PACKAGE / "data" / "figure6_14" / filename).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if "benchmark" not in (reader.fieldnames or []):
            raise ValueError(f"{filename} requires a benchmark column")
        rows = list(reader)
    by_name = {row["benchmark"]: row for row in rows}
    if set(by_name) != set(benchmarks) or len(rows) != len(benchmarks):
        raise ValueError(f"{filename} must contain one row for each expected benchmark")
    return by_name


def load_results():
    helm = load_table("helm_profiled_source.csv")
    mixte = load_table("mixte_adaptive_updated.csv", set(BENCHMARKS) - {"cg"})
    with (PACKAGE / "data" / "figure6_14" / "mixte_adaptive_cg_repeats.csv").open(newline="") as stream:
        repeats = [float(row["Kernel Time"]) for row in csv.DictReader(stream)]
    if len(repeats) < 2 or any(not math.isfinite(value) or value <= 0 for value in repeats):
        raise ValueError("CG repeats require at least two positive, finite kernel times")
    cg_mean, cg_sd = mean(repeats), stdev(repeats)
    results = []
    for benchmark in BENCHMARKS:
        phases = {key: float(helm[benchmark][key]) for key in PHASES}
        adaptive, sd, count = cg_mean, cg_sd, len(repeats)
        if benchmark != "cg":
            adaptive, sd, count = float(mixte[benchmark]["runtime_s"]), None, 1
        if any(not math.isfinite(value) or value < 0 for value in phases.values()):
            raise ValueError(f"Invalid HELM phase timing for {benchmark}")
        kernel = phases["helm_kernel_runtime_s"]
        if kernel <= 0 or not math.isfinite(adaptive) or adaptive <= 0:
            raise ValueError(f"Invalid runtime for {benchmark}")
        total = sum(phases.values())
        results.append({
            "benchmark": benchmark,
            **phases,
            "helm_panel_total_s": total,
            "helm_recorded_wall_total_s": float(helm[benchmark]["helm_total_s"]),
            "mixte_adaptive_runtime_s": adaptive,
            "mixte_adaptive_runtime_sd_s": sd,
            "mixte_adaptive_runs": count,
            "mixte_share_of_helm_panel_total": adaptive / total,
            "mixte_share_sd": sd / total if sd is not None else None,
            "mixte_speedup_vs_helm_kernel": kernel / adaptive,
        })
    return results


def draw_panel(results, breakdown):
    fig, ax = plt.subplots(figsize=(6, 3.25), layout="constrained")
    width = 0.34
    bar_style = {"width": width, "edgecolor": "#222222", "linewidth": 0.8, "zorder": 3}
    for i, row in enumerate(results):
        left, right = i - width / 2, i + width / 2
        adaptive = row["mixte_adaptive_runtime_s"]
        error_style = {"capsize": 3, "ecolor": "#222222", "elinewidth": 1.1, "zorder": 4}
        if breakdown:
            total = row["helm_panel_total_s"]
            bottom = 0
            for key, (label, color) in PHASES.items():
                share = row[key] / total
                ax.bar(left, share, bottom=bottom, color=color,
                       label=label if i == 0 else None, **bar_style)
                bottom += share
            ax.bar(right, row["mixte_share_of_helm_panel_total"], color=MIXTE,
                   label="MIXTE-adaptive" if i == 0 else None,
                   yerr=row["mixte_share_sd"], error_kw=error_style, **bar_style)
            ax.annotate(f"{total:.0f} s", (left, 1), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", color="#444444")
        else:
            kernel = row["helm_kernel_runtime_s"]
            ax.bar(left, kernel - 1, bottom=1, color=PHASES["helm_kernel_runtime_s"][1], **bar_style)
            ax.bar(right, adaptive - 1, bottom=1, color=MIXTE,
                   yerr=row["mixte_adaptive_runtime_sd_s"], error_kw=error_style, **bar_style)
            ratio = row["mixte_speedup_vs_helm_kernel"]
            ax.annotate(f"{ratio:.1f}×", (right, max(kernel, adaptive)),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                        color="#2a6db8" if ratio >= 1 else "#444444")

    if breakdown:
        ax.set_ylim(0, 1.32)
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_ylabel("Share of HELM total")
        handles, labels = ax.get_legend_handles_labels()
        legend_fig = plt.figure(figsize=(7, 0.6))
        legend = legend_fig.legend(handles, labels, loc="center", ncols=5,
                                   frameon=False, handlelength=0.9,
                                   columnspacing=0.65, handletextpad=0.35)
        legend_fig.canvas.draw()
        bounds = legend.get_window_extent().transformed(legend_fig.dpi_scale_trans.inverted())
        legend_fig.savefig(ATTACHMENTS / "helm_shared_legend.pdf", bbox_inches=bounds.padded(0.06))
        plt.close(legend_fig)
        stem = "helm_end_to_end_breakdown_cg_repeats"
    else:
        ax.set_yscale("log")
        ax.set_ylim(1, 1.4e4)
        ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel("Kernel time [s]")
        stem = "helm_kernel_runtime_cg_repeats"
    ax.set_xticks(range(len(BENCHMARKS)), BENCHMARKS, rotation=28, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(BENCHMARKS) - 0.4)
    ax.tick_params(axis="x", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.85)
    ax.set_axisbelow(True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{stem}.{extension}", dpi=300)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 14,
                         "pdf.fonttype": 42, "axes.linewidth": 1.1})
    results = load_results()
    draw_panel(results, breakdown=True)
    draw_panel(results, breakdown=False)
    with (DATA_DIR / "helm_mixte_plotted_cg_repeats.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
