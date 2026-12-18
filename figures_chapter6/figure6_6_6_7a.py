#!/usr/bin/env python3
"""Build the device split using the bundled, normalized source data."""

import csv
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_6_6_7a"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
SUFFIX = "0_5x"
DEVICES = ("RTX 5080", "A40", "H200")
WORKLOADS = ("pathfinder", "kmeans", "cnn", "bitonic", "radix", "bfs")
METHODS = {
    "uvm": ("Naive UVM", "#ffffff"),
    "prefetch": ("Prefetch", "#c5c5c5"),
    "mapped": ("UVM-mapped", "#818181"),
    "static": ("MIXTE-static", "#2b4c99"),
    "adaptive": ("MIXTE-adaptive", "#7da5e0"),
    "ariadne_like": ("ARIADNE-like", "#cf711f"),
}


def read_results():
    results = {}
    baseline_runtimes = {}
    with (PACKAGE / "data" / "figure6_6_6_7a" / "source_results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["device"], row["benchmark"], row["method"]
            if key in results:
                raise ValueError(f"Duplicate result: {key}")
            speedup = float(row["speedup"])
            sem = float(row["speedup_sem"] or 0)
            if not math.isfinite(speedup) or speedup <= 0 or not math.isfinite(sem) or sem < 0:
                raise ValueError(f"Invalid speedup or SEM: {key}")
            if key[0] == "RTX 5080" and key[2] == "uvm":
                baseline_runtimes[key[1]] = float(row["runtime_s"])
            results[key] = (speedup, sem, row.get("substituted_timeout", "").lower() == "true")

    expected = {(device, workload, method) for device in DEVICES for workload in WORKLOADS
                for method in METHODS if method != "ariadne_like"}
    if results.keys() != expected:
        raise ValueError(f"Unexpected source coverage. Missing: {sorted(expected - results.keys())}")

    reruns = {workload: {} for workload in set(WORKLOADS)}
    with (PACKAGE / "data" / "figure6_6_6_7a" / "rtx5080_adaptive_reruns.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            workload = row["benchmark"]
            repeat = int(row["repeat"])
            runtime = float(row["runtime_s"])
            if workload not in reruns or int(row["size_gib"]) != 8:
                raise ValueError(f"Unexpected RTX 5080 rerun: {workload}, {row['size_gib']} GiB")
            if repeat in reruns[workload] or not math.isfinite(runtime) or runtime <= 0:
                raise ValueError(f"Invalid RTX 5080 rerun: {workload}, repeat {repeat}")
            reruns[workload][repeat] = runtime
    for workload, repeats in reruns.items():
        if set(repeats) != {1, 2}:
            raise ValueError(f"Missing repeats for RTX 5080 {workload}")
        samples = list(repeats.values())
        runtime = mean(samples)
        speedup = baseline_runtimes[workload] / runtime
        sem = speedup * stdev(samples) / (math.sqrt(len(samples)) * runtime)
        results["RTX 5080", workload, "adaptive"] = speedup, sem, False

    seen = set()
    with (PACKAGE / "data" / "figure6_6_6_7a" / "ariadne_like_speedups.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            workload = row["benchmark"]
            if workload in seen or workload not in WORKLOADS:
                raise ValueError(f"Invalid or duplicate ARIADNE-like workload: {workload}")
            seen.add(workload)
            if row["speedup_vs_naive_uvm"].strip():
                value = float(row["speedup_vs_naive_uvm"])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid ARIADNE-like speedup for {workload}")
                sem = float(row.get("speedup_sem") or 0)
                if not math.isfinite(sem) or sem < 0:
                    raise ValueError(f"Invalid ARIADNE-like SEM for {workload}")
                timeout = row.get("substituted_timeout", "").lower() == "true"
                results["RTX 5080", workload, "ariadne_like"] = value, sem, timeout
    if seen != set(WORKLOADS):
        raise ValueError("ARIADNE-like input must have one row per workload")
    return results


def draw_panel(group, devices, results, y_min, y_max):
    fig, grid = plt.subplots(1, len(devices), sharey=True, squeeze=False,
                             figsize=(7.1 if len(devices) == 1 else 12.1, 3.3),
                             layout="constrained")
    axes = grid[0]
    for axis, device in zip(axes, devices):
        methods = tuple(method for method in METHODS if method != "ariadne_like" or device == "RTX 5080")
        width = 0.137 if len(methods) == 6 else 0.16
        for position, workload in enumerate(WORKLOADS):
            measured = [(method, results[device, workload, method]) for method in methods
                        if (device, workload, method) in results]
            best_method, (best_speedup, best_sem, _) = max(measured, key=lambda item: item[1][0])
            for index, method in enumerate(methods):
                x = position + (index - (len(methods) - 1) / 2) * width
                color = METHODS[method][1]
                row = results.get((device, workload, method))
                if row is None:
                    axis.plot(x, 0.045, marker="s", markerfacecolor="none", markeredgecolor=color,
                              markeredgewidth=1.3, markersize=4.2, linestyle="none",
                              transform=axis.get_xaxis_transform(), zorder=5)
                    continue
                value, sem, timeout = row
                axis.bar(x, value - y_min, bottom=y_min, width=width, color=color,
                         edgecolor="#333333", linewidth=0.8, yerr=sem if sem else None,
                         capsize=1.5, error_kw={"elinewidth": 0.65}, zorder=2)
                if timeout:
                    axis.annotate("†", (x, value), xytext=(0, 2), textcoords="offset points",
                                  ha="center", va="bottom", fontsize=11)
            dagger = SUFFIX == "1_5x" and (workload == "cnn" or (device == "RTX 5080" and workload == "radix"))
            value_label = f"{best_speedup:.0f}" if best_speedup >= 10 else f"{best_speedup:.1f}".rstrip("0").rstrip(".")
            best_color = METHODS[best_method][1] if best_method in ("static", "adaptive", "ariadne_like") else "#333333"
            axis.annotate(f"{value_label}×" + (r"$^\dagger$" if dagger else ""),
                          (position, best_speedup + best_sem), xytext=(0, 4),
                          textcoords="offset points", ha="center", va="bottom",
                          fontsize=13, color=best_color)
        axis.set_title(device, fontsize=18, pad=5)
        axis.set_xticks(range(len(WORKLOADS)), WORKLOADS, rotation=28, ha="right", rotation_mode="anchor")
        axis.set_yscale("log")
        axis.set_ylim(y_min, y_max)
        axis.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100, 1000]))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.tick_params(axis="both", labelsize=13, length=4)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.85)
        axis.set_axisbelow(True)
        axis.axhline(1, color="#666666", linestyle="--", linewidth=0.9, zorder=3)
        axis.spines[["top", "right"]].set_visible(False)
    fig.supylabel("Speedup vs. naive UVM", fontsize=17, rotation=90)
    stem = f"{group}_mixte_adaptive_speedup_{SUFFIX}_vram_20261216_142407"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    with (DATA_DIR / f"{stem}_plotted.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["device", "benchmark", "method", "speedup", "speedup_sem", "status"])
        for device in devices:
            for workload in WORKLOADS:
                for method in METHODS:
                    key = device, workload, method
                    if key in results:
                        value, sem, timeout = results[key]
                        writer.writerow([*key, value, sem, "timeout_substitution" if timeout else "source_result"])
                    elif device == "RTX 5080":
                        writer.writerow([*key, "", "", "pending"])


def draw_legend(entries, output_name):
    fig = plt.figure(figsize=(12, 0.75))
    legend = fig.legend(
        handles=[Patch(facecolor=color, edgecolor="#333333", linewidth=0.8, label=label)
                 for label, color in entries],
        loc="center", ncols=len(entries), frameon=False, fontsize=15,
        handlelength=1.25, columnspacing=1.05, handletextpad=0.45,
    )
    fig.canvas.draw()
    bounds = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(ATTACHMENTS / output_name, bbox_inches=bounds.padded(0.06))
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "STIXGeneral", "pdf.fonttype": 42, "axes.linewidth": 1.15})
    results = read_results()
    y_min = min(0.025 if SUFFIX == "0_5x" else 0.3, min(value for value, _, _ in results.values()) * 0.75)
    y_max = max(value + sem for value, sem, _ in results.values()) * 1.8
    draw_panel("rtx5080", ("RTX 5080",), results, y_min, y_max)
    draw_panel("a40_h200", ("A40", "H200"), results, y_min, y_max)
    draw_legend(tuple(METHODS.values()), "mixte_adaptive_shared_legend.pdf")
    entries_without_ariadne = [
        ("MIXTE-adaptive (w/o VAB)" if method == "adaptive" else label, color)
        for method, (label, color) in METHODS.items() if method != "ariadne_like"
    ]
    draw_legend(entries_without_ariadne, "mixte_adaptive_legend_without_ariadne.pdf")


if __name__ == "__main__":
    main()
