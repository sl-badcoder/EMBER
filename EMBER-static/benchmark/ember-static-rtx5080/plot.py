#!/usr/bin/env python3
"""Produce vector PDF figures from actual CSV measurements (medians, min/max)."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VARIANTS = {
    "uvm": ("UVM", "#62454e", "o"),
    "prefetch": ("Prefetch", "#9d8b8f", "s"),
    "mapped": ("UVM-mapped", "#b2a1cb", "^"),
    "mixte": ("MIXTE-static", "#304b83", "D"),
}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.axisbelow": True})


def summarize(rows, xkey, variants, xs, metric):
    groups = defaultdict(list)
    for r in rows:
        if r["status"] != "ok":
            continue
        x = int(r[xkey])
        val = float(r[metric])
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"Invalid {metric}: {r}")
        groups[(r["variant"], x)].append(val)
    out = {}
    for v in variants:
        vals = [groups[(v, x)] for x in xs]
        out[v] = [(statistics.median(a), min(a), max(a), len(a)) if a else
                  (float("nan"), float("nan"), float("nan"), 0) for a in vals]
    return out


def draw(path, rows, xkey, xs, variants, metric, ylabel, xlabel, scale=1):
    stats = summarize(rows, xkey, variants, xs, metric)
    fig, ax = plt.subplots(figsize=(4.8, 2.8), layout="constrained")
    xpos = [x/scale for x in xs]
    for v in variants:
        label, color, marker = VARIANTS[v]
        s = stats[v]
        med = [a[0] for a in s]
        if not any(a[3] for a in s):
            print(f"Warning: no successful measurements for {v}, {metric}")
            continue
        ax.errorbar(xpos, med, yerr=[[a[0]-a[1] for a in s], [a[2]-a[0] for a in s]],
                    color=color, marker=marker, markersize=4, linewidth=1.5, capsize=2, label=label)
    ax.set_xticks(xpos)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=.23)
    ax.legend(loc="best", ncol=2, fontsize=8, frameon=False)
    fig.savefig(path)
    plt.close(fig)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, help="Path to measurements.csv")
    args = p.parse_args()
    rows = list(csv.DictReader(args.csv.open()))
    if not rows or not any(r["status"] == "ok" for r in rows):
        p.error("No successful measurements to plot")
    kind, = {r["benchmark"] for r in rows}
    for key in ["window_mib", "phases", "hot_passes", "headroom_mib", "prefetch_scope", "prefix_preferred", "device"]:
        if len({r[key] for r in rows}) != 1:
            p.error(f"Mixed experimental settings: {key}")
    variants = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    if kind == "drift":
        xkey, xlabel, scale = "drift_pct", "Hot-set shift per phase (%)", 1
        if len({r["total_mib"] for r in rows}) != 1:
            p.error("Mixed allocations in drift sweep")
    elif kind == "hotcold":
        xkey, xlabel, scale = "total_mib", "Managed allocation (GiB)", 1024
    else:
        p.error("Unknown benchmark")
    xs = sorted({int(r[xkey]) for r in rows})
    out = args.csv.parent
    summary = []
    for metric, file, ylabel in [
        ("execution_s", "runtime", "Execution time (s)"),
        ("setup_s", "placement", "Placement time (s)"),
        ("total_s", "total", "Placement + execution (s)"),
    ]:
        stats = draw(out / f"rtx5080_{kind}_{file}.pdf", rows, xkey, xs, variants,
                     metric, ylabel, xlabel, scale)
        for v in variants:
            for x, val in zip(xs, stats[v]):
                attempted = sum(r["variant"] == v and int(r[xkey]) == x for r in rows)
                summary.append([v, x, metric, *val, attempted])
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", xkey, "metric", "median", "min", "max", "successful", "attempted"])
        writer.writerows(summary)
    missing = sum(r["status"] != "ok" for r in rows)
    if missing:
        print(f"WARNING: {missing} failed/timed-out measurements; missing points are not plotted. Review raw data.")
    print(f"Figures and summary: {out}")


if __name__ == "__main__":
    main()
