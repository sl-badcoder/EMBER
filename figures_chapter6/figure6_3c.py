import csv
from collections import defaultdict
from math import hypot, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_3c"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
WORKLOADS = ("k-means", "radix-sort", "vLLM", "crystal")
BASELINE = "base"
LEGEND_TITLE = 'Minimum residency × sampling interval (ms)'
STEM = 'kmeans_vab_residency_interval_interaction_speedup'
LABELS = {'small_small': '25 × 50', 'small_large': '25 × 800', 'large_small': '400 × 50', 'large_large': '400 × 800', 'base': 'Base: 100 × 100'}
COLORS = dict(zip(LABELS, ("#d4e4f6", "#a9c7e9", "#789fd1", "#294b88",
                           "#bcbcbc")))
METRICS = dict.fromkeys(WORKLOADS, "runtime_s")
METRICS["vLLM"] = "output_token_throughput"


def load_samples():
    samples = defaultdict(dict)
    required = {"workload", "setting", "repeat", *METRICS.values()}
    with (PACKAGE / "data" / "figure6_3c" / "interaction_samples.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"interaction_samples.csv is missing columns: {sorted(missing)}")
        for row in reader:
            workload = row["workload"]
            setting = row["setting"]
            repeat = int(row["repeat"])
            if workload not in WORKLOADS or setting not in COLORS:
                raise ValueError(f"Unknown workload or setting on line {reader.line_num}")
            value = float(row[METRICS[workload]])
            group = samples[workload, setting]
            if repeat < 1 or repeat in group or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid repeat or metric value on line {reader.line_num}")
            group[repeat] = value
    for setting in LABELS:
        if not {1, 2}.issubset(samples.get(("k-means", setting), {})):
            raise ValueError(f"Expected k-means repeats 1 and 2 at setting {setting}")
    for workload, _ in samples:
        if (workload, BASELINE) not in samples:
            raise ValueError(f"Missing setting {BASELINE} baseline for {workload}")
    return samples


def main():
    samples = load_samples()
    stats = {key: (mean(group.values()),
                   stdev(group.values()) if len(group) > 1 else None, len(group))
             for key, group in samples.items()}
    speedups = {}
    bounds = {}
    for (workload, setting), (average, sd, count) in stats.items():
        baseline, baseline_sd, baseline_count = stats[workload, BASELINE]
        speedup = average / baseline if workload == "vLLM" else baseline / average
        error = None
        low = high = speedup
        if workload == "vLLM" and count > 1:
            values = samples[workload, setting].values()
            low, high = min(values) / baseline, max(values) / baseline
        elif workload == "crystal" and count > 1:
            values = samples[workload, setting].values()
            low, high = baseline / max(values), baseline / min(values)
        elif setting == BASELINE:
            error = 0.0
        elif workload != "vLLM" and sd is not None and baseline_sd is not None:
            relative_se = hypot(sd / (sqrt(count) * average),
                                baseline_sd / (sqrt(baseline_count) * baseline))
            error = speedup * relative_se
            low, high = speedup - error, speedup + error
        speedups[workload, setting] = (speedup, error)
        bounds[workload, setting] = (low, high)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                         "font.size": 14, "text.color": "#272727",
                         "axes.labelcolor": "#272727", "xtick.color": "#272727",
                         "ytick.color": "#272727", "svg.fonttype": "path",
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.4, 3.7), layout="constrained",
                           facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dedede", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#232323")
        ax.spines[side].set_linewidth(1.05)
    ax.set_ylabel("Speedup", fontsize=23, labelpad=8)
    ax.set_xticks(range(len(WORKLOADS)), WORKLOADS,
                  rotation=35, ha="right", rotation_mode="anchor", fontsize=17)
    ax.set_xlim(-0.49, len(WORKLOADS) - 0.51)
    upper = 1.12 * max(high for _, high in bounds.values())
    ax.set_ylim(0, upper)
    # Keep the 1× reference on a labeled tick at the scale of the current data.
    if upper <= 2:
        ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))
    ax.axhline(1, color="#777777", linestyle="--", linewidth=1, zorder=1)
    ax.tick_params(axis="x", length=3, pad=5)

    with (DATA_DIR / f"{STEM}.csv").open("w", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["workload", "setting", "metric", "metric_mean",
                         "metric_sample_sd", "completed_runs", "speedup", "speedup_se",
                         "whisker_low", "whisker_high"])
        for x, workload in enumerate(WORKLOADS):
            if all((workload, setting) not in samples for setting in COLORS):
                ax.text(x, 0.06, "No data", transform=ax.get_xaxis_transform(),
                        ha="center", color="#666666", fontsize=10)
            for i, (setting, color) in enumerate(COLORS.items()):
                key = (workload, setting)
                if key in speedups:
                    speedup, error = speedups[key]
                    low, high = bounds[key]
                    whiskers = [[speedup - low], [high - speedup]] if low < high else None
                    ax.bar(x + (i - (len(COLORS) - 1) / 2) * 0.145, speedup, width=0.135,
                           color=color, edgecolor="#232323", linewidth=0.8,
                           yerr=whiskers, ecolor="#232323", capsize=3,
                           error_kw={"elinewidth": 0.9, "capthick": 0.9})
                    writer.writerow([workload, setting, METRICS[workload],
                                     *stats[key], speedup, error, low, high])

    legend_order = ("small_small", "large_large", "small_large", "base",
                    "large_small")
    handles = [
        Patch(facecolor=COLORS[setting] if any(key[1] == setting for key in samples) else "none",
              edgecolor="#232323", label=LABELS[setting])
        for setting in legend_order
    ]
    ax.legend(handles=handles, title=LEGEND_TITLE,
              title_fontproperties={"size": 15, "weight": "bold"},
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=3, frameon=False,
              fontsize=12, handlelength=1.15,
              handletextpad=0.4, columnspacing=0.8, borderaxespad=0)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{STEM}.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
