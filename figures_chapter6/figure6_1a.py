import csv
from collections import defaultdict
from math import hypot, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_1a"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
WORKLOADS = ("k-means", "radix-sort", "vLLM", "crystal")
COLORS = {
    16: "#d4e4f6",
    32: "#a9c7e9",
    64: "#789fd1",
    128: "#4c78b4",
    256: "#294b88",
}
METRICS = dict.fromkeys(WORKLOADS, "runtime_s")
METRICS["vLLM"] = "output_token_throughput"
BASELINE = 128
STEM = "access_counter_threshold_runtime"


def load_samples():
    samples = defaultdict(dict)
    required = {"workload", "threshold", "repeat", *METRICS.values()}
    with (PACKAGE / "data" / "figure6_1a" / "runtime_samples.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"runtime_samples.csv is missing columns: {sorted(missing)}")
        for row in reader:
            workload = row["workload"]
            threshold = int(row["threshold"])
            repeat = int(row["repeat"])
            if workload not in WORKLOADS or threshold not in COLORS:
                raise ValueError(f"Unknown workload or threshold on line {reader.line_num}")
            value = float(row[METRICS[workload]])
            group = samples[workload, threshold]
            if repeat < 1 or repeat in group or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid repeat or metric value on line {reader.line_num}")
            group[repeat] = value
    for threshold in COLORS:
        if set(samples.get(("k-means", threshold), {})) != {1, 2, 3}:
            raise ValueError(f"Expected three k-means repeats at threshold {threshold}")
    for workload, _ in samples:
        if (workload, BASELINE) not in samples:
            raise ValueError(f"Missing threshold {BASELINE} baseline for {workload}")
    return samples


def main():
    samples = load_samples()
    stats = {key: (mean(group.values()),
                   stdev(group.values()) if len(group) > 1 else None, len(group))
             for key, group in samples.items()}
    speedups = {}
    bounds = {}
    for (workload, threshold), (average, sd, count) in stats.items():
        baseline, baseline_sd, baseline_count = stats[workload, BASELINE]
        speedup = average / baseline if workload == "vLLM" else baseline / average
        error = None
        low = high = speedup
        if workload == "vLLM" and count > 1:
            values = samples[workload, threshold].values()
            low, high = min(values) / baseline, max(values) / baseline
        elif threshold == BASELINE:
            error = 0.0
        elif workload != "vLLM" and sd is not None and baseline_sd is not None:
            relative_se = hypot(sd / (sqrt(count) * average),
                                baseline_sd / (sqrt(baseline_count) * baseline))
            error = speedup * relative_se
            low, high = speedup - error, speedup + error
        speedups[workload, threshold] = (speedup, error)
        bounds[workload, threshold] = (low, high)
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
        writer.writerow(["workload", "threshold", "metric", "metric_mean",
                         "metric_sample_sd", "completed_runs", "speedup", "speedup_se",
                         "whisker_low", "whisker_high"])
        for x, workload in enumerate(WORKLOADS):
            if all((workload, threshold) not in samples for threshold in COLORS):
                ax.text(x, 0.06, "No data", transform=ax.get_xaxis_transform(),
                        ha="center", color="#666666", fontsize=10)
            for i, (threshold, color) in enumerate(COLORS.items()):
                key = (workload, threshold)
                if key in speedups:
                    speedup, error = speedups[key]
                    low, high = bounds[key]
                    whiskers = [[speedup - low], [high - speedup]] if low < high else None
                    ax.bar(x + (i - 2) * 0.145, speedup, width=0.135,
                           color=color, edgecolor="#232323", linewidth=0.8,
                           yerr=whiskers, ecolor="#232323", capsize=3,
                           error_kw={"elinewidth": 0.9, "capthick": 0.9})
                    writer.writerow([workload, threshold, METRICS[workload],
                                     *stats[key], speedup, error, low, high])

    ax.legend(handles=[Patch(facecolor=color, edgecolor="#232323", label=str(threshold))
                       for threshold, color in COLORS.items()],
              title="Access counter (AC) threshold",
              title_fontproperties={"size": 16, "weight": "bold"},
              loc="lower center",
              bbox_to_anchor=(0.5, 1.02), ncols=len(COLORS), frameon=False,
              fontsize=14, handlelength=1.15,
              handletextpad=0.4, columnspacing=0.8, borderaxespad=0)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{STEM}.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
