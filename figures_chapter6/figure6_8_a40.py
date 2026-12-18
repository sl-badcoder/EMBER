#!/usr/bin/env python3
"""Plot per-phase Llama speedup over the matching Naive UVM measurement."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_8_a40"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
VRAM_BYTES = 16_000_000_000
COLORS = {
    "managed": "#ffffff",
    "prefetch": "#c5c5c5",
    "advise": "#818181",
    "static": "#2b4c99",
    "adaptive": "#7da5e0",
}
LINE_STYLES = {
    "managed": ("#353535", "D", "-"),
    "prefetch": ("#a2a2a2", "^", ":"),
    "advise": (COLORS["advise"], "o", "--"),
    "static": (COLORS["static"], "s", "-"),
    "adaptive": (COLORS["adaptive"], "P", "-"),
}
METHOD_LABELS = {
    "managed": "Naive UVM",
    "prefetch": "Prefetch",
    "advise": "UVM-mapped",
    "static": "MIXTE-static",
    "adaptive": "MIXTE-adaptive (w/o VAB)",
}
PHASES = {
    "prompt": 512,
    "generation": 128,
}


def load_measurements():
    data = {}
    sizes = {}
    with (PACKAGE / "data" / "figure6_8_a40" / "llama_phase_measurements.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"model_key", "model_size_bytes", "method"}
        for phase in PHASES:
            required.update((f"{phase}_tokens", f"{phase}_throughput_tok_s"))
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        for row in reader:
            model, method = row["model_key"], row["method"]
            size = int(row["model_size_bytes"])
            if size <= 0 or sizes.setdefault(model, size) != size:
                raise ValueError(f"Invalid or inconsistent size for {model}")
            if (model, method) in data:
                raise ValueError(f"Duplicate measurement for {model}, {method}")
            for phase, count in PHASES.items():
                throughput = float(row[f"{phase}_throughput_tok_s"])
                if int(row[f"{phase}_tokens"]) != count or not math.isfinite(throughput) or throughput <= 0:
                    raise ValueError(f"Invalid {phase} measurement for {model}, {method}")
            data[model, method] = row
    if len(sizes) != 6 or len(set(sizes.values())) != 6:
        raise ValueError("Expected six distinct model sizes")
    expected = {(model, method) for model in sizes for method in COLORS}
    if data.keys() != expected:
        raise ValueError(f"Unexpected model/method coverage. Missing: {sorted(expected - data.keys())}")
    models = sorted(sizes.items(), key=lambda item: item[1])
    return data, [(model, size) for model, size in models
                  if f"{size / VRAM_BYTES:.2f}" != "0.90"]


def draw_phase(data, models, phase, tokens):
    metric = f"{phase}_throughput_tok_s"
    records = []
    for model, size in models:
        baseline = float(data[model, "managed"][metric])
        for method in COLORS:
            row = data[model, method]
            throughput = float(row[metric])
            records.append({
                "model_key": model,
                "model_size_bytes": size,
                "working_set_multiple_of_vram": size / VRAM_BYTES,
                "method": method,
                "tokens": tokens,
                "throughput_tok_s": throughput,
                "runtime_s": tokens / throughput,
                "speedup_vs_naive_uvm": throughput / baseline,
            })

    values = {(row["model_key"], row["method"]): row["speedup_vs_naive_uvm"] for row in records}
    y_min = min(0.5, min(values.values()) * 0.8)
    y_max = max(1.75, max(values.values()) * 2.0)
    fig, ax = plt.subplots(figsize=(7.1, 3.3), layout="constrained")
    if phase == "prompt":
        positions = [size / VRAM_BYTES for _, size in models]
        for method, color in COLORS.items():
            line_color, marker, linestyle = LINE_STYLES[method]
            ax.plot(positions, [values[model, method] for model, _ in models],
                    color=line_color, linestyle=linestyle, marker=marker,
                    markerfacecolor=color, markeredgecolor=line_color,
                    markersize=6, linewidth=1.8, zorder=4)
    else:
        positions = list(range(len(models)))
        width = 0.155
        for position, (model, _) in zip(positions, models):
            for index, (method, color) in enumerate(COLORS.items()):
                value = values[model, method]
                ax.bar(position + (index - 2) * width, value - y_min, width=width,
                       bottom=y_min, color=color, edgecolor="#333333", linewidth=0.8, zorder=2)
        for position, (model, _) in zip(positions, models):
            winner = max(COLORS, key=lambda method: values[model, method])
            value = values[model, winner]
            label = f"{value:.2f}".rstrip("0").rstrip(".")
            ax.annotate(f"{label}×", (position, value), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=13,
                        color=COLORS[winner] if winner in ("static", "adaptive") else "#333333")

    ax.set_xticks(positions, [f"{size / VRAM_BYTES:.2f}×" for _, size in models])
    ax.set_xlabel("Working set (multiple of VRAM)", fontsize=16)
    ax.set_ylabel("Speedup vs. naive UVM", fontsize=16)
    ax.set_yscale("log")
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", labelsize=13, length=4)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.85)
    ax.set_axisbelow(True)
    ax.axhline(1, color="#666666", linestyle="--", linewidth=0.9, zorder=3)
    ax.spines[["top", "right"]].set_visible(False)
    stem = f"a40_llama_{phase}_speedup_20261216_150040"
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{stem}.{extension}", dpi=300)
    plt.close(fig)
    with (DATA_DIR / f"{stem}_plotted.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def draw_shared_legend():
    handles = []
    for method, fill in COLORS.items():
        color, marker, linestyle = LINE_STYLES[method]
        line = Line2D([], [], color=color, linestyle=linestyle, marker=marker,
                      markerfacecolor=fill, markeredgecolor=color, markersize=6,
                      linewidth=1.8)
        bar = Patch(facecolor=fill, edgecolor="#333333", linewidth=0.8)
        handles.append((line, bar))

    fig = plt.figure(figsize=(12, 0.75))
    legend = fig.legend(handles, list(METHOD_LABELS.values()), loc="center",
                        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)},
                        ncols=len(handles), frameon=False, fontsize=15,
                        handlelength=2.8, handletextpad=0.45, columnspacing=1.0)
    fig.canvas.draw()
    bounds = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(ATTACHMENTS / "llama_phase_shared_legend.pdf", bbox_inches=bounds.padded(0.06))
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "STIXGeneral", "pdf.fonttype": 42, "axes.linewidth": 1.15})
    data, models = load_measurements()
    for phase, tokens in PHASES.items():
        draw_phase(data, models, phase, tokens)
    draw_shared_legend()


if __name__ == "__main__":
    main()
