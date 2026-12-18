#!/usr/bin/env python3
"""Plot prompt and output throughput for the third pass."""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, StrMethodFormatter

PACKAGE = Path(__file__).resolve().parent
DATA_DIR = PACKAGE / "data" / "figure6_10"
ATTACHMENTS = PACKAGE / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
BATCHES = (1, 2, 4, 8, 16, 24, 32)
METHODS = {
    "uvm": ("Naive UVM", "#353535", "D", "-", "#ffffff"),
    "mapped": ("UVM-mapped", "#818181", "o", "--", "#818181"),
    "offload": ("vLLM (CPU offload)", "#a2a2a2", "^", ":", "#c5c5c5"),
    "mixte": ("MIXTE-adaptive", "#7da5e0", "P", "-", "#7da5e0"),
    "ariadne": ("ARIADNE-like", "#cf711f", "s", "-", "#cf711f"),
}
PHASES = {
    "prefill": ("Prompt throughput (tokens/s)", "request_prefill_time_seconds"),
    "generation": ("Output throughput (tokens/s)", "output_tokens_per_second"),
}


def metric_delta(rounds, metric, expected_count, source):
    def histogram(index):
        value, = (m for m in rounds[index]["metrics"] if m["name"] == f"vllm:{metric}")
        return value

    before, after = histogram(1), histogram(2)
    count = after["count"] - before["count"]
    seconds = after["sum"] - before["sum"]
    if count != expected_count or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{source.name}: invalid pass-2 delta for {metric}")
    return seconds


def load():
    results = {}
    for method in METHODS:
        for batch in BATCHES:
            source = PACKAGE / "data" / "figure6_10" / "inputs" / f"kv-{method}-batch-{batch}.json"
            if method in {"mapped", "ariadne"} and not source.is_file():
                continue
            result = json.loads(source.read_text())
            workload = tuple(result[key] for key in
                             ("model", "batch_size", "num_prompts", "input_tokens", "output_tokens"))
            if workload != ("Qwen/Qwen2.5-3B-Instruct", batch, 32, 10240, 256):
                raise ValueError(f"{source.name}: unexpected model or workload")
            rounds = {row["pass"]: row for row in result["rounds"]}
            prefill = 32 * 10240 / metric_delta(rounds, PHASES["prefill"][1], 32, source)
            generation = float(rounds[2]["output_tokens_per_second"])
            results[method, batch] = (prefill, generation, rounds[2]["cached_prompt_tokens"], source.name)
    labels = {"UVM": "uvm", "vLLM": "offload", "MIXTE": "mixte", "ARIADNE-like": "ariadne"}
    historical = {}
    filename = "dec08_pass2_output_throughput.csv"
    with (PACKAGE / "data" / "figure6_10" / "inputs" / filename).open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = labels[row["method"]], int(row["batch_size"])
            value = float(row["output_tokens_per_second"])
            if key in historical or int(row["pass"]) != 2 or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{filename}: invalid or duplicate measurement {key}")
            historical[key] = (value, row["source_file"])
    if historical.keys() != {(method, batch) for method in labels.values() for batch in BATCHES}:
        raise ValueError(f"{filename}: incomplete batch sweep")
    for key in results:
        if key[0] in {"ariadne", "mixte"}:
            historical.pop(key, None)
    return results, historical


def draw(values_by_key, phase):
    fig, ax = plt.subplots(figsize=(7.1, 3.45), layout="constrained")
    for method, (label, color, marker, linestyle, fill) in METHODS.items():
        if not any((method, batch) in values_by_key for batch in BATCHES):
            continue
        values = [values_by_key.get((method, batch), math.nan) for batch in BATCHES]
        ax.plot(BATCHES, values, label=label, color=color, marker=marker,
                linestyle=linestyle, markerfacecolor=fill, markersize=7, linewidth=2)
    ax.set_xticks(BATCHES)
    ax.set_xlabel("Batch size")
    ax.set_ylabel(PHASES[phase][0])
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000, 100000]))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.85)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"vllm_pass2_{phase}_latency.{extension}", dpi=300)
    plt.close(fig)


def draw_shared_legend(methods):
    handles = [
        Line2D([], [], label=label, color=color, marker=marker, linestyle=linestyle,
               markerfacecolor=fill, markersize=7, linewidth=2)
        for key, (label, color, marker, linestyle, fill) in METHODS.items() if key in methods
    ]
    fig = plt.figure(figsize=(11, 0.75))
    legend = fig.legend(handles=handles, loc="center", ncols=len(handles), frameon=False,
                        fontsize=14, columnspacing=1.0, handlelength=1.6, handletextpad=0.45)
    fig.canvas.draw()
    bounds = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(ATTACHMENTS / "rtx5080_vllm_hot_pass2_throughput_shared_legend.pdf",
                bbox_inches=bounds.padded(0.06))
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 16,
                         "pdf.fonttype": 42, "axes.linewidth": 1.15})
    results, historical = load()
    prefill = {key: values[0] for key, values in results.items()}
    generation = {key: values[1] for key, values in results.items()}
    generation.update({key: value for key, (value, _) in historical.items()})
    draw(prefill, "prefill")
    draw(generation, "generation")
    draw_shared_legend({method for method, _ in prefill.keys() | generation.keys()})
    with (DATA_DIR / "vllm_pass2_phase_latency_plotted.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "batch_size", "effective_prefill_tokens_per_second",
                         "output_tokens_per_second", "cached_prompt_tokens",
                         "prefill_source", "output_source"])
        for method in METHODS:
            for batch in BATCHES:
                key = method, batch
                if key not in prefill and key not in generation:
                    continue
                _, _, cached, prefill_source = results.get(key, ("", "", "", ""))
                output_source = historical.get(key, (0, prefill_source))[1]
                writer.writerow([METHODS[method][0], batch, prefill.get(key, ""),
                                 generation.get(key, ""), cached, prefill_source, output_source])


if __name__ == "__main__":
    main()
