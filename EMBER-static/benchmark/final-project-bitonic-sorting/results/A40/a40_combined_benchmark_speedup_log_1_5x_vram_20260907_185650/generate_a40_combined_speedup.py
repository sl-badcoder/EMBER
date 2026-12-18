#!/usr/bin/env python3
"""Plot A40 benchmark speedups for the user-designated 1.5X VRAM runs."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
RUN_DIRS = (SCRIPT_DIR / "inputs/A40_uvm_bench_20260907_131032",)
TIMEOUT_S = 1800.0
BENCHMARKS = ("kmeans", "cnn", "pathfinder", "gramschm")
METHODS = ("none", "memadvise", "pref", "both")
SIZES_GIB = (8, 16, 24, 32, 40)

METHOD_LABELS = {
    "none": "TBN",
    "memadvise": "Memory Advice",
    "pref": "Prefetching",
    "both": "Mixte Static",
}
BENCHMARK_LABELS = {
    "kmeans": "K-Means",
    "cnn": "CNN",
    "pathfinder": "Pathfinder",
    "gramschm": "Gram-Schmidt",
}
COLORS = ("#4C78A8", "#F58518", "#54A24B", "#B279A2")
HATCHES = ("", "//", "..", "xx")


def size_gib(benchmark: str, size: str) -> int:
    """Convert each benchmark's size representation to logical GiB."""
    if benchmark in {"kmeans", "cnn"}:
        return int(size.removesuffix("GiB"))
    first_dimension = int(size.split(":", 1)[0])
    if benchmark == "pathfinder":
        return round(first_dimension * 100 * 4 / 1024**3)
    # Gram-Schmidt has three N x N float matrices.
    return round(3 * first_dimension**2 * 4 / 1024**3)


def runtime_seconds(benchmark: str, log_path: Path) -> float | None:
    text = log_path.read_text(errors="replace")
    patterns = {
        "kmeans": (r"k-means took:\s*([0-9.]+)\s*s", 1.0),
        "cnn": (r"time_on_gpu:\s*([0-9.]+)", 1.0),
        "pathfinder": (r"Runtime:\s*([0-9.]+)\s*us", 1e-6),
        "gramschm": (r"GPU Runtime:\s*([0-9.]+)\s*s", 1.0),
    }
    pattern, scale = patterns[benchmark]
    matches = re.findall(pattern, text)
    return float(matches[-1]) * scale if matches else None


def load_uvm_runs() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for run_dir in RUN_DIRS:
        summary = pd.read_csv(run_dir / "summary.tsv", sep="\t")
        required = {"benchmark", "config", "size", "repeat", "status", "log"}
        if required - set(summary.columns):
            raise ValueError(f"Missing summary columns: {required - set(summary.columns)}")
        for item in summary.itertuples(index=False):
            benchmark = str(item.benchmark)
            method = str(item.config)
            if benchmark not in BENCHMARKS or method not in METHODS:
                continue
            gib = size_gib(benchmark, str(item.size))
            if gib not in SIZES_GIB:
                continue
            log_path = run_dir / Path(str(item.log)).name
            if not log_path.is_file():
                raise FileNotFoundError(f"Missing input log: {log_path}")
            measured = runtime_seconds(benchmark, log_path) if item.status == "ok" else None
            if item.status == "ok" and (measured is None or measured <= 0):
                raise ValueError(f"Missing or invalid runtime in successful log: {log_path}")
            substituted = measured is None
            rows.append(
                {
                    "benchmark": benchmark,
                    "method": method,
                    "size_gib": gib,
                    "repeat": int(item.repeat),
                    "runtime_s": TIMEOUT_S if substituted else measured,
                    "status": str(item.status),
                    "substituted_timeout": substituted,
                    "source_log": str(log_path),
                }
            )

    return pd.DataFrame(rows)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    def sem(values: pd.Series) -> float:
        return float(values.sem()) if len(values) > 1 else 0.0

    result = (
        raw.groupby(["size_gib", "benchmark", "method"], sort=False)
        .agg(
            runtime_s=("runtime_s", "mean"),
            sem_s=("runtime_s", sem),
            n=("runtime_s", "size"),
            substituted_timeout=("substituted_timeout", "any"),
        )
        .reset_index()
    )
    baselines = (
        result[result["method"] == "none"][["size_gib", "benchmark", "runtime_s", "sem_s"]]
        .rename(columns={"runtime_s": "tbn_runtime_s", "sem_s": "tbn_sem_s"})
    )
    result = result.merge(baselines, on=["size_gib", "benchmark"], how="left")
    result["speedup_vs_tbn"] = result["tbn_runtime_s"] / result["runtime_s"]
    result["speedup_sem"] = result["speedup_vs_tbn"] * np.sqrt(
        (result["tbn_sem_s"] / result["tbn_runtime_s"]) ** 2
        + (result["sem_s"] / result["runtime_s"]) ** 2
    )
    result.loc[result["method"] == "none", "speedup_sem"] = 0.0
    return result


def apply_style() -> None:
    plt.style.use("default")
    plt.rcParams.update({
        "figure.dpi": 120, "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "axes.linewidth": 1.3,
        "axes.labelcolor": "black", "xtick.color": "0.2", "ytick.color": "0.2",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def create_plot(summary: pd.DataFrame, gib: int) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    order = ("pathfinder", "kmeans", "gramschm", "cnn", "bitonic", "thrust", "bfs")
    labels = ("pathfinder", "kmeans", "gramschm", "cnn", "bitonic-sort", "radix-sort", "bfs")
    colors = ("#a63829", "#2d6298", "#b3770d", "#000000")
    legend_labels = ("Naive UVM", "Memory Advice", "Prefetch", "MIXTE-static")
    fig, ax = plt.subplots(figsize=(10.4, 6.6))
    x = np.arange(len(order))
    width = 0.19
    for index, (method, color, label) in enumerate(zip(METHODS, colors, legend_labels)):
        group = summary[summary.method == method].set_index("benchmark").loc[list(order)]
        values = group.speedup_vs_tbn.to_numpy()
        errors = group.speedup_sem.to_numpy()
        bars = ax.bar(x + (index - 1.5) * width, values, width=width,
                      color=color, edgecolor="0.2", linewidth=1.0, label=label,
                      yerr=errors, capsize=2, error_kw={"elinewidth": 0.8})
        # The reference annotates only the black MIXTE-static series.
        if method == "both":
            for bar, value, error in zip(bars, values, errors):
                label_value = f"{value:.0f}" if value >= 10 else f"{value:.1f}".rstrip("0").rstrip(".")
                ax.annotate(f"{label_value}×", (bar.get_x() + bar.get_width()/2, value + error),
                            xytext=(0, 4), textcoords="offset points", ha="center",
                            va="bottom", fontsize=20)
    ax.set_yscale("log")
    ax.set_ylim(min(0.5, summary.speedup_vs_tbn.min() / 1.2),
                max(300, (summary.speedup_vs_tbn + summary.speedup_sem).max() * 2.5))
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}×"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Speedup vs naive UVM", fontsize=27)
    ax.set_xticks(x, labels, rotation=38, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="both", labelsize=24, length=6, width=1.2, pad=10)
    ax.grid(axis="y", color="0.9", linewidth=1.2)
    ax.axhline(1, color="0.5", linestyle=(0, (4, 3)), linewidth=1.3)
    ax.axvline(3.5, color="0.6", linestyle=(0, (4, 3)), linewidth=1.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for center, label in ((1.5, "sequential / ranged"), (5.0, "random")):
        ax.text(center, 1.045, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color="0.4", fontsize=22)
    fig.legend(loc="upper center", bbox_to_anchor=(0.52, 0.99), ncols=4,
               frameon=False, fontsize=22, handlelength=1.1,
               handletextpad=0.35, columnspacing=0.85)
    fig.subplots_adjust(top=0.79, bottom=0.26, left=0.18, right=0.98)
    output_base = SCRIPT_DIR / "a40_combined_speedup_log_1_5x_vram_updated_bitonic_20260907_185650"
    for extension in ("pdf", "svg", "png"):
        fig.savefig(Path(f"{output_base}.{extension}"), bbox_inches="tight",
                    **({"dpi": 300} if extension == "png" else {}))
    plt.close(fig)


UVM_BENCHMARKS = BENCHMARKS
SELECTED_SIZES = dict.fromkeys((*UVM_BENCHMARKS, "bitonic", "bfs", "thrust"), 24)


def load_new_runs():
    rows = []
    def add(benchmark, method, size, repeat, body, pattern, scale, status, source, **extra):
        matches = re.findall(pattern, body, re.M)
        measured = float(matches[-1]) * scale if matches and status == "ok" else None
        if status == "ok" and measured is None:
            raise ValueError(f"Missing runtime in successful record: {source}")
        if measured is not None and measured <= 0:
            raise ValueError(f"Nonpositive runtime in {source}")
        rows.append(dict(benchmark=benchmark, method=method, size_gib=int(size), repeat=int(repeat),
                         runtime_s=TIMEOUT_S if measured is None else measured,
                         measured_runtime_s=measured, status=status,
                         substituted_timeout=measured is None, source_log=str(source.relative_to(SCRIPT_DIR)), **extra))

    source = SCRIPT_DIR / "inputs/A40_gpu_unified_memory_20260907_181758.txt"
    parts = re.split(r"^CONFIG=(\w+) SIZE=(\d+)GiB RUN=(\d+)\n", source.read_text(), flags=re.M)
    mapping = {"NONE": "none", "PREF": "pref", "ADVISE": "memadvise", "PREF_ADVISE": "both"}
    for i in range(1, len(parts), 4):
        config, size, repeat, body = parts[i:i+4]
        status = re.search(r"^STATUS=(\w+)", body, re.M)
        status = "ok" if status and status[1] == "SUCCESS" else "failed_or_incomplete"
        add("bitonic", mapping[config], size, repeat, body, r"GPU Sort in ([0-9.]+)", 1, status, source)

    source = SCRIPT_DIR / "inputs/A40_bfs_results_20260907_172219.txt"
    parts = re.split(r"^=== (\d+) GiB / (\w+) / UVM_DIRECT ===\n", source.read_text(), flags=re.M)
    mapping = {"none": "none", "pref": "pref", "advise": "memadvise", "pref_advise": "both"}
    for i in range(1, len(parts), 3):
        size, config, body = parts[i:i+3]
        status = "ok" if "Average run time" in body else "failed_or_incomplete"
        add("bfs", mapping[config], size, 1, body, r"Average run time ([0-9.]+) ms", 1e-3, status, source)

    source = SCRIPT_DIR / "inputs/A40_scattered_access_thrust_20260907_172644_436511.txt"
    parts = re.split(r"^SIZE GIB: (\d+)\nCOMPILE OPTION: (\w+)\n", source.read_text(), flags=re.M)
    mapping = {"TBN": "none", "Prefetch": "pref", "memAdvise": "memadvise", "memAdvisePrefetch": "both"}
    for i in range(1, len(parts), 3):
        size, config, body = parts[i:i+3]
        status_match = re.search(r"^RUN STATUS: (.+)$", body, re.M)
        status = ("ok" if status_match[1] == "OK" else status_match[1]) if status_match else "incomplete"
        allocation = re.search(r"^(\d+),[0-9.]+$", body, re.M)
        add("thrust", mapping[config], size, 1, body, r"^\d+,([0-9.]+)$", 1e-6, status, source,
            allocated_bytes=int(allocation[1]) if allocation else None)
    frame = pd.DataFrame(rows)
    for benchmark in ("bitonic", "bfs", "thrust"):
        if frame[frame.benchmark == benchmark].empty:
            raise ValueError(f"No runs parsed for {benchmark}")
    return frame


def main():
    global BENCHMARKS
    apply_style()
    uvm = load_uvm_runs()
    uvm["source_log"] = uvm.source_log.map(lambda value: str(Path(value).relative_to(SCRIPT_DIR)))
    uvm["measured_runtime_s"] = uvm.runtime_s.where(~uvm.substituted_timeout)
    new = load_new_runs()
    raw = pd.concat([uvm, new], ignore_index=True)
    for benchmark in ("bitonic", "bfs", "thrust"):
        new[new.benchmark == benchmark].to_csv(SCRIPT_DIR / f"a40_{benchmark}_log_processed_runs_20260907_185650.csv", index=False)
    raw.to_csv(SCRIPT_DIR / "a40_combined_log_all_runs_20260907_185650.csv", index=False)
    selected = raw[raw.size_gib == raw.benchmark.map(SELECTED_SIZES)].copy()
    for benchmark, size in SELECTED_SIZES.items():
        for method in METHODS:
            if selected[(selected.benchmark == benchmark) & (selected.method == method)].empty:
                raise ValueError(f"Missing required series: {benchmark}, {size} GiB, {method}")
    BENCHMARKS = (*UVM_BENCHMARKS, "bitonic", "bfs", "thrust")
    BENCHMARK_LABELS.update(bitonic="Bitonic", bfs="BFS", thrust="Thrust")
    selected["comparison_label"] = "1.5X VRAM"
    selected.to_csv(SCRIPT_DIR / "a40_combined_log_selected_runs_20260907_185650.csv", index=False)
    summary = summarize(selected)
    summary["comparison_label"] = "1.5X VRAM"
    summary.to_csv(SCRIPT_DIR / "a40_combined_speedup_log_1_5x_vram_updated_bitonic_20260907_185650_plot_data.csv", index=False)
    create_plot(summary, 16)
    for name in OUTPUT_FILES:
        path = SCRIPT_DIR / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty output: {name}")
    print(f"Verified {len(OUTPUT_FILES)} outputs in {SCRIPT_DIR}")

OUTPUT_FILES = ["a40_bitonic_log_processed_runs_20260907_185650.csv", "a40_bfs_log_processed_runs_20260907_185650.csv", "a40_thrust_log_processed_runs_20260907_185650.csv",
                "a40_combined_log_all_runs_20260907_185650.csv", "a40_combined_log_selected_runs_20260907_185650.csv", "a40_combined_speedup_log_1_5x_vram_updated_bitonic_20260907_185650_plot_data.csv",
                *[f"a40_combined_speedup_log_1_5x_vram_updated_bitonic_20260907_185650.{ext}" for ext in ("pdf", "svg", "png")]]

if __name__ == "__main__":
    main()
