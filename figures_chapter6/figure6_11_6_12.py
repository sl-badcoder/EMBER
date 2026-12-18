#!/usr/bin/env python3
"""Generate six individual Crystal query runtime panels."""
from __future__ import annotations

from pathlib import Path
import argparse
import math
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd


PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data" / "figure6_11_6_12"
ATTACHMENTS = PACKAGE_DIR / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
INPUT_DIR = PACKAGE_DIR / "data" / "figure6_11_6_12" / "inputs"
LOG_DIR = INPUT_DIR / "logs"
PREFIX = "crystal_query_runtime_split_20261216_155516"
SCALES = [100, 150]
DEVICES = ["RTX 5080", "A40", "H200"]
ALL_QUERIES = ["q13", "q21", "q22", "q23", "q31", "q32", "q33", "q34", "q41", "q42", "q43"]
QUERY_SETS = {
    "RTX 5080": ALL_QUERIES[:8],
    "A40": ALL_QUERIES,
    "H200": ALL_QUERIES,
}
VARIANTS = ["none", "memadvise", "mixte_static", "mixte_adaptive"]
COLORS = {
    "none": "#ffffff",
    "memadvise": "#818181",
    "mixte_static": "#2b4c99",
    "mixte_adaptive": "#7da5e0",
}
DATASET_FILES = {
    100: INPUT_DIR / "datasets" / "sf100.json",
    150: INPUT_DIR / "datasets" / "sf150.json",
}
A40_INPUT = INPUT_DIR / "a40_runtime_values.csv"
LOG_SPECS = [
    ("RTX 5080", 100, "none", 3, "rtx5080_sf100_none_run*.log"),
    ("RTX 5080", 100, "memadvise", 3, "rtx5080_sf100_memadvise_run*.log"),
    ("RTX 5080", 100, "mixte_static", 3, "rtx5080_sf100_mixte_static_run*.log"),
    ("RTX 5080", 100, "mixte_adaptive", 3, "rtx5080_sf100_mixte_adaptive_run*.log"),
    ("RTX 5080", 150, "none", 3, "rtx5080_sf150_none_run*.log"),
    ("RTX 5080", 150, "memadvise", 3, "rtx5080_sf150_memadvise_run*.log"),
    ("RTX 5080", 150, "mixte_static", 3, "rtx5080_sf150_mixte_static_run*.log"),
    ("RTX 5080", 150, "mixte_adaptive", 3, "rtx5080_sf150_mixte_adaptive_run*.log"),
    ("A40", 100, "mixte_adaptive", 1, "a40_sf100_mixte_adaptive_run*.log"),
    ("A40", 150, "mixte_adaptive", 1, "a40_sf150_mixte_adaptive_run*.log"),
    ("H200", 100, "none", 1, "h200_sf100_none_run*.log"),
    ("H200", 100, "memadvise", 1, "h200_sf100_memadvise_run*.log"),
    ("H200", 100, "mixte_static", 1, "h200_sf100_mixte_static_run*.log"),
    ("H200", 100, "mixte_adaptive", 1, "h200_sf100_mixte_adaptive_run*.log"),
    ("H200", 150, "none", 3, "h200_sf150_none_run*.log"),
    ("H200", 150, "memadvise", 3, "h200_sf150_memadvise_run*.log"),
    ("H200", 150, "mixte_static", 3, "h200_sf150_mixte_static_run*.log"),
    ("H200", 150, "mixte_adaptive", 1, "h200_sf150_mixte_adaptive_run*.log"),
]
def panel_stem(device: str, scale: int) -> str:
    return f"crystal_{device.lower().replace(' ', '')}_sf{scale}_query_runtime_20261216_155516"


OUTPUTS = [
    f"{panel_stem(device, scale)}.{extension}"
    for device in DEVICES for scale in SCALES for extension in ("pdf", "svg", "png")
] + [f"{PREFIX}_plot_data.csv", f"{PREFIX}_measured_run_data.csv"]


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty input: {path}")


def load_dataset_metadata() -> dict[int, dict[str, object]]:
    metadata = {}
    for scale, path in DATASET_FILES.items():
        require_file(path)
        with path.open() as handle:
            row = json.load(handle)
        if int(row["scale_factor"]) != scale:
            raise ValueError(f"Expected SF{scale} in {path}")
        if int(row["columnar_bytes"]) <= 0:
            raise ValueError(f"Invalid columnar_bytes in {path}")
        metadata[scale] = row
    return metadata


def parse_log(
    path: Path,
    device: str,
    scale_factor: int,
    variant: str,
    repeat: int,
) -> list[dict[str, object]]:
    require_file(path)
    text = path.read_text(errors="replace")
    command_pattern = re.compile(r"^.*\./bin/ssb/q(\d{2}) --t=1\)$", re.MULTILINE)
    legacy_pattern = re.compile(r"^(\d{2}),([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)$", re.MULTILINE)
    labeled_pattern = re.compile(
        r"^q(\d{2}),([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)$",
        re.MULTILINE,
    )
    time_pattern = re.compile(r"^Time \[ms\] = ([0-9]+(?:\.[0-9]+)?)$", re.MULTILINE)
    expected_queries = QUERY_SETS[device]
    commands = list(command_pattern.finditer(text))
    if not commands:
        raise ValueError(f"No Crystal query commands found in {path}")

    rows = []
    for index, command in enumerate(commands):
        query = f"q{command.group(1)}"
        if query not in expected_queries:
            continue
        segment_end = commands[index + 1].start() if index + 1 < len(commands) else len(text)
        segment = text[command.end():segment_end]
        legacy = legacy_pattern.search(segment)
        labeled = labeled_pattern.search(segment)
        if legacy and labeled:
            raise ValueError(f"Ambiguous runtime summaries for {query} in {path}")
        if not legacy and not labeled:
            raise ValueError(f"Missing complete runtime summary for {query} in {path}")

        base = {
            "device": device,
            "scale_factor": scale_factor,
            "variant": variant,
            "query": query,
            "repeat": repeat,
            "source_log": str(path.relative_to(PACKAGE_DIR)),
        }
        if legacy:
            summary_query, second_column_ms, third_column_ms = legacy.groups()
            if summary_query != command.group(1):
                raise ValueError(f"Mismatched legacy summary for {query} in {path}")
            time_values = [float(value) for value in time_pattern.findall(segment[:legacy.start()])]
            if not time_values:
                raise ValueError(f"No Time [ms] values for {query} in {path}")
            data_loading_ms = sum(time_values)
            query_runtime_ms = float(second_column_ms)
            base.update(
                {
                    "input_format": "legacy_compact",
                    "summary_second_column_ms": query_runtime_ms,
                    "summary_third_column_ms": float(third_column_ms),
                    "query_runtime_including_demand_migration_ms": None,
                    "explicit_prefetch_advise_runtime_ms": None,
                    "data_loading_ms": data_loading_ms,
                    "end_to_end_runtime_ms": data_loading_ms + query_runtime_ms,
                }
            )
        else:
            summary_query, demand_ms, explicit_ms, combined_ms = labeled.groups()
            if summary_query != command.group(1):
                raise ValueError(f"Mismatched labeled summary for {query} in {path}")
            demand_runtime_ms = float(demand_ms)
            explicit_runtime_ms = float(explicit_ms)
            end_to_end_runtime_ms = float(combined_ms)
            if abs((demand_runtime_ms + explicit_runtime_ms) - end_to_end_runtime_ms) > 0.002:
                raise ValueError(f"Inconsistent labeled runtime summary for {query} in {path}")
            base.update(
                {
                    "input_format": "labeled_combined",
                    "summary_second_column_ms": None,
                    "summary_third_column_ms": None,
                    "query_runtime_including_demand_migration_ms": demand_runtime_ms,
                    "explicit_prefetch_advise_runtime_ms": explicit_runtime_ms,
                    "data_loading_ms": explicit_runtime_ms,
                    "end_to_end_runtime_ms": end_to_end_runtime_ms,
                }
            )
        rows.append(base)

    observed = {row["query"] for row in rows}
    if observed != set(expected_queries):
        raise ValueError(
            f"Unexpected query coverage in {path}: "
            f"missing={sorted(set(expected_queries) - observed)}, "
            f"extra={sorted(observed - set(expected_queries))}"
        )
    return rows


def load_measured_runs() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for device, scale, variant, expected_count, pattern in LOG_SPECS:
        paths = sorted(LOG_DIR.glob(pattern))
        if len(paths) != expected_count:
            raise ValueError(
                f"Expected {expected_count} logs matching {pattern}, found {len(paths)}"
            )
        for path in paths:
            match = re.search(r"_run(\d+)\.log$", path.name)
            if match is None:
                raise ValueError(f"Cannot determine repeat number from {path.name}")
            rows.extend(parse_log(path, device, scale, variant, int(match.group(1))))
    return pd.DataFrame(rows)


def aggregate_measured_runs(raw_data: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        raw_data.groupby(["device", "scale_factor", "variant", "query"], as_index=False)
        .agg(
            mean_runtime_ms=("end_to_end_runtime_ms", "mean"),
            std_runtime_ms=("end_to_end_runtime_ms", "std"),
            n_runs=("end_to_end_runtime_ms", "size"),
        )
    )
    grouped["std_runtime_ms"] = grouped["std_runtime_ms"].fillna(0.0)
    grouped["measurement_status"] = "measured"
    grouped["runtime_basis"] = "mean of parsed run logs"
    return grouped


def load_a40_values() -> pd.DataFrame:
    require_file(A40_INPUT)
    data = pd.read_csv(A40_INPUT)
    required = {
        "scale_factor",
        "query",
        "variant",
        "mean_runtime_ms",
        "std_runtime_ms",
        "n_runs",
        "measurement_status",
        "runtime_basis",
    }
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"A40 input lacks columns: {sorted(missing_columns)}")
    expected = {(scale, variant, query) for scale in SCALES for variant in VARIANTS[:3] for query in QUERY_SETS["A40"]}
    observed = set(zip(data["scale_factor"], data["variant"], data["query"]))
    if observed != expected:
        raise ValueError(
            f"Unexpected A40 rows. missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )
    if (data["mean_runtime_ms"] <= 0).any() or (data["std_runtime_ms"] < 0).any():
        raise ValueError("A40 runtime values must be positive and standard deviations nonnegative")
    allowed_statuses = {"synthetic_draft", "measured"}
    if not set(data["measurement_status"]).issubset(allowed_statuses):
        raise ValueError(f"A40 measurement_status must be one of {sorted(allowed_statuses)}")
    measured = data["measurement_status"] == "measured"
    if (data.loc[measured, "n_runs"] < 1).any() or (data.loc[~measured, "n_runs"] != 0).any():
        raise ValueError("A40 measured rows need n_runs >= 1; synthetic rows need n_runs = 0")
    result = data.copy()
    result.insert(0, "device", "A40")
    return result


def add_dataset_sizes(data: pd.DataFrame, metadata: dict[int, dict[str, object]]) -> pd.DataFrame:
    result = data.copy()
    result["dataset_bytes"] = result["scale_factor"].map(
        {scale: int(row["columnar_bytes"]) for scale, row in metadata.items()}
    )
    result["dataset_gib"] = result["dataset_bytes"] / (1024**3)
    return result


def validate_plot_data(data: pd.DataFrame) -> None:
    expected = {
        (device, scale, variant, query)
        for device in DEVICES
        for scale in SCALES
        for variant in VARIANTS
        for query in QUERY_SETS[device]
    }
    observed = set(zip(data["device"], data["scale_factor"], data["variant"], data["query"]))
    if observed != expected:
        raise ValueError(
            f"Unexpected plotted data. missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )


def apply_style() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "pdf.fonttype": 42,
            "font.size": 17,
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": "0.88",
            "grid.linewidth": 0.65,
            "axes.axisbelow": True,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def plot_panels(data: pd.DataFrame) -> None:
    apply_style()
    width = 0.18
    all_positions = list(range(len(ALL_QUERIES)))
    positions_by_query = dict(zip(ALL_QUERIES, all_positions))
    for device in DEVICES:
        measured_queries = QUERY_SETS[device]
        for scale in SCALES:
            fig, ax = plt.subplots(figsize=(8.0, 2.45), layout="constrained")
            subset = data[(data["device"] == device) & (data["scale_factor"] == scale)]
            for index, variant in enumerate(VARIANTS):
                group = subset[subset["variant"] == variant].set_index("query").loc[measured_queries]
                ax.bar([positions_by_query[query] + (index - 1.5) * width for query in measured_queries],
                       group["mean_runtime_ms"] / 1000, width=width,
                       color=COLORS[variant], edgecolor="#333333", linewidth=0.8)
            missing = [query for query in ALL_QUERIES if query not in measured_queries]
            for query in missing:
                ax.text(positions_by_query[query], 0.13, "×", transform=ax.get_xaxis_transform(),
                        ha="center", va="center", fontsize=20, color="#333333")
            panel_max = float(subset["mean_runtime_ms"].max()) / 1000
            ax.set_xticks(all_positions, [query[1:] for query in ALL_QUERIES])
            ax.set_xlim(-0.5, len(ALL_QUERIES) - 0.5)
            ax.set_ylim(0, panel_max * 1.10)
            fig.supylabel("Query runtime [s]", fontsize=19)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.85)
            ax.tick_params(axis="both", labelsize=15, width=1.1, length=4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            for extension in ("pdf", "svg", "png"):
                fig.savefig(ATTACHMENTS / f"{panel_stem(device, scale)}.{extension}", dpi=300)
            plt.close(fig)


RTX_SCALES = (25, 50)
RTX_QUERIES = ["q11", "q12", *ALL_QUERIES]
RTX_COLORS = {
    "none": COLORS["none"],
    "memadvise": COLORS["memadvise"],
    "mixte_adaptive": COLORS["mixte_adaptive"],
    "ariadne": "#cf711f",
}
RTX_EXPORTS = [
    f"{panel_stem('RTX 5080', scale)}.{extension}"
    for scale in RTX_SCALES for extension in ("pdf", "svg", "png")
] + ["crystal_rtx5080_sf25_sf50_plot_data.csv", "shared_legend.pdf",
     "shared_legend_without_ariadne.pdf"]


def plot_rtx_refresh() -> None:
    runs = pd.read_csv(INPUT_DIR / "rtx5080_sf25_sf50_runs.csv")
    keys = ["scale_factor", "variant", "query", "repeat"]
    expected = {(scale, variant, query, repeat) for scale in RTX_SCALES
                for variant in RTX_COLORS for query in RTX_QUERIES for repeat in (1, 2)}
    observed = set(runs[keys].itertuples(index=False, name=None))
    if observed != expected or len(runs) != len(expected):
        raise ValueError("Invalid SF25/SF50 RTX 5080 run coverage")
    runtimes = runs["end_to_end_runtime_ms"]
    if not runtimes.map(math.isfinite).all() or (runtimes <= 0).any():
        raise ValueError("RTX 5080 timings must be finite and positive")
    data = aggregate_measured_runs(runs.assign(device="RTX 5080"))
    data.to_csv(DATA_DIR / "crystal_rtx5080_sf25_sf50_plot_data.csv", index=False)

    apply_style()
    positions = list(range(len(RTX_QUERIES)))
    width = 0.18
    for scale in RTX_SCALES:
        fig, ax = plt.subplots(figsize=(8.0, 2.45), layout="constrained")
        panel = data[data["scale_factor"] == scale]
        for index, (variant, color) in enumerate(RTX_COLORS.items()):
            group = panel[panel["variant"] == variant].set_index("query").loc[RTX_QUERIES]
            ax.bar([position + (index - (len(RTX_COLORS) - 1) / 2) * width for position in positions],
                   group["mean_runtime_ms"] / 1000, width=width, color=color,
                   edgecolor="#333333", linewidth=0.8)
        ax.set_xticks(positions, [query[1:] for query in RTX_QUERIES])
        ax.set_xlim(-0.5, len(positions) - 0.5)
        ax.set_ylim(0, float(panel["mean_runtime_ms"].max()) / 1000 * 1.10)
        fig.supylabel("Query runtime [s]", fontsize=19)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.85)
        ax.tick_params(axis="both", labelsize=15, width=1.1, length=4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        for extension in ("pdf", "svg", "png"):
            fig.savefig(ATTACHMENTS / f"{panel_stem('RTX 5080', scale)}.{extension}", dpi=300)
        plt.close(fig)


def plot_shared_legend(include_ariadne: bool) -> None:
    entries = [
        ("Naive UVM", COLORS["none"]),
        ("UVM-mapped", COLORS["memadvise"]),
        #("MIXTE-static", COLORS["mixte_static"]),
        ("MIXTE-adaptive" if include_ariadne else "MIXTE-adaptive (w/o VAB)",
         COLORS["mixte_adaptive"]),
    ]
    if include_ariadne:
        entries.append(("ARIADNE-like", RTX_COLORS["ariadne"]))
    fig = plt.figure(figsize=(10, 0.75))
    legend = fig.legend(
        handles=[Patch(facecolor=color, edgecolor="#333333", linewidth=0.8, label=label)
                 for label, color in entries],
        loc="center", ncols=len(entries), frameon=False, handlelength=1.1,
        handletextpad=0.4, columnspacing=0.9,
    )
    fig.canvas.draw()
    bounds = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    filename = "shared_legend.pdf" if include_ariadne else "shared_legend_without_ariadne.pdf"
    fig.savefig(ATTACHMENTS / filename, bbox_inches=bounds.padded(0.06))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtx-refresh-only", action="store_true")
    args = parser.parse_args()
    plot_rtx_refresh()
    plot_shared_legend(include_ariadne=True)
    plot_shared_legend(include_ariadne=False)
    for name in RTX_EXPORTS:
        require_file((DATA_DIR if name.endswith(".csv") else ATTACHMENTS) / name)
    if args.rtx_refresh_only:
        return

    metadata = load_dataset_metadata()
    raw_data = load_measured_runs()
    measured = aggregate_measured_runs(raw_data)
    a40 = load_a40_values()
    plot_data = add_dataset_sizes(
        pd.concat([measured, a40], ignore_index=True),
        metadata,
    )
    validate_plot_data(plot_data)

    device_order = {device: index for index, device in enumerate(DEVICES)}
    variant_order = {variant: index for index, variant in enumerate(VARIANTS)}
    plot_data["device_order"] = plot_data["device"].map(device_order)
    plot_data["variant_order"] = plot_data["variant"].map(variant_order)
    plot_data.sort_values(["device_order", "scale_factor", "query", "variant_order"]).drop(
        columns=["device_order", "variant_order"]
    ).to_csv(DATA_DIR / f"{PREFIX}_plot_data.csv", index=False)
    raw_data.sort_values(["device", "scale_factor", "query", "variant", "repeat"]).to_csv(
        DATA_DIR / f"{PREFIX}_measured_run_data.csv", index=False
    )
    plot_panels(plot_data)

    for name in OUTPUTS:
        path = (DATA_DIR if name.endswith(".csv") else ATTACHMENTS) / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing output: {name}")
    print(f"Verified {len(OUTPUTS)} outputs in {PACKAGE_DIR}")


if __name__ == "__main__":
    main()
