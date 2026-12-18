#!/usr/bin/env python3
# just run python warp_fig3.py
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_DIR = SCRIPT_DIR.parent
DEFAULT_LINEAR_CSV = "nsight_um_linear.csv"
DEFAULT_RANDOM_CSV = "nsight_um_random.csv"
METRIC = "compute_warps_in_flight"
ASSUMED_RANDOM_VALUE = 70.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear", type=Path, default=DEFAULT_LINEAR_CSV)
    parser.add_argument("--random", type=Path, default=DEFAULT_RANDOM_CSV)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--output-name", default="warp_occupancy_linear_vs_random")
    return parser.parse_args()


def load_series(path: Path, workload: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"time_ms", METRIC}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")

    data = data[["time_ms", METRIC]].copy()
    data["workload"] = workload
    data["assumption"] = ""

    if workload == "random" and not data[METRIC].notna().any():
        data[METRIC] = ASSUMED_RANDOM_VALUE
        data["assumption"] = (
            f"assumed {ASSUMED_RANDOM_VALUE:g}% because no in-kernel samples exist"
        )
    return data


def apply_thesis_style() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.labelcolor": "0.15",
            "axes.edgecolor": "0.25",
            "axes.linewidth": 0.8,
            "xtick.color": "0.2",
            "ytick.color": "0.2",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def main() -> None:
    args = parse_args()
    apply_thesis_style()

    data = pd.concat(
        [load_series(args.linear, "linear"), load_series(args.random, "random")],
        ignore_index=True,
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    colors = {"linear": "#d62728", "random": "#1f77b4"}

    for workload, group in data.groupby("workload", sort=False):
        label = workload.capitalize()
        if group["assumption"].astype(bool).any():
            label = f"{label} (assumed {ASSUMED_RANDOM_VALUE:g}%)"
        ax.plot(
            group["time_ms"],
            group[METRIC],
            color=colors[workload],
            linewidth=1.9,
            label=label,
        )

    ax.set_xlabel("Kernel Time [ms]", fontsize=18, weight="bold")
    ax.set_ylabel("Compute Warps In Flight [%]", fontsize=18, weight="bold")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="both", which="major", labelsize=15)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.legend(frameon=True, fontsize=17)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_base = args.output_dir / args.output_name
    for extension in ("pdf", "svg"):
        fig.savefig(output_base.with_suffix(f".{extension}"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), bbox_inches="tight", dpi=300)
    data.to_csv(args.output_dir / f"{args.output_name}_data.csv", index=False)
    plt.close(fig)

    print(f"Created {output_base}.pdf")
    print(f"Created {output_base}.svg")
    print(f"Created {output_base}.png")
    print(f"Created {output_base}_data.csv")


if __name__ == "__main__":
    main()
