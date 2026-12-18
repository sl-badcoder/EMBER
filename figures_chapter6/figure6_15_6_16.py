#!/usr/bin/env python3
"""Regenerate the MIXTE microbenchmark runtime and migration figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data" / "figure6_15_6_16"
ATTACHMENTS = PACKAGE_DIR / "attachments"
ATTACHMENTS.mkdir(exist_ok=True)
INPUTS = PACKAGE_DIR / "data" / "figure6_15_6_16" / "inputs"
RANDOMNESS = (0, 10, 25, 50, 75, 100)
LINE_RANDOMNESS = (0, 50, 75, 100)
ACCESSES = PLOTTED_ACCESSES_PER_PAGE = (32, 64, 128, 256, 512, 1024)
FULL_ACCESSES = (1, 2, 4, 8, 16, *ACCESSES)
X_LIMITS = (28, 1160)
STATIC_COLOR = "#294f99"
ADAPTIVE_COLOR = "#7aa6df"
TIE_COLOR = "#d9d9d9"
KEYS = ["randomness", "accesses_per_page"]


def apply_style() -> None:
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "axes.labelcolor": "black",
            "xtick.color": "0.2",
            "ytick.color": "0.2",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def create_heatmap(data: pd.DataFrame, output_prefix: str) -> None:
    apply_style()
    matrix = (
        data.pivot(index="accesses_per_page", columns="randomness", values="winner_code")
        .reindex(index=PLOTTED_ACCESSES_PER_PAGE, columns=RANDOMNESS)
        .to_numpy(dtype=float)
    )
    if np.isnan(matrix).any():
        raise ValueError("Winner matrix contains missing cells")

    cmap = ListedColormap([STATIC_COLOR, ADAPTIVE_COLOR, TIE_COLOR])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    ax.pcolormesh(
        np.arange(len(RANDOMNESS) + 1),
        np.arange(len(PLOTTED_ACCESSES_PER_PAGE) + 1),
        matrix,
        cmap=cmap,
        norm=norm,
        edgecolors="white",
        linewidth=2.0,
        antialiased=True,
    )
    ax.set_aspect("equal")
    ax.set_xlim(0, len(RANDOMNESS))
    ax.set_ylim(0, len(PLOTTED_ACCESSES_PER_PAGE))
    ax.set_xticks(np.arange(len(RANDOMNESS)) + 0.5, [f"{value}%" for value in RANDOMNESS])
    ax.set_yticks(
        np.arange(len(PLOTTED_ACCESSES_PER_PAGE)) + 0.5,
        [str(value) for value in PLOTTED_ACCESSES_PER_PAGE],
    )
    ax.tick_params(axis="both", which="both", length=0, labelsize=14, pad=7)
    ax.set_xlabel("Randomness", fontsize=19, labelpad=10)
    ax.set_ylabel("Accesses per page", fontsize=19, labelpad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

    handles = [
        Patch(facecolor=STATIC_COLOR, edgecolor="0.15", label="MIXTE-static"),
        Patch(facecolor=ADAPTIVE_COLOR, edgecolor="0.15", label="MIXTE-adaptive"),
    ]
    if (data["winner"] == "Tie").any():
        handles.append(Patch(facecolor=TIE_COLOR, edgecolor="0.15", label="Tie"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncols=len(handles),
        frameon=False,
        fontsize=16,
        handlelength=1.3,
        handletextpad=0.45,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.12, top=0.84)

    output_base = ATTACHMENTS / output_prefix
    for extension in ("pdf", "svg", "png"):
        kwargs = {"dpi": 300} if extension == "png" else {}
        fig.savefig(Path(f"{output_base}.{extension}"), bbox_inches="tight", **kwargs)
    plt.close(fig)


def _cell_boundaries() -> np.ndarray:
    x = np.asarray(ACCESSES, dtype=float)
    middle = np.sqrt(x[:-1] * x[1:])
    return np.concatenate(([X_LIMITS[0]], middle, [X_LIMITS[1]]))


def create_migration_plot(data: pd.DataFrame, output_prefix: str, within: bool) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.6, 3.75))
    boundaries = _cell_boundaries()
    panel = data.set_index("accesses_per_page").loc[list(ACCESSES)]

    for index, (_, row) in enumerate(panel.iterrows()):
        adaptive_wins = row["winner"] == "MIXTE-adaptive"
        color = TIE_COLOR if row["winner"] == "Tie" else (ADAPTIVE_COLOR if adaptive_wins else STATIC_COLOR)
        background_alpha = 0.16 if adaptive_wins else 0.28
        ax.axvspan(
            boundaries[index],
            boundaries[index + 1],
            color=color,
            alpha=background_alpha,
            linewidth=0,
            zorder=0,
        )

    ax.plot(
        ACCESSES,
        panel["static_data_moved_gb"],
        color=STATIC_COLOR,
        linewidth=2.2,
        linestyle="-",
        marker="s",
        markersize=6.5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        zorder=3,
    )
    ax.plot(
        ACCESSES,
        panel["adaptive_data_moved_gb"],
        color=ADAPTIVE_COLOR,
        linewidth=2.2,
        linestyle=(0, (1.4, 1.2)),
        marker="^",
        markersize=7.2,
        markeredgecolor="white",
        markeredgewidth=0.8,
        zorder=4,
    )

    ax.set_xscale("log", base=2)
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(0, 28 if within else 72)
    if within:
        ax.set_yticks(np.arange(0, 26, 5))
    ax.set_xticks(ACCESSES, [str(value) for value in ACCESSES])
    ax.set_xlabel("Accesses per page", fontsize=16, labelpad=7)
    ax.set_ylabel("Historical data moved [GB]", fontsize=16, labelpad=7)
    ax.grid(axis="y", color="0.84", linewidth=0.8, zorder=1)
    ax.tick_params(axis="both", labelsize=13, width=1.1, length=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("0.35")
    ax.spines["bottom"].set_color("0.35")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=STATIC_COLOR,
            marker="s",
            linestyle="-",
            linewidth=2.2,
            markersize=6.5,
            label="MIXTE-static",
        ),
        Line2D(
            [0],
            [0],
            color=ADAPTIVE_COLOR,
            marker="^",
            linestyle=(0, (1.4, 1.2)),
            linewidth=2.2,
            markersize=7.2,
            label="MIXTE-adaptive (old profile)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncols=2,
        frameon=False,
        fontsize=14,
        handlelength=2.7,
        columnspacing=1.5,
    )
    ax.set_title("Shading shows the updated runtime winner", fontsize=12)
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.22, top=0.79)

    output_base = ATTACHMENTS / output_prefix
    for extension in ("pdf", "svg", "png"):
        kwargs = {"dpi": 300} if extension == "png" else {}
        fig.savefig(Path(f"{output_base}.{extension}"), bbox_inches="tight", **kwargs)
    plt.close(fig)


def read_runtime(path, allow_extra_accesses=False):
    data = pd.read_csv(path)
    required = {*KEYS, "total_ms"}
    if not required.issubset(data.columns):
        raise ValueError(f"{path.name}: Missing {sorted(required - set(data.columns))}")
    expected = {(r, a) for r in RANDOMNESS for a in FULL_ACCESSES}
    if allow_extra_accesses:
        data = data[data["accesses_per_page"].isin(FULL_ACCESSES)]
    actual = set(data[KEYS].itertuples(index=False, name=None))
    if actual != expected or len(data) != len(expected):
        raise ValueError(f"{path.name}: Incomplete or duplicate runtime grid")
    if not np.isfinite(data["total_ms"]).all() or (data["total_ms"] <= 0).any():
        raise ValueError(f"{path.name}: Invalid runtime")
    return data.set_index(KEYS)["total_ms"]


def winner(static, adaptive):
    return np.where(np.isclose(static, adaptive, rtol=1e-9, atol=1e-9), "Tie",
                    np.where(static < adaptive, "MIXTE-static", "MIXTE-adaptive"))


def compare(case):
    data = pd.DataFrame({
        "static_total_ms": read_runtime(INPUTS / f"{case}_static_runtime.csv", allow_extra_accesses=True),
        "old_adaptive_total_ms": read_runtime(INPUTS / f"{case}_old_adaptive_runtime.csv"),
        "adaptive_total_ms": read_runtime(INPUTS / f"{case}_vab_runtime.csv"),
    }).reset_index()
    data["old_winner"] = winner(data["static_total_ms"], data["old_adaptive_total_ms"])
    data["winner"] = winner(data["static_total_ms"], data["adaptive_total_ms"])
    data["winner_code"] = data["winner"].map({"MIXTE-static": 0, "MIXTE-adaptive": 1, "Tie": 2})
    data["adaptive_speedup_vs_old"] = data["old_adaptive_total_ms"] / data["adaptive_total_ms"]
    data["adaptive_runtime_change_pct"] = 100 * (1 / data["adaptive_speedup_vs_old"] - 1)
    return data.sort_values(KEYS).reset_index(drop=True)


def with_historical_migration(data, case):
    source = INPUTS / f"{case}_historical_migration.csv"
    moved = pd.read_csv(source).rename(columns={"sweeps": "accesses_per_page"})
    moved = moved.loc[(moved["randomness"] == 0) & moved["accesses_per_page"].isin(ACCESSES),
                      [*KEYS, "htod_mb", "dtoh_mb", "total_migration_mb"]]
    if set(moved["accesses_per_page"]) != set(ACCESSES) or len(moved) != len(ACCESSES):
        raise ValueError(f"{source.name}: Incomplete or duplicate migration points")
    values = moved[["htod_mb", "dtoh_mb", "total_migration_mb"]]
    if not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError(f"{source.name}: Invalid migration values")
    result = data.merge(moved, on=KEYS, validate="one_to_one")
    result["adaptive_data_moved_gb"] = result["total_migration_mb"] / 1000
    result["static_data_moved_gb"] = 16.0
    result["migration_basis"] = "historical profile; no VAB migration measurements"
    return result


def create_sweep_lines(data: pd.DataFrame, styles, ylabel: str, stem: str, *, log_y: bool) -> None:
    apply_style()
    data = data[data["randomness"].isin(LINE_RANDOMNESS)]
    fig, axes = plt.subplots(1, len(LINE_RANDOMNESS), figsize=(15, 4.1),
                             sharex=True, sharey=True, layout="constrained")
    for ax, randomness in zip(axes, LINE_RANDOMNESS):
        panel = data[data["randomness"].eq(randomness)].set_index("accesses_per_page").loc[list(ACCESSES)]
        for column, label, color, marker, linestyle in styles:
            ax.plot(ACCESSES, panel[column], label=label, color=color, marker=marker,
                    linestyle=linestyle, linewidth=1.8, markersize=4.5)
        ax.set_title(f"{randomness}% random", fontsize=19)
        ax.set_xscale("log", base=2)
        if log_y:
            ax.set_yscale("log")
        ax.set_xticks(ACCESSES, [str(value) for value in ACCESSES])
        ax.tick_params(labelsize=15)
        ax.grid(axis="y", color="0.88", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    if not log_y:
        maximum = max(data[column].max() for column, *_ in styles)
        axes[0].set_ylim(-0.035 * maximum, 1.08 * maximum)
    fig.supxlabel("Accesses per page", fontsize=20)
    fig.supylabel(ylabel, fontsize=20)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False, fontsize=18)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(ATTACHMENTS / f"{stem}.{extension}", dpi=300)
    plt.close(fig)


def create_runtime_lines(data: pd.DataFrame, case: str) -> None:
    styles = (
        ("static_total_ms", "MIXTE-static", STATIC_COLOR, "s", "-"),
        ("old_adaptive_total_ms", "MIXTE-adaptive (w/o VAB)", "#686868", "o", "--"),
        ("adaptive_total_ms", "MIXTE-adaptive", ADAPTIVE_COLOR, "^", "-"),
    )
    create_sweep_lines(data, styles, "Total runtime [ms]",
                       f"microbench_130_{case}_passes_vab_runtime_lines_four_panels", log_y=True)


def read_migration(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path).rename(columns={"sweeps": "accesses_per_page"})
    expected = {(r, a) for r in RANDOMNESS for a in ACCESSES}
    actual = set(data[KEYS].itertuples(index=False, name=None))
    if actual != expected or len(data) != len(expected):
        raise ValueError(f"{path.name}: incomplete or duplicate migration grid")
    values = data[["htod_mb", "dtoh_mb", "total_migration_mb"]]
    if not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError(f"{path.name}: invalid migration counters")
    if not np.allclose(values["htod_mb"] + values["dtoh_mb"], values["total_migration_mb"], atol=0.01):
        raise ValueError(f"{path.name}: migration totals do not match direction counters")
    return data.set_index(KEYS)


def create_migration_lines(case: str) -> None:
    old = read_migration(INPUTS / f"{case}_historical_migration.csv")
    new = read_migration(INPUTS / f"{case}_vab_migration.csv")
    data = pd.DataFrame({
        "static_reference_gb": 16.0,
        "old_adaptive_gb": old["total_migration_mb"] / 1000,
        "adaptive_gb": new["total_migration_mb"] / 1000,
        "old_adaptive_htod_mb": old["htod_mb"],
        "old_adaptive_dtoh_mb": old["dtoh_mb"],
        "adaptive_htod_mb": new["htod_mb"],
        "adaptive_dtoh_mb": new["dtoh_mb"],
    }).reset_index().sort_values(KEYS)
    styles = (
        ("static_reference_gb", "MIXTE-static", STATIC_COLOR, "s", "-"),
        ("old_adaptive_gb", "MIXTE-adaptive (w/o VAB)", "#686868", "o", "--"),
        ("adaptive_gb", "MIXTE-adaptive", ADAPTIVE_COLOR, "^", "-"),
    )
    stem = f"microbench_130_{case}_passes_vab_migration_lines_four_panels"
    create_sweep_lines(data, styles, "Data moved [GB]", stem, log_y=False)
    plotted_data = data[data["randomness"].isin(LINE_RANDOMNESS)]
    plotted_data.to_csv(DATA_DIR / f"{stem}_plot_data.csv", index=False)


def main():
    for case in ("across", "within"):
        data = compare(case)
        heat = data[data["accesses_per_page"].isin(ACCESSES)]
        moved = with_historical_migration(heat, case)
        heat_name = f"microbench_130_{case}_passes_vab_winner"
        move_name = f"microbench_130_{case}_passes_data_moved"
        create_heatmap(heat, heat_name)
        create_runtime_lines(heat, case)
        create_migration_lines(case)
        create_migration_plot(moved, move_name, within=case == "within")
        data.to_csv(DATA_DIR / f"{heat_name}_runtime_comparison.csv", index=False)
        moved.to_csv(DATA_DIR / f"{move_name}_plot_data.csv", index=False)
        for label, scope in (("full sweep", data), ("heatmap", heat), ("migration shading", moved)):
            geomean = np.exp(np.log(scope["adaptive_speedup_vs_old"]).mean())
            faster = (scope["adaptive_speedup_vs_old"] > 1).sum()
            old_wins = scope["old_winner"].eq("MIXTE-adaptive").sum()
            new_wins = scope["winner"].eq("MIXTE-adaptive").sum()
            print(f"{case} {label}: {faster}/{len(scope)} faster, {geomean:.3f}x geometric mean, "
                  f"adaptive wins {old_wins} -> {new_wins}, "
                  f"{(scope['old_winner'] != scope['winner']).sum()} flips")
            if label == "heatmap":
                for index in (scope["adaptive_runtime_change_pct"].idxmin(), scope["adaptive_runtime_change_pct"].idxmax()):
                    r = scope.loc[index]
                    print(f"  {r['randomness']}% random, {r['accesses_per_page']} accesses: "
                          f"{r['old_adaptive_total_ms']:.3f} -> {r['adaptive_total_ms']:.3f} ms "
                          f"({r['adaptive_runtime_change_pct']:+.1f}%)")


if __name__ == "__main__":
    main()
