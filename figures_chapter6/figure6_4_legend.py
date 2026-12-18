#!/usr/bin/env python3
"""Export the shared ablation legend as a cropped vector PDF."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ENTRIES = (
    ("UVM", "#484848"),
    ("UVM w/o TBN", "#8a8a8a"),
    ("Mapped", "#d4e4f6"),
    ("Population", "#a9c7e9"),
    ("MIXTE", "#294b88"),
)


def main():
    plt.rcParams.update({"font.size": 16, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(10, 0.8))
    legend = fig.legend(
        handles=[Patch(facecolor=color, edgecolor="#232323", linewidth=1.2, label=label)
                 for label, color in ENTRIES],
        loc="center", ncols=len(ENTRIES), frameon=False, handlelength=1.5,
        handletextpad=0.5, columnspacing=1.1,
    )
    fig.canvas.draw()
    bounds = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    attachments = Path(__file__).resolve().parent / "attachments"
    attachments.mkdir(exist_ok=True)
    output = attachments / "ablation_shared_legend.pdf"
    fig.savefig(output, bbox_inches=bounds.padded(0.06))
    plt.close(fig)


if __name__ == "__main__":
    main()
