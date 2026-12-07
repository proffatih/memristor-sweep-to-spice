"""make_fig_workflow.py - Fig. 1, the numbered workflow (vector PDF)."""

import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from pro_style import PALETTE, apply  # noqa: E402

apply()
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")

STEPS = [
    ("1", "Measured sweep", "time, voltage, current\nper-polarity compliance\ndetected and masked"),
    ("2", "Model library", "7 models written once\nas symbolic equations\n(2009-2020)"),
    ("3", "Code generation", "same equations printed to\na compiled Python evaluator\nand an ngspice subcircuit"),
    ("4", "Fit", "Sobol screen, trust-region\nrefinement; linear + log-\ncurrent error, one recipe"),
    ("5", "Export check", "ngspice run vs Python on\nthe measured drive; a\nfailing fit is refitted"),
    ("6", "Use checks", "held-out cycles, divider\ncircuit, pulse SET time\n-> .subckt + report"),
]


def main():
    fig, ax = plt.subplots(figsize=(7.16, 3.0))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.axis("off")
    w, h, hb = 0.92, 0.74, 0.2
    cols = [PALETTE[0], PALETTE[0], PALETTE[2], PALETTE[0], PALETTE[2], PALETTE[0]]
    pos = {}
    for i, (n, title, body) in enumerate(STEPS):
        r, c = divmod(i, 3)
        x0, y0 = c + (1 - w) / 2, (1 - r) + (1 - h) / 2
        pos[i] = (x0, y0)
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="white", ec=cols[i], lw=1.3))
        ax.add_patch(FancyBboxPatch((x0, y0 + h - hb), w, hb,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=cols[i], ec=cols[i], lw=1.3))
        ax.text(x0 + 0.04, y0 + h - hb / 2, n, color="white", fontsize=11,
                fontweight="bold", va="center", ha="left")
        ax.text(x0 + w / 2 + 0.04, y0 + h - hb / 2, title, color="white", fontsize=9,
                fontweight="bold", va="center", ha="center")
        ax.text(x0 + w / 2, y0 + (h - hb) / 2, body, fontsize=7.6, va="center",
                ha="center", linespacing=1.3)
    arrow = dict(arrowstyle="-|>", mutation_scale=10, lw=1.1, color="#444444")
    for i in (0, 1, 3, 4):
        x0, y0 = pos[i]
        ax.add_patch(FancyArrowPatch((x0 + w, y0 + (h - hb) / 2),
                                     (x0 + 1, y0 + (h - hb) / 2), **arrow))
    # 3 -> 4: elbow through the gap between the rows
    x3, y3 = pos[2]
    x4, y4 = pos[3]
    ym = (y3 + y4 + h) / 2
    ax.plot([x3 + w / 2, x3 + w / 2, x4 + w / 2], [y3, ym, ym], color="#444444", lw=1.1)
    ax.add_patch(FancyArrowPatch((x4 + w / 2, ym), (x4 + w / 2, y4 + h), **arrow))
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig1_workflow.pdf"))
    fig.savefig(os.path.join(OUT, "fig1_workflow.png"), dpi=300)


if __name__ == "__main__":
    main()
