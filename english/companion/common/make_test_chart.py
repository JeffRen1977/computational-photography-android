#!/usr/bin/env python3
"""Generate the printable test chart used by the real-device captures.

The chart has three rows:
  1. Neutral and exposure patches (six gray steps, near black to paper white)
  2. Color samples (six hues, for visual exercises only)
  3. Focus and detail (Siemens star, slanted edge, line groups, checkerboard, text)

Run from any directory:
    python3 english/companion/common/make_test_chart.py
    python3 english/companion/common/make_test_chart.py --paper a4

Writes test_chart.pdf (vector, for printing) and test_chart.png (preview) next to
this script. Print at 100% scale ("actual size"), in color, on matte paper.
A home printer is not calibrated: use the patches for relative comparisons, not
as a measured gray or color reference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
import matplotlib

if (
    "ipykernel" not in sys.modules
    and "google.colab" not in sys.modules
    and "inline" not in matplotlib.get_backend().lower()
):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Wedge
from matplotlib.transforms import Affine2D
import numpy as np

PAPER_IN = {"letter": (11.0, 8.5), "a4": (11.693, 8.268)}  # landscape, inches

GRAYS = [("near black", 0.04), ("dark", 0.16), ("middle", 0.36), ("light", 0.60), ("near white", 0.84), ("white", 1.00)]
COLORS = [("red", "#c8102e"), ("orange", "#f26a1b"), ("yellow", "#f2c300"),
          ("green", "#2e9b4f"), ("blue", "#1f77c9"), ("violet", "#7b3fa0")]
INK = "#111111"


def patch_row(ax, x0, y0, width, height, items, gap=0.0):
    """Draw equal patches left to right, with a label under each."""
    n = len(items)
    w = (width - gap * (n - 1)) / n
    for i, (label, fill) in enumerate(items):
        x = x0 + i * (w + gap)
        color = str(fill) if isinstance(fill, float) else fill
        ax.add_patch(Rectangle((x, y0), w, height, facecolor=color, edgecolor=INK, linewidth=0.6))
        ax.text(x + w / 2, y0 - 0.10, label, ha="center", va="top", fontsize=7, color=INK)


def siemens_star(ax, cx, cy, radius, spokes=36):
    step = 360.0 / (2 * spokes)
    for k in range(spokes):
        ax.add_patch(Wedge((cx, cy), radius, 2 * k * step, (2 * k + 1) * step, facecolor="black", edgecolor="none"))
    ax.add_patch(plt.Circle((cx, cy), radius, facecolor="none", edgecolor=INK, linewidth=0.6))
    ax.add_patch(plt.Circle((cx, cy), radius * 0.04, facecolor="white", edgecolor="none"))


def slanted_edge(ax, cx, cy, size, angle_deg=5.0):
    """A black square rotated by a small angle, on white: four slanted edges."""
    ax.add_patch(Rectangle((cx - size * 0.75, cy - size * 0.75), size * 1.5, size * 1.5,
                           facecolor="white", edgecolor=INK, linewidth=0.6))
    half = size / 2
    square = Rectangle((cx - half, cy - half), size, size, facecolor="black", edgecolor="none")
    square.set_transform(Affine2D().rotate_deg_around(cx, cy, angle_deg) + ax.transData)
    ax.add_patch(square)


def line_groups(ax, x0, y0, width, height, pitches_mm=(2.0, 1.4, 1.0, 0.7, 0.5)):
    """Vertical bars on the top half and horizontal bars on the bottom half, one group per pitch."""
    n = len(pitches_mm)
    gap = 0.08
    gw = (width - gap * (n - 1)) / n
    gh = (height - gap) / 2
    for i, pitch_mm in enumerate(pitches_mm):
        pitch = pitch_mm / 25.4  # one black bar plus one white bar, in inches
        gx = x0 + i * (gw + gap)
        top = y0 + gh + gap
        x = gx
        while x + pitch / 2 <= gx + gw + 1e-9:
            ax.add_patch(Rectangle((x, top), pitch / 2, gh, facecolor="black", edgecolor="none"))
            x += pitch
        y = y0
        while y + pitch / 2 <= y0 + gh + 1e-9:
            ax.add_patch(Rectangle((gx, y), gw, pitch / 2, facecolor="black", edgecolor="none"))
            y += pitch
        ax.text(gx + gw / 2, y0 - 0.10, f"{pitch_mm:g} mm", ha="center", va="top", fontsize=7, color=INK)


def checkerboard(ax, x0, y0, size, cells=8):
    c = size / cells
    for r in range(cells):
        for k in range(cells):
            if (r + k) % 2 == 0:
                ax.add_patch(Rectangle((x0 + k * c, y0 + r * c), c, c, facecolor="black", edgecolor="none"))
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor="none", edgecolor=INK, linewidth=0.6))


def corner_marks(ax, page_w, page_h, margin, arm=0.3):
    for cx in (margin, page_w - margin):
        for cy in (margin, page_h - margin):
            sx = 1 if cx < page_w / 2 else -1
            sy = 1 if cy < page_h / 2 else -1
            ax.add_patch(Polygon([(cx, cy), (cx + sx * arm, cy), (cx, cy + sy * arm)], facecolor="black", edgecolor="none"))


def build(paper: str):
    page_w, page_h = PAPER_IN[paper]
    fig = plt.figure(figsize=(page_w, page_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, page_w)
    ax.set_ylim(0, page_h)
    ax.set_aspect("equal")
    ax.axis("off")

    margin = 0.5
    left = margin + 0.35
    width = page_w - 2 * left
    corner_marks(ax, page_w, page_h, margin)

    def heading(y, title, note):
        ax.text(left, y, title, fontsize=10.5, fontweight="bold", color=INK, va="bottom")
        ax.text(left, y - 0.06, note, fontsize=7, color=INK, va="top")

    # Row 1: neutral patches
    top = page_h - margin - 0.35
    heading(top, "1. Neutral and exposure patches",
            "Use the center of a patch; avoid glare and shadows. Printer output is not a calibrated gray reference.")
    patch_row(ax, left, top - 1.75, width, 1.45, GRAYS)

    # Row 2: color samples
    top2 = top - 2.35
    heading(top2, "2. Color samples (visual exercises only)",
            "Useful for comparing casts under one light; not a substitute for a measured color chart.")
    patch_row(ax, left, top2 - 1.55, width, 1.25, COLORS)

    # Row 3: focus and detail
    top3 = top2 - 2.15
    heading(top3, "3. Focus and detail",
            "Focus on the star or the slanted square. Line groups give the width of one black-and-white pair as printed.")
    row_h = top3 - 0.30 - (margin + 0.55)
    base = margin + 0.55
    r = row_h / 2
    x = left
    siemens_star(ax, x + r, base + r, r)
    x += 2 * r + 0.3
    slanted_edge(ax, x + r, base + r, row_h / 1.5)
    x += 2 * r + 0.3
    groups_w = 2.4
    line_groups(ax, x, base, groups_w, row_h)
    x += groups_w + 0.3
    # Last column: text at several sizes on top; a checkerboard and a plain white box below
    right = page_w - left
    lines = [(11, "Sharp text 11 pt"), (9, "Sharp text 9 pt ABC 123"), (7, "Sharp text 7 pt ABCDEF 12345"),
             (5.5, "Sharp text 5.5 pt ABCDEFGH 1234567"), (4, "Sharp text 4 pt ABCDEFGHIJKL 123456789")]
    y = base + row_h
    for size, text in lines:
        ax.text(x, y, text, fontsize=size, color=INK, va="top")
        y -= size / 72 * 1.75
    lower_h = y - 0.08 - base
    checkerboard(ax, x, base, lower_h)
    ax.text(x + lower_h / 2, base - 0.10, "checkerboard", ha="center", va="top", fontsize=7, color=INK)
    wx = x + lower_h + 0.15
    # The plain white box is a weak-texture region for focus exercises
    ax.add_patch(Rectangle((wx, base), right - wx, lower_h, facecolor="white", edgecolor=INK, linewidth=0.6))
    ax.text((wx + right) / 2, base - 0.10, "plain white", ha="center", va="top", fontsize=7, color=INK)

    ax.text(page_w / 2, margin + 0.02, "Test chart for Computational Photography on Android Systems · print at 100% scale on matte paper",
            ha="center", va="bottom", fontsize=6.5, color="#555555")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--paper", choices=sorted(PAPER_IN), default="letter")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    fig = build(args.paper)
    args.out.mkdir(parents=True, exist_ok=True)
    pdf, png = args.out / "test_chart.pdf", args.out / "test_chart.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=150)
    print(f"Wrote {pdf}\nWrote {png}")


if __name__ == "__main__":
    main()
