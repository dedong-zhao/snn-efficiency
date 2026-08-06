"""Shared publication style and color palette for all report figures."""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito color-blind-friendly palette for scientific figures.
COLORS = {
    "blue": "#0072B2",
    "cyan": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "red": "#D55E00",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "grey": "#9A9A9A",
    "grid": "#D7DDE2",
    "dark": "#2E2E2E",
}

def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "font.cursive": ["Arial"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.sf": "Arial",
            "mathtext.cal": "Arial",
            "mathtext.default": "regular",
            "font.size": 10.0,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.0,
            "legend.fontsize": 10.0,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "axes.edgecolor": COLORS["dark"],
            "axes.linewidth": 0.7,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.42,
            "grid.alpha": 0.62,
            "lines.linewidth": 1.55,
            "savefig.bbox": None,
            "savefig.pad_inches": 0.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def new_figure(width: float = 4.0, height: float = 3.0):
    apply_style()
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    return fig, ax


def finish(ax, *, log_grid: bool = False) -> None:
    ax.grid(True, which="both" if log_grid else "major", linestyle=":")
    ax.tick_params(direction="in", length=2.6, width=0.55)
    for spine in ax.spines.values():
        spine.set_color(COLORS["dark"])


def save(fig, stem: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf")
    fig.savefig(output_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
