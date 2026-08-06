from pathlib import Path
import numpy as np

from analysis import AREA_COST_SCENARIOS, TIME_EXAMPLE, area_cost_ratios, energy_ratio
from plot_style import COLORS, finish, new_figure, save

SCENARIOS = (
    (AREA_COST_SCENARIOS[0], COLORS["blue"], "-"),
    (AREA_COST_SCENARIOS[1], COLORS["green"], "--"),
    (AREA_COST_SCENARIOS[2], COLORS["red"], ":"),
)


def make(output_dir: Path) -> None:
    sparsity = np.linspace(50.0, 100.0, 501)
    fig, ax = new_figure()
    for bits, color, ls in SCENARIOS:
        costs = area_cost_ratios(bits)
        label = f"INT{bits}"
        alpha = costs["alpha"]
        delta = costs["delta"]
        gamma = costs["gamma"]
        vals = np.array([energy_ratio(TIME_EXAMPLE, x, alpha, delta, gamma) for x in sparsity])
        ax.plot(sparsity, vals, label=label, color=color, linestyle=ls)
    ax.axhline(1.0, color=COLORS["dark"], linestyle="--", linewidth=1.0, label="ANN")
    ax.set_yscale("log")
    ax.set_xlim(50, 100)
    ax.set_ylim(0.08, 5.0)
    ax.set_xlabel("Compute-weighted spike sparsity (%)")
    ax.set_ylabel(r"SNN / ANN cost ratio at $T=16$")
    ax.legend(
        loc="lower left",
        ncol=2,
        frameon=True,
        framealpha=0.86,
        edgecolor="none",
        borderpad=0.25,
        columnspacing=0.8,
        handlelength=1.7,
    )
    finish(ax, log_grid=True)
    save(fig, "fig2_cost_ratio_t16", output_dir)


if __name__ == "__main__":
    make(Path(__file__).resolve().parents[1] / "figures")
