from pathlib import Path
import numpy as np

from analysis import AREA_COST_SCENARIOS, area_cost_ratios, equal_cost_time_steps
from plot_style import COLORS, finish, new_figure, save

SCENARIOS = (
    (AREA_COST_SCENARIOS[0], COLORS["blue"], "-"),
    (AREA_COST_SCENARIOS[1], COLORS["green"], "--"),
    (AREA_COST_SCENARIOS[2], COLORS["red"], ":"),
)


def make(output_dir: Path) -> None:
    sparsity = np.linspace(0.0, 100.0, 501)
    fig, ax = new_figure()
    for bits, color, ls in SCENARIOS:
        costs = area_cost_ratios(bits)
        alpha = costs["alpha"]
        delta = costs["delta"]
        gamma = costs["gamma"]
        label = f"INT{bits}"
        vals = np.array([equal_cost_time_steps(x, alpha, delta, gamma) for x in sparsity])
        ax.plot(sparsity, vals, label=label, color=color, linestyle=ls)
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_ylim(1, 220)
    ax.set_xlabel("Compute-weighted spike sparsity (%)")
    ax.set_ylabel("Equal-cost time steps")
    ax.legend(loc="upper left", frameon=False)
    finish(ax, log_grid=True)
    save(fig, "fig1_equal_cost_time_steps", output_dir)


if __name__ == "__main__":
    make(Path(__file__).resolve().parents[1] / "figures")
