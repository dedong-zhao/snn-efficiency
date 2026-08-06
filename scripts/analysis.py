"""Computational-cost model for ANN VGG-16 and a topology-matched SNN."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
from typing import Iterable


@dataclass(frozen=True)
class Layer:
    name: str
    stage: str
    kind: str
    output_elements: int
    macs: int


INPUT_SIZE = 224
INPUT_CHANNELS = 3
NUM_CLASSES = 1000
TIME_EXAMPLE = 16
SHARE_SPARSITY = 90
BOUNDARY_SPARSITIES = (80, 90, 95, 98, 99)
BOUNDARY_TIME_STEPS = (8, 16, 32, 64)
POOL_OUTPUTS = (
    (112, 112, 64),
    (56, 56, 128),
    (28, 28, 256),
    (14, 14, 512),
    (7, 7, 512),
)


def conv_layer(name: str, stage: str, h: int, w: int, cin: int, cout: int, k: int = 3) -> Layer:
    states = h * w * cout
    macs = states * (k * k * cin)
    return Layer(name, stage, "conv", states, macs)


def fc_layer(name: str, stage: str, nin: int, nout: int) -> Layer:
    return Layer(name, stage, "fc", nout, nin * nout)


def vgg16_layers() -> list[Layer]:
    layers: list[Layer] = []
    h = w = 224
    cin = 3
    blocks = [
        ("Conv block 1", 2, 64),
        ("Conv block 2", 2, 128),
        ("Conv block 3", 3, 256),
        ("Conv block 4", 3, 512),
        ("Conv block 5", 3, 512),
    ]
    for bidx, (stage, nconv, cout) in enumerate(blocks, start=1):
        for cidx in range(1, nconv + 1):
            layers.append(conv_layer(f"conv{bidx}_{cidx}", stage, h, w, cin, cout))
            cin = cout
        h //= 2
        w //= 2
    layers.extend(
        [
            fc_layer("fc6", "Fully connected", 7 * 7 * 512, 4096),
            fc_layer("fc7", "Fully connected", 4096, 4096),
            fc_layer("fc8", "Fully connected", 4096, NUM_CLASSES),
        ]
    )
    return layers


LAYERS = vgg16_layers()
C_VGG = sum(layer.macs for layer in LAYERS)
C1 = LAYERS[0].macs
C_REST = C_VGG - C1
N_LIF = sum(layer.output_elements for layer in LAYERS)
N_RELU = sum(layer.output_elements for layer in LAYERS[:-1])
N_POOL_CMP = sum(3 * h * w * c for h, w, c in POOL_OUTPUTS)
Q = C1 / C_VGG
N = N_LIF / C_VGG
RHO = N_RELU / C_VGG
PI = N_POOL_CMP / C_VGG
F_EFF = C_REST / N_LIF
R_CROSS = N_LIF / C_REST

AREA_COSTS_UM2 = {
    8: {"adder": 242.150, "cmp_ge": 186.546, "shift": 1.080, "mul_var": 1077.395},
    16: {"adder": 506.886, "cmp_ge": 391.647, "shift": 3.960, "mul_var": 4114.108},
    32: {"adder": 1036.358, "cmp_ge": 766.756, "shift": 9.720, "mul_var": 14438.892},
    64: {"adder": 2095.302, "cmp_ge": 1549.041, "shift": 21.240, "mul_var": 53119.287},
    128: {"adder": 4213.190, "cmp_ge": 3113.611, "shift": 44.280, "mul_var": 201851.120},
}
AREA_COST_SCENARIOS = (8, 16, 32)


def area_cost_ratios(bit_width: int) -> dict[str, float]:
    """Return area-derived cost ratios from the area-scaling study.

    MAC is modeled as a variable multiplier followed by an adder. ACC is modeled
    as an adder. SHIFT is the shift block used for power-of-two decay. CMP is a
    greater-or-equal comparator.
    """
    costs = AREA_COSTS_UM2[bit_width]
    mac = costs["mul_var"] + costs["adder"]
    return {
        "bit_width": bit_width,
        "mac_um2": mac,
        "acc_um2": costs["adder"],
        "shift_um2": costs["shift"],
        "cmp_um2": costs["cmp_ge"],
        "alpha": costs["adder"] / mac,
        "sigma": costs["shift"] / mac,
        "delta": (costs["shift"] + costs["cmp_ge"]) / mac,
        "gamma": costs["cmp_ge"] / mac,
    }


def weighted_firing_rate_from_sparsity(sparsity_percent: float) -> float:
    return 1.0 - sparsity_percent / 100.0


def energy_ratio(
    time_steps: float,
    sparsity_percent: float,
    alpha: float,
    delta: float,
    gamma: float,
) -> float:
    """Return the SNN/ANN cost ratio.

    alpha = ACC/MAC cost coefficient
    delta and gamma are kept for operation-share tables but are omitted from
    the dominant MAC/ACC boundary model.
    """
    r = weighted_firing_rate_from_sparsity(sparsity_percent)
    return time_steps * (Q + alpha * (1.0 - Q) * r)


def equal_cost_time_steps(sparsity_percent: float, alpha: float, delta: float, gamma: float) -> float:
    r = weighted_firing_rate_from_sparsity(sparsity_percent)
    return 1.0 / (Q + alpha * (1.0 - Q) * r)


def min_sparsity_for_time_steps(time_steps: float, alpha: float, delta: float, gamma: float) -> float:
    a = Q
    m = alpha * (1.0 - Q)
    firing_rate_max = (1.0 / time_steps - a) / m
    return max(0.0, 100.0 * (1.0 - firing_rate_max))


def operation_cost_shares(
    bit_width: int,
    time_steps: float = TIME_EXAMPLE,
    sparsity_percent: float = SHARE_SPARSITY,
) -> list[tuple[str, str, float]]:
    """Return within-network operation-cost shares for the representative point."""
    costs = AREA_COSTS_UM2[bit_width]
    mac = costs["mul_var"] + costs["adder"]
    alpha = costs["adder"] / mac
    sigma = costs["shift"] / mac
    gamma = costs["cmp_ge"] / mac
    r = weighted_firing_rate_from_sparsity(sparsity_percent)
    ann = {
        "MAC": 1.0,
        "Bias ACC": N * alpha,
        "ReLU CMP": RHO * gamma,
        "MaxPool CMP": PI * gamma,
    }
    snn = {
        "First-layer MAC": time_steps * Q,
        "Sparse ACC": time_steps * alpha * (1.0 - Q) * r,
        "Bias ACC": N * alpha,
        "Decay shift": time_steps * N * sigma,
        "Threshold CMP": time_steps * N * gamma,
        "MaxPool CMP": time_steps * PI * gamma,
    }
    rows = []
    for network, parts in (("ANN", ann), ("SNN", snn)):
        total = sum(parts.values())
        rows.extend((network, op, 100.0 * value / total) for op, value in parts.items())
    return rows


def write_csvs(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [
        (
            f"INT{bits}",
            area_cost_ratios(bits)["alpha"],
            area_cost_ratios(bits)["delta"],
            area_cost_ratios(bits)["gamma"],
        )
        for bits in AREA_COST_SCENARIOS
    ]
    with (data_dir / "cost_ratio_T16.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sparsity_percent"] + [name for name, _, _, _ in scenarios])
        for s in [80, 90, 95, 98]:
            writer.writerow([s] + [energy_ratio(16, s, a, d, g) for _, a, d, g in scenarios])

    with (data_dir / "area_cost_reference.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "bit_width",
                "mac_area_um2",
                "acc_area_um2",
                "shift_area_um2",
                "cmp_area_um2",
                "alpha_acc_over_mac",
                "sigma_shift_over_mac",
                "delta_shift_plus_cmp_over_mac",
                "gamma_relu_cmp_over_mac",
            ]
        )
        for bits in sorted(AREA_COSTS_UM2):
            row = area_cost_ratios(bits)
            writer.writerow(
                [
                    row["bit_width"],
                    row["mac_um2"],
                    row["acc_um2"],
                    row["shift_um2"],
                    row["cmp_um2"],
                    row["alpha"],
                    row["sigma"],
                    row["delta"],
                    row["gamma"],
                ]
            )

    with (data_dir / "cost_boundaries.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["maximum_time_steps_for_sparsity"])
        writer.writerow(["sparsity_percent"] + [f"INT{bits}" for bits in AREA_COST_SCENARIOS])
        for sparsity in BOUNDARY_SPARSITIES:
            writer.writerow(
                [sparsity]
                + [
                    equal_cost_time_steps(
                        sparsity,
                        area_cost_ratios(bits)["alpha"],
                        area_cost_ratios(bits)["delta"],
                        area_cost_ratios(bits)["gamma"],
                    )
                    for bits in AREA_COST_SCENARIOS
                ]
            )
        writer.writerow([])
        writer.writerow(["minimum_sparsity_for_time_steps"])
        writer.writerow(["time_steps"] + [f"INT{bits}" for bits in AREA_COST_SCENARIOS])
        for time_steps in BOUNDARY_TIME_STEPS:
            writer.writerow(
                [time_steps]
                + [
                    min_sparsity_for_time_steps(
                        time_steps,
                        area_cost_ratios(bits)["alpha"],
                        area_cost_ratios(bits)["delta"],
                        area_cost_ratios(bits)["gamma"],
                    )
                    for bits in AREA_COST_SCENARIOS
                ]
            )

    with (data_dir / "operation_cost_shares_T16_S90.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["network", "operation"] + [f"INT{bits}" for bits in AREA_COST_SCENARIOS])
        keys = [(network, op) for network, op, _ in operation_cost_shares(AREA_COST_SCENARIOS[0])]
        share_maps = {
            bits: {(network, op): share for network, op, share in operation_cost_shares(bits)}
            for bits in AREA_COST_SCENARIOS
        }
        for network, op in keys:
            writer.writerow([network, op] + [share_maps[bits][(network, op)] for bits in AREA_COST_SCENARIOS])


def print_summary() -> None:
    print("Cost model inputs")
    print(f"q = C1/C_VGG       = {Q:.8f}")
    print(f"n = N_LIF/C_VGG    = {N:.8f}")
    print(f"rho = N_RELU/C_VGG = {RHO:.8f}")
    print(f"pi = N_POOL/C_VGG  = {PI:.8f}")
    for bits in AREA_COST_SCENARIOS:
        row = area_cost_ratios(bits)
        print(f"INT{bits}: alpha={row['alpha']:.3f}, delta={row['delta']:.3f}, gamma={row['gamma']:.3f}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    write_csvs(root / "data")
    print_summary()
