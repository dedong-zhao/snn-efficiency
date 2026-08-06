"""Generate all report figures and CSV tables."""
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from analysis import print_summary, write_csvs  # noqa: E402
from fig1_equal_cost_time_steps import make as fig1  # noqa: E402
from fig2_cost_ratio_t16 import make as fig2  # noqa: E402


def main() -> None:
    write_csvs(ROOT / "data")
    for fn in (fig1, fig2):
        fn(ROOT / "figures")
    print_summary()
    print(f"Figures written to {ROOT / 'figures'}")


if __name__ == "__main__":
    main()
