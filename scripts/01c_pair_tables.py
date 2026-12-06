"""Stage 01c: language-pair predictor table (results/tables/pair_predictors.csv).

    python scripts/01c_pair_tables.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.data import pairs  # noqa: E402


def main():
    print(pairs.write_pair_predictors().relative_to(REPO))


if __name__ == "__main__":
    main()
