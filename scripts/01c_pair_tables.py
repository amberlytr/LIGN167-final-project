"""Stage 01c: language-pair tables.

    python scripts/01c_pair_tables.py   # results/tables/pair_predictors.csv, results/tables/same_answer_pairs.csv, results/tables/table1_languages.csv
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.data import pairs  # noqa: E402


def main():
    print(pairs.write_pair_predictors().relative_to(REPO))
    path, counts = pairs.write_same_answer_pairs()
    print(path.relative_to(REPO))
    print(pairs.table1_languages().relative_to(REPO))
    per_pair = {}
    for (a, b, same), n in counts.items():
        per_pair.setdefault((a, b), {True: 0, False: 0})[same] = n
    for (a, b), c in per_pair.items():
        print(f"{a}-{b}: same {c[True]}, different {c[False]}")


if __name__ == "__main__":
    main()
