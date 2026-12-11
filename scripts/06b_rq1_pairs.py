"""Stage 06b: RQ1 robustness (7 vs 13 languages) and pair-level checks for RQ2.

    python scripts/06b_rq1_pairs.py          # seconds, no GPU

Reads only results/neurons/ and data/rmllama/stage2/ (gold answers). Writes to results/tables/:
  rq1_robustness.csv     per model: per-fact Jaccard of L7 vs L13 LAKN sets (mean, median, 95% CI),
                         retention both ways, share identical, mismatched-fact baseline
  pair_ranks_{tag}.csv   all 78 pairs ranked by mean per-fact Jaccard, with 95% CIs
  controls_2x2.csv       the paper's Table 1 control pairs, per model
  spelling_split.csv     Latin-script pairs: overlap on facts with same vs different answer spelling
  spelling_summary.csv   pooled same-minus-different difference with a 95% CI
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.analysis import pairs, sharing  # noqa: E402
from lakn.data.records import read_records  # noqa: E402

# tag -> (display name, L7 file, L13 file)
RQ1_RUNS = {
    "mbert_amig": ("mBERT", "mbert_amig_L7_800.json", "mbert_amig_L13_800.json"),
    "mgpt_amig_geo": ("mGPT", "mgpt_amig_geo_L7_800.json", "mgpt_amig_geo_L13_800.json"),
    "mbert_exact": ("mBERT exact (400 facts, side check)", "mbert_exact_L7.json", "mbert_exact_L13.json"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = REPO / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- RQ1
    rows = []
    for tag, (name, f7, f13) in RQ1_RUNS.items():
        p7, p13 = sharing.NEURON_DIR / f7, sharing.NEURON_DIR / f13
        if not (p7.exists() and p13.exists()):
            print(f"skipping {tag}: missing {p7.name} or {p13.name}")
            continue
        res = pairs.rq1_robustness(pairs.load_lakn_sets(p7), pairs.load_lakn_sets(p13),
                                   args.n_boot, args.seed)
        rows.append({"model": name, "tag": tag, **res})
    rq1 = pd.DataFrame(rows)
    rq1.to_csv(out / "rq1_robustness.csv", index=False)

    # ------------------------------------------------- pairs, 2x2, spelling
    answers = None
    ctrl_rows, spell_rows, spell_summary = [], [], []
    for tag, (name, _) in sharing.MODELS.items():
        facts, langs = sharing.load_perlang(tag)
        fact_ids = [f["fact_id"] for f in json.loads(sharing.perlang_path(tag).read_text())["facts"]]
        per_fact = sharing.fact_jaccard(facts, langs)

        table = pairs.pair_table(per_fact, langs, args.n_boot, args.seed)
        table.to_csv(out / f"pair_ranks_{tag}.csv", index=False)
        ctrl = pairs.controls_table(table)
        ctrl.insert(0, "model", name)
        ctrl_rows.append(ctrl)

        if answers is None:
            answers = {l: {r["fact_id"]: r["answer"] for r in read_records(l, 2)} for l in pairs.LATIN}
        st, summ = pairs.spelling_split(per_fact, langs, answers, fact_ids,
                                        n_boot=args.n_boot, seed=args.seed)
        st.insert(0, "model", name)
        spell_rows.append(st)
        spell_summary.append({"model": name, **summ})

    pd.concat(ctrl_rows).to_csv(out / "controls_2x2.csv", index=False)
    pd.concat(spell_rows).to_csv(out / "spelling_split.csv", index=False)
    pd.DataFrame(spell_summary).to_csv(out / "spelling_summary.csv", index=False)

    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format,
                           "display.max_columns", 30):
        print("RQ1: 7 vs 13 languages")
        print(rq1.drop(columns=["tag"]).T.to_string())
        print("\nTable 1 control pairs")
        print(pd.concat(ctrl_rows).to_string(index=False))
        print("\nSame vs different answer spelling (Latin-script pairs)")
        print(pd.DataFrame(spell_summary).to_string(index=False))


if __name__ == "__main__":
    main()
