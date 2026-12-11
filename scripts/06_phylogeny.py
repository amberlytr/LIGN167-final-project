"""Stage 06: phylogeny. Does cross-language neuron sharing follow the family tree?

    python scripts/06_phylogeny.py                    # both main models, ~1-2 min on a laptop
    python scripts/06_phylogeny.py --n-perm 999 --n-boot 200   # quick check

Needs only results/neurons/{tag}_perlang_800.json (no GPU, no raw attribution arrays).
Model distance: 1 - mean per-fact Jaccard overlap of the per-language neuron sets
(src/lakn/analysis/sharing.py). References (src/lakn/analysis/distances.py):
  genealogical   shared Glottolog lineage
  typological    URIEL syntax_knn features (lang2vec); skipped if lang2vec is not installed
  token_overlap  1 - Jaccard of the model's token ids in the queries (results/tables/token_overlap_*.csv)
  script         0/1 same writing system (configs/languages.yaml), Mantel only

Writes to results/tables/:
  phylogeny_tests.csv             Mantel / partial Mantel (Spearman, label permutations), bootstrap
                                  CIs over facts, cophenetic correlation, Robinson-Foulds
  sharing_{model}.csv             the model distance matrix
  sharing_summary.csv             mean overlap vs a random-set baseline, hi-ur check
  phylogeny_trees.json            Newick trees
and the reference matrices to data/distances/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.analysis import clustering, distances, sharing, tree_compare  # noqa: E402

TOKEN_TABLE_TAG = {"mbert_amig": "bert-base-multilingual-cased", "mgpt_amig_geo": "mGPT"}
N_NEURONS = {"mbert_amig": 3072, "mgpt_amig_geo": 8192}


def references(langs: list[str], tag: str) -> dict[str, pd.DataFrame]:
    refs = {"genealogical": distances.genealogical_distance(langs)}
    try:
        refs["typological"] = distances.typological_distance(langs)
    except ImportError as e:
        print(f"skipping typological distance: {e}")
    refs["token_overlap"] = distances.script_distance(langs, TOKEN_TABLE_TAG[tag])
    return refs


def bootstrap_mantel(per_fact, langs, refs, n_boot, seed):
    """Percentile 95% CI of the Mantel r for each reference, resampling facts with replacement."""
    rng = np.random.default_rng(seed)
    f = per_fact.shape[0]
    reps = {name: [] for name in refs}
    for _ in range(n_boot):
        d = sharing.sharing_distance(per_fact, langs, rng.integers(0, f, size=f))
        for name, ref in refs.items():
            reps[name].append(tree_compare.mantel(d, ref, n_perm=0)["r"])
    return {name: np.nanpercentile(v, [2.5, 97.5]) for name, v in reps.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(sharing.MODELS))
    ap.add_argument("--linkage", default="average", choices=clustering.LINKAGES)
    ap.add_argument("--n-perm", type=int, default=9999)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = REPO / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    rows, summary, trees = [], [], {}

    for tag in args.models:
        name, n_layers = sharing.MODELS[tag]
        facts, langs = sharing.load_perlang(tag)
        per_fact = sharing.fact_jaccard(facts, langs)
        dist = sharing.sharing_distance(per_fact, langs)
        dist.to_csv(out / f"sharing_{tag}.csv")

        refs = references(langs, tag)
        for rname, ref in refs.items():
            distances.save(ref, rname if rname != "token_overlap" else f"token_overlap_{tag}")
        script = distances.script_label_distance(langs)
        z = clustering.cluster(dist, args.linkage)
        trees[name] = clustering.to_newick(z, langs)
        ci = bootstrap_mantel(per_fact, langs, refs, args.n_boot, args.seed)

        def add(test, ref, controls, stat, p="", lo="", hi=""):
            rows.append({"model": name, "test": test, "reference": ref, "controls": controls,
                         "stat": stat, "p": p, "ci_low": lo, "ci_high": hi})

        for rname, ref in refs.items():
            m = tree_compare.mantel(dist, ref, n_perm=args.n_perm, seed=args.seed)
            add("mantel", rname, "", m["r"], m["p"], *ci[rname])
            others = [o for o in refs if o != rname]
            pm = tree_compare.partial_mantel(dist, ref, [refs[o] for o in others],
                                             n_perm=args.n_perm, seed=args.seed)
            add("partial_mantel", rname, "+".join(others), pm["r"], pm["p"])
            add("cophenetic", rname, "", tree_compare.cophenetic_correlation(z, ref))
        m = tree_compare.mantel(dist, script, n_perm=args.n_perm, seed=args.seed)
        add("mantel", "script", "", m["r"], m["p"])
        rf = tree_compare.robinson_foulds(z, langs, distances.lineages(langs))
        add("robinson_foulds", "glottolog", "", rf["normalized"], "", "", "")

        sim = 1 - dist.to_numpy()
        off = sim[np.triu_indices(len(langs), k=1)]
        i, j = langs.index("hi"), langs.index("ur")
        others_hi = [sim[i, k] for k in range(len(langs)) if k not in (i, j)]
        summary.append({
            "model": name, "facts": len(facts),
            "mean_pairwise_jaccard": off.mean(),
            "random_set_jaccard": sharing.chance_jaccard(facts, langs, n_layers, N_NEURONS[tag], args.seed),
            "max_pair": "-".join(langs[k] for k in np.unravel_index(
                np.argmax(np.where(np.eye(len(langs), dtype=bool), -1, sim)), sim.shape)),
            "max_pair_jaccard": off.max(),
            "hi_ur_jaccard": sim[i, j], "hi_mean_other_jaccard": float(np.mean(others_hi)),
        })

    table = pd.DataFrame(rows)
    table.to_csv(out / "phylogeny_tests.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "sharing_summary.csv", index=False)
    (out / "phylogeny_trees.json").write_text(json.dumps({
        "trees": trees, "linkage": args.linkage, "n_perm": args.n_perm, "n_boot": args.n_boot,
        "seed": args.seed, "fact_set": sharing.FACT_SET}, indent=2))
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
        print(pd.DataFrame(summary).to_string(index=False))
    for name, t in trees.items():
        print(name, t)


if __name__ == "__main__":
    main()
