# OWNER: 4 (Analysis + paper lead)
"""Stage 06: phylogeny. Entry point; logic lives in src/lakn/analysis/.
    python scripts/06_phylogeny.py --model mgpt              # real profiles from stage 04
    python scripts/06_phylogeny.py --fake                    # synthetic tree-structured profiles
Builds the language distance matrices (data/distances/), clusters languages on their MaTrice
profiles, and compares the tree with Glottolog:
  results/tables/phylogeny_{model}.csv          cophenetic corr, Robinson-Foulds, Mantel, partial Mantel
  results/tables/phylogeny_{model}_distance.csv  model distance matrix
  results/tables/phylogeny_{model}.json          newick tree, settings
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.analysis import clustering, distances, tree_compare  # noqa: E402

MODELS = {"bert": "bert-base-multilingual-cased", "mgpt": "mGPT"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mgpt")
    ap.add_argument("--metric", default="correlation", choices=clustering.METRICS)
    ap.add_argument("--linkage", default="average", choices=clustering.LINKAGES)
    ap.add_argument("--n-perm", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "results" / "tables"))
    args = ap.parse_args()

    model = MODELS.get(args.model, args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.fake:
        from lakn.fake import make_fake_profiles

        langs = list(distances.LINEAGES)
        profiles = make_fake_profiles(langs, distances.lineages(langs), noise=0.3, seed=args.seed)
        model = "fake"
    else:
        profiles, langs = clustering.load_profiles(model)

    # reference distances (genealogical always; typological only if URIEL is available)
    refs = {"genealogical": distances.genealogical_distance(langs),
            "script": distances.script_distance(langs, "mGPT" if model != MODELS["bert"] else "bert-base-multilingual-cased"),
            "script_label": distances.script_label_distance(langs)}
    try:
        refs["typological"] = distances.typological_distance(langs)
    except ImportError as e:
        print(f"skipping typological distance: {e}")
    if not args.fake:
        for name, df in refs.items():
            if name in ("genealogical", "typological", "script"):
                distances.save(df, name)

    dist = clustering.profile_distance(profiles, langs, args.metric)
    z = clustering.cluster(dist, args.linkage)
    lin = distances.lineages(langs)

    rows = []
    for name, ref in refs.items():
        m = tree_compare.mantel(dist, ref, n_perm=args.n_perm, seed=args.seed)
        rows.append({"test": "mantel", "reference": name, "controls": "", "stat": m["r"], "p": m["p"]})
        rows.append({"test": "cophenetic", "reference": name, "controls": "",
                     "stat": tree_compare.cophenetic_correlation(z, ref), "p": ""})
        others = [n for n in refs if n != name and n != "script_label"] if name != "script_label" else []
        if others:
            pm = tree_compare.partial_mantel(dist, ref, [refs[o] for o in others],
                                             n_perm=args.n_perm, seed=args.seed)
            rows.append({"test": "partial_mantel", "reference": name, "controls": "+".join(others),
                         "stat": pm["r"], "p": pm["p"]})
    for rooted in (False, True):
        rf = tree_compare.robinson_foulds(z, langs, lin, rooted=rooted)
        rows.append({"test": "robinson_foulds_" + ("rooted" if rooted else "unrooted"),
                     "reference": "glottolog", "controls": "", "stat": rf["normalized"], "p": ""})

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"phylogeny_{model}.csv", index=False)
    dist.to_csv(out_dir / f"phylogeny_{model}_distance.csv")
    (out_dir / f"phylogeny_{model}.json").write_text(json.dumps({
        "model": model, "languages": langs, "metric": args.metric, "linkage": args.linkage,
        "newick": clustering.to_newick(z, langs), "n_perm": args.n_perm, "seed": args.seed}, indent=2))
    print(table.to_string(index=False))
    print(clustering.to_newick(z, langs))


if __name__ == "__main__":
    main()
