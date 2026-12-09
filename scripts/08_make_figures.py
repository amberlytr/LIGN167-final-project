# OWNER: 4 (Analysis + paper lead)
"""Stage 08: make_figures. Every figure from saved results; nothing is recomputed from the model.
    python scripts/08_make_figures.py --model mgpt
    python scripts/08_make_figures.py --fake        # demo figures from synthetic data
Figures (results/figures/):
  dendrogram_{model}.png       language tree from MaTrice profiles
  distance_heatmaps_{model}.png  model distance vs genealogical / typological / script
  layer_distribution_{model}.png Figure 4 / 4.5 (needs results/neurons/{model}.json made with --tiers)
  manipulation_{model}.png     Figure 5 / 5.5 (needs results/tables/manipulation_{model}.csv)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.analysis import clustering, distances  # noqa: E402

MODELS = {"bert": "bert-base-multilingual-cased", "mgpt": "mGPT"}
FIG = REPO / "results" / "figures"
TABLES = REPO / "results" / "tables"
FAMILY_COLORS = {"Indo-European": "#4c78a8", "Uralic": "#f58518", "Sino-Tibetan": "#54a24b",
                 "Japonic": "#b279a2", "Koreanic": "#e45756"}


def fig_dendrogram(dist, langs, family_of, path):
    z = clustering.cluster(dist)
    fig, ax = plt.subplots(figsize=(7, 4))
    dendrogram(z, labels=langs, ax=ax, color_threshold=0, above_threshold_color="0.4")
    for tick in ax.get_xticklabels():
        tick.set_color(FAMILY_COLORS.get(family_of.get(tick.get_text()), "black"))
        tick.set_fontweight("bold")
    ax.set_ylabel("distance between language profiles")
    handles = [plt.Line2D([], [], color=c, lw=6, label=f) for f, c in FAMILY_COLORS.items()
               if f in set(family_of.values())]
    ax.legend(handles=handles, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_heatmaps(dist, refs, path):
    mats = {"model": dist, **refs}
    order = clustering.leaf_order(clustering.cluster(dist))
    names = [dist.index[i] for i in order]
    fig, axes = plt.subplots(1, len(mats), figsize=(3.2 * len(mats), 3.4))
    for ax, (title, m) in zip(np.atleast_1d(axes), mats.items()):
        im = ax.imshow(m.loc[names, names].to_numpy(), cmap="viridis")
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
        ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_layers(result, path):
    dist = clustering.layer_distribution(result)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for tier, arr in dist.items():
        ax.plot(range(len(arr)), arr, marker="o", label=tier.replace("_", " "))
    ax.set_xlabel("layer")
    ax.set_ylabel("share of selected neurons")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_manipulation(table, path):
    """table columns: lang, method (ours/amig/random), mode (suppress/enhance), change_rate."""
    modes = sorted(table["mode"].unique())
    fig, axes = plt.subplots(1, len(modes), figsize=(4.5 * len(modes), 3.4), squeeze=False)
    for ax, mode in zip(axes[0], modes):
        piv = table[table["mode"] == mode].pivot(index="lang", columns="method", values="change_rate")
        piv.plot.bar(ax=ax, width=0.8)
        ax.set_title(mode)
        ax.set_ylabel("probability change rate")
        ax.axhline(0, color="0.3", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mgpt")
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    model = "fake" if args.fake else MODELS.get(args.model, args.model)
    FIG.mkdir(parents=True, exist_ok=True)

    table = distances.load_language_table()
    if args.fake:
        from lakn.fake import make_fake_profiles

        langs = list(distances.LINEAGES)
        profiles = make_fake_profiles(langs, distances.lineages(langs), noise=0.3)
    else:
        profiles, langs = clustering.load_profiles(model)
    family_of = table.loc[langs, "family"].to_dict()
    dist = clustering.profile_distance(profiles, langs)

    fig_dendrogram(dist, langs, family_of, FIG / f"dendrogram_{model}.png")
    refs = {"genealogical": distances.genealogical_distance(langs),
            "script": distances.script_distance(langs, "mGPT")}
    try:
        refs["typological"] = distances.typological_distance(langs)
    except ImportError:
        pass
    fig_heatmaps(dist, refs, FIG / f"distance_heatmaps_{model}.png")
    made = ["dendrogram", "distance_heatmaps"]

    nj = REPO / "results" / "neurons" / f"{model}.json"
    if nj.exists():
        result = json.loads(nj.read_text())
        if any("tiers" in e for e in result["facts"].values()):
            fig_layers(result, FIG / f"layer_distribution_{model}.png")
            made.append("layer_distribution")
    mp = TABLES / f"manipulation_{model}.csv"
    if mp.exists():
        fig_manipulation(pd.read_csv(mp), FIG / f"manipulation_{model}.png")
        made.append("manipulation")
    print("wrote:", ", ".join(made), "->", FIG)


if __name__ == "__main__":
    main()
