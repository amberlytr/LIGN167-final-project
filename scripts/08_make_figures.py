"""Stage 08: figures for the paper, from saved results only (run 06_phylogeny.py first).

    python scripts/08_make_figures.py

Writes PNG (300 dpi) and PDF to results/figures/:
  fig1_trees            Glottolog reference tree vs trees from mBERT / mGPT neuron sharing
  fig2_sharing_heatmaps neuron-sharing similarity per model next to genealogy and token overlap
  fig3_mantel           Mantel r (95% bootstrap CI) and partial Mantel r per reference
  fig4_layers           where language-agnostic neurons (L13 LAKNs) sit, by relative depth
  fig5_per_language     each language's mean overlap with the other 12, per model
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy.cluster.hierarchy import dendrogram  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.analysis import clustering, distances, sharing  # noqa: E402

FIG = REPO / "results" / "figures"
TABLES = REPO / "results" / "tables"

# categorical slots in fixed order (validated: dataviz reference palette, light mode)
FAMILY_COLORS = {"Indo-European": "#257de0", "Uralic": "#f47230", "Sino-Tibetan": "#00b894",
                 "Japonic": "#f2a600", "Koreanic": "#ee7fac"}
MODEL_COLORS = {"mBERT": "#257de0", "mGPT": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
REF_LABELS = {"genealogical": "Genealogy\n(Glottolog)", "typological": "Typology\n(URIEL syntax)",
              "token_overlap": "Token overlap\n(shared subwords)"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def lang_table():
    return distances.load_language_table()


def family_order(langs, table):
    fams = list(FAMILY_COLORS)
    return sorted(langs, key=lambda l: (fams.index(table.loc[l, "family"]), table.loc[l, "genus"], l))


def similarity(dist: pd.DataFrame) -> pd.DataFrame:
    s = 1 - dist
    return s


# ------------------------------------------------------------------ figure 1
def fig_trees(models, table):
    langs = family_order(list(models.values())[0].index, table)
    panels = {"Glottolog (reference)": distances.genealogical_distance(langs)}
    panels.update({f"{m}: neuron sharing": d.loc[langs, langs] for m, d in models.items()})
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.6))
    for ax, (title, d) in zip(axes, panels.items()):
        z = clustering.cluster(d)
        dn = dendrogram(z, labels=langs, ax=ax, orientation="left", color_threshold=0,
                        above_threshold_color=TEXT2, leaf_font_size=8)
        for line in ax.collections:
            line.set_linewidth(1.2)
        # identity by a family swatch + script code next to each leaf (text stays in text ink)
        ylabels = []
        for k, lab in enumerate(dn["ivl"]):
            y = 5 + 10 * k
            ax.add_patch(Rectangle((1.01, y - 3.2), 0.025, 6.4, transform=ax.get_yaxis_transform(),
                                   color=FAMILY_COLORS[table.loc[lab, "family"]], clip_on=False, lw=0))
            ylabels.append(f"{lab}  {table.loc[lab, 'script']}")
        ax.set_yticklabels(ylabels, fontsize=8, color=TEXT)
        ax.tick_params(axis="y", length=0, pad=16)
        if "Glottolog" not in title:   # zoom to where the merges happen (all overlaps are small)
            h = z[:, 2]
            ax.set_xlim(h.max() + 0.01, max(0.0, h.min() - 0.05))
        ax.set_title(title)
        ax.set_xlabel("distance (UPGMA)" if "Glottolog" in title else "1 − mean Jaccard overlap")
        ax.spines["left"].set_visible(False)
    handles = [Patch(color=c, label=f) for f, c in FAMILY_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.tight_layout()
    save(fig, "fig1_trees")


# ------------------------------------------------------------------ figure 2
def fig_heatmaps(models, table):
    langs = family_order(list(models.values())[0].index, table)
    tok = pd.read_csv(REPO / "data" / "distances" / "token_overlap_mbert_amig.csv", index_col=0)
    panels = {f"{m} neuron sharing\n(mean Jaccard)": similarity(d.loc[langs, langs]) for m, d in models.items()}
    panels["Genealogy\n(shared Glottolog nodes)"] = similarity(distances.genealogical_distance(langs))
    panels["Token overlap, mBERT\n(Jaccard of query tokens)"] = similarity(tok.loc[langs, langs])
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.3))
    for ax, (title, s) in zip(axes, panels.items()):
        a = s.to_numpy().astype(float).copy()
        np.fill_diagonal(a, np.nan)
        vmax = np.nanmax(a)
        im = ax.imshow(a, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(langs)), langs, rotation=90, fontsize=7)
        ax.set_yticks(range(len(langs)), langs, fontsize=7)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        # family blocks
        fams = [table.loc[l, "family"] for l in langs]
        edges = [k for k in range(1, len(langs)) if fams[k] != fams[k - 1]]
        for e in edges:
            ax.axhline(e - 0.5, color="white", lw=2)
            ax.axvline(e - 0.5, color="white", lw=2)
        ax.set_title(title, fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7, length=0)
    fig.tight_layout()
    save(fig, "fig2_sharing_heatmaps")


# ------------------------------------------------------------------ figure 3
def fig_mantel(tests):
    refs = [r for r in REF_LABELS if r in set(tests["reference"])]
    models = list(dict.fromkeys(tests["model"]))
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    offs = np.linspace(-0.15, 0.15, len(models))
    for off, m in zip(offs, models):
        t = tests[tests["model"] == m]
        for k, r in enumerate(refs):
            mm = t[(t["test"] == "mantel") & (t["reference"] == r)].iloc[0]
            pm = t[(t["test"] == "partial_mantel") & (t["reference"] == r)].iloc[0]
            y = k + off
            ax.plot([mm.ci_low, mm.ci_high], [y, y], color=MODEL_COLORS[m], lw=2, solid_capstyle="round")
            ax.plot(mm.stat, y, "o", ms=8, color=MODEL_COLORS[m], mec="white", mew=2,
                    label=f"{m}: Mantel r (95% CI)" if k == 0 else None)
            ax.plot(pm.stat, y, "D", ms=7, mfc="white", mec=MODEL_COLORS[m], mew=1.6,
                    label=f"{m}: partial r (other two controlled)" if k == 0 else None)
            star = "*" if float(mm.p) < 0.05 else ""
            pv = float(mm.p)
            ptxt = "p<.001" if pv < 0.001 else f"p={pv:.3f}"
            ax.text(max(mm.ci_high, pm.stat) + 0.03, y, ptxt + star, va="center",
                    fontsize=7, color=TEXT2)
    ax.axvline(0, color=TEXT2, lw=0.6)
    ax.set_yticks(range(len(refs)), [REF_LABELS[r] for r in refs])
    ax.invert_yaxis()
    ax.set_xlim(-0.2, 0.9)
    ax.set_xlabel("Spearman correlation with neuron-sharing distance")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=7, handletextpad=0.4)
    fig.tight_layout()
    save(fig, "fig3_mantel")


# ------------------------------------------------------------------ figure 4
def fig_layers():
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    for tag, (name, n_layers) in sharing.MODELS.items():
        h = sharing.layer_hist(tag, "L13")
        share = h / h.sum()
        depth = (np.arange(n_layers) + 0.5) / n_layers
        ax.plot(depth, share * n_layers / 12, "-o", color=MODEL_COLORS[name], lw=2, ms=4, mec="white", mew=1)
        ax.text(depth[-1] + 0.02, share[-1] * n_layers / 12, name, color=TEXT, fontsize=8, va="center")
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 1 / 3, 2 / 3, 1], ["input", "1/3", "2/3", "output"])
    ax.set_xlabel("relative layer depth")
    ax.set_ylabel("share of LAKNs\n(per 1/12 of depth)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig4_layers")


# ------------------------------------------------------------------ figure 5
def fig_per_language(models, table):
    langs = family_order(list(models.values())[0].index, table)
    fig, ax = plt.subplots(figsize=(7.6, 2.8))
    w = 0.38
    for k, (m, d) in enumerate(models.items()):
        s = similarity(d.loc[langs, langs]).to_numpy()
        np.fill_diagonal(s, np.nan)
        vals = np.nanmean(s, axis=1)
        x = np.arange(len(langs)) + (k - 0.5) * (w + 0.02)
        ax.bar(x, vals, width=w, color=MODEL_COLORS[m], label=m, linewidth=0)
    ax.set_xticks(range(len(langs)), [f"{l}\n{table.loc[l, 'script']}" for l in langs], fontsize=7)
    fams = [table.loc[l, "family"] for l in langs]
    ymax = ax.get_ylim()[1]
    k0 = 0
    for k in range(1, len(langs) + 1):
        if k == len(langs) or fams[k] != fams[k - 1]:
            if k < len(langs):
                ax.axvline(k - 0.5, color=TEXT2, lw=0.6, ls=":")
            ax.text((k0 + k - 1) / 2, ymax * 1.02, fams[k0].replace("-", "-\n") if k - k0 < 3 else fams[k0],
                    ha="center", va="bottom", fontsize=6.5, color=TEXT2)
            k0 = k
    ax.set_ylabel("mean Jaccard overlap\nwith the other 12 languages")
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.98))
    fig.tight_layout()
    save(fig, "fig5_per_language")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tests_path = TABLES / "phylogeny_tests.csv"
    if not tests_path.exists():
        sys.exit("missing results/tables/phylogeny_tests.csv; run scripts/06_phylogeny.py first")
    table = lang_table()
    models = {name: pd.read_csv(TABLES / f"sharing_{tag}.csv", index_col=0)
              for tag, (name, _) in sharing.MODELS.items() if (TABLES / f"sharing_{tag}.csv").exists()}
    fig_trees(models, table)
    fig_heatmaps(models, table)
    fig_mantel(pd.read_csv(tests_path))
    fig_layers()
    fig_per_language(models, table)
    print("wrote figures ->", FIG)


if __name__ == "__main__":
    main()
