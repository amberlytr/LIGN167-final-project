"""Stage 09: turn knowledge neurons off or up in mBERT (forward passes only, no gradients).

    python scripts/09_manipulate.py                     # 200 facts, ~10-30 min on a laptop CPU
    python scripts/09_manipulate.py --n-facts 50        # quick check first
    python scripts/09_manipulate.py --n-facts 800       # everything (GPU / Colab recommended)

Downloads bert-base-multilingual-cased on first run. Uses a GPU if one is available.
Neuron sets come from results/neurons/ (main run mbert_amig, 800 facts):
  ours      the fact's 13-language LAKNs (mbert_amig_L13_800.json)
  en_only   the fact's English-only set (mbert_amig_perlang_800.json), the monolingual AMIG-style
            baseline (about 3x larger than `ours`)
  en_only_topk  the top-k of the English-only set, k = size of `ours` (size-matched)
  random    same count and same layers as `ours`, random indices

Experiments (each fact uses its first query that can be formatted; query 0 is mLAMA's):
  fig5   every language x {ours, en_only, en_only_topk, random} x {suppress, enhance}: change in
         the gold answer's probability, reported as log10(P_after / P_before). (The relative rate
         (P_after - P_before) / P_before is kept in the rows, but its mean explodes when P_before
         is tiny, as it is for hi, ja, ko, ur, zh in mBERT.)
  fig6   fi, hu, ja, ko facts the model gets WRONG: enhance {ours, random}; share now correct
  cross  suppress the SOURCE language's own neuron set and measure the change on the TARGET
         language and on English (control) for the same fact: hi->ur, ur->hi, zh->ja, ja->zh,
         each also with a random layer-matched set of the same size

Writes to results/tables/:
  manipulation_rows.csv      one row per fact x language x condition (everything below is computed from it)
  manipulation_fig5.csv      per language / method / mode: mean log10 ratio (95% CI), median, share of
                             facts moving in the expected direction, accuracy before
  manipulation_fig5_vs_random.csv  each method minus random, paired by fact (per language and pooled)
  manipulation_fig6.csv      share of wrong facts fixed per language / method
  manipulation_cross.csv     target vs control log10 change per pair, with a paired bootstrap 95% CI

Re-summarize saved rows without the model:  python scripts/09_manipulate.py --from-rows results/tables/manipulation_rows.csv
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn import manipulate as M  # noqa: E402
from lakn.data.records import languages, read_records  # noqa: E402
from lakn.models import MBERT_NAME, load  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("manipulate")

NEURONS = REPO / "results" / "neurons"
TABLES = REPO / "results" / "tables"
FIG6_LANGS = ["fi", "hu", "ja", "ko"]
CROSS = [("hi", "ur"), ("ur", "hi"), ("zh", "ja"), ("ja", "zh")]
CONTROL = "en"


def neuron_sets(n_facts: int, seed: int):
    l13 = json.loads((NEURONS / "mbert_amig_L13_800.json").read_text())
    perlang = json.loads((NEURONS / "mbert_amig_perlang_800.json").read_text())
    ours = {f["fact_id"]: [tuple(n) for n in f["neurons"]] for f in l13["facts"] if f["neurons"]}
    # per-language sets are stored in descending score order, so [:k] is the top-k
    own = {f["fact_id"]: {l: [tuple(n) for n in v.get("neurons") or []] for l, v in f["langs"].items()}
           for f in perlang["facts"]}
    ids = sorted(ours)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(ids), size=min(n_facts, len(ids)), replace=False))
    return [ids[i] for i in pick], ours, own


def paired_ci(x: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return tuple(float(v) for v in np.percentile(m, [2.5, 97.5]))


def run(model, tokenizer, spec, fact_ids, ours, own, langs, seed):
    encode = M.make_encoder(model, tokenizer, spec)
    records = {l: {r["fact_id"]: r for r in read_records(l, 2)} for l in langs}
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for k, fid in enumerate(fact_ids):
        enc, base = {}, {}
        for l in langs:
            _, e = M.first_usable(encode, records[l][fid])
            if e is not None:
                enc[l] = e
                base[l] = M.answer_prob(model, spec, e)

        def add(exp, lang, method, mode, neurons, source=""):
            if lang not in enc or not neurons:
                return
            p0, c0 = base[lang]
            p1, c1 = M.answer_prob(model, spec, enc[lang], neurons, M.FACTORS[mode])
            rows.append({"experiment": exp, "fact_id": fid, "lang": lang, "source": source,
                         "method": method, "mode": mode, "n_neurons": len(neurons),
                         "p_before": p0, "p_after": p1, "rate": M.change_rate(p0, p1),
                         "correct_before": c0, "correct_after": c1})

        en_set = own[fid].get("en", [])
        sets = {"ours": ours[fid], "en_only": en_set, "en_only_topk": en_set[:len(ours[fid])],
                "random": M.random_layer_matched(ours[fid], spec.n_neurons, rng)}
        for l in langs:                                           # Fig 5
            for method, ns in sets.items():
                for mode in M.FACTORS:
                    add("fig5", l, method, mode, ns)
        for l in FIG6_LANGS:                                      # Fig 6
            if l in base and not base[l][1]:
                add("fig6", l, "ours", "enhance", sets["ours"])
                add("fig6", l, "random", "enhance", sets["random"])
        for src, tgt in CROSS:                                    # causal cross-language
            src_set = own[fid].get(src, [])
            if not src_set:
                continue
            rnd = M.random_layer_matched(src_set, spec.n_neurons, rng)
            for lang in (tgt, CONTROL):
                add("cross", lang, "source_own", "suppress", src_set, source=src)
                add("cross", lang, "random", "suppress", rnd, source=src)
        if (k + 1) % 10 == 0 or k + 1 == len(fact_ids):
            el = time.time() - t0
            log.info("%d/%d facts, %.0f s elapsed, ~%.0f s left", k + 1, len(fact_ids), el,
                     el / (k + 1) * (len(fact_ids) - k - 1))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, seed: int):
    """Summaries on log10(P_after / P_before), which stays well behaved when P_before is tiny."""
    df = df.copy()
    df["log10_ratio"] = np.log10(df["p_after"] / df["p_before"])

    def agg(g):
        x = g["log10_ratio"].to_numpy()
        lo, hi = paired_ci(x, seed=seed)
        expected = -1 if g.name[2] == "suppress" else 1
        return pd.Series({"n_facts": g["fact_id"].nunique(), "mean_n_neurons": g["n_neurons"].mean(),
                          "mean_log10_ratio": x.mean(), "ci_low": lo, "ci_high": hi,
                          "median_log10_ratio": np.median(x),
                          "share_expected_direction": float(np.mean(np.sign(x) == expected)),
                          "accuracy_before": g["correct_before"].mean(),
                          "median_rate": g["rate"].median()})

    f = df[df.experiment == "fig5"]
    f5 = f.groupby(["lang", "method", "mode"]).apply(agg, include_groups=False).reset_index()
    # paired: each method minus random, same fact and language
    piv = f.pivot_table(index=["fact_id", "lang", "mode"], columns="method", values="log10_ratio").reset_index()
    paired = []
    for mode in ("suppress", "enhance"):
        s = piv[piv["mode"] == mode]
        for method in [m for m in ("ours", "en_only", "en_only_topk") if m in s]:
            for lang, g in list(s.groupby("lang")) + [("all", s)]:
                dd = (g[method] - g["random"]).to_numpy()
                lo, hi = paired_ci(dd, seed=seed)
                paired.append({"mode": mode, "method": method, "lang": lang, "n": int(np.sum(~np.isnan(dd))),
                               "mean_diff_vs_random": float(np.nanmean(dd)), "ci_low": lo, "ci_high": hi})
    f5_paired = pd.DataFrame(paired)

    f6 = df[df.experiment == "fig6"].groupby(["lang", "method"]).agg(
        n_wrong=("fact_id", "nunique"), share_fixed=("correct_after", "mean"),
        median_log10_ratio=("log10_ratio", "median")).reset_index()

    cr = []
    c = df[df.experiment == "cross"]
    for src, tgt in CROSS:
        for method in ("source_own", "random"):
            s = c[(c.source == src) & (c.method == method)]
            t_ = s[s.lang == tgt].set_index("fact_id")["log10_ratio"]
            e = s[s.lang == CONTROL].set_index("fact_id")["log10_ratio"]
            both = t_.index.intersection(e.index)
            diff = (t_[both] - e[both]).to_numpy()
            lo, hi = paired_ci(diff, seed=seed)
            cr.append({"source": src, "target": tgt, "control": CONTROL, "method": method,
                       "n_facts": len(both), "mean_log10_target": float(t_[both].mean()),
                       "mean_log10_control": float(e[both].mean()),
                       "mean_diff_target_minus_control": float(np.mean(diff)) if len(diff) else float("nan"),
                       "ci_low": lo, "ci_high": hi,
                       "median_p_before_target": float(s[s.lang == tgt]["p_before"].median())})
    return f5, f5_paired, f6, pd.DataFrame(cr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-facts", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--out-suffix", default="", help="appended to output file names")
    ap.add_argument("--from-rows", help="re-summarize an existing manipulation_rows CSV (no model needed)")
    args = ap.parse_args()

    TABLES.mkdir(parents=True, exist_ok=True)
    s = args.out_suffix
    if args.from_rows:
        df = pd.read_csv(args.from_rows)
    else:
        torch.manual_seed(args.seed)
        model, tokenizer, spec = load(MBERT_NAME, device=args.device)
        log.info("model on %s", next(model.parameters()).device)
        fact_ids, ours, own = neuron_sets(args.n_facts, args.seed)
        df = run(model, tokenizer, spec, fact_ids, ours, own, languages(2), args.seed)
    df.to_csv(TABLES / f"manipulation_rows{s}.csv", index=False)
    f5, f5_paired, f6, cr = summarize(df, args.seed)
    f5.to_csv(TABLES / f"manipulation_fig5{s}.csv", index=False)
    f5_paired.to_csv(TABLES / f"manipulation_fig5_vs_random{s}.csv", index=False)
    f6.to_csv(TABLES / f"manipulation_fig6{s}.csv", index=False)
    cr.to_csv(TABLES / f"manipulation_cross{s}.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(f5.pivot_table(index="lang", columns=["mode", "method"], values="mean_log10_ratio").to_string())
        print(f5_paired[f5_paired.lang == "all"].to_string(index=False))
        print(f6.to_string(index=False))
        print(cr.to_string(index=False))


if __name__ == "__main__":
    main()
