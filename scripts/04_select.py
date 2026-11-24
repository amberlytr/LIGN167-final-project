# OWNER: 3 (Selection)
"""Stage 04: Run MaTRICE neuron selection (Eq. 6-13) on saved attribution arrays.

Usage:
    python scripts/04_select.py                                        # all models
    python scripts/04_select.py --model bert-base-multilingual-cased
    python scripts/04_select.py --ablation wo_uaq                      # Table II ablation
    python scripts/04_select.py --ablation wo_ual                      # Table II ablation
    python scripts/04_select.py --family                               # our family-level extension
"""
import argparse
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import yaml
from lakn.attribution import ATTR_DIR, model_tag as make_tag
from lakn.matrice import (MatriceConfig, run_matrice, load_fact_attributions,
                          matrice_one_fact, matrice_without_uaq, matrice_without_ual,
                          matrice_family_ual, RESULTS_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("select")


def load_config():
    cfg_path = REPO / "configs" / "matrice.yaml"
    if cfg_path.exists():
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return {}


def load_languages():
    cfg_path = REPO / "configs" / "languages.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return raw.get("stage1", [])


def discover_fact_ids(tag: str, langs: list[str]) -> list[str]:
    """Find fact_ids that have attributions for ALL languages."""
    sets = []
    for lang in langs:
        lang_dir = ATTR_DIR / tag / lang
        if not lang_dir.exists():
            return []
        ids = {p.stem for p in lang_dir.glob("*.npy")}
        sets.append(ids)
    if not sets:
        return []
    common = set.intersection(*sets)
    return sorted(common)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--ablation", choices=["wo_uaq", "wo_ual"], default=None)
    ap.add_argument("--family", action="store_true", help="Run family-level extension")
    args = ap.parse_args()

    cfg = load_config()
    matrice_cfg = MatriceConfig.from_yaml()
    lang_cfgs = load_languages()
    langs = [c["code"] for c in lang_cfgs]
    lang_to_family = {c["code"]: c.get("paper_family", c.get("family", "unknown"))
                      for c in lang_cfgs}

    models = [args.model] if args.model else cfg.get("models", ["bert-base-multilingual-cased"])

    for model_name in models:
        tag = make_tag(model_name)
        fact_ids = discover_fact_ids(tag, langs)
        log.info("%s: %d facts with attributions in all %d languages", tag, len(fact_ids), len(langs))

        if not fact_ids:
            log.warning("No facts found for %s — run 03_attribute.py first", tag)
            continue

        if args.ablation:
            log.info("Running ablation: %s", args.ablation)
            out_dir = RESULTS_DIR / "neurons" / tag
            out_dir.mkdir(parents=True, exist_ok=True)

            results = []
            for fid in fact_ids:
                attrs = load_fact_attributions(tag, fid, langs)
                if attrs is None:
                    continue
                if args.ablation == "wo_uaq":
                    sel, _ = matrice_without_uaq(attrs, matrice_cfg, fact_id=fid)
                else:
                    sel, _ = matrice_without_ual(attrs, matrice_cfg, fact_id=fid)
                results.append({
                    "fact_id": fid, "neurons": sel.neurons, "scores": sel.scores,
                    "n_selected": len(sel.neurons), "skipped": sel.skipped,
                })

            out_path = out_dir / f"selections_{args.ablation}.json"
            out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            log.info("Saved %d results to %s", len(results), out_path)

        elif args.family:
            log.info("Running family-level extension")
            out_dir = RESULTS_DIR / "neurons" / tag
            out_dir.mkdir(parents=True, exist_ok=True)

            results = []
            for fid in fact_ids:
                attrs = load_fact_attributions(tag, fid, langs)
                if attrs is None:
                    continue
                sel, S, fam_S = matrice_family_ual(attrs, lang_to_family, matrice_cfg, fact_id=fid)
                results.append({
                    "fact_id": fid, "neurons": sel.neurons, "scores": sel.scores,
                    "n_selected": len(sel.neurons), "skipped": sel.skipped,
                })

            out_path = out_dir / "selections_family.json"
            out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            log.info("Saved %d results to %s", len(results), out_path)

        else:
            # Standard MaTRICE.
            stats = run_matrice(tag, fact_ids, langs, cfg=matrice_cfg,
                                lang_to_family=lang_to_family)
            log.info("MaTRICE results: %s", stats)


if __name__ == "__main__":
    main()
