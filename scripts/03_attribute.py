# OWNER: 2 (Attribution + compute)
"""Stage 03: Run IG attribution on all (fact, language) pairs.

Usage:
    python scripts/03_attribute.py                                      # all models, all languages
    python scripts/03_attribute.py --model bert-base-multilingual-cased # one model
    python scripts/03_attribute.py --model bert-base-multilingual-cased --lang en --limit 10
    python scripts/03_attribute.py --resume                             # skip existing files
"""
import argparse
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import yaml
from lakn.attribution import SAIG, run_attribution
from lakn.data.fill_queries import read_records

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("attribute")


def load_config():
    cfg_path = REPO / "configs" / "matrice.yaml"
    if cfg_path.exists():
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return {}


def load_languages():
    cfg_path = REPO / "configs" / "languages.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return raw.get("stage1", [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--lang", default=None)
    ap.add_argument("--limit", type=int, default=None, help="Max facts per language")
    ap.add_argument("--resume", action="store_true", default=True,
                    help="Skip (fact, lang) pairs that already have attribution files")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config()
    matrice_cfg = cfg.get("matrice", {})
    models = [args.model] if args.model else cfg.get("models", ["bert-base-multilingual-cased"])
    lang_cfgs = load_languages()
    langs = [args.lang] if args.lang else [c["code"] for c in lang_cfgs]

    for model_name in models:
        log.info("Loading %s ...", model_name)
        saig = SAIG(model_name, device=args.device,
                     steps=matrice_cfg.get("ig_steps", 20),
                     batch_size=matrice_cfg.get("ig_batch_size", 10))

        for lang in langs:
            log.info("Attributing %s / %s ...", model_name, lang)
            records = read_records(lang)
            if args.limit:
                records = records[:args.limit]
            log.info("  %d records to process", len(records))

            stats = run_attribution(saig, records, skip_existing=args.resume)
            log.info("  Done: %s", stats)


if __name__ == "__main__":
    main()
