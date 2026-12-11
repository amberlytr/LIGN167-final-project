"""Stage 04: MATRICE neuron selection (Cao et al. 2024, Eq. 5-13) on offloaded attribution arrays.

Usage:
    python scripts/04_select.py --tag mbert --langs L7 --mode lakn      # -> mbert_exact_L7.json
    python scripts/04_select.py --tag mbert --langs L13 --mode lakn
    python scripts/04_select.py --tag mbert --langs L13 --mode perlang
    python scripts/04_select.py --tag mbert --langs L7 --mode lakn --tau 0.2
    python scripts/04_select.py --tag mgpt_amig_geo --langs L13 --mode lakn --facts results/selection/facts_800.json
"""
import argparse
import dataclasses
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.matrice import RESULTS_DIR, TAG_PARTS, MatriceConfig, run_lakn, run_perlang

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("select")

LANG_SETS = {
    "L7": ["en", "fr", "zh", "fi", "hu", "ja", "ko"],
    "L13": ["en", "fr", "zh", "fi", "hu", "ja", "ko", "de", "es", "hi", "ru", "et", "ur"],
}
TAG_LABELS = {"mbert": "mbert_exact", "mbert_amig": "mbert_amig", "mgpt_amig_geo": "mgpt_amig_geo"}
OUT_DIR = RESULTS_DIR / "neurons"


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def index_coverage(tag: str, fact_ids: list[str], langs: list[str]) -> dict:
    """Arrays the index lists as absent (null path) for this tag, fact set and language set."""
    index = json.loads((REPO / "results" / "attributions" / "index_all.json").read_text())
    wanted, null_by_lang = set(fact_ids), {}
    for e in index["entries"]:
        if e["tag"] in TAG_PARTS.get(tag, (tag,)) and e["lang"] in langs and e["fact_id"] in wanted and e["path"] is None:
            null_by_lang[e["lang"]] = null_by_lang.get(e["lang"], 0) + 1
    return null_by_lang


def update_manifest(out_name: str, entry: dict) -> None:
    path = OUT_DIR / "README.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"outputs": {}}
    manifest["outputs"][out_name] = entry
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(TAG_LABELS))
    ap.add_argument("--langs", required=True, choices=sorted(LANG_SETS))
    ap.add_argument("--mode", required=True, choices=["lakn", "perlang"])
    ap.add_argument("--facts", default="results/selection/facts_400.json")
    ap.add_argument("--tau", type=float, default=None, help="override for the pre-registered sensitivity run")
    args = ap.parse_args()

    cfg = MatriceConfig.from_yaml()
    if args.tau is not None:
        cfg = dataclasses.replace(cfg, tau=args.tau)
    langs = LANG_SETS[args.langs]
    facts_path = REPO / args.facts
    fact_ids = json.loads(facts_path.read_text())["fact_ids"]

    suffix = args.langs if args.mode == "lakn" else "perlang"
    out_name = f"{TAG_LABELS[args.tag]}_{suffix}"
    if facts_path.stem != "facts_400":
        out_name += f"_{facts_path.stem.removeprefix('facts_')}"
    if args.tau is not None:
        out_name += f"_tau{args.tau:g}"
    out_name += ".json"

    null_by_lang = index_coverage(args.tag, fact_ids, langs)
    log.info("%s: %d facts, langs=%s, index null paths=%s", out_name, len(fact_ids), langs, null_by_lang)

    t0 = time.time()
    if args.mode == "lakn":
        result = run_lakn(args.tag, fact_ids, langs, cfg)
    else:
        result = run_perlang(args.tag, fact_ids, langs, cfg)
    elapsed = time.time() - t0

    meta = {
        "tag": args.tag, "mode": args.mode, "langs": langs, "fact_set": args.facts,
        "n_fact_ids": len(fact_ids), "config": dataclasses.asdict(cfg), "eq5": "plain signed sum (D4)",
        "git_sha": git_sha(), "timestamp": datetime.now().isoformat(timespec="seconds"),
        "index_null_paths": null_by_lang, "elapsed_s": round(elapsed, 1),
    }
    result = {"meta": meta} | result
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / out_name).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    update_manifest(out_name, meta | {"summary": result["summary"]})
    log.info("wrote %s in %.0fs: %s", out_name, elapsed, json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
