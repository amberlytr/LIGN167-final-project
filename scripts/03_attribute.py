# OWNER: 2 (Attribution + compute)
"""Stage 03: attribute. SAIG attribution of every (fact, language), saving raw scores.
    python scripts/03_attribute.py --model mgpt --stage 2 --limit 20        # pilot: test small first
    python scripts/03_attribute.py --model mgpt --stage 2                   # full run, resumable
Writes results/attributions/{model}/{lang}/{fact_id}.npy (+ .json with probabilities). Existing
files are skipped, so re-running after a crash resumes. Everything downstream (stage 04) reads
these files; IG is never rerun.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn import attribution, models  # noqa: E402
from lakn.data.records import languages, read_records  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mgpt")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=2)
    ap.add_argument("--langs", nargs="*")
    ap.add_argument("--limit", type=int, help="only the first N facts per language (pilot)")
    ap.add_argument("--only-correct", action="store_true",
                    help="skip facts whose first usable query the model gets wrong (Dai et al. / AMIG)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch-size", type=int)
    args = ap.parse_args()

    print("hardware:", models.device_info())
    langs = args.langs or languages(args.stage)
    # all languages share one fact set; keep the order so stage 04 sees the same facts everywhere
    records = {l: read_records(l, args.stage) for l in langs}
    saig = attribution.SAIG(args.model, steps=args.steps, batch_size=args.batch_size)
    stats = attribution.run_attribution(saig, records, only_correct=args.only_correct, limit=args.limit)
    print({l: s["done"] for l, s in stats.items()})


if __name__ == "__main__":
    main()
