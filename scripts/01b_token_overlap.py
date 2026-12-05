"""Stage 01b: tokenizer-only statistics for the stage-2 dataset (no GPU, no model weights).

    python scripts/01b_token_overlap.py                 # both tokenizers
    python scripts/01b_token_overlap.py --model mgpt   # one of: bert, mgpt
Writes results/tables/token_stats_{model}.csv and results/tables/token_overlap_{model}.csv.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.data import token_overlap as to  # noqa: E402

CHOICES = {"bert": "bert-base-multilingual-cased", "mgpt": "ai-forever/mGPT"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=[*CHOICES, "both"], default="both")
    args = ap.parse_args()
    names = list(CHOICES.values()) if args.model == "both" else [CHOICES[args.model]]
    for model_id in names:
        for path in to.write(model_id):
            print(f"{model_id} -> {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
