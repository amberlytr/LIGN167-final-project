# OWNER: 2 (Attribution + compute)
"""Stage 05: validate. Entry point; logic lives in src/lakn/."""	"""Stage 05: validate. Suppress / enhance the selected neurons (Figure 5 / 5.5).
# TODO	
    python scripts/05_validate.py --model mgpt --max-facts 50
    python scripts/05_validate.py --model mgpt --methods ours random      # subset of methods
Needs results/neurons/{model}.json from stage 04 (run it with --tiers for the "family" method) and
the attributions from stage 03. Writes results/tables/manipulation_{model}.csv; stage 08 plots it.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn import attribution, manipulate, matrice, models  # noqa: E402
from lakn.data.records import read_records  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mgpt")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=2)
    ap.add_argument("--methods", nargs="*", default=list(manipulate.METHODS), choices=manipulate.METHODS)
    ap.add_argument("--modes", nargs="*", default=list(manipulate.MODES), choices=manipulate.MODES)
    ap.add_argument("--max-facts", type=int, default=100)
    args = ap.parse_args()

    model_id = models.resolve(args.model)
    tag = models.model_tag(model_id)
    path = matrice.NEURON_DIR / f"{tag}.json"
    if not path.exists():
        sys.exit(f"missing {path}; run scripts/04_select.py first")
    result = json.loads(path.read_text())
    langs = result["languages"]

    import yaml
    with open(REPO / "configs" / "languages.yaml", encoding="utf-8") as f:
        ycfg = yaml.safe_load(f)
    family_of = {r["code"]: r["family"] for r in ycfg["stage1"] + ycfg["stage2"]}

    records = {l: read_records(l, args.stage) for l in langs}
    cfg = matrice.MatriceConfig(**{k: v for k, v in result["config"].items() if k != "extra"})
    saig = attribution.SAIG(args.model)
    df = manipulate.run_figure5(saig, records, result, cfg, family_of, langs, tuple(args.methods),
                                tuple(args.modes), args.max_facts)
    out = manipulate.save_figure5(df, tag)
    print(df.groupby(["method", "mode"])["change_rate"].mean())
    print("->", out)


if __name__ == "__main__":
    main()
