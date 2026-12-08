# OWNER: 3 (Selection)
"""Stage 04: select. Entry point; logic lives in src/lakn/matrice.py.
    python scripts/04_select.py --model mgpt --stage 2
    python scripts/04_select.py --model mgpt --ablations --tiers      # Table II and tiers
    python scripts/04_select.py --fake                                # synthetic data, no GPU
Reads results/attributions/{model}/{lang}/{fact_id}.npy, writes results/neurons/{model}.json and
results/neurons/{model}_profiles.npz (per-language profiles for stage 06).
"""
import argparse
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn import matrice  # noqa: E402
from lakn.data.build_templates import language_codes  # noqa: E402

MODELS = {"bert": "bert-base-multilingual-cased", "mgpt": "mGPT"}


def family_map(stage: int) -> dict[str, str]:
    import yaml

    with open(REPO / "configs" / "languages.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rows = cfg["stage1"] + (cfg["stage2"] if stage == 2 else [])
    return {r["code"]: r["family"] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mgpt", help="bert, mgpt, or a directory name under results/attributions")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=2)
    ap.add_argument("--langs", nargs="*", help="subset of languages (default: all for the stage)")
    ap.add_argument("--ablations", action="store_true", help="also compute w/o UaQ and w/o UaL (Table II)")
    ap.add_argument("--tiers", action="store_true", help="family-level tiers and leave-out overlap")
    ap.add_argument("--config", default=str(matrice.CONFIG_PATH))
    ap.add_argument("--fake", action="store_true", help="use synthetic attributions in a temp dir")
    args = ap.parse_args()

    cfg = matrice.load_config(args.config)
    fam = family_map(args.stage)
    langs = args.langs or list(fam)
    model = MODELS.get(args.model, args.model)

    kwargs = {}
    if args.fake:
        from lakn.fake import write_fake_attributions

        tmp = Path(tempfile.mkdtemp(prefix="lakn_fake_"))
        write_fake_attributions(tmp / "attr", model, langs, fam, n_facts=10)
        kwargs = {"attr_root": tmp / "attr", "out_dir": tmp / "neurons"}
        print(f"fake data in {tmp}")

    res = matrice.run(model, langs, cfg, family_of=fam, with_ablations=args.ablations,
                      with_tiers=args.tiers, **kwargs)
    log = res["log"]
    print(f"{model}: {res['n_facts']} facts over {len(langs)} languages "
          f"({len(log['missing_language'])} missing a language, "
          f"{len(log['nonpositive_max'])} with max(S) <= 0)")


if __name__ == "__main__":
    main()
