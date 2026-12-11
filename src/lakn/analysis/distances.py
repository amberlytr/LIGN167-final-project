"""Language distance matrices: genealogical, typological, script / token overlap.

All matrices are square pandas DataFrames indexed and labelled by language code, symmetric, zero
diagonal, values in [0, 1]. They are saved as CSV under data/distances/.

genealogical   shared-lineage distance in the Glottolog classification tree (lineages below).
typological    URIEL / lang2vec syntactic features (hamming over the features both languages have).
script         1 - mean per-fact Jaccard of token-id sets of the full queries (our measure,
               from results/tables/token_overlap_*.csv); `script_label` is the 0/1 same-script variant.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
DIST_DIR = REPO_ROOT / "data" / "distances"
TABLES_DIR = REPO_ROOT / "results" / "tables"
LANGUAGES_YAML = REPO_ROOT / "configs" / "languages.yaml"
LINEAGE_OVERRIDE = DIST_DIR / "glottolog_lineages.json"

# Glottolog classification, family -> language, for every language in configs/languages.yaml.
# Entered by hand from the Glottolog tree (the sandbox that wrote this had no network). Verify
# against https://glottolog.org (codes are in configs/languages.yaml) and, if you export the real
# lineages, drop them in data/distances/glottolog_lineages.json ({code: [node, ...]}) to override.
LINEAGES: dict[str, list[str]] = {
    "en": ["Indo-European", "Germanic", "West Germanic", "English"],
    "de": ["Indo-European", "Germanic", "West Germanic", "German"],
    "fr": ["Indo-European", "Italic", "Romance", "Gallo-Romance", "French"],
    "es": ["Indo-European", "Italic", "Romance", "Ibero-Romance", "Spanish"],
    "hi": ["Indo-European", "Indo-Iranian", "Indo-Aryan", "Hindi"],
    "ur": ["Indo-European", "Indo-Iranian", "Indo-Aryan", "Urdu"],
    "ru": ["Indo-European", "Balto-Slavic", "Slavic", "East Slavic", "Russian"],
    "fi": ["Uralic", "Finnic", "Finnish"],
    "et": ["Uralic", "Finnic", "Estonian"],
    "hu": ["Uralic", "Ugric", "Hungarian"],
    "zh": ["Sino-Tibetan", "Sinitic", "Mandarin", "Chinese"],
    "ja": ["Japonic", "Japanese"],
    "ko": ["Koreanic", "Korean"],
}


# ----------------------------------------------------------------- helpers
def load_language_table(path: Path = LANGUAGES_YAML) -> pd.DataFrame:
    """configs/languages.yaml as a DataFrame indexed by language code (stage1 + stage2)."""
    import yaml

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return pd.DataFrame(cfg["stage1"] + cfg.get("stage2", [])).set_index("code")


def lineages(langs: list[str] | None = None) -> dict[str, list[str]]:
    lin = dict(LINEAGES)
    if LINEAGE_OVERRIDE.exists():
        lin.update(json.loads(LINEAGE_OVERRIDE.read_text(encoding="utf-8")))
    if langs is not None:
        missing = [l for l in langs if l not in lin]
        if missing:
            raise KeyError(f"no lineage for {missing}; add them to LINEAGES or {LINEAGE_OVERRIDE}")
        lin = {l: lin[l] for l in langs}
    return lin


def to_frame(mat: np.ndarray, langs: list[str]) -> pd.DataFrame:
    return pd.DataFrame(mat, index=langs, columns=langs)


def check_distance_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Raise if the matrix is not square, symmetric, zero-diagonal and finite."""
    if list(df.index) != list(df.columns):
        raise ValueError("rows and columns must be the same languages in the same order")
    a = df.to_numpy(dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("distance matrix has NaN/inf")
    if not np.allclose(a, a.T, atol=1e-9):
        raise ValueError("distance matrix is not symmetric")
    if not np.allclose(np.diag(a), 0.0):
        raise ValueError("distance matrix has a non-zero diagonal")
    return df


def condensed(df: pd.DataFrame) -> np.ndarray:
    """Upper triangle (scipy `squareform` order) of a distance DataFrame."""
    a = df.to_numpy(dtype=float)
    return a[np.triu_indices_from(a, k=1)]


def reorder(df: pd.DataFrame, langs: list[str]) -> pd.DataFrame:
    return df.loc[langs, langs]


# ------------------------------------------------------------ genealogical
def genealogical_distance(langs: list[str], lin: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Shared-lineage distance from the Glottolog classification:

        d(a, b) = 1 - (number of classification nodes a and b share) / max(len(lineage_a), len(lineage_b))

    Languages in different families share 0 nodes (distance 1); two languages in the same genus
    are close to 0. Plain path length through a virtual root is NOT used: lineages differ in depth
    (French has 5 nodes, Finnish 3), which made English-French and English-Finnish equally far.
    """
    lin = lin or lineages(langs)
    n = len(langs)
    d = np.zeros((n, n))
    for i, a in enumerate(langs):
        for j, b in enumerate(langs):
            if i == j:
                continue
            la, lb = lin[a], lin[b]
            common = 0
            for x, y in zip(la[:-1], lb[:-1]):   # the last node is the language itself
                if x != y:
                    break
                common += 1
            d[i, j] = 1.0 - common / max(len(la), len(lb))
    return to_frame(d, langs)


# -------------------------------------------------------------- typological
def typological_distance(langs: list[str], features: pd.DataFrame | None = None,
                         feature_set: str = "syntax_knn") -> pd.DataFrame:
    """Hamming distance over URIEL syntactic features, using only features known for both
    languages. `features` (rows = language code, columns = features, NaN = unknown, values 0/1)
    can be passed in; otherwise it is read from data/distances/uriel_features.csv, or fetched
    from lang2vec if that package is installed (needs the ISO 639-3 code, see ISO3).
    """
    if features is None:
        features = load_uriel_features(langs, feature_set)
    features = features.loc[langs]
    x = features.to_numpy(dtype=float)
    n = len(langs)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            both = ~np.isnan(x[i]) & ~np.isnan(x[j])
            if both.sum() == 0:
                raise ValueError(f"{langs[i]} and {langs[j]} share no known typological features")
            d[i, j] = d[j, i] = float(np.mean(x[i][both] != x[j][both]))
    return to_frame(d, langs)


ISO3 = {"en": "eng", "de": "deu", "fr": "fra", "es": "spa", "hi": "hin", "ur": "urd", "ru": "rus",
        "fi": "fin", "et": "est", "hu": "hun", "zh": "cmn", "ja": "jpn", "ko": "kor"}


def load_uriel_features(langs: list[str], feature_set: str = "syntax_knn") -> pd.DataFrame:
    cache = DIST_DIR / "uriel_features.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0).loc[langs]
    try:
        import lang2vec.lang2vec as l2v
    except ImportError as e:
        raise ImportError(
            "typological distance needs URIEL features: either `pip install lang2vec` or put a "
            f"CSV (rows = language code, columns = binary features, blank = unknown) at {cache}"
        ) from e
    vecs = l2v.get_features([ISO3[l] for l in langs], feature_set, header=False)
    df = pd.DataFrame({l: vecs[ISO3[l]] for l in langs}).T
    df = df.replace("--", np.nan).astype(float)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df


# ------------------------------------------------------- script / token overlap
def script_distance(langs: list[str], model_tag: str = "mGPT", field: str = "query",
                    tables_dir: Path = TABLES_DIR) -> pd.DataFrame:
    """Our script/token-overlap measure: 1 - mean per-fact Jaccard of the token-id sets of the
    full queries (answer filled in), from results/tables/token_overlap_{model_tag}.csv
    (scripts/01b_token_overlap.py). Two languages with the same script and many shared subwords
    are close; different scripts share almost no ids and are near 1."""
    t = pd.read_csv(Path(tables_dir) / f"token_overlap_{model_tag}.csv")
    t = t[t["field"] == field]
    n = len(langs)
    d = np.zeros((n, n))
    lookup = {(r.lang_a, r.lang_b): r.jaccard for r in t.itertuples()}
    lookup |= {(b, a): j for (a, b), j in list(lookup.items())}
    for i, a in enumerate(langs):
        for j, b in enumerate(langs):
            if i != j:
                if (a, b) not in lookup:
                    raise KeyError(f"no token-overlap row for {a}-{b} in {model_tag}")
                d[i, j] = 1.0 - float(lookup[(a, b)])
    return to_frame(d, langs)


def script_label_distance(langs: list[str], table: pd.DataFrame | None = None) -> pd.DataFrame:
    """0 if two languages share a writing system (configs/languages.yaml `script`), else 1."""
    table = table if table is not None else load_language_table()
    sc = table.loc[langs, "script"].to_numpy()
    return to_frame((sc[:, None] != sc[None, :]).astype(float), langs)


# ----------------------------------------------------------------------- io
def save(df: pd.DataFrame, name: str, out_dir: Path = DIST_DIR) -> Path:
    check_distance_matrix(df)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path)
    return path


def load(name: str, langs: list[str] | None = None, out_dir: Path = DIST_DIR) -> pd.DataFrame:
    df = pd.read_csv(Path(out_dir) / f"{name}.csv", index_col=0)
    return check_distance_matrix(reorder(df, langs) if langs else df)


def build_all(langs: list[str], out_dir: Path = DIST_DIR, model_tag: str = "mGPT",
              skip_typological_if_missing: bool = True) -> dict[str, Path]:
    """Write genealogical.csv, typological.csv (if URIEL is available) and script.csv."""
    out = {"genealogical": save(genealogical_distance(langs), "genealogical", out_dir)}
    try:
        out["typological"] = save(typological_distance(langs), "typological", out_dir)
    except ImportError:
        if not skip_typological_if_missing:
            raise
    out["script"] = save(script_distance(langs, model_tag), "script", out_dir)
    return out
