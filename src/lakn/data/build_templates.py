# OWNER: 1 (Data)
"""Generate paraphrased cloze templates per language with Claude (RML-LAMA construction, step 1-2).

Paper recipe (Cao et al. 2024, Sec. IV-A): combine the English ParaRel paraphrases of a
relation template with the mLAMA template in the target language, and ask Claude to
produce paraphrases in the target language. Regenerate low-quality outputs with feedback.

What this module does
- Loads mLAMA 1.1 templates/facts and ParaRel English patterns from data/raw/ (data only).
- English: templates = mLAMA template + ParaRel paraphrases (deduplicated). No generation.
- Other languages: one Claude call per (relation, language). The prompt gives the English
  LAMA template, its ParaRel paraphrases, the target-language mLAMA template and two example
  facts; Claude returns one target-language template per English paraphrase.
- Automatic QC (placeholders, script, English leakage, duplicates, ...) flags bad templates;
  flagged ones are sent back with explicit correction feedback and regenerated (up to
  `max_qc_rounds` rounds). Anything still failing is dropped. Everything is logged.
- Every raw API response is cached under data/templates/raw_responses/ keyed by a hash of the
  exact request, so re-running never re-bills a call.

Output: data/templates/{lang}.json  {relation: [ {template, source, generated, en_source, ...}, ...]}
with the original mLAMA template always first.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw"
MLAMA_DIR = RAW / "mlama" / "mlama1.1"
PARAREL_DIR = RAW / "pararel" / "pararel-main" / "data" / "pattern_data" / "graphs_json"
TEMPLATES_DIR = REPO / "data" / "templates"
CACHE_DIR = TEMPLATES_DIR / "raw_responses"

# The 8 relations named in Cao et al. 2024 (x-axis of Fig. 6 and the per-relation figures).
RELATIONS = ["P136", "P463", "P276", "P413", "P1303", "P17", "P131", "P127"]
RELATION_INFO = {
    "P136": ("genre", "the genre of the subject; mostly musicians/bands and their musical genre, sometimes works such as novels or operas"),
    "P463": ("member of", "an organization, club or alliance the subject belongs to"),
    "P276": ("location", "the place where the subject (an event, object, institution) is located"),
    "P413": ("position played on team", "the position a sports player plays (e.g. goalkeeper, midfielder)"),
    "P1303": ("instrument", "the musical instrument a musician plays"),
    "P17": ("country", "the country the subject is located in"),
    "P131": ("located in the administrative territorial entity", "the region/state/city the subject is located in"),
    "P127": ("owned by", "the owner of the subject (a company, person, government)"),
}

PREFERRED_MODEL = "claude-3-opus-20240229"   # what the paper used
FALLBACK_MODEL = "claude-opus-5-5"           # used only if the preferred model is unavailable
SEED = 167
MAX_QC_ROUNDS = 2


# ----------------------------------------------------------------------------- loading
def load_languages(stage: str = "stage1") -> list[dict]:
    import yaml
    with open(REPO / "configs" / "languages.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)[stage]


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_mlama_templates(lang: str) -> dict[str, str]:
    return {d["relation"]: d["template"] for d in _read_jsonl(MLAMA_DIR / lang / "templates.jsonl")}


def load_mlama_facts(lang: str, relation: str) -> dict[str, dict]:
    """uuid -> fact dict (sub_uri, obj_uri, sub_label, obj_label, lineid, uuid)."""
    path = MLAMA_DIR / lang / f"{relation}.jsonl"
    if not path.exists():
        return {}
    return {d["uuid"]: d for d in _read_jsonl(path)}


def load_pararel_patterns(relation: str) -> list[str]:
    return [d["pattern"] for d in _read_jsonl(PARAREL_DIR / f"{relation}.jsonl")]


def shared_fact_ids(langs: list[str], relation: str) -> list[str]:
    """mLAMA facts present in every language, same (sub_uri, obj_uri) everywhere. Sorted by lineid."""
    per_lang = [load_mlama_facts(l, relation) for l in langs]
    ids = set.intersection(*(set(p) for p in per_lang))
    keep = []
    for u in ids:
        keys = {(p[u]["sub_uri"], p[u]["obj_uri"]) for p in per_lang}
        if len(keys) == 1:
            keep.append(u)
    return sorted(keep, key=lambda u: per_lang[0][u]["lineid"])


# ----------------------------------------------------------------------------- normalization
_PUNCT = re.compile(r"[\s.,;:!?。、，．！？「」\"'’`-]+")


def norm(t: str) -> str:
    """Normalization used only for duplicate detection."""
    t = unicodedata.normalize("NFKC", t).lower()
    return _PUNCT.sub(" ", t).strip()


def dedup_keep_order(templates: list[str]) -> list[str]:
    seen, out = set(), []
    for t in templates:
        k = norm(t)
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


# ----------------------------------------------------------------------------- QC
_ENGLISH_ONLY = {
    "the", "is", "was", "which", "who", "of", "by", "located", "plays", "playing", "owned",
    "owns", "owner", "member", "player", "music", "musicians", "position", "belongs",
    "affiliated", "organization", "found", "can", "be", "with", "an", "such", "as", "in",
}


def _chars(text: str):
    han = sum(1 for c in text if "一" <= c <= "鿿" or "㐀" <= c <= "䶿")
    kana = sum(1 for c in text if "぀" <= c <= "ヿ")
    hangul = sum(1 for c in text if "가" <= c <= "힯" or "ᄀ" <= c <= "ᇿ")
    latin = sum(1 for c in text if c.isalpha() and unicodedata.name(c, "").startswith("LATIN"))
    return han, kana, hangul, latin


def qc_template(t: str, lang: str, script: str, earlier: list[str], en_source: str | None,
                banned_strings: list[str] = ()) -> list[str]:
    """Return a list of human-readable problems (empty list = passes)."""
    issues = []
    if not isinstance(t, str) or not t.strip():
        return ["empty template"]
    nx, ny = t.count("[X]"), t.count("[Y]")
    if ny == 0:
        issues.append("[Y] (object placeholder) is missing")
    elif ny > 1:
        issues.append(f"[Y] appears {ny} times; it must appear exactly once")
    if nx == 0:
        issues.append("[X] (subject placeholder) is missing")
    elif nx > 1:
        issues.append(f"[X] appears {nx} times; it must appear exactly once")
    other = [p for p in re.findall(r"\[[^\]]*\]", t) if p not in ("[X]", "[Y]")]
    if other:
        issues.append(f"unexpected bracketed placeholder(s) {other}; only [X] and [Y] are allowed")
    body = t.replace("[X]", " ").replace("[Y]", " ")
    han, kana, hangul, latin = _chars(body)
    if script == "Hans":
        if han == 0:
            issues.append("no Chinese characters; the template must be written in Chinese")
        if kana or hangul or latin:
            issues.append("contains Japanese kana, Korean hangul or Latin letters; use Chinese only")
    elif script == "Jpan":
        if kana == 0:
            issues.append("no hiragana/katakana; this does not look like Japanese")
        if hangul or latin:
            issues.append("contains Korean hangul or Latin letters; use Japanese only")
    elif script == "Kore":
        if hangul == 0:
            issues.append("no hangul; this does not look like Korean")
        if kana or han or latin:
            issues.append("contains kana, Chinese characters or Latin letters; use hangul only")
    elif script == "Latn":
        if han or kana or hangul:
            issues.append("contains CJK/hangul characters; use the Latin script only")
        if lang != "en":
            words = re.findall(r"[^\W\d_]+", body.lower())
            # Hungarian "is" (also) and "be" (preverb), French "an" (year) are real words there.
            ok_here = {"hu": {"is", "be"}, "fr": {"an"}}.get(lang, set())
            eng = [w for w in words if w in _ENGLISH_ONLY and w not in ok_here]
            if en_source is not None and norm(t) == norm(en_source):
                issues.append("identical to the English template (not translated)")
            elif words and (len(eng) >= 2 or len(eng) / len(words) >= 0.5):
                issues.append(f"looks like English, not the target language (English words: {eng})")
    for s in banned_strings:
        if s and len(s) > 1 and s in body:
            issues.append(f"contains the example entity '{s}'; use only [X] and [Y] for entities")
    k = norm(t)
    for j, e in enumerate(earlier):
        if norm(e) == k:
            issues.append(f"identical to another template already in the set: \"{e}\"; use a different wording")
            break
    if len(body) > 6 * max(len(earlier[0]) if earlier else 30, 30):
        issues.append("far too long for a cloze template")
    return issues


# ----------------------------------------------------------------------------- prompts
SYSTEM_PROMPT = (
    "You are an expert linguist and a native-level writer of {name}. You help build a "
    "multilingual cloze-style benchmark for probing factual knowledge in language models. "
    "You write short, natural, grammatical {name} sentence templates with the placeholders "
    "[X] (subject) and [Y] (object)."
)


def example_facts(relation: str, langs: list[str], lang: str, k: int = 2) -> list[dict]:
    ids = shared_fact_ids(langs, relation)
    rng = random.Random(f"{SEED}-{relation}")
    chosen = rng.sample(ids, min(k, len(ids)))
    en, tgt = load_mlama_facts("en", relation), load_mlama_facts(lang, relation)
    return [{"sub_en": en[u]["sub_label"], "obj_en": en[u]["obj_label"],
             "sub": tgt[u]["sub_label"], "obj": tgt[u]["obj_label"]} for u in chosen]


def build_prompt(relation: str, lang_cfg: dict, en_template: str, tgt_template: str,
                 paraphrases: list[str], examples: list[dict]) -> str:
    name = lang_cfg["name"]
    label, desc = RELATION_INFO[relation]
    para = "\n".join(f"{i}. {p}" for i, p in enumerate(paraphrases, 1))
    ex = "\n".join(f"- [X] = {e['sub']} ({e['sub_en']}), [Y] = {e['obj']} ({e['obj_en']})"
                   for e in examples)
    return f"""Relation {relation} ("{label}"): {desc}.

English query template (from LAMA):
{en_template}

The same template in {name} (from mLAMA; it was machine-translated, so it can be unidiomatic or use the wrong word sense):
{tgt_template}

English rephrased query templates for the same relation (from ParaRel):
{para}

Example facts for this relation in {name} (for grounding only; never put these names into a template):
{ex}

Task: for each numbered English rephrased template, write one {name} template that expresses the same meaning, with [X] as the subject and [Y] as the object, exactly as in the English template.

Requirements:
- Use exactly one [X] and exactly one [Y], written exactly like that. Do not translate, inflect or remove the placeholders. If {name} needs a case ending, postposition or particle on an entity, put it outside the brackets, as the mLAMA template does.
- Write natural, grammatical {name} that a native speaker would use, in standard {name} orthography.
- Use the intended sense of the relation ({desc}), even if the mLAMA template uses a wrong word sense.
- Make every template different from the mLAMA template above and from each other.
- Output only templates: no example names, no explanations, no alternatives.

Reply with JSON only, in this format:
{{"templates": [{{"id": 1, "template": "..."}}, {{"id": 2, "template": "..."}}]}}"""


def build_feedback_prompt(lang_cfg: dict, flagged: list[dict]) -> str:
    lines = []
    for f in flagged:
        lines.append(f"- id {f['id']} (English: \"{f['en_source']}\"), your template: \"{f['template']}\"\n"
                     + "\n".join(f"    problem: {p}" for p in f["issues"]))
    return f"""Some of your {lang_cfg['name']} templates failed our quality checks. For each one below, the problems are listed. Write a corrected {lang_cfg['name']} template for each id that fixes every listed problem, still follows all the original requirements, and still means the same as its English template.

{chr(10).join(lines)}

Reply with JSON only, containing only these ids:
{{"templates": [{{"id": <id>, "template": "..."}}]}}"""


# ----------------------------------------------------------------------------- API
class Claude:
    """Thin cached wrapper. The key comes from ANTHROPIC_API_KEY only (never logged)."""

    def __init__(self, model: str | None = None, cache_dir: Path = CACHE_DIR):
        self.cache_dir = cache_dir
        self.model = model
        self.n_calls = 0          # billed calls made in this process
        self.n_cached = 0         # served from cache
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set; cannot call the API.")
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def resolve_model(self) -> str:
        """Try the paper's model with one tiny call; fall back if it is unavailable/retired."""
        record = TEMPLATES_DIR / "model.json"
        if record.exists():
            self.model = json.loads(record.read_text())["model"]
            return self.model
        import anthropic
        note = None
        try:
            self.client.messages.create(model=PREFERRED_MODEL, max_tokens=5,
                                        messages=[{"role": "user", "content": "Say OK."}])
            self.model = PREFERRED_MODEL
            self.n_calls += 1
        except (anthropic.NotFoundError, anthropic.BadRequestError, anthropic.PermissionDeniedError) as e:
            self.model = FALLBACK_MODEL
            note = f"{PREFERRED_MODEL} unavailable ({type(e).__name__}: {getattr(e, 'message', str(e))[:200]})"
        TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"model": self.model, "preferred": PREFERRED_MODEL,
                                      "substitution_reason": note,
                                      "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
        return self.model

    def request_params(self, system: str, messages: list[dict]) -> dict:
        params = {"model": self.model, "system": system, "messages": messages}
        if self.model.startswith("claude-3"):
            params["max_tokens"] = 4000
        else:
            # Opus 5.5: thinking is always on (adaptive); effort set explicitly.
            params["max_tokens"] = 16000
            params["output_config"] = {"effort": "medium"}
        return params

    def call(self, system: str, messages: list[dict], tag: str) -> dict:
        params = self.request_params(system, messages)
        key = hashlib.sha256(json.dumps(params, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        path = self.cache_dir / self.model / f"{tag}__{key}.json"
        if path.exists():
            self.n_cached += 1
            return json.loads(path.read_text(encoding="utf-8"))
        resp = self.client.messages.create(**params)
        self.n_calls += 1
        out = {"request": params, "response": resp.to_dict(),
               "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.usage["input_tokens"] += resp.usage.input_tokens
        self.usage["output_tokens"] += resp.usage.output_tokens
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out


def response_text(cached: dict) -> str:
    r = cached["response"]
    if r.get("stop_reason") == "refusal":
        return ""
    return "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")


def parse_templates(text: str) -> dict[int, str]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    out = {}
    for item in data.get("templates", []):
        try:
            out[int(item["id"])] = str(item["template"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
    return out


# ----------------------------------------------------------------------------- per relation
def english_templates(relation: str) -> list[dict]:
    mlama = load_mlama_templates("en")[relation]
    out = [{"template": mlama, "source": "mlama", "generated": False, "en_source": mlama}]
    for p in load_pararel_patterns(relation):
        if norm(p) not in {norm(o["template"]) for o in out}:
            out.append({"template": p, "source": "pararel", "generated": False, "en_source": p})
    return out


def paraphrases_to_generate(relation: str) -> tuple[str, list[str]]:
    """English mLAMA template + the ParaRel paraphrases that differ from it."""
    en = english_templates(relation)
    return en[0]["template"], [o["template"] for o in en[1:]]


def generate_relation(relation: str, lang_cfg: dict, langs: list[str], llm: Claude,
                      max_qc_rounds: int = MAX_QC_ROUNDS, qc_log: list | None = None) -> list[dict]:
    lang, script = lang_cfg["code"], lang_cfg["script"]
    en_template, paras = paraphrases_to_generate(relation)
    tgt_template = load_mlama_templates(lang)[relation]
    examples = example_facts(relation, langs, lang)
    banned = [e["sub"] for e in examples] + [e["obj"] for e in examples]
    system = SYSTEM_PROMPT.format(name=lang_cfg["name"])
    messages = [{"role": "user", "content": build_prompt(relation, lang_cfg, en_template,
                                                         tgt_template, paras, examples)}]
    cached = llm.call(system, messages, tag=f"{lang}_{relation}_r0")
    gen = parse_templates(response_text(cached))
    current = {i: gen.get(i, "") for i in range(1, len(paras) + 1)}
    rounds_used = {i: 0 for i in current}
    qc_log = qc_log if qc_log is not None else []

    def check_all():
        accepted, flagged = [tgt_template], []
        for i in sorted(current):
            issues = qc_template(current[i], lang, script, accepted, paras[i - 1], banned)
            if issues:
                flagged.append({"id": i, "en_source": paras[i - 1], "template": current[i], "issues": issues})
            else:
                accepted.append(current[i])
        return flagged

    flagged = check_all()
    for rnd in range(1, max_qc_rounds + 1):
        if not flagged:
            break
        for f in flagged:
            qc_log.append({"lang": lang, "relation": relation, "id": f["id"], "round": rnd - 1,
                           "en_source": f["en_source"], "template": f["template"],
                           "issues": f["issues"], "action": "regenerate"})
        assistant_text = response_text(cached) or '{"templates": []}'
        messages = messages + [{"role": "assistant", "content": assistant_text},
                               {"role": "user", "content": build_feedback_prompt(lang_cfg, flagged)}]
        cached = llm.call(system, messages, tag=f"{lang}_{relation}_r{rnd}")
        fixes = parse_templates(response_text(cached))
        for f in flagged:
            if f["id"] in fixes:
                current[f["id"]] = fixes[f["id"]]
                rounds_used[f["id"]] = rnd
        flagged = check_all()

    dropped = {f["id"] for f in flagged}
    for f in flagged:
        qc_log.append({"lang": lang, "relation": relation, "id": f["id"], "round": max_qc_rounds,
                       "en_source": f["en_source"], "template": f["template"],
                       "issues": f["issues"], "action": "dropped"})
    for i, r in rounds_used.items():
        if r > 0 and i not in dropped:
            qc_log.append({"lang": lang, "relation": relation, "id": i, "round": r,
                           "en_source": paras[i - 1], "template": current[i], "issues": [],
                           "action": "accepted_after_regeneration"})

    out = [{"template": tgt_template, "source": "mlama", "generated": False, "en_source": en_template}]
    for i in sorted(current):
        if i in dropped:
            continue
        out.append({"template": current[i], "source": "claude", "generated": True,
                    "en_source": paras[i - 1], "qc_regeneration_rounds": rounds_used[i]})
    return out


def build_language(lang_cfg: dict, langs: list[str], llm: Claude | None,
                   relations: list[str] = RELATIONS, max_qc_rounds: int = MAX_QC_ROUNDS,
                   qc_log: list | None = None) -> dict:
    lang = lang_cfg["code"]
    if lang == "en":
        return {r: english_templates(r) for r in relations}
    return {r: generate_relation(r, lang_cfg, langs, llm, max_qc_rounds, qc_log) for r in relations}


def dry_run(relation: str, lang: str, stage: str = "stage1") -> str:
    """The exact system + user prompt that would be sent for one relation x language."""
    cfgs = load_languages(stage)
    langs = [c["code"] for c in cfgs]
    cfg = next(c for c in cfgs if c["code"] == lang)
    en_template, paras = paraphrases_to_generate(relation)
    prompt = build_prompt(relation, cfg, en_template, load_mlama_templates(lang)[relation],
                          paras, example_facts(relation, langs, lang))
    return f"=== SYSTEM ===\n{SYSTEM_PROMPT.format(name=cfg['name'])}\n\n=== USER ===\n{prompt}\n"


def write_templates(lang: str, templates: dict, out_dir: Path = TEMPLATES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{lang}.json"
    path.write_text(json.dumps(templates, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_templates(lang: str, out_dir: Path = TEMPLATES_DIR) -> dict:
    return json.loads((out_dir / f"{lang}.json").read_text(encoding="utf-8"))
