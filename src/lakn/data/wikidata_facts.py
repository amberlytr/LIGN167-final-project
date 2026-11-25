# OWNER: 1 (Data)
"""Extra facts from Wikidata for the 8 RML-LAMA relations (beyond mLAMA's ~1k-per-relation sample).

Cao et al. 2024 report 7,849 facts shared by all 7 languages, which mLAMA 1.1 cannot supply
(994 for these relations). The paper doesn't say where the rest came from; this is our design,
kept as close to mLAMA/LAMA (T-REx) as we could:

- Same relations, and the same OBJECT VOCABULARY: for relation R we only use objects that occur
  as R's object in mLAMA's English file (LAMA's T-REx sample), and we sample new facts so the
  object distribution follows mLAMA's (e.g. P136 is ~55% jazz in mLAMA, so ~55% of new P136 facts).
- Single gold answer first: phase 1 only takes subjects whose truthy (best-rank) values for R
  are exactly {object}. Only if that can't reach the relation's target does phase 2 take
  subjects with several truthy values; those facts are flagged "multi_answer" in the pool and
  all their values are kept in "all_objects" (the record's `answer` is still the one object).
- Both entities need a plain label in all 7 stage-1 languages (en, zh, fr, fi, hu, ja, ko);
  labels in the 6 stage-2 languages are recorded when present but not required (see usable_in).
- The subject must have an English Wikipedia article (T-REx facts come from Wikipedia).
- Dropped: labels with parentheses, subject == object, object label contained in the subject
  label in any stage-1 language, disambiguation/list/category items, and any subject that
  already has a fact for R in any mLAMA language file (so no (subject, object) pair repeats).
- Object labels: mLAMA's label for that object/language when mLAMA has one (keeps answers
  identical to the mLAMA facts), else the Wikidata label. Chinese is converted to simplified at
  fill time, like the mLAMA facts.

Sources and caching
- Candidate subjects per (R, object): Wikidata CirrusSearch via the Action API
  (`haswbstatement:R=O haslabel:xx ...`), paged 500 at a time (up to POOL_CAP) and only as far
  as needed; each page is shuffled with a fixed seed.
- Labels, truthy values and enwiki sitelinks: small batched SPARQL queries (VALUES) on
  query.wikidata.org.
- Every raw response is cached under data/raw/wikidata/ with the request text and date, so
  rebuilding never needs the network.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from .build_templates import MLAMA_DIR, RAW, REPO, RELATIONS, SEED, load_mlama_facts, shared_fact_ids

WD_RAW = RAW / "wikidata"
FACTS_DIR = REPO / "data" / "facts"
POOL_PATH = FACTS_DIR / "wikidata_facts.jsonl"

USER_AGENT = "rmllama-fact-builder/0.1 (academic dataset construction; python-urllib)"
SEARCH_API = "https://www.wikidata.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"

STAGE1 = ["en", "zh", "fr", "fi", "hu", "ja", "ko"]
STAGE2 = ["de", "es", "hi", "ru", "et", "ur"]
ALL_LANGS = STAGE1 + STAGE2
TARGET_TOTAL = 7849           # paper, Table I
POOL_CAP = 5000               # max candidate ids enumerated per (relation, object)
BATCH = 150                   # ids per SPARQL details query
REQUEST_DEADLINE = 120        # hard wall-clock limit per HTTP attempt, seconds
MAX_PAUSE = 16.0              # ceiling for the adaptive pause between requests, seconds
MIN_SPLIT = 10                # smallest SPARQL VALUES batch we split down to
EXCLUDE_P31 = ["Q4167410", "Q13406463", "Q4167836"]  # disambiguation page, list, category

SEARCH_TEMPLATE = ("haswbstatement:{rel}={obj} "
                   + " ".join(f"haslabel:{l}" for l in STAGE1) + " "
                   + " ".join(f"-haswbstatement:P31={q}" for q in EXCLUDE_P31))

DETAILS_TEMPLATE = """SELECT ?s ?k ?v WHERE {{
  VALUES ?s {{ {ids} }}
  {{ ?s rdfs:label ?v . BIND(LANG(?v) AS ?k) FILTER(?k IN ({langs})) }}
  UNION {{ ?s wdt:{rel} ?v . BIND("value" AS ?k) }}
  UNION {{ ?v schema:about ?s ; schema:isPartOf <https://en.wikipedia.org/> . BIND("enwiki" AS ?k) }}
}}"""

LABELS_TEMPLATE = """SELECT ?s ?k ?v WHERE {{
  VALUES ?s {{ {ids} }}
  ?s rdfs:label ?v . BIND(LANG(?v) AS ?k) FILTER(?k IN ({langs}))
}}"""


# ----------------------------------------------------------------------------- HTTP + cache
class WikidataClient:
    def __init__(self, raw_dir: Path = WD_RAW, offline: bool = False, pause: float = 1.0):
        self.raw_dir, self.offline = raw_dir, offline
        # Adaptive pause per endpoint: doubled after a 429 (up to MAX_PAUSE), relaxed by 10%
        # after each success (never below the base pause).
        self.base_pause = pause
        self.pause = {"search": pause, "sparql": pause}
        self.n_http = {"search": 0, "sparql": 0}
        self.n_cached = 0

    def _path(self, kind: str, key_text: str) -> Path:
        h = hashlib.sha256(key_text.encode()).hexdigest()[:20]
        return self.raw_dir / kind / f"{h}.json"

    def lookup(self, kind: str, key_text: str):
        path = self._path(kind, key_text)
        if path.exists():
            self.n_cached += 1
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        return None

    def store(self, kind: str, key_text: str, resp, note: str | None = None):
        path = self._path(kind, key_text)
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"request": key_text, "date": time.strftime("%Y-%m-%d %H:%M:%S %z"), "response": resp}
        if note:
            rec["note"] = note
        path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")

    def _cached(self, kind: str, key_text: str, fetch):
        resp = self.lookup(kind, key_text)
        if resp is not None:
            return resp
        if self.offline:
            raise RuntimeError(f"offline and not cached: {kind} {key_text[:120]}")
        resp = fetch()
        self.store(kind, key_text, resp)
        return resp

    @staticmethod
    def _fetch_once(req: urllib.request.Request, deadline: float) -> bytes:
        """One request with a hard wall-clock deadline. The socket timeout only bounds each
        read, so a server that trickles bytes could otherwise block forever; we read in chunks
        and check the deadline after each one."""
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=min(REQUEST_DEADLINE / 2, 60)) as r:
            chunks = []
            while True:
                if time.monotonic() - t0 > deadline:
                    raise TimeoutError(f"wall-clock deadline {deadline:.0f}s exceeded")
                c = r.read(65536)
                if not c:
                    break
                chunks.append(c)
        return b"".join(chunks)

    def _http(self, req: urllib.request.Request, kind: str, attempts: int = 5):
        """Serial requests, pause between them, retry with backoff on 429/5xx/timeouts. Each
        attempt runs in a worker thread and is abandoned after REQUEST_DEADLINE seconds even if
        the socket is stuck before the first byte (DNS/TLS/server hang)."""
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
        for attempt in range(attempts):
            time.sleep(self.pause[kind])
            ex = ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(self._fetch_once, req, REQUEST_DEADLINE)
            try:
                body = fut.result(timeout=REQUEST_DEADLINE + 5).decode("utf-8")
                self.n_http[kind] += 1
                self.pause[kind] = max(self.base_pause, self.pause[kind] * 0.9)
                return json.loads(body)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    self.pause[kind] = min(MAX_PAUSE, self.pause[kind] * 2)
                if e.code in (429, 500, 502, 503, 504):
                    wait = int(e.headers.get("Retry-After", "0") or 0) or 30 * (attempt + 1)
                    if wait > 1800:
                        raise
                    print(f"    HTTP {e.code} ({kind}); waiting {wait}s, pause now {self.pause[kind]:.1f}s", flush=True)
                    time.sleep(wait)
                    continue
                raise
            except (FutTimeout, json.JSONDecodeError, urllib.error.URLError, TimeoutError, OSError) as e:
                # WDQS returns an HTML/text error body on query timeout.
                wait = 20 * (attempt + 1)
                print(f"    {type(e).__name__} ({kind}); retrying in {wait}s", flush=True)
                time.sleep(wait)
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
        raise RuntimeError(f"giving up after {attempts} attempts ({kind})")

    def search(self, query: str, offset: int) -> dict:
        params = {"action": "query", "list": "search", "srsearch": query, "srlimit": "500",
                  "sroffset": str(offset), "srinfo": "totalhits", "srprop": "", "format": "json"}
        url = SEARCH_API + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        return self._cached("search", f"{query}|offset={offset}", lambda: self._http(req, "search"))

    def _sparql_req(self, query: str) -> urllib.request.Request:
        data = urllib.parse.urlencode({"query": query}).encode()
        return urllib.request.Request(SPARQL, data=data, headers={
            "User-Agent": USER_AGENT, "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded"})

    def sparql(self, query: str) -> list[dict]:
        resp = self._cached("sparql", query, lambda: self._http(self._sparql_req(query), "sparql"))
        return resp["results"]["bindings"]

    def sparql_values(self, template: str, ids: list[str], **fmt) -> list[dict]:
        """Run a VALUES-batched query. If the full batch keeps failing, split the id list in
        halves (recursively, down to MIN_SPLIT ids), merge the rows and cache the merged result
        under the full-batch query text, so cache keys don't depend on whether a split happened."""
        q = template.format(ids=" ".join(f"wd:{i}" for i in ids), **fmt)
        resp = self.lookup("sparql", q)
        if resp is not None:
            return resp["results"]["bindings"]
        if self.offline:
            raise RuntimeError(f"offline and not cached: sparql {q[:120]}")
        try:
            resp = self._http(self._sparql_req(q), "sparql", attempts=3 if len(ids) > MIN_SPLIT else 5)
            self.store("sparql", q, resp)
            return resp["results"]["bindings"]
        except RuntimeError:
            if len(ids) <= MIN_SPLIT:
                raise
        h = len(ids) // 2
        print(f"    splitting SPARQL batch of {len(ids)} ids", flush=True)
        rows = self.sparql_values(template, ids[:h], **fmt) + self.sparql_values(template, ids[h:], **fmt)
        self.store("sparql", q, {"results": {"bindings": rows}},
                   note=f"merged from split sub-batches (full batch of {len(ids)} kept failing)")
        return rows


def _qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def _langs_sparql(langs=ALL_LANGS) -> str:
    return ", ".join(f'"{l}"' for l in langs)


# ----------------------------------------------------------------------------- pieces
class Candidates:
    """Lazily paged candidate subjects for (relation, object). Each search page (500 hits, in
    CirrusSearch's default ranking) is shuffled with its own fixed seed, so the order is
    deterministic and later pages are only fetched when the earlier ones run out."""

    def __init__(self, wd: WikidataClient, rel: str, obj: str):
        self.wd, self.rel, self.obj = wd, rel, obj
        self.query = SEARCH_TEMPLATE.format(rel=rel, obj=obj)
        self.pages: list[list[str]] = []
        self.next_offset: int | None = 0
        self.hits = 0

    def _fetch_page(self) -> bool:
        if self.next_offset is None or self.next_offset >= POOL_CAP:
            return False
        off = self.next_offset
        r = self.wd.search(self.query, off)
        self.hits = r.get("query", {}).get("searchinfo", {}).get("totalhits", 0) or 0
        hits = [h["title"] for h in r.get("query", {}).get("search", [])]
        nxt = r.get("continue", {}).get("sroffset")
        self.next_offset = int(nxt) if (hits and nxt is not None) else None
        page = [h for h in hits if h.startswith("Q")]
        seed = f"{SEED}-{self.rel}-{self.obj}" if off == 0 else f"{SEED}-{self.rel}-{self.obj}-{off}"
        random.Random(seed).shuffle(page)
        self.pages.append(page)
        return True

    def get(self, i: int) -> tuple[str, list[str]] | None:
        """(i-th candidate id, the details batch that contains it) or None when exhausted."""
        while True:
            start = 0
            for page in self.pages:
                if i < start + len(page):
                    j = i - start
                    c = j // BATCH
                    return page[j], page[c * BATCH:(c + 1) * BATCH]
                start += len(page)
            if not self._fetch_page():
                return None

    @property
    def n_loaded(self) -> int:
        return sum(len(p) for p in self.pages)


def fetch_details(wd: WikidataClient, rel: str, ids: list[str]) -> dict[str, dict]:
    out = {i: {"labels": {}, "values": set(), "enwiki": False} for i in ids}
    for b in wd.sparql_values(DETAILS_TEMPLATE, ids, langs=_langs_sparql(), rel=rel):
        s, k, v = _qid(b["s"]["value"]), b["k"]["value"], b["v"]
        if k == "value":
            out[s]["values"].add(_qid(v["value"]) if v["type"] == "uri" else f"_:{v['value']}")
        elif k == "enwiki":
            out[s]["enwiki"] = True
        else:
            out[s]["labels"][k] = v["value"]
    return out


def fetch_labels(wd: WikidataClient, ids: list[str]) -> dict[str, dict]:
    out = {i: {} for i in ids}
    for i in range(0, len(ids), BATCH):
        chunk = ids[i:i + BATCH]
        for b in wd.sparql_values(LABELS_TEMPLATE, chunk, langs=_langs_sparql()):
            out[_qid(b["s"]["value"])][b["k"]["value"]] = b["v"]["value"]
    return out


def mlama_object_labels(rel: str) -> dict[str, dict[str, str]]:
    """obj_uri -> {lang: label} from mLAMA (this relation first, then any relation)."""
    out: dict[str, dict[str, str]] = {}
    rels = [rel] + [r for r in sorted(p.stem for p in (MLAMA_DIR / "en").glob("P*.jsonl")) if r != rel]
    for r in rels:
        for lang in ALL_LANGS:
            for d in load_mlama_facts(lang, r).values():
                out.setdefault(d["obj_uri"], {}).setdefault(lang, d["obj_label"])
    return out


def _bad_label(s: str | None) -> bool:
    return (not s or not s.strip() or any(c in s for c in "()（）\n")
            or (s.startswith("Q") and s[1:].isdigit()))


def _simpl(s: str) -> str:
    from .fill_queries import to_simplified
    return to_simplified(s)


def _substring(sub_label: str, obj_label: str, lang: str) -> bool:
    a, b = (sub_label, obj_label) if lang != "zh" else (_simpl(sub_label), _simpl(obj_label))
    return b.lower() in a.lower()


def check_candidate(sid: str, obj: str, det: dict, obj_labels: dict[str, str]) -> str | None:
    """None if the fact passes, "MULTI" if it passes except that the subject has other truthy
    values for the relation too, else the reason it is rejected."""
    if sid == obj:
        return "subject == object"
    if obj not in det["values"]:
        return "object is not a truthy (best-rank) value"
    if not det["enwiki"]:
        return "no enwiki article"
    for l in STAGE1:
        sl, ol = det["labels"].get(l), obj_labels.get(l)
        if not sl:
            return f"no {l} subject label"
        if _bad_label(sl):
            return "bad subject label (parentheses/empty/id)"
        if _substring(sl, ol, l):
            return "object label is a substring of the subject label"
    if det["values"] != {obj}:
        return "MULTI"
    return None


def usable_in(d: dict, lang: str) -> bool:
    """A pool fact can be used in `lang` if both labels exist there, are plain, and the object
    label isn't inside the subject label (the same checks the stage-1 languages had to pass)."""
    sl, ol = d["sub_labels"].get(lang), d["obj_labels"].get(lang)
    return not _bad_label(sl) and not _bad_label(ol) and not _substring(sl, ol, lang)


def allocate(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation of `total` over keys by weight."""
    if total <= 0 or not weights:
        return {k: 0 for k in weights}
    s = sum(weights.values())
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    rest = total - sum(out.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:rest]:
        out[k] += 1
    return out


# ----------------------------------------------------------------------------- per relation
def relation_targets(langs: list[str]) -> dict[str, int]:
    base, rem = divmod(TARGET_TOTAL, len(RELATIONS))
    return {r: base + (1 if i < rem else 0) for i, r in enumerate(RELATIONS)}


def build_relation(wd: WikidataClient, rel: str, target_new: int, log: dict) -> list[dict]:
    """Add up to `target_new` facts for `rel`. New facts follow the object distribution of
    mLAMA's English file for `rel`. Phase 1 takes only subjects whose truthy values for `rel`
    are exactly {object}; if that can't reach the target, phase 2 also takes subjects with
    several truthy values (flagged multi_answer, all values recorded in all_objects)."""
    en = load_mlama_facts("en", rel)
    weights = Counter(d["obj_uri"] for d in en.values())
    existing_pairs, existing_subs = set(), set()
    for lang in ALL_LANGS:
        for d in load_mlama_facts(lang, rel).values():
            existing_pairs.add((d["sub_uri"], d["obj_uri"]))
            existing_subs.add(d["sub_uri"])

    # object labels: mLAMA first, then Wikidata
    mlab = mlama_object_labels(rel)
    wlab = fetch_labels(wd, sorted(weights))
    obj_labels, dropped_objs = {}, []
    for o in weights:
        lab = {l: mlab.get(o, {}).get(l) or wlab.get(o, {}).get(l) for l in ALL_LANGS}
        if any(_bad_label(lab[l]) for l in STAGE1):
            dropped_objs.append(o)
            continue
        obj_labels[o] = lab
    weights = {o: w for o, w in weights.items() if o in obj_labels}

    state = {o: {"cands": Candidates(wd, rel, o), "pos": 0, "accepted": [], "deferred": [],
                 "done": False} for o in weights}
    details: dict[str, dict] = {}
    reasons = Counter()
    used_subjects: set[str] = set()

    def take(o: str, sid: str, multi: bool):
        used_subjects.add(sid)
        state[o]["accepted"].append({"sub": sid, "labels": details[sid]["labels"], "multi": multi,
                                     "values": sorted(details[sid]["values"])})

    def fill_to(o: str, n: int, allow_multi: bool):
        st = state[o]
        if allow_multi:
            while st["deferred"] and len(st["accepted"]) < n:
                sid = st["deferred"].pop(0)
                if sid in used_subjects:
                    reasons["duplicate subject"] += 1
                    continue
                take(o, sid, True)
        while len(st["accepted"]) < n:
            got = st["cands"].get(st["pos"])
            if got is None:
                st["done"] = True
                return
            sid, batch = got
            if sid not in details:
                details.update(fetch_details(wd, rel, batch))
            st["pos"] += 1
            why = check_candidate(sid, o, details[sid], obj_labels[o])
            if why in (None, "MULTI"):
                if (sid, o) in existing_pairs or sid in existing_subs:
                    why = "subject already in mLAMA for this relation"
                elif sid in used_subjects:
                    why = "duplicate subject"
            if why == "MULTI" and not allow_multi:
                st["deferred"].append(sid)
                continue
            if why not in (None, "MULTI"):
                reasons[why] += 1
                continue
            take(o, sid, why == "MULTI")

    def run_phase(allow_multi: bool):
        """Fill objects toward weight-proportional quotas that sum to target_new. Objects that
        ran out of candidates, or (in phase 2) already hold more than their recomputed quota
        from phase 1, keep what they have and the rest is reallocated over the others."""
        exhausted: set[str] = set()
        while True:
            held = set(exhausted)
            while True:
                fixed = sum(len(state[o]["accepted"]) for o in held)
                active = {o: w for o, w in weights.items() if o not in held}
                quotas = allocate(target_new - fixed, active)
                over = {o for o in active if len(state[o]["accepted"]) > quotas[o]}
                if not over:
                    break
                held |= over
            if not active:
                break
            newly = False
            for o in sorted(active, key=lambda o: (-active[o], o)):
                fill_to(o, quotas[o], allow_multi)
                if len(state[o]["accepted"]) < quotas[o]:
                    exhausted.add(o)
                    newly = True
            if not newly:
                break

    run_phase(False)
    n_single = sum(len(s["accepted"]) for s in state.values())
    if n_single < target_new:
        run_phase(True)
    for s in state.values():
        reasons["multi-valued subject not needed"] += sum(1 for x in s["deferred"] if x not in used_subjects)

    facts = []
    for o in sorted(weights, key=lambda o: (-weights[o], o)):
        for a in state[o]["accepted"]:
            facts.append({
                "fact_id": f"wd-{rel}-{a['sub']}-{o}", "relation": rel, "sub_uri": a["sub"], "obj_uri": o,
                "sub_labels": {l: a["labels"].get(l) for l in ALL_LANGS},
                "obj_labels": obj_labels[o],
                "multi_answer": a["multi"], "all_objects": a["values"],
            })
    log[rel] = {
        "target_new": target_new, "added": len(facts),
        "added_single_answer": sum(1 for f in facts if not f["multi_answer"]),
        "added_multi_answer": sum(1 for f in facts if f["multi_answer"]),
        "objects_mlama": len(weights) + len(dropped_objs), "objects_dropped_bad_labels": dropped_objs,
        "candidates_loaded": sum(s["cands"].n_loaded for s in state.values()),
        "candidates_checked": sum(s["pos"] for s in state.values()),
        "rejections": dict(reasons),
        "per_object": {o: {"mlama": int(weights[o]), "added": len(state[o]["accepted"]),
                           "search_hits": state[o]["cands"].hits, "exhausted": state[o]["done"]}
                       for o in weights},
    }
    return facts


def build_pool(langs: list[str], offline: bool = False) -> tuple[list[dict], dict]:
    """Target TARGET_TOTAL facts, split evenly over the relations (mLAMA facts count toward each
    relation's share). If Wikidata can't fill a relation, its shortfall is spread evenly over the
    relations that still have candidates, so the total stays close to the paper's 7,849."""
    wd = WikidataClient(offline=offline)
    targets = relation_targets(langs)
    n_mlama = {r: len(shared_fact_ids(langs, r)) for r in RELATIONS}
    short: set[str] = set()
    results: dict[str, list[dict]] = {}
    log: dict = {}
    for _pass in range(4):
        for rel in RELATIONS:
            need = targets[rel] - n_mlama[rel]
            if rel in results and len(results[rel]) == need:
                continue
            print(f"  {rel}: target {targets[rel]} (mLAMA {n_mlama[rel]}, need {need})", flush=True)
            results[rel] = build_relation(wd, rel, need, log)
            print(f"    added {len(results[rel])} (checked {log[rel]['candidates_checked']}, "
                  f"http {wd.n_http}, cached {wd.n_cached})", flush=True)
            if len(results[rel]) < need:
                short.add(rel)
        deficit = sum(targets[r] - n_mlama[r] - len(results[r]) for r in short)
        open_rels = [r for r in RELATIONS if r not in short]
        if deficit <= 0 or not open_rels:
            break
        for r in short:
            targets[r] = n_mlama[r] + len(results[r])
        for r, extra in allocate(deficit, {r: 1.0 for r in open_rels}).items():
            targets[r] += extra
    facts = [d for r in RELATIONS for d in results[r]]
    log["_meta"] = {"date": time.strftime("%Y-%m-%d"), "user_agent": USER_AGENT,
                    "search_endpoint": SEARCH_API, "sparql_endpoint": SPARQL,
                    "search_template": SEARCH_TEMPLATE, "details_template": DETAILS_TEMPLATE,
                    "labels_template": LABELS_TEMPLATE, "pool_cap": POOL_CAP, "seed": SEED,
                    "final_targets": targets, "short_relations": sorted(short),
                    "http_requests": wd.n_http}
    return facts, log


def write_pool(facts: list[dict], log: dict) -> None:
    FACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(POOL_PATH, "w", encoding="utf-8") as f:
        for d in facts:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (FACTS_DIR / "wikidata_build_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
    write_fetch_log(log.get("_meta", {}))


def write_fetch_log(meta: dict, raw_dir: Path = WD_RAW) -> Path:
    """data/raw/wikidata/fetch_log.json: endpoints, user agent, the exact query templates, and one
    entry per cached raw response (file, fetch date, what it was for). The full filled-in query
    text is stored as "request" inside each cached file."""
    import re
    entries = []
    for kind in ("search", "sparql"):
        for p in sorted((raw_dir / kind).glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            req = d["request"]
            e = {"file": f"{kind}/{p.name}", "date": d["date"]}
            if kind == "search":
                m = re.match(r"haswbstatement:(P\d+)=(Q\d+)", req)
                e.update(relation=m.group(1), object=m.group(2), offset=int(req.rsplit("offset=", 1)[1]))
            else:
                m = re.search(r"wdt:(P\d+)", req)
                e.update(query="details" if m else "labels", relation=m.group(1) if m else None,
                         n_ids=len(re.findall(r"wd:Q\d+", req)))
            entries.append(e)
    dates = sorted(e["date"] for e in entries)
    out = {"user_agent": USER_AGENT, "search_endpoint": SEARCH_API, "sparql_endpoint": SPARQL,
           "search_params": {"action": "query", "list": "search", "srlimit": 500, "srprop": "",
                             "srinfo": "totalhits", "sroffset": "0, 500, ... (< POOL_CAP)"},
           "search_template": SEARCH_TEMPLATE, "details_template": DETAILS_TEMPLATE,
           "labels_template": LABELS_TEMPLATE, "details_batch": BATCH, "pool_cap": POOL_CAP,
           "request_deadline_s": REQUEST_DEADLINE, "min_split": MIN_SPLIT,
           "seed": SEED, "first_fetch": dates[0] if dates else None,
           "last_fetch": dates[-1] if dates else None,
           "n_search": sum(e["file"].startswith("search/") for e in entries),
           "n_sparql": sum(e["file"].startswith("sparql/") for e in entries),
           "build": meta, "responses": entries}
    path = raw_dir / "fetch_log.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def read_pool() -> list[dict]:
    if not POOL_PATH.exists():
        return []
    with open(POOL_PATH, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
