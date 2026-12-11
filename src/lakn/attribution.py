from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import subprocess
import time
from typing import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from lakn.batched_ig import eq4_attribution, eq4_attribution_per_token_baselines, mask_token_probs
from lakn.gpt_ig import gpt_eq4_attribution, gpt_eq4_geomean_attribution, gpt_mask_free_prob
from lakn.models import MBERT_NAME, gpt_separator, load, load_gpt, model_revision, model_tag

REPO_ROOT = Path(__file__).resolve().parents[2]
ATTR_DIR = REPO_ROOT / "results" / "attributions"
PROB_DIR = REPO_ROOT / "results" / "probabilities"
BLANK = "[Y]"
VARIANT = "eq4"
NORMALIZE_MODES = ("abs", "none")
BASELINE_MODES = ("per_token", "mean")
GPT_TARGETS = ("mean", "geomean")
TARGET_LABELS = {
    "mean": "eq4 averaged over answer tokens",
    "geomean": "eq4 of the geometric-mean answer probability (teacher-forced)",
}

BASELINE_LABELS = {
    "per_token": "per_query_token_baselines_summed (paper Eq. 3-5); all layers at once",
    "mean": "mean_baseline_single_path (AMIG-style); all layers at once",
}

log = logging.getLogger(__name__)

HOME_QUOTA_BYTES = 10 * 1024**3
MIN_FREE_BYTES = int(1.5 * 1024**3)


def tree_bytes(root: Path) -> int:
    """Allocated bytes of the regular files under root, each inode once, symlinks skipped (like du)."""
    total = 0
    seen: set[tuple[int, int]] = set()
    for dirpath, _, names in os.walk(root):
        for name in names:
            try:
                st = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += st.st_blocks * 512
    return total


class ThrottledUsage:
    """Home-usage reader: re-walks at most once per ttl seconds and adds bytes this process wrote since."""

    def __init__(self, walk: Callable[[], int], ttl: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.walk = walk
        self.ttl = ttl
        self.clock = clock
        self.last: float | None = None
        self.value = 0
        self.written = 0

    def __call__(self) -> int:
        now = self.clock()
        if self.last is None or now - self.last >= self.ttl:
            self.value = self.walk()
            self.last = now
            self.written = 0
        return self.value + self.written

    def note_written(self, nbytes: int) -> None:
        self.written += nbytes


def wait_for_disk(usage_fn: Callable[[], int], *, quota: int = HOME_QUOTA_BYTES,
                  min_free: int = MIN_FREE_BYTES, sleep: Callable[[float], None] = time.sleep,
                  poll_s: float = 300.0) -> int:
    """Block while the free quota is below min_free; return how many polls were paused."""
    pauses = 0
    while quota - usage_fn() < min_free:
        pauses += 1
        log.warning("paused: low disk (free %.2f GB < %.2f GB); sleeping %d s",
                    (quota - usage_fn()) / 1024**3, min_free / 1024**3, int(poll_s))
        sleep(poll_s)
    return pauses

_IDENTITY_KEYS = ("model", "revision", "steps", "variant", "dtype", "baseline", "target", "gpt_target", "stage")
_NON_IDENTITY_KEYS = ("git_sha", "torch", "transformers")


@dataclass
class Encoded:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    mask_positions: list[int]
    target_ids: list[int]
    base_positions: list[int]
    n_answer_tokens: int


@dataclass
class RunStats:
    total: int
    computed: int
    skipped_existing: int
    no_kept: int
    stopped_early: bool
    elapsed_s: float


class SAIG:
    def __init__(self, model_name: str = MBERT_NAME, device: str | None = None,
                 dtype: torch.dtype = torch.float32, steps: int = 20, row_chunk: int = 64,
                 baseline: str = "per_token", gpt_target: str = "mean", tag_suffix: str = ""):
        if baseline not in BASELINE_MODES:
            raise ValueError(f"baseline must be one of {BASELINE_MODES}, got {baseline!r}")
        if gpt_target not in GPT_TARGETS:
            raise ValueError(f"gpt_target must be one of {GPT_TARGETS}, got {gpt_target!r}")
        if gpt_target == "geomean" and baseline != "mean":
            raise ValueError("gpt_target=geomean is defined for the mean baseline only")
        self.family = "gpt" if model_tag(model_name) == "mgpt" else "bert"
        loader = load_gpt if self.family == "gpt" else load
        self.model, self.tokenizer, self.spec = loader(model_name, dtype=dtype, device=device)
        self.model_name = model_name
        self.baseline = baseline
        self.gpt_target = gpt_target
        self.tag = (model_tag(model_name) + ("_amig" if baseline == "mean" else "")
                    + ("_geo" if gpt_target == "geomean" else "") + tag_suffix)
        self.steps = steps
        self.row_chunk = row_chunk
        self.device = next(self.model.parameters()).device

    def build_inputs(self, query: str, answer: str) -> tuple[Encoded | None, str | None]:
        """Replace the blank with one [MASK] per answer token; return (encoded, None) or (None, reason)."""
        if self.family == "gpt":
            return None, "gpt_use_attribute_query"
        if query.count(BLANK) != 1:
            return None, "blank_count"
        ans_ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        if not ans_ids:
            return None, "empty_answer"
        k = len(ans_ids)
        text = query.replace(BLANK, "[MASK]" * k)
        enc = self.tokenizer(text, return_tensors="pt")
        ids = enc.input_ids[0].tolist()
        if len(ids) > 512:
            return None, "too_long"
        spec = self.spec
        positions = [i for i, t in enumerate(ids) if t == spec.mask_id]
        if len(positions) != k:
            return None, "mask_count_mismatch"
        base = [i for i, t in enumerate(ids)
                if t not in (spec.cls_id, spec.sep_id, spec.mask_id, spec.pad_id)]
        if not base:
            return None, "no_base_tokens"
        encoded = Encoded(
            input_ids=enc.input_ids.to(self.device),
            attention_mask=enc.attention_mask.to(self.device),
            mask_positions=positions,
            target_ids=ans_ids,
            base_positions=base,
            n_answer_tokens=k,
        )
        return encoded, None

    def _gpt_inputs(self, query: str, answer: str, lang: str | None
                    ) -> tuple[list[int] | None, list[int] | None, str | None]:
        """(prefix_ids, answer_ids, None), or (None, None, reason); tokenized as probe.GptProber does."""
        if query.count(BLANK) != 1:
            return None, None, "blank_count"
        prefix = query.split(BLANK)[0].rstrip()
        if not prefix.strip():
            return None, None, "blank_initial"
        prefix_ids = self.tokenizer(prefix, add_special_tokens=False)["input_ids"]
        joint = self.tokenizer(prefix + gpt_separator(lang) + answer, add_special_tokens=False)["input_ids"]
        if joint[:len(prefix_ids)] != prefix_ids:
            return None, None, "prefix_inconsistent"
        answer_ids = joint[len(prefix_ids):]
        if not answer_ids:
            return None, None, "empty_answer"
        if len(prefix_ids) < 2:
            return None, None, "prefix_too_short"
        return prefix_ids, answer_ids, None

    def _gpt_answer_probability(self, query: str, answer: str, answers: list[str],
                                lang: str | None) -> dict | None:
        prefix_ids, answer_ids, reason = self._gpt_inputs(query, answer, lang)
        if reason is not None:
            return None
        prob, argmax = gpt_mask_free_prob(self.model, self.spec, prefix_ids, answer_ids[0])
        correct_any = False
        for a in dict.fromkeys(answers):
            if not a:
                continue
            _, other_ids, other_reason = self._gpt_inputs(query, a, lang)
            if other_reason is None and other_ids[0] == argmax:
                correct_any = True
                break
        return {
            "p_correct": prob,
            "argmax_ids": [argmax],
            "n_answer_tokens": 1,
            "correct_any": correct_any,
            "first_token_ok": argmax == answer_ids[0],
        }

    def answer_probability(self, query: str, answer: str, answers: list[str],
                           lang: str | None = None) -> dict | None:
        """Probability of the gold answer and whether any accepted answer is the argmax fill."""
        if self.family == "gpt":
            return self._gpt_answer_probability(query, answer, answers, lang)
        enc, _ = self.build_inputs(query, answer)
        if enc is None:
            return None
        tp = mask_token_probs(self.model, self.spec, enc.input_ids, enc.attention_mask,
                              enc.mask_positions, enc.target_ids)
        correct_any = False
        for a in dict.fromkeys(answers):
            if not a:
                continue
            cand, _ = self.build_inputs(query, a)
            if cand is None:
                continue
            cand_tp = mask_token_probs(self.model, self.spec, cand.input_ids, cand.attention_mask,
                                       cand.mask_positions, cand.target_ids)
            if cand_tp.argmax_ids == cand.target_ids:
                correct_any = True
                break
        return {
            "p_correct": float(np.prod(tp.probs)),
            "argmax_ids": tp.argmax_ids,
            "n_answer_tokens": enc.n_answer_tokens,
            "correct_any": correct_any,
            "first_token_ok": tp.argmax_ids[0] == enc.target_ids[0],
        }

    def attribute_query(self, query: str, answer: str, lang: str | None = None
                        ) -> tuple[np.ndarray | None, int | None, str | None]:
        """Eq. 4 attribution for one query, shape (n_layers, n_neurons); (None, None, reason) if skipped."""
        if self.family == "gpt":
            prefix_ids, answer_ids, reason = self._gpt_inputs(query, answer, lang)
            if reason is not None:
                return None, None, reason
            if self.gpt_target == "geomean":
                res = gpt_eq4_geomean_attribution(self.model, self.spec, prefix_ids, answer_ids,
                                                  steps=self.steps, row_chunk=self.row_chunk)
            else:
                res = gpt_eq4_attribution(self.model, self.spec, prefix_ids, answer_ids, steps=self.steps,
                                          row_chunk=self.row_chunk, baseline=self.baseline)
            return res.eq4.detach().float().cpu().numpy(), len(answer_ids), None
        enc, reason = self.build_inputs(query, answer)
        if enc is None:
            return None, None, reason
        attribute = (eq4_attribution_per_token_baselines if self.baseline == "per_token"
                     else eq4_attribution)
        res = attribute(self.model, self.spec, enc.input_ids, enc.attention_mask,
                        enc.mask_positions, enc.target_ids, enc.base_positions,
                        steps=self.steps, row_chunk=self.row_chunk)
        return res.eq4.detach().float().cpu().numpy(), enc.n_answer_tokens, None


def run_attribution(saig: SAIG, lang: str, records: list[dict], *, log_path: Path,
                    deadline: float | None = None, limit: int | None = None,
                    usage_fn: Callable[[], int] | None = None,
                    sleep: Callable[[float], None] = time.sleep) -> RunStats:
    """Attribute every unseen fact in md5-sorted order, saving each fact and logging it to log_path."""
    t0 = time.monotonic()
    ordered = sorted(records, key=lambda r: hashlib.md5(r["fact_id"].encode()).hexdigest())
    if limit is not None:
        ordered = ordered[:limit]

    skipped_existing = 0
    computed = 0
    no_kept = 0
    stopped_early = False
    for rec in ordered:
        fact_id = rec["fact_id"]
        if attribution_exists(saig.tag, lang, fact_id):
            skipped_existing += 1
            continue
        if deadline is not None and time.monotonic() > deadline:
            stopped_early = True
            break
        if usage_fn is not None:
            wait_for_disk(usage_fn, sleep=sleep)

        t_fact = time.monotonic()
        answer = rec["answer"]
        answers = rec["answers"]
        rows: list[np.ndarray] = []
        query_meta: list[dict] = []
        skip_reasons: dict[str, int] = {}
        for idx, query in enumerate(rec["queries"]):
            meta = {"idx": idx, "text": query, "kept": False,
                    "skip_reason": None, "n_answer_tokens": None, "p_correct": None,
                    "argmax_ok": None, "first_token_ok": None, "row": None, "scale": None}
            prob = saig.answer_probability(query, answer, answers, lang=lang)
            if prob is None:
                _, meta["skip_reason"] = saig.build_inputs(query, answer)
            else:
                meta["p_correct"] = prob["p_correct"]
                meta["argmax_ok"] = prob["correct_any"]
                meta["first_token_ok"] = prob["first_token_ok"]
                meta["n_answer_tokens"] = prob["n_answer_tokens"]

            attr, n_tok, reason = saig.attribute_query(query, answer, lang=lang)
            if attr is None:
                meta["skip_reason"] = reason
            else:
                rows.append(attr)
                meta["kept"] = True
                meta["row"] = len(rows) - 1
                meta["n_answer_tokens"] = n_tok

            if meta["skip_reason"] is not None:
                skip_reasons[meta["skip_reason"]] = skip_reasons.get(meta["skip_reason"], 0) + 1
            query_meta.append(meta)

        if rows:
            stacked = np.stack(rows, axis=0).astype(np.float32)
        else:
            stacked = np.empty((0, saig.spec.n_layers, saig.spec.n_neurons), dtype=np.float32)
            no_kept += 1
        save_fact(saig.tag, lang, rec, stacked, query_meta)
        if hasattr(usage_fn, "note_written"):
            written = sum(os.path.getsize(q) for q in (
                ATTR_DIR / saig.tag / lang / f"{fact_id}.{VARIANT}.npy",
                PROB_DIR / saig.tag / lang / f"{fact_id}.json") if q.exists())
            usage_fn.note_written(written)

        n_kept = sum(1 for m in query_meta if m["kept"])
        _append_jsonl(log_path, {
            "lang": lang,
            "fact_id": fact_id,
            "n_queries": len(rec["queries"]),
            "n_kept": n_kept,
            "seconds": round(time.monotonic() - t_fact, 3),
            "skip_reasons": skip_reasons,
        })
        computed += 1
        if computed % 50 == 0:
            log.info("%s: %d facts computed (%.1f s elapsed)", lang, computed,
                     time.monotonic() - t0)

    return RunStats(total=len(records), computed=computed, skipped_existing=skipped_existing,
                    no_kept=no_kept, stopped_early=stopped_early,
                    elapsed_s=time.monotonic() - t0)


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _write_atomic(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def save_fact(tag: str, lang: str, record: dict, rows: np.ndarray, query_meta: list[dict]) -> Path:
    """Write the per-fact attribution array (scaled to float16) and then its JSON completion marker."""
    fact_id = record["fact_id"]
    n_rows = rows.shape[0]
    out_dir = ATTR_DIR / tag / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{fact_id}.{VARIANT}.npy"

    if n_rows > 0:
        scale = np.abs(rows).max(axis=(1, 2))
        scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
        stored = (rows / scale[:, None, None]).astype(np.float16)
        _write_atomic(result_path, lambda f: np.save(f, stored))
        for m in query_meta:
            if m["kept"]:
                m["scale"] = float(scale[m["row"]])

    prob_dir = PROB_DIR / tag / lang
    prob_dir.mkdir(parents=True, exist_ok=True)
    prob_path = prob_dir / f"{fact_id}.json"
    payload = {
        "fact_id": fact_id,
        "lang": lang,
        "relation": record["relation"],
        "subject": record["subject"],
        "answer": record["answer"],
        "answers": list(record["answers"]),
        "variant": VARIANT,
        "n_rows": n_rows,
        "queries": query_meta,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=None)
    _write_atomic(prob_path, lambda f: f.write(text.encode("utf-8")))
    return result_path if n_rows > 0 else prob_path


def attribution_exists(model_tag: str, lang: str, fact_id: str) -> bool:
    """True once the JSON completion marker for this (model, lang, fact) is on disk."""
    return (PROB_DIR / model_tag / lang / f"{fact_id}.json").exists()


def load_attributions(model_tag: str, lang: str, fact_id: str, variant: str = VARIANT,
                      *, normalize: str) -> np.ndarray | None:
    """Load the (T, L, N) attribution array with scales restored and optional per-layer normalization."""
    if normalize not in NORMALIZE_MODES:
        raise ValueError(f"normalize must be one of {NORMALIZE_MODES}, got {normalize!r}")
    npy_path = ATTR_DIR / model_tag / lang / f"{fact_id}.{variant}.npy"
    if not npy_path.exists():
        return None
    meta = load_probabilities(model_tag, lang, fact_id)
    if meta is None:
        return None

    arr = np.load(npy_path).astype(np.float32)
    kept = [m for m in meta["queries"] if m["kept"]]
    if kept:
        rows = np.array([m["row"] for m in kept], dtype=np.int64)
        scales = np.array([m["scale"] for m in kept], dtype=np.float32)
        arr[rows] *= scales[:, None, None]

    if normalize == "abs":
        sums = np.abs(arr).sum(axis=-1, keepdims=True)
        arr = np.divide(arr, sums, out=np.zeros_like(arr), where=sums > 0)
    return arr


def load_probabilities(model_tag: str, lang: str, fact_id: str) -> dict | None:
    """Parsed per-fact JSON (queries, probabilities, scales), or None if absent."""
    path = PROB_DIR / model_tag / lang / f"{fact_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_config(saig: SAIG, stage: int, variant: str = VARIANT) -> dict:
    """Describe the model, method and environment so cached attributions can be checked for reuse."""
    import transformers

    try:
        git_sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                 capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_sha = None
    cfg = {
        "model": saig.model_name,
        "tag": saig.tag,
        "revision": model_revision(saig.model),
        "steps": saig.steps,
        "variant": variant,
        "dtype": str(saig.model.dtype),
        "baseline": BASELINE_LABELS[saig.baseline],
        "target": TARGET_LABELS[saig.gpt_target if saig.family == "gpt" else "mean"],
        "stage": stage,
        "git_sha": git_sha,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    if saig.family == "gpt":
        cfg["gpt_target"] = saig.gpt_target
    return cfg


def _verify_legacy_gpt_target(tag: str, requested: str, path: Path) -> None:
    """Legacy GPT configs have no gpt_target; the run's target is the one its tag was built with."""
    recorded = "geomean" if "_geo" in tag else "mean"
    if recorded != requested:
        raise RuntimeError(f"legacy config {path} records target {recorded!r} via its tag, "
                           f"but this run requests {requested!r}")


def ensure_run_config(tag: str, cfg: dict) -> None:
    """Write config.json for this model tag, or raise if the identity fields differ from the stored config."""
    path = ATTR_DIR / tag / "config.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    stored = json.loads(path.read_text(encoding="utf-8"))
    keys = _IDENTITY_KEYS
    if cfg.get("gpt_target") is not None and "gpt_target" not in stored:
        keys = tuple(k for k in _IDENTITY_KEYS if k not in ("target", "gpt_target"))
        _verify_legacy_gpt_target(tag, cfg["gpt_target"], path)
    diffs = [f"{k}: {stored.get(k)!r} -> {cfg.get(k)!r}"
             for k in keys if stored.get(k) != cfg.get(k)]
    if diffs:
        raise RuntimeError(f"run config mismatch with {path}: " + "; ".join(diffs))
    for k in _NON_IDENTITY_KEYS:
        if stored.get(k) != cfg.get(k):
            log.warning("run config %s differs from stored %r -> %r", k, stored.get(k), cfg.get(k))
