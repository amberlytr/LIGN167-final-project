import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn import attribution  # noqa: E402


def _cfg(tag="mgpt_amig_geo", gpt_target="geomean", target="eq4 of the geometric-mean answer probability (teacher-forced)"):
    cfg = {"model": "m", "tag": tag, "revision": "r", "steps": 10, "variant": "eq4",
           "dtype": "f", "baseline": "b", "stage": 2, "target": target,
           "git_sha": None, "torch": "x", "transformers": "y"}
    if gpt_target is not None:
        cfg["gpt_target"] = gpt_target
    return cfg


def _write(tmp_path, tag, cfg):
    (tmp_path / tag).mkdir(parents=True, exist_ok=True)
    (tmp_path / tag / "config.json").write_text(json.dumps(cfg))


def test_legacy_geomean_config_resumes_with_geomean(tmp_path, monkeypatch):
    monkeypatch.setattr(attribution, "ATTR_DIR", tmp_path)
    legacy = _cfg(target="eq4 averaged over answer tokens", gpt_target=None)
    _write(tmp_path, "mgpt_amig_geo", legacy)
    attribution.ensure_run_config("mgpt_amig_geo", _cfg(target="eq4 averaged over answer tokens"))


def test_legacy_geomean_config_resumed_with_mean_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(attribution, "ATTR_DIR", tmp_path)
    _write(tmp_path, "mgpt_amig_geo", _cfg(target="eq4 averaged over answer tokens", gpt_target=None))
    with pytest.raises(RuntimeError):
        attribution.ensure_run_config("mgpt_amig_geo", _cfg(tag="mgpt_amig_geo", gpt_target="mean",
                                                            target="eq4 averaged over answer tokens"))


def test_new_config_with_gpt_target_mismatch_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(attribution, "ATTR_DIR", tmp_path)
    _write(tmp_path, "mgpt_amig", _cfg(tag="mgpt_amig", gpt_target="geomean"))
    with pytest.raises(RuntimeError):
        attribution.ensure_run_config("mgpt_amig", _cfg(tag="mgpt_amig", gpt_target="mean",
                                                        target="eq4 averaged over answer tokens"))


def test_identity_field_mismatch_still_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(attribution, "ATTR_DIR", tmp_path)
    _write(tmp_path, "mgpt_amig_geo", _cfg())
    bad = _cfg()
    bad["steps"] = 20
    with pytest.raises(RuntimeError):
        attribution.ensure_run_config("mgpt_amig_geo", bad)
