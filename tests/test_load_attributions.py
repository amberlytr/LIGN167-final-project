import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakn import attribution  # noqa: E402


def test_normalize_is_required():
    with pytest.raises(TypeError):
        attribution.load_attributions("m", "en", "f")


def test_normalize_rejects_unknown_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(attribution, "ATTR_DIR", tmp_path)
    with pytest.raises(ValueError):
        attribution.load_attributions("m", "en", "f", normalize="bogus")
