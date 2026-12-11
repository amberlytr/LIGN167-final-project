import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lakn.attribution import MIN_FREE_BYTES, HOME_QUOTA_BYTES, tree_bytes, wait_for_disk  # noqa: E402

GB = 1024**3


def test_no_pause_when_enough_free(caplog):
    calls = []
    sleeps = []
    with caplog.at_level(logging.WARNING):
        pauses = wait_for_disk(lambda: calls.append(1) or 5 * GB, sleep=sleeps.append)
    assert pauses == 0
    assert sleeps == []
    assert "paused: low disk" not in caplog.text


def test_pauses_until_streaming_frees_space(caplog):
    usage = iter([9.5 * GB, 9.5 * GB, 9.5 * GB, 8.0 * GB])
    last = {"v": 8.0 * GB}

    def usage_fn():
        try:
            last["v"] = next(usage)
        except StopIteration:
            pass
        return last["v"]

    sleeps = []
    with caplog.at_level(logging.WARNING):
        pauses = wait_for_disk(usage_fn, sleep=sleeps.append, poll_s=300.0)
    assert pauses >= 1
    assert sleeps == [300.0] * pauses
    assert "paused: low disk" in caplog.text
    assert HOME_QUOTA_BYTES - last["v"] >= MIN_FREE_BYTES


def test_threshold_is_free_space_not_usage(caplog):
    sleeps = []
    free_exact = HOME_QUOTA_BYTES - MIN_FREE_BYTES
    with caplog.at_level(logging.WARNING):
        pauses = wait_for_disk(lambda: free_exact, sleep=sleeps.append)
    assert pauses == 0


def test_tree_bytes_sums_regular_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"x" * 1000)
    (tmp_path / "y.bin").write_bytes(b"y" * 234)
    expected = sum(f.stat().st_blocks * 512 for f in (tmp_path / "a" / "x.bin", tmp_path / "y.bin"))
    assert tree_bytes(tmp_path) == expected


def test_symlink_counted_once(tmp_path):
    blob = tmp_path / "blobs" / "big.bin"
    blob.parent.mkdir()
    blob.write_bytes(b"z" * 300_000)
    snap = tmp_path / "snapshots" / "rev"
    snap.mkdir(parents=True)
    (snap / "pytorch_model.bin").symlink_to(blob)
    once = tree_bytes(tmp_path)
    assert once == blob.stat().st_blocks * 512
    assert once < 2 * 300_000


def test_throttled_usage_walks_at_most_once_per_ttl():
    from lakn.attribution import ThrottledUsage
    now = {"t": 0.0}
    walks = []
    reader = ThrottledUsage(lambda: walks.append(1) or 1000, ttl=60.0, clock=lambda: now["t"])
    assert reader() == 1000 and len(walks) == 1
    now["t"] = 30.0
    assert reader() == 1000 and len(walks) == 1
    now["t"] = 61.0
    assert reader() == 1000 and len(walks) == 2


def test_throttled_usage_adds_bytes_written_since_walk():
    from lakn.attribution import ThrottledUsage
    now = {"t": 0.0}
    reader = ThrottledUsage(lambda: 1000, ttl=60.0, clock=lambda: now["t"])
    assert reader() == 1000
    reader.note_written(250)
    now["t"] = 10.0
    assert reader() == 1250
    now["t"] = 61.0
    assert reader() == 1000
