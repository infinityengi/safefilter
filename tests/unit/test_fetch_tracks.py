import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "fetch_tracks.py"
CSV = b"x,y\n1,2\n"
TRACK = "Spielberg.csv"
SHA256 = "81bf9fa83c6f7f151bd491a98cd7d933de3965289e3ebd77c6c425f7eaa16392"


def _load_fetcher(source: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_tracks", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BASE_URL = source.as_uri()
    module.TRACK_SHA256 = {TRACK: SHA256}
    return module


def test_fetch_reuses_verified_csv_without_downloading(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    upstream = source / TRACK
    upstream.write_bytes(CSV)
    fetcher = _load_fetcher(source)
    destination = tmp_path / "data" / "tracks"

    fetcher.fetch_tracks(destination)
    assert (destination / TRACK).read_bytes() == CSV

    upstream.unlink()
    fetcher.fetch_tracks(destination)
    assert (destination / TRACK).read_bytes() == CSV


def test_fetch_rejects_tampered_cached_csv(tmp_path: Path) -> None:
    fetcher = _load_fetcher(tmp_path / "offline-source")
    cached = tmp_path / TRACK
    cached.write_bytes(b"tampered")

    with pytest.raises(ValueError, match=r"Spielberg\.csv.*SHA256 mismatch"):
        fetcher.fetch_tracks(tmp_path)

    assert cached.read_bytes() == b"tampered"


def test_fetch_does_not_store_bad_download(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / TRACK).write_bytes(b"bad download")
    fetcher = _load_fetcher(source)
    destination = tmp_path / "tracks"

    with pytest.raises(ValueError, match=r"Spielberg\.csv.*SHA256 mismatch"):
        fetcher.fetch_tracks(destination)

    assert not (destination / TRACK).exists()
