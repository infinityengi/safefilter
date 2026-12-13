"""Fetch the pinned TUMFTM track CSVs (LGPL-3.0) without vendoring them."""

import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

COMMIT = "e59595d1f3573b30d1ded6a08984935b957688e0"
BASE_URL = f"https://raw.githubusercontent.com/TUMFTM/racetrack-database/{COMMIT}/tracks"
TRACK_SHA256 = {
    "Spielberg.csv": "277b2854c4323021b10b6b63ebfe6a6cc971f494c0728202e910d67d7d65dc8c",
    "Hockenheim.csv": "5eb6b7d8ff7b9fc905b38caed9a65d8e76e4bd7af5af9ba82aecdf4a6e0eacc5",
    "Nuerburgring.csv": "9fea2a9daa25311bb251be416140b6c55cb2e53bb4f69c28f512fbfce25a3f87",
    "Catalunya.csv": "8d6dc9d50e98bdecd818cb880a4b12bb5cec25d699a6b774e0b593c0f8a9da5e",
}


def fetch_tracks(destination: Path) -> None:
    """Fetch missing tracks and verify both cached and downloaded bytes."""
    destination.mkdir(parents=True, exist_ok=True)
    for filename, expected in TRACK_SHA256.items():
        path = destination / filename
        cached = path.exists()
        data: bytes
        if cached:
            data = path.read_bytes()
        else:
            with urlopen(f"{BASE_URL}/{filename}", timeout=15) as response:
                data = response.read()

        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            source = "cached file" if cached else "download"
            raise ValueError(
                f"{path}: SHA256 mismatch ({source}); expected {expected}, got {actual}"
            )

        if not cached:
            path.write_bytes(data)
        print(f"{filename}: {'verified cached file' if cached else 'downloaded and verified'}")


if __name__ == "__main__":
    try:
        fetch_tracks(Path(__file__).resolve().parents[1] / "data" / "tracks")
    except (OSError, ValueError) as exc:
        sys.exit(f"Track fetch failed: {exc}")
