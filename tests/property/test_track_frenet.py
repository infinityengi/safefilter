from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from safefilter.models import Track

SPIELBERG = Path(__file__).resolve().parents[2] / "data/tracks/Spielberg.csv"


@pytest.fixture(
    scope="module",
    params=[
        "oval",
        pytest.param(
            "spielberg",
            marks=pytest.mark.skipif(
                not SPIELBERG.is_file(), reason="Spielberg track data not fetched"
            ),
        ),
    ],
)
def track(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Track:
    if request.param == "spielberg":
        return Track.from_csv(SPIELBERG)
    path = tmp_path_factory.mktemp("track") / "oval.csv"
    theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    np.savetxt(
        path,
        np.column_stack(
            (30 * np.cos(theta), 15 * np.sin(theta), np.full_like(theta, 2), np.full_like(theta, 3))
        ),
        delimiter=",",
    )
    return Track.from_csv(path)


@given(
    lap=st.floats(-2, 2),
    n=st.floats(-1.5, 1.5),
    mu=st.floats(-np.pi, np.pi),
)
@example(lap=-1e-9, n=-1.5, mu=2.9)
@example(lap=1, n=1.5, mu=-2.9)
def test_frenet_round_trip(track: Track, lap: float, n: float, mu: float) -> None:
    length = track.length_m
    s = lap * length
    pose = track.frenet_to_cartesian(s, n, mu)
    recovered_s, recovered_n, recovered_mu = track.cartesian_to_frenet(*pose)
    assert 0 <= recovered_s < length
    assert abs((recovered_s - s + length / 2) % length - length / 2) < 1e-3
    assert abs(recovered_n - n) < 1e-3
    assert abs((recovered_mu - mu + np.pi) % (2 * np.pi) - np.pi) < 1e-3
