from pathlib import Path

import numpy as np
import pytest

from safefilter.models import Track


@pytest.mark.parametrize("repeat_start", [False, True])
def test_widths_match_csv_at_knots(tmp_path: Path, repeat_start: bool) -> None:
    path = tmp_path / "track.csv"
    path.write_text(
        "x_m,y_m,w_tr_right_m,w_tr_left_m\n"
        "10,0,1,2\n0,10,3,4\n-10,0,5,6\n0,-10,7,8\n" + ("10,0,1,2\n" if repeat_start else "")
    )
    track = Track.from_csv(path)
    for i, widths in enumerate(((1, 2), (3, 4), (5, 6), (7, 8))):
        assert track.widths(float(track.s_knots_m[i])) == widths
    assert track.widths(track.length_m) == (1, 2)


def test_signed_curvature_and_left_normal_at_lap_seam(tmp_path: Path) -> None:
    path = tmp_path / "track.csv"
    path.write_text(
        "# x_m,y_m,w_tr_right_m,w_tr_left_m\n10,0,2,2\n0,10,2,2\n-10,0,2,2\n0,-10,2,2\n"
    )
    track = Track.from_csv(path)
    length = track.length_m
    assert track.frenet_to_cartesian(0, 1, 0) == pytest.approx((9, 0, np.pi / 2))
    assert track.frenet_to_cartesian(length, 1, 0) == track.frenet_to_cartesian(0, 1, 0)
    assert track.curvature(0) == pytest.approx(2 / 15)
    assert track.curvature(length - 1e-5) == pytest.approx(track.curvature(1e-5), abs=1e-7)
    origin = np.array(track.frenet_to_cartesian(0, 0, 0)[:2])
    before = np.array(track.frenet_to_cartesian(length - 1e-5, 0, 0)[:2])
    assert np.linalg.norm(origin - before) == pytest.approx(1e-5, abs=1e-9)


def test_rejects_repeated_consecutive_points(tmp_path: Path) -> None:
    path = tmp_path / "track.csv"
    path.write_text("0,0,2,2\n10,0,2,2\n10,0,2,2\n0,10,2,2\n")
    with pytest.raises(ValueError, match="consecutive"):
        Track.from_csv(path)


def test_spielberg_widths_match_csv_at_every_knot() -> None:
    path = Path(__file__).resolve().parents[2] / "data/tracks/Spielberg.csv"
    if not path.is_file():
        pytest.skip("Spielberg track data not fetched")
    track = Track.from_csv(path)
    expected = np.loadtxt(path, delimiter=",")[:, 2:]
    actual = [track.widths(float(s)) for s in track.s_knots_m[:-1]]
    np.testing.assert_array_equal(actual, expected)
