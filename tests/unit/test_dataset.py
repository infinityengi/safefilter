import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from safefilter.models.dynamic_bicycle import DynamicBicycle
from safefilter.sim.plant import PlantParams, RacingPlant


@pytest.mark.parametrize(("requested_force", "bound"), [(50_000.0, "drive"), (-50_000.0, "brake")])
def test_residual_uses_ground_truth_and_applied_inputs(requested_force: float, bound: str) -> None:
    from safefilter.learn.dataset import residual_transition

    params = PlantParams(mass_kg=1400.0, friction=0.5)
    plant = RacingPlant(params)
    prior = DynamicBicycle()
    state = np.array([3.0, -2.0, 0.3, 12.0, -0.5, 0.2, 0.04])
    command = np.array([requested_force, 0.22])
    # Axles are 1.25 m front, 1.45 m rear; CG height is 0.50 m.
    grip = params.friction * params.mass_kg * 9.81 * 1.25 / 2.70
    transfer = params.friction * 0.50 / 2.70
    force = grip / (1 - transfer) if bound == "drive" else -grip / (1 + transfer)
    manual = state.copy()
    for _ in range(10):
        manual = plant.step(manual, command)
    nominal = prior.step(state[:6], np.array([force, 0.04]), 0.02)

    inputs, target, next_state = residual_transition(plant, prior, state, command)

    np.testing.assert_allclose(inputs, [12.0, -0.5, 0.2, force, 0.04])
    np.testing.assert_allclose(next_state, manual)
    np.testing.assert_allclose(target, manual[3:6] - nominal[3:6])


def test_episode_split_preserves_complete_episodes_and_row_order() -> None:
    from safefilter.learn.dataset import split_episodes

    episodes = np.array([1, 2, 3, 4, 1, 2, 5, 6, 3, 4])
    train, calibration = split_episodes(episodes, calibration_fraction=0.3, seed=3)

    np.testing.assert_array_equal(np.sort(np.r_[train, calibration]), np.arange(len(episodes)))
    assert set(episodes[train]).isdisjoint(episodes[calibration])
    assert 2 <= len(calibration) <= 4
    np.testing.assert_array_equal(train, np.sort(train))
    np.testing.assert_array_equal(calibration, np.sort(calibration))
    with pytest.raises(ValueError, match="two episodes"):
        split_episodes(np.ones(6, dtype=np.int64), calibration_fraction=0.3, seed=3)


@pytest.mark.bench
def test_collection_is_reproducible_and_keeps_ood_out_of_splits(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    from safefilter.learn.dataset import load_dataset

    tracks = tmp_path / "tracks"
    tracks.mkdir()
    angle = np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
    for name, radius in (("Spielberg", 80), ("Hockenheim", 100), ("Nuerburgring", 120)):
        rows = np.column_stack(
            (radius * np.cos(angle), radius * np.sin(angle), np.full((48, 2), 8))
        )
        np.savetxt(tracks / f"{name}.csv", rows, delimiter=",")
    for name in ("first", "second"):
        subprocess.run(
            [
                sys.executable,
                "benchmarks/collect_data.py",
                f"output_dir={tmp_path / name}",
                f"track_dir={tracks}",
                "n_transitions=200",
                "n_ood_transitions=25",
                "episode_steps=20",
                "seed=42",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
        )

    seen: set[int] = set()
    regimes: list[str] = []
    for name in ("train", "calibration", "ood_hockenheim", "ood_nuerburgring", "ood_wet"):
        first = tmp_path / "first" / f"{name}.parquet"
        second = tmp_path / "second" / first.name
        assert (
            hashlib.sha256(first.read_bytes()).digest()
            == hashlib.sha256(second.read_bytes()).digest()
        )
        dataset = load_dataset(first)
        assert len(dataset.episode_ids) > 0
        assert seen.isdisjoint(dataset.episode_ids)
        seen.update(dataset.episode_ids)
        assert dataset.inputs.shape == (len(dataset.episode_ids), 5)
        assert dataset.targets.shape == (len(dataset.episode_ids), 3)
        assert np.isfinite(dataset.inputs).all()
        assert np.isfinite(dataset.targets).all()
        if not name.startswith("ood"):
            regimes.extend(pq.read_table(first, columns=["regime"])["regime"].to_pylist())
        else:
            assert len(dataset.episode_ids) == 25
        if name == "ood_wet":
            assert set(pq.read_table(first, columns=["friction"])["friction"].to_pylist()) == {0.5}

    assert len(regimes) == 200
    for mode, fraction in (("nominal", 0.5), ("excitation", 0.3), ("friction", 0.2)):
        assert regimes.count(mode) / len(regimes) == pytest.approx(fraction, abs=0.02)
