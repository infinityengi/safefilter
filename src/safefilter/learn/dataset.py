"""Ground-truth racing transitions and episode-wise dataset utilities."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from safefilter.models.dynamic_bicycle import DynamicBicycle
from safefilter.sim.plant import RacingPlant
from safefilter.types import FloatArray

CONTROL_DT_S = 0.02
INPUT_COLUMNS = ("v_x", "v_y", "omega", "drive_force_n", "actual_steer_rad")
TARGET_COLUMNS = ("residual_v_x", "residual_v_y", "residual_omega")


@dataclass(frozen=True)
class ResidualDataset:
    """Residual inputs ``(N, 5)``, targets ``(N, 3)`` and episode IDs ``(N,)``."""

    inputs: FloatArray
    targets: FloatArray
    episode_ids: NDArray[np.int64]


def residual_transition(
    plant: RacingPlant, prior: DynamicBicycle, state: FloatArray, command: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return features ``(5,)``, residual ``(3,)`` and next plant state ``(7,)``.

    Features use the ground-truth pre-step ``(v_x, v_y, yaw_rate)``, applied rear
    force after traction clipping, and actual pre-step steering (not the command).
    The target is the next true plant velocity vector after ten 500 Hz substeps
    minus the Pacejka prior's velocity vector stepped from the same true state
    over 20 ms with the applied force and pre-step steering held constant.
    """
    # Use the plant's own force limits rather than duplicating its traction model.
    drive_force = np.clip(command[0], -plant._brake_limit_n, plant._drive_limit_n)
    applied = np.array([drive_force, state[6]], dtype=np.float64)
    features = np.concatenate((state[3:6], applied))
    nominal = prior.step(state[:6], applied, CONTROL_DT_S)
    next_state = state
    for _ in range(round(CONTROL_DT_S / plant.dt_s)):
        next_state = plant.step(next_state, command)
    return features, next_state[3:6] - nominal[3:6], next_state


def split_episodes(
    episode_ids: NDArray[np.int64], *, calibration_fraction: float, seed: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return train and calibration row indices, keeping source order within each.

    Select a seeded, shuffled prefix of whole episodes whose transition count
    is nearest the requested fraction, with at least one episode per split.
    """
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between 0 and 1")
    if episode_ids.ndim != 1:
        raise ValueError("episode_ids must be one-dimensional")
    ids, counts = np.unique(episode_ids, return_counts=True)
    if len(ids) < 2:
        raise ValueError("splitting requires at least two episodes")
    order = np.random.default_rng(seed).permutation(len(ids))
    cumulative = np.cumsum(counts[order[:-1]])
    cut = int(np.argmin(np.abs(cumulative - calibration_fraction * len(episode_ids)))) + 1
    calibration = np.isin(episode_ids, ids[order[:cut]])
    return np.flatnonzero(~calibration), np.flatnonzero(calibration)


def load_dataset(path: Path | str) -> ResidualDataset:
    """Read one Parquet split into NumPy arrays (requires the bench extra, not torch)."""
    import pyarrow.parquet as pq

    columns = (*INPUT_COLUMNS, *TARGET_COLUMNS, "episode_id")
    table = pq.read_table(path, columns=list(columns))
    if any(table[name].null_count for name in columns):
        raise ValueError("dataset columns must not contain nulls")

    def matrix(names: tuple[str, ...]) -> FloatArray:
        return np.asarray(
            np.column_stack([table[name].to_numpy() for name in names]), dtype=np.float64
        )

    return ResidualDataset(
        matrix(INPUT_COLUMNS),
        matrix(TARGET_COLUMNS),
        np.asarray(table["episode_id"].to_numpy(), dtype=np.int64),
    )
