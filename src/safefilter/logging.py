"""Deterministic step logs and run provenance for offline evaluation."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import numpy as np

from safefilter.types import FilterMode, ReasonCode

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

_DATA_FIELDS = (
    "step",
    "mode",
    "reason",
    "intervened",
    "intervention_norm",
    "solver_status",
    "min_certainty",
    "off_track",
    "progress_m",
    "s_m",
    "n_m",
    "speed_mps",
)
_TIMING_FIELDS = ("step", "solve_time_s", "total_time_s")


@dataclass(frozen=True, slots=True)
class StepRecord:
    """Scalar diagnostics for a simulation or control step, indexed from zero.

    Racing diagnostics describe the true plant after the step; ``progress_m`` is
    the signed arc-length gain since the preceding state.
    """

    step: int
    mode: FilterMode
    reason: ReasonCode
    intervened: bool
    intervention_norm: float
    solver_status: int
    min_certainty: float
    solve_time_s: float
    total_time_s: float
    off_track: bool = False
    progress_m: float = np.nan
    s_m: float = np.nan
    n_m: float = np.nan
    speed_mps: float = np.nan


@dataclass(frozen=True)
class RunManifest:
    """Provenance accompanying each Parquet file in a run."""

    git_sha: str
    dirty: bool
    resolved_config: dict[str, object]
    uv_lock_sha256: str
    seeds: dict[str, int | Sequence[int]]
    acados_version: str
    host: dict[str, str]

    @classmethod
    def capture(
        cls,
        repo_root: Path,
        resolved_config: Mapping[str, object],
        seeds: Mapping[str, int | Sequence[int]],
    ) -> RunManifest:
        """Capture provenance from a checkout and JSON-compatible run inputs."""

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args], cwd=repo_root, check=True, capture_output=True, text=True
            ).stdout.strip()

        try:
            acados_version = version("acados_template")
        except PackageNotFoundError:
            acados_version = "absent"

        with (repo_root / "uv.lock").open("rb") as lock:
            lock_hash = hashlib.file_digest(lock, "sha256").hexdigest()
        return cls(
            git_sha=git("rev-parse", "HEAD"),
            dirty=bool(git("status", "--porcelain", "--untracked-files=normal")),
            resolved_config=dict(resolved_config),
            uv_lock_sha256=lock_hash,
            seeds=dict(seeds),
            acados_version=acados_version,
            host={
                "node": platform.node(),
                "system": platform.system(),
                "machine": platform.machine(),
                "python": platform.python_version(),
            },
        )

    def write(self, path: Path) -> None:
        """Write the manifest as JSON."""
        contents = json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False)
        path.write_text(contents + "\n", encoding="utf-8")


class StepRecordRingBuffer:
    """Keep the latest ``capacity`` records in preallocated NumPy columns."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._next = 0
        self._size = 0
        reason_width = max(len(reason.value) for reason in ReasonCode)
        self._columns: dict[str, NDArray[np.generic]] = {
            "step": np.empty(capacity, dtype=np.int64),
            "mode": np.empty(capacity, dtype=np.int8),
            "reason": np.empty(capacity, dtype=f"U{reason_width}"),
            "intervened": np.empty(capacity, dtype=np.bool_),
            "intervention_norm": np.empty(capacity, dtype=np.float64),
            "solver_status": np.empty(capacity, dtype=np.int64),
            "min_certainty": np.empty(capacity, dtype=np.float64),
            "solve_time_s": np.empty(capacity, dtype=np.float64),
            "total_time_s": np.empty(capacity, dtype=np.float64),
            "off_track": np.empty(capacity, dtype=np.bool_),
            "progress_m": np.empty(capacity, dtype=np.float64),
            "s_m": np.empty(capacity, dtype=np.float64),
            "n_m": np.empty(capacity, dtype=np.float64),
            "speed_mps": np.empty(capacity, dtype=np.float64),
        }

    def append(self, record: StepRecord) -> None:
        """Copy a record into the next slot without allocating arrays or doing I/O."""
        i = self._next
        columns = self._columns
        columns["step"][i] = record.step
        columns["mode"][i] = record.mode.value
        columns["reason"][i] = record.reason.value
        columns["intervened"][i] = record.intervened
        columns["intervention_norm"][i] = record.intervention_norm
        columns["solver_status"][i] = record.solver_status
        columns["min_certainty"][i] = record.min_certainty
        columns["solve_time_s"][i] = record.solve_time_s
        columns["total_time_s"][i] = record.total_time_s
        columns["off_track"][i] = record.off_track
        columns["progress_m"][i] = record.progress_m
        columns["s_m"][i] = record.s_m
        columns["n_m"][i] = record.n_m
        columns["speed_mps"][i] = record.speed_mps
        self._next = (i + 1) % self._capacity
        if self._size < self._capacity:
            self._size += 1

    def flush(self, path: Path, manifest: RunManifest) -> None:
        """Write a chronological snapshot, separate timing Parquet and two JSON sidecars.

        ``run.parquet`` produces ``run.timing.parquet`` and a ``.manifest.json`` sidecar
        for each file. Only the main Parquet file is suitable for reproducibility hashes.
        Flushing does not clear the buffer.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        start = (self._next - self._size) % self._capacity
        end = start + self._size
        arrays = {}
        for name, column in self._columns.items():
            values = column[start:end]
            if end > self._capacity:
                values = np.concatenate((values, column[: end - self._capacity]))
            if name == "reason":
                arrays[name] = pa.array(values.tolist(), type=pa.string())
            else:
                arrays[name] = pa.array(values)

        timing_path = path.with_suffix(".timing.parquet")
        for output, fields in ((path, _DATA_FIELDS), (timing_path, _TIMING_FIELDS)):
            table = pa.Table.from_arrays([arrays[name] for name in fields], names=list(fields))
            pq.write_table(table, output, compression="zstd", compression_level=3)
            manifest.write(output.with_suffix(".manifest.json"))
