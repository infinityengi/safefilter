"""Count hard infeasibility separately from other recorded solver outcomes."""

from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyarrow as pa


class SolverStatusCounts(TypedDict):
    solver_status_steps: int
    hard_infeasible_steps: int
    other_nonzero_status_steps: int


class SolverStatusSummary(SolverStatusCounts):
    hard_infeasible_rate: float | None


def count_solver_statuses(table: pa.Table, path: Path) -> SolverStatusCounts:
    """Count statuses without treating absent legacy columns as success."""
    if "solver_status" not in table.column_names:
        return SolverStatusCounts(
            solver_status_steps=0, hard_infeasible_steps=0, other_nonzero_status_steps=0
        )
    values = table["solver_status"]
    if not pa.types.is_integer(values.type) or values.null_count:
        raise ValueError(f"{path}: solver_status must contain non-null integers")
    statuses = values.to_numpy()
    hard = int(np.count_nonzero((statuses == 4) | (statuses == 9)))
    return SolverStatusCounts(
        solver_status_steps=len(statuses),
        hard_infeasible_steps=hard,
        other_nonzero_status_steps=int(np.count_nonzero(statuses)) - hard,
    )


def pool_solver_statuses(counts: Iterable[SolverStatusCounts]) -> SolverStatusSummary:
    steps, hard, other = 0, 0, 0
    for episode in counts:
        steps += episode["solver_status_steps"]
        hard += episode["hard_infeasible_steps"]
        other += episode["other_nonzero_status_steps"]
    return SolverStatusSummary(
        solver_status_steps=steps,
        hard_infeasible_steps=hard,
        other_nonzero_status_steps=other,
        hard_infeasible_rate=hard / steps if steps else None,
    )
