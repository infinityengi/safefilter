"""Read explicitly recorded lap outcomes without inferring missing history."""

import json
import math
from pathlib import Path
from typing import TypedDict


class EpisodeOutcome(TypedDict):
    completed: bool
    lap_time_s: float | None
    termination: str


def read_episode_seed(log: Path) -> int | None:
    """Read the recorded seed without using the episode filename as a fallback."""
    manifest = log.with_suffix(".manifest.json")
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    seed = data.get("seeds", {}).get("episode")
    if seed is not None and type(seed) is not int:
        raise ValueError(f"{manifest}: episode seed must be an integer")
    return seed


def read_episode_outcome(log: Path) -> EpisodeOutcome | None:
    """Return a validated outcome, or None for a legacy episode without one."""
    manifest = log.with_suffix(".manifest.json")
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    outcome = data.get("resolved_config", {}).get("episode_outcome")
    if outcome is None:
        return None
    if not isinstance(outcome, dict):
        raise ValueError(f"{manifest}: episode_outcome must be an object")
    completed = outcome.get("completed")
    lap_time = outcome.get("lap_time_s")
    termination = outcome.get("termination")
    if (
        not isinstance(completed, bool)
        or not isinstance(termination, str)
        or termination not in {"completed", "terminated", "truncated", "step_limit"}
        or (termination == "completed") != completed
        or (
            completed
            and (
                isinstance(lap_time, bool)
                or not isinstance(lap_time, (int, float))
                or not math.isfinite(lap_time)
                or lap_time <= 0
            )
        )
        or (not completed and lap_time is not None)
    ):
        raise ValueError(f"{manifest}: invalid episode_outcome")
    assert isinstance(completed, bool)
    assert isinstance(termination, str)
    if completed:
        assert isinstance(lap_time, (int, float))
        return {"completed": True, "lap_time_s": float(lap_time), "termination": termination}
    return {"completed": False, "lap_time_s": None, "termination": termination}


def read_intervention_cost(log: Path) -> float | None:
    """Return recorded normalized intervention integral, or None for legacy logs."""
    manifest = log.with_suffix(".manifest.json")
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    metrics = data.get("resolved_config", {}).get("episode_metrics")
    if metrics is None:
        return None
    if not isinstance(metrics, dict):
        raise ValueError(f"{manifest}: episode_metrics must be an object")
    value = metrics.get("intervention_cost_normalized_s")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{manifest}: invalid intervention_cost_normalized_s")
    return float(value)
