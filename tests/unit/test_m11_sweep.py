import json
from pathlib import Path

import pytest


@pytest.fixture
def sweep(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import m11_sweep

    return m11_sweep


def test_sweep_command_uses_scenario_pose_and_records_contacts(sweep, tmp_path: Path) -> None:
    scenario = {
        "id": 7,
        "spawn": [0.63, 0.46],
        "goal": [-1.53, 0.53],
    }
    command = sweep._launch_command(scenario, "filtered-delay", tmp_path / "attempt_001")
    assert "mode:=filtered-delay" in command
    assert "seed:=7" in command
    assert "spawn_x:=0.63" in command
    assert "spawn_y:=0.46" in command
    assert "goal_x:=-1.53" in command
    assert "goal_y:=0.53" in command
    assert "record_contacts:=true" in command
    assert any(arg.startswith("runs_dir:=") for arg in command)


@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_sweep_does_not_repeat_a_completed_manifest(sweep, tmp_path: Path, outcome: str) -> None:
    trial = tmp_path / "attempt_001" / "trial"
    trial.mkdir(parents=True)
    (trial / "manifest.json").write_text(json.dumps({"outcome": outcome}), encoding="utf-8")
    assert sweep._has_completed_manifest(tmp_path)


def test_sweep_retries_an_interrupted_attempt_without_deleting_it(sweep, tmp_path: Path) -> None:
    trial = tmp_path / "attempt_001" / "trial"
    trial.mkdir(parents=True)
    manifest = trial / "manifest.json"
    manifest.write_text(json.dumps({"outcome": "started"}), encoding="utf-8")
    assert not sweep._has_completed_manifest(tmp_path)
    assert manifest.exists()


def _write_attempt(pair: Path, number: int, manifest: dict) -> Path:
    trial = pair / f"attempt_{number:03d}" / "trial"
    trial.mkdir(parents=True)
    path = trial / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "error",
    [
        "Timed out waiting for the navigator to activate",
        "Timed out waiting for MCAP subscriptions on the command chain",
    ],
)
def test_sweep_retries_a_nav2_bringup_failure_and_keeps_it(
    sweep, tmp_path: Path, error: str
) -> None:
    failed = _write_attempt(tmp_path, 1, {"outcome": "failed", "error": error})
    assert not sweep._has_completed_manifest(tmp_path)
    assert failed.exists()


def test_sweep_bringup_retries_are_capped(sweep, tmp_path: Path) -> None:
    error = {"outcome": "failed", "error": "Timed out waiting for the navigator to activate"}
    for number in range(1, sweep._MAX_BRINGUP_ATTEMPTS + 1):
        _write_attempt(tmp_path, number, error)
    assert sweep._has_completed_manifest(tmp_path)


def test_sweep_does_not_retry_a_failure_after_the_goal_was_sent(sweep, tmp_path: Path) -> None:
    _write_attempt(
        tmp_path, 1, {"outcome": "failed", "error": "Timed out waiting for navigation result"}
    )
    assert sweep._has_completed_manifest(tmp_path)


def test_sweep_does_not_retry_a_launch_killed_with_a_started_manifest(
    sweep, tmp_path: Path
) -> None:
    _write_attempt(tmp_path, 1, {"outcome": "started"})
    (tmp_path / "attempt_001" / "result.json").write_text(
        json.dumps({"outcome": "timeout"}), encoding="utf-8"
    )
    assert sweep._has_completed_manifest(tmp_path)


def test_sweep_refuses_to_launch_from_a_dirty_source_tree(sweep, monkeypatch) -> None:
    from types import SimpleNamespace

    responses = iter(
        [SimpleNamespace(stdout=" M tracked.py\n"), SimpleNamespace(stdout="abc123\n")]
    )
    monkeypatch.setattr(sweep.subprocess, "run", lambda *args, **kwargs: next(responses))
    with pytest.raises(RuntimeError, match="clean source tree"):
        sweep._source_sha()
