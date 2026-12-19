"""Run or resume paired M11 Gazebo trials."""

import argparse
import json
import math
import os
import signal
import subprocess
from contextlib import suppress
from pathlib import Path

_MODES = ("unfiltered", "filtered", "unfiltered-delay", "filtered-delay")
_ROOT = Path(__file__).resolve().parents[1]
# Startup hangs happen before any goal is sent, so the robot never moved.
_BRINGUP_ERRORS = frozenset(
    {
        "Timed out waiting for MCAP subscriptions on the command chain",
        "Timed out waiting for Nav2",
        "Timed out waiting for navigator lifecycle state",
        "Timed out waiting for the navigator to activate",
    }
)
_MAX_BRINGUP_ATTEMPTS = 3


def _launch_command(scenario: dict, mode: str, attempt_dir: Path) -> list[str]:
    """Build the single-trial launch command for a scenario/mode pair."""
    scenario_id = int(scenario["id"])
    spawn_x, spawn_y = scenario["spawn"]
    goal_x, goal_y = scenario["goal"]
    return [
        "ros2",
        "launch",
        "safefilter_ros",
        "tb3_trial.launch.py",
        f"mode:={mode}",
        f"seed:={scenario_id}",
        f"spawn_x:={spawn_x}",
        f"spawn_y:={spawn_y}",
        f"goal_x:={goal_x}",
        f"goal_y:={goal_y}",
        f"runs_dir:={attempt_dir}",
        "record_contacts:=true",
    ]


def _has_completed_manifest(pair_dir: Path) -> bool:
    """Return whether this pair has a terminal manifest; leave all evidence intact.

    A Nav2 bringup failure is retried until it has happened _MAX_BRINGUP_ATTEMPTS times.
    An attempt whose launcher finished (result.json) without a terminal manifest is final:
    the goal may already have been sent before the process group was killed.
    """
    bringup_failures = 0
    for path in pair_dir.rglob("manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        outcome = manifest.get("outcome")
        if outcome not in ("started", "succeeded", "failed"):
            raise ValueError(f"{path}: invalid trial outcome {outcome!r}")
        if outcome == "failed" and manifest.get("error") in _BRINGUP_ERRORS:
            bringup_failures += 1
        elif outcome in ("succeeded", "failed"):
            return True
    for attempt in pair_dir.glob("attempt_*"):
        manifests = [
            json.loads(p.read_text(encoding="utf-8")).get("outcome")
            for p in attempt.rglob("manifest.json")
        ]
        if (attempt / "result.json").exists() and not any(
            outcome in ("succeeded", "failed") for outcome in manifests
        ):
            return True
    return bringup_failures >= _MAX_BRINGUP_ATTEMPTS


def _next_attempt_dir(pair_dir: Path) -> Path:
    attempt_numbers = [
        int(path.name.removeprefix("attempt_"))
        for path in pair_dir.glob("attempt_*")
        if path.is_dir() and path.name.removeprefix("attempt_").isdigit()
    ]
    return pair_dir / f"attempt_{max(attempt_numbers, default=0) + 1:03d}"


def _stop_process_group(process: subprocess.Popen, sig: int) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, sig)


def _run_attempt(command: list[str], attempt_dir: Path, timeout: float, git_sha: str) -> dict:
    attempt_dir.mkdir(parents=True)
    log_path = attempt_dir / "launch.log"
    result_path = attempt_dir / "result.json"
    env = os.environ.copy()
    env["SAFEFILTER_GIT_SHA"] = git_sha
    outcome = "completed"
    error = None
    returncode = None

    with log_path.open("x", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                command,
                cwd=_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            outcome = "crashed"
            error = f"could not start ros2 launch: {exc}"
        else:
            try:
                returncode = process.wait(timeout=timeout)
                if returncode:
                    outcome = "failed"
                    error = f"ros2 launch exited with status {returncode}"
            except subprocess.TimeoutExpired:
                outcome = "timeout"
                error = f"ros2 launch exceeded {timeout:g} seconds"
                _stop_process_group(process, signal.SIGTERM)
                try:
                    returncode = process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    _stop_process_group(process, signal.SIGKILL)
                    returncode = process.wait()

    result = {
        "outcome": outcome,
        "returncode": returncode,
        "error": error,
        "command": command,
    }
    with result_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def _load_scenarios(path: Path) -> list[dict]:
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError(f"{path}: expected a non-empty scenario list")
    ids = []
    for scenario in scenarios:
        if not isinstance(scenario, dict):
            raise ValueError(f"{path}: each scenario must be an object")
        scenario_id = scenario.get("id")
        if type(scenario_id) is not int or scenario_id < 0:
            raise ValueError(f"{path}: scenario IDs must be nonnegative integers")
        if scenario_id in ids:
            raise ValueError(f"{path}: duplicate scenario ID {scenario_id}")
        ids.append(scenario_id)
        for key in ("spawn", "goal", "obstacles"):
            if key not in scenario:
                raise ValueError(f"{path}: scenario {scenario_id} is missing {key}")
    return scenarios


def _source_sha() -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status.strip():
        raise RuntimeError("M11 sweeps require a clean source tree")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    """Run each requested scenario/mode pair once, retaining every attempt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=_ROOT / "configs/m11_scenarios.json")
    parser.add_argument("--modes", nargs="+", choices=_MODES, default=list(_MODES))
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--only", type=int, help="run one scenario ID")
    parser.add_argument("--launch-timeout", type=float, default=300.0)
    args = parser.parse_args()
    if not math.isfinite(args.launch_timeout) or args.launch_timeout <= 0:
        parser.error("--launch-timeout must be positive and finite")

    scenarios = _load_scenarios(args.scenarios)
    if args.only is not None:
        scenarios = [scenario for scenario in scenarios if scenario["id"] == args.only]
        if not scenarios:
            parser.error(f"scenario ID {args.only} is not in {args.scenarios}")

    args.runs_dir = args.runs_dir.resolve()
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    try:
        git_sha = _source_sha()
    except RuntimeError as exc:
        parser.error(str(exc))
    for scenario in scenarios:
        for mode in args.modes:
            pair_dir = args.runs_dir / f"scenario_{scenario['id']:02d}" / mode
            if _has_completed_manifest(pair_dir):
                print(f"skip scenario {scenario['id']} / {mode}: completed manifest exists")
                continue
            attempt_dir = _next_attempt_dir(pair_dir)
            command = _launch_command(scenario, mode, attempt_dir)
            result = _run_attempt(command, attempt_dir, args.launch_timeout, git_sha)
            print(
                f"scenario {scenario['id']} / {mode}: {result['outcome']}"
                + (f" ({result['error']})" if result["error"] else "")
            )


if __name__ == "__main__":
    main()
