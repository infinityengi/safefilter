"""Run one exact-model pendulum episode with and without the predictive safety filter."""

from pathlib import Path
from time import monotonic

import numpy as np

from safefilter import FilterConfig, SafetyFilter
from safefilter.backup import PENDULUM_TERMINAL_SET, PendulumLQR
from safefilter.constraints import BoxConstraints
from safefilter.models import Pendulum
from safefilter.solvers import AcadosSolverBackend
from safefilter.types import FloatArray

DT_S = 0.02
EPISODE_STEPS = 120
TORQUE_LIMIT_NM = 0.7
ANGLE_MIN_RAD, ANGLE_MAX_RAD = np.deg2rad([-90.0, 190.0])


def bang_bang(seed: int) -> FloatArray:
    """Draw the two inclusive switch steps and return the episode's torque proposals."""
    rng = np.random.default_rng(seed)
    ks2 = rng.integers(0, 151)
    ks1 = rng.integers(0, ks2 + 1)
    steps = np.arange(EPISODE_STEPS)
    return np.where(steps <= ks1, -TORQUE_LIMIT_NM, np.where(steps <= ks2, TORQUE_LIMIT_NM, 0.0))[
        :, None
    ]


def build_filter(model: Pendulum, build_dir: Path) -> SafetyFilter:
    """Compile one nominal SQP solver for reuse across steps and episodes."""
    config = FilterConfig(horizon=50, n_fine=50, dt_fine=DT_S, solver_mode="SQP", deadline_s=1.0)
    # At +/-15 rad/s damping dominates both gravity and input torque.
    box = BoxConstraints(
        np.array([ANGLE_MIN_RAD, -15.0]),
        np.array([ANGLE_MAX_RAD, 15.0]),
        np.array([-TORQUE_LIMIT_NM]),
        np.array([TORQUE_LIMIT_NM]),
    )
    solver = AcadosSolverBackend(model, box, PENDULUM_TERMINAL_SET, config, build_dir=build_dir)
    return SafetyFilter(model, solver, PendulumLQR(model), config=config)


def rollout(
    model: Pendulum, proposals: FloatArray, safety_filter: SafetyFilter | None = None
) -> tuple[FloatArray, FloatArray]:
    """Return all plant states and applied torques from rest at the hanging equilibrium."""
    states = np.zeros((len(proposals) + 1, model.n_x))
    actions = np.empty_like(proposals)
    if safety_filter is not None:
        safety_filter.reset(states[0])
    for k, proposal in enumerate(proposals):
        x = states[k]
        u = (
            proposal
            if safety_filter is None
            else safety_filter.filter(x, proposal, monotonic()).u_safe
        )
        actions[k] = u
        states[k + 1] = model.step(x, u, DT_S)
    return states, actions


def main(seed: int = 0, build_dir: Path = Path("build/acados")) -> None:
    """Print the observed angle range of each rollout for a fixed seed."""
    model = Pendulum()
    proposals = bang_bang(seed)
    safety_filter = build_filter(model, build_dir)
    print(f"Pendulum seed {seed}; angle bounds [-90, 190] deg")
    for label, controller in (("unfiltered", None), ("filtered", safety_filter)):
        states, _ = rollout(model, proposals, controller)
        angle = np.rad2deg(states[:, 0])
        print(f"{label}: angle range [{angle.min():.3f}, {angle.max():.3f}] deg")


if __name__ == "__main__":
    main()
