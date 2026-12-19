"""Offline racing PSF with privileged Fiala dynamics and exact state feedback."""

import os
import subprocess
from collections.abc import Callable, Mapping
from math import atan, pi
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import casadi as ca
import numpy as np

from safefilter.config import FilterConfig
from safefilter.constraints import LowSpeedTerminalSet, TrackCorridor
from safefilter.filter import SafetyFilter
from safefilter.models import Track
from safefilter.models.kinematic_bicycle import _FRONT_AXLE_M, _REAR_AXLE_M, _rk4
from safefilter.sim.plant import _TRANSFER_RATIO, _WHEELBASE_M, PlantParams
from safefilter.types import BackupController, FilterResult, FloatArray


def _fiala(slip: ca.SX, stiffness: ca.SX, grip: ca.SX, longitudinal: ca.SX | float) -> ca.SX:
    remaining = grip**2 - longitudinal**2
    # Guard the inactive branch too: SX evaluates both sides and IPOPT differentiates them.
    limit = ca.sqrt(ca.if_else(remaining > 0, remaining, 1))
    sliding = ca.fabs(slip) >= ca.atan(3 * limit / stiffness)
    scaled = stiffness * ca.tan(ca.if_else(sliding, 0, slip)) / (3 * limit)
    brush = limit * scaled * (3 - ca.fabs(scaled) * (3 - ca.fabs(scaled)))
    return ca.if_else(remaining > 0, ca.if_else(sliding, ca.sign(slip) * limit, brush), 0)


def casadi_plant_dynamics() -> ca.Function:
    """Build the Cartesian plant RHS ``(state[7], command[2], parameters[5]) -> dx[7]``.

    Parameters follow the field order of :class:`PlantParams`. Commands are
    rear force (N) and commanded road-wheel steer (rad).
    """
    x, u, p = ca.SX.sym("state", 7), ca.SX.sym("command", 2), ca.SX.sym("plant", 5)
    heading, vx, vy, yaw, steer = (x[i] for i in range(2, 7))
    mass, inertia, mu, cf, cr = (p[i] for i in range(5))
    steer_rate = ca.fmin(0.6, ca.fmax(-0.6, (u[1] - steer) / 0.05))
    weight = mass * 9.81
    rear_static = weight * _FRONT_AXLE_M / _WHEELBASE_M
    transfer_gain = mu * _TRANSFER_RATIO
    rear_grip = mu * rear_static
    below_one = transfer_gain < 1
    drive_limit = ca.if_else(
        below_one,
        ca.fmin(mu * weight, rear_grip / ca.if_else(below_one, 1 - transfer_gain, 1)),
        mu * weight,
    )
    brake_limit = rear_grip / (1 + transfer_gain)
    force = ca.fmin(drive_limit, ca.fmax(-brake_limit, u[0]))
    rear_load = ca.fmin(weight, rear_static + force * _TRANSFER_RATIO)
    slip_speed = ca.sqrt(vx**2 + 0.01**2)
    front_slip = steer - ca.atan((_FRONT_AXLE_M * yaw + vy) / slip_speed)
    rear_slip = ca.atan((_REAR_AXLE_M * yaw - vy) / slip_speed)
    front_lat = _fiala(front_slip, cf, mu * (weight - rear_load), 0)
    rear_lat = _fiala(rear_slip, cr, mu * rear_load, force)
    cos_steer = ca.cos(steer)
    front_projected = front_lat * cos_steer
    ax = force / mass
    ax_dynamic = ax - front_lat * ca.sin(steer) / mass + vy * yaw
    ay_dynamic = (rear_lat + front_projected) / mass - vx * yaw
    yaw_dynamic = (_FRONT_AXLE_M * front_projected - _REAR_AXLE_M * rear_lat) / inertia
    yaw_per_vx = ca.tan(steer) / _WHEELBASE_M
    yaw_target = vx * yaw_per_vx
    yaw_target_rate = ax * yaw_per_vx + vx * steer_rate / (_WHEELBASE_M * cos_steer**2)
    yaw_kinematic = yaw_target_rate + (yaw_target - yaw) / 0.1
    ay_kinematic = _REAR_AXLE_M * yaw_target_rate + (_REAR_AXLE_M * yaw_target - vy) / 0.1
    dynamic = 0.5 * (1 + ca.tanh((vx - 1.2) / 0.2))
    dx = ca.vertcat(
        vx * ca.cos(heading) - vy * ca.sin(heading),
        vx * ca.sin(heading) + vy * ca.cos(heading),
        yaw,
        (1 - dynamic) * ax + dynamic * ax_dynamic,
        (1 - dynamic) * ay_kinematic + dynamic * ay_dynamic,
        (1 - dynamic) * yaw_kinematic + dynamic * yaw_dynamic,
        steer_rate,
    )
    return ca.Function("oracle_plant_rhs", [x, u, p], [dx])


class _OracleModel:
    name = "oracle_fiala_frenet"
    n_x = 7
    n_u = 2

    def __init__(self) -> None:
        self.episode = np.empty(5)
        x, u, p, dx = self.casadi_dynamics()
        rhs = ca.Function("oracle_frenet_rhs", [x, u, p], [dx])
        dt = ca.SX.sym("dt")
        metrics: list[ca.SX] = []

        def chart_rhs(a: ca.SX, b: ca.SX) -> ca.SX:
            metrics.append(1 - a[1] * p[0])
            return rhs(a, b, p)

        mid = _rk4(chart_rhs, x, u, dt / 2)
        end = _rk4(chart_rhs, mid, u, dt / 2)
        self.integrate = ca.Function("oracle_step", [x, u, p, dt], [end, ca.vertcat(*metrics)])
        self._jacobians = ca.Function(
            "oracle_jacobians", [x, u, p, dt], [ca.jacobian(end, x), ca.jacobian(end, u)]
        )

    def casadi_dynamics(self) -> tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
        p = ca.SX.sym("params", 6)
        rhs = casadi_plant_dynamics()
        x, u = rhs.sx_in(0), rhs.sx_in(1)
        dx = rhs(x, u, p[1:])
        ds = dx[0] / (1 - x[1] * p[0])
        return x, u, p, ca.vertcat(ds, dx[1], dx[2] - p[0] * ds, dx[3:])

    def step(self, x: FloatArray, u: FloatArray, dt: float) -> FloatArray:
        dx, _ = self.integrate(x, u, np.r_[0.0, self.episode], dt)
        return np.asarray(dx, dtype=np.float64).ravel()

    def linearize(self, x: FloatArray, u: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
        a, b = self._jacobians(x, u, np.r_[0.0, self.episode], dt)
        return np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)


class _OracleBackend:
    margin_count = 2

    def __init__(
        self,
        model: _OracleModel,
        corridor: TrackCorridor,
        terminal: LowSpeedTerminalSet,
        lower: FloatArray,
        upper: FloatArray,
        config: FilterConfig,
        *,
        compile_nlp: bool = False,
    ) -> None:
        if (
            lower.shape != (2,)
            or upper.shape != (2,)
            or not np.isfinite([lower, upper]).all()
            or (lower > upper).any()
            or not -pi / 2 < lower[1] <= upper[1] < pi / 2
        ):
            raise ValueError("input bounds must be finite ordered [force, steer] pairs")
        self._model = model
        self._scale = np.maximum(1, np.maximum(abs(lower), abs(upper)))
        self._lo, self._hi = lower / self._scale, upper / self._scale
        self._half_width = corridor.vehicle_width_m / 2
        self._terminal = terminal
        n, nx, nu = config.horizon, model.n_x, model.n_u
        self._dt = config.time_steps
        self._remaining = np.cumsum(self._dt[::-1])[::-1]
        x, v = ca.MX.sym("X", nx, n + 1), ca.MX.sym("scaled_u", nu, n)
        k = ca.MX.sym("curvature", 1, n + 1)
        p, proposal = ca.MX.sym("plant", 5), ca.MX.sym("proposal", nu)
        stage_p = ca.vertcat(k[:, :-1], ca.repmat(p, 1, n))
        end, metrics = model.integrate.map(n)(
            x[:, :-1], self._scale * v, stage_p, self._dt.reshape(1, n)
        )
        z = ca.vertcat(ca.vec(x), ca.vec(v))
        g = ca.vertcat(ca.vec(x[:, 1:] - end), ca.vec(metrics), 1 - x[1, -1] * k[-1])
        objective = ca.sumsqr(v[:, 0] - proposal) + 1e-3 * ca.sumsqr(v[:, 1:] - v[:, :-1])
        objective += 1e-9 * ca.sumsqr(x[1:, :])
        ipopt_opts: dict[str, bool | int | float | str] = {
            "print_time": False,
            "error_on_fail": False,
            "ipopt.sb": "yes",
            "ipopt.print_level": 0,
            "ipopt.tol": 1e-9,
            "ipopt.constr_viol_tol": 1e-10,
            "ipopt.acceptable_iter": 0,
            "ipopt.bound_relax_factor": 0.0,
            "ipopt.max_iter": 150,
        }
        solver = ca.nlpsol(
            "oracle_psf",
            "ipopt",
            {"x": z, "p": ca.vertcat(p, proposal, ca.vec(k)), "f": objective, "g": g},
            {"expand": not compile_nlp, **ipopt_opts},
        )
        self._compile_dir: TemporaryDirectory[str] | None = None
        if compile_nlp:
            self._compile_dir = TemporaryDirectory(prefix="safefilter_oracle_")
            tmp = Path(self._compile_dir.name)
            c_path, so_path = tmp / "oracle_psf.c", tmp / "oracle_psf.so"
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                solver.generate_dependencies(c_path.name)
            finally:
                os.chdir(cwd)
            subprocess.run(
                ["gcc", "-fPIC", "-shared", "-O1", str(c_path), "-lm", "-o", str(so_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            solver = ca.nlpsol("oracle_psf", "ipopt", str(so_path), ipopt_opts)
        self._lb = np.full(z.numel(), -np.inf)
        self._ub = np.full(z.numel(), np.inf)
        self._guess = np.zeros(z.numel())
        self._result = np.empty_like(self._guess)
        self._p = np.empty(5 + nu + n + 1)
        self._stage_p = np.empty(6)
        self._candidate = np.empty(nu)
        self._lbg = np.zeros(g.numel())
        self._ubg = np.zeros_like(self._lbg)
        self._lbg[n * nx :], self._ubg[n * nx :] = 1e-8, np.inf
        self._x = slice(0, x.numel())
        self._u = slice(x.numel(), None)
        self._lx = self._lb[self._x].reshape(n + 1, nx)
        self._ux = self._ub[self._x].reshape(n + 1, nx)
        self._lv = self._lb[self._u].reshape(n, nu)
        self._uv = self._ub[self._u].reshape(n, nu)
        self._lx[-1, 2:4] = -terminal.heading_max_rad, 0
        self._ux[-1, 2:4] = terminal.heading_max_rad, terminal.v_t_mps
        self._lv[:], self._uv[:] = self._lo, self._hi
        self._states = self._result[self._x].reshape(n + 1, nx)
        self._scaled = self._result[self._u].reshape(n, nu)
        self._inputs = np.empty_like(self._scaled)
        self._buffer, self._run = solver.buffer()
        for key, array in (
            ("x0", self._guess),
            ("p", self._p),
            ("lbx", self._lb),
            ("ubx", self._ub),
            ("lbg", self._lbg),
            ("ubg", self._ubg),
        ):
            self._buffer.set_arg(solver.index_in(key), array.data)  # type: ignore[call-arg]
        self._buffer.set_res(solver.index_out("x"), self._result.data)  # type: ignore[call-arg]
        self._warm = False

    def reset_warm_start(self) -> None:
        self._warm = False

    def solve(
        self,
        x0: FloatArray,
        u_plan: FloatArray,
        margins: FloatArray,
        params: FloatArray | None = None,
    ) -> tuple[int, FloatArray, FloatArray]:
        if params is None or params.shape != (len(self._states), 3) or margins.any():
            raise ValueError("oracle must receive [curvature, right, left] stages and zero margins")
        self._p[:5] = self._stage_p[1:] = self._model.episode
        self._p[5:7] = u_plan / self._scale
        self._p[7:] = params[:, 0]
        np.subtract(self._half_width, params[:, 1], out=self._lx[:, 1])
        np.subtract(params[:, 2], self._half_width, out=self._ux[:, 1])
        self._lx[-1, 1] = max(self._lx[-1, 1], -self._terminal.n_max_m)
        self._ux[-1, 1] = min(self._ux[-1, 1], self._terminal.n_max_m)
        status = 9
        if (
            self._lx[0, 1] <= x0[1] <= self._ux[0, 1]
            and 1 - x0[1] * params[0, 0] > 0
            and (self._lx[:, 1] <= self._ux[:, 1]).all()
        ):
            self._lx[0] = self._ux[0] = x0
            guess_x = self._guess[self._x].reshape(self._states.shape)
            guess_v = self._guess[self._u].reshape(self._inputs.shape)
            demand = self._p[5:7]
            np.clip(demand, self._lo, self._hi, out=self._candidate)
            # The input-box projection is optimal for the first-action objective
            # if a dynamically feasible tail exists. Try a cheap, feasible witness
            # before asking IPOPT to navigate the Fiala and steering saturation kinks.
            if self._rollout(x0, guess_x, guess_v):
                self._result[:] = self._guess
                self._warm = True
                np.multiply(self._scaled, self._scale, out=self._inputs)
                return 0, self._states, self._inputs
            if self._warm:
                guess_x[:-1], guess_x[-1] = self._states[1:], self._states[-1]
                guess_x[:, 0] += x0[0] - guess_x[0, 0]  # Rebase across the start/finish seam.
                guess_v[:-1], guess_v[-1] = self._scaled[1:], self._scaled[-1]
            guess_x[0] = x0
            self._lv[0] = self._uv[0] = self._candidate
            status = self._optimize()
            if status != 0:
                self._lv[0], self._uv[0] = self._lo, self._hi
                status = self._optimize()
        self._warm = status == 0
        if self._warm:
            np.multiply(self._scaled, self._scale, out=self._inputs)
        else:
            self._result.fill(np.nan)
            self._inputs.fill(np.nan)
        return status, self._states, self._inputs

    def _rollout(self, x0: FloatArray, states: FloatArray, controls: FloatArray) -> bool:
        states[0], controls[0] = x0, self._candidate
        feasible = True
        for i, dt in enumerate(self._dt):
            k = self._p[7 + i]
            self._stage_p[0] = k
            if i:
                n, heading, vx, vy = states[i, 1:5]
                target = 0.98 * self._terminal.v_t_mps
                force = self._model.episode[0] * min(0.0, (target - vx) / self._remaining[i])
                speed = max(0.0, vx) + 0.5
                # Align the velocity vector, not just the chassis, with the corridor.
                steer = atan(_WHEELBASE_M * k) - heading - atan(vy / speed) - atan(1.5 * n / speed)
                controls[i] = force / self._scale[0], steer / self._scale[1]
                np.clip(controls[i], self._lo, self._hi, out=controls[i])
            end, metrics = self._model.integrate(
                states[i], controls[i] * self._scale, self._stage_p, dt
            )
            states[i + 1] = np.asarray(end).ravel()
            feasible &= bool(
                np.isfinite(states[i + 1]).all()
                and (np.asarray(metrics) >= 1e-8).all()
                and self._lx[i + 1, 1] <= states[i + 1, 1] <= self._ux[i + 1, 1]
            )
        return bool(
            feasible
            and 1 - states[-1, 1] * self._p[-1] >= 1e-8
            and (self._lx[-1, 2:4] <= states[-1, 2:4]).all()
            and (states[-1, 2:4] <= self._ux[-1, 2:4]).all()
        )

    def _optimize(self) -> int:
        self._run()
        stats = self._buffer.stats()
        if self._buffer.ret() == 0 and stats["success"]:
            return 0
        return {"Invalid_Number_Detected": 1, "Maximum_Iterations_Exceeded": 2}.get(
            stats["return_status"], 9
        )


class OracleMpc:
    """Use exact episode info with the B2 corridor and hard low-speed terminal bounds.

    This offline baseline neither estimates state nor replays delayed commands.
    Apply ``u_safe`` directly to the simulator, bypassing its actuation FIFO.
    Predictions are Frenet states with actual steer appended. As in B2, the
    track preview uses constant curvature and widths within each shooting stage.
    """

    def __init__(
        self,
        track: Track,
        corridor: TrackCorridor,
        terminal_set: LowSpeedTerminalSet,
        backup: BackupController,
        *,
        u_lower: FloatArray,
        u_upper: FloatArray,
        config: FilterConfig | None = None,
        compile_nlp: bool = False,
    ) -> None:
        self.config = config if config is not None else FilterConfig(deadline_s=120.0)
        self._track = track
        self._model = _OracleModel()
        backend = _OracleBackend(
            self._model,
            corridor,
            terminal_set,
            u_lower,
            u_upper,
            self.config,
            compile_nlp=compile_nlp,
        )
        emergency: Callable[[FloatArray | None], FloatArray] | None = getattr(
            backup, "emergency_stop", None
        )
        adapted_emergency = None
        if emergency is not None:

            def emergency_stop(x: FloatArray | None) -> FloatArray:
                return np.clip(emergency(None if x is None else x[:6]), u_lower, u_upper)

            adapted_emergency = emergency_stop
        self._filter = SafetyFilter(
            self._model,
            backend,
            lambda x: backup(x[:6]),
            config=self.config,
            emergency_stop=adapted_emergency,
        )
        self._state = np.empty(7)
        self._stage_times = np.r_[0.0, np.cumsum(self.config.time_steps)]
        self._preview = np.empty((self.config.horizon + 1, 3))
        self._context: dict[str, object] = {"params": self._preview}
        self._episode: PlantParams | None = None

    def _read_state(self, info: Mapping[str, object]) -> None:
        frenet, plant = info.get("frenet_state"), info.get("plant_state")
        if (
            not isinstance(frenet, np.ndarray)
            or frenet.shape != (6,)
            or not isinstance(plant, np.ndarray)
            or plant.shape != (7,)
        ):
            raise ValueError("oracle info must contain exact Frenet (6,) and plant (7,) states")
        self._state[:6], self._state[6] = frenet, plant[6]

    def reset(self, info: Mapping[str, object]) -> None:
        """Bind the episode's true parameters from environment reset info."""
        p = info.get("plant_params")
        if not isinstance(p, PlantParams):
            raise ValueError("oracle reset info must include PlantParams")
        self._read_state(info)
        self._filter.reset(self._state)
        self._model.episode[:] = (
            p.mass_kg,
            p.yaw_inertia_kgm2,
            p.friction,
            p.front_stiffness_n_per_rad,
            p.rear_stiffness_n_per_rad,
        )
        self._episode = p

    def filter(self, info: Mapping[str, object], u_plan: FloatArray) -> FilterResult:
        """Filter the command using this tick's privileged environment info."""
        params = info.get("plant_params")
        if not isinstance(params, PlantParams) or params != self._episode:
            raise ValueError("oracle must be reset with the current episode's plant parameters")
        self._read_state(info)
        s, vx = self._state[0], max(0.0, self._state[3])
        if np.isfinite(self._state).all():
            for i, dt in enumerate(self._stage_times):
                position = float(s + vx * dt)
                self._preview[i] = self._track.curvature(position), *self._track.widths(position)
        return self._filter.filter(self._state, u_plan, monotonic(), context=self._context)
