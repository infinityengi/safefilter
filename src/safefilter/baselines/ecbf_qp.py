"""Relative-degree-two exponential control barrier function QP."""

from collections.abc import Callable
from math import hypot, isfinite, sqrt
from time import monotonic

import casadi as ca
import numpy as np

from safefilter.constraints.corridor import TrackCorridor
from safefilter.models.double_integrator import DoubleIntegrator
from safefilter.models.frenet_bicycle import FrenetBicycle
from safefilter.types import DynamicsModel, FilterMode, FilterResult, FloatArray, ReasonCode

_FEASIBILITY_TOL = 1e-8
_RACING_QP_STEPS = 6


def _braking_upper(x: FloatArray, p_max: float, dt: float, a_max: float) -> float | None:
    position, velocity = map(float, x)
    distance = p_max - position
    stopping_distance = (velocity / a_max) * (velocity / 2)
    slack = distance - stopping_distance
    if slack < 0:
        return None

    # With z = (u + a_max)*dt >= 0, the endpoint condition is
    # z**2/2 + (velocity - a_max*dt/2)*z <= a_max*slack.
    b = velocity - a_max * dt / 2
    root = hypot(b, sqrt(2 * a_max * slack))
    z = 2 * a_max * slack / (root + b) if b > 0 else root - b
    upper = z / dt - a_max
    # Also constrain the interior peak if stopping there could cross the wall.
    if velocity > 0 and distance < velocity * dt / 2:
        if distance == 0:
            return -a_max
        upper = min(upper, -a_max * (stopping_distance / distance))
    return max(-a_max, upper)


class EcbfQp:
    """Project the planned input onto ECBF half-spaces and actuator bounds.

    ``model`` supplies continuous, control-affine dynamics. ``barrier(x, p)``
    returns a nonempty column of symbolic barriers with the safe sign ``h >= 0``;
    ``p`` is the model's parameter vector, held fixed in the Lie derivatives.
    The finite vectors ``u_min``, ``u_max`` and ``brake_input`` have shape ``(n_u,)``.
    Set ``brake_input`` to the model's max-braking command in the input box.

    The two negative real poles place the roots of ``s² + k1*s + k0``:
    ``k1 = -(pole1 + pole2)`` and ``k0 = pole1 * pole2``. The defaults (-4/s,
    -1/s) were tuned on the double-integrator wall with bounded acceleration.
    Starting with ``h >= 0`` alone (even inside the braking-viable set) does not
    imply exponential-barrier invariance: the cascade also needs an initial
    condition ``Lf h - pole1*h >= 0``, and feasibility and sampling still matter.

    For a double-integrator upper wall, ``braking_viability=True`` additionally
    requires finite ``p_max`` and a positive sample period ``dt`` (seconds).
    The lower input bound and brake command must both be ``-a_max < 0``.
    The added sampled barrier keeps ``p_max - p - v²/(2*a_max)`` nonnegative
    throughout a constant-input step by tightening the scalar upper input bound.
    """

    _viability: tuple[float, float, float] | None

    def __init__(
        self,
        model: DynamicsModel,
        barrier: Callable[[ca.SX, ca.SX], ca.SX],
        *,
        u_min: FloatArray,
        u_max: FloatArray,
        brake_input: FloatArray,
        poles: tuple[float, float] = (-4.0, -1.0),
        braking_viability: bool = False,
        p_max: float | None = None,
        dt: float | None = None,
    ) -> None:
        pole1, pole2 = poles
        k1, k0 = -(pole1 + pole2), pole1 * pole2
        if not (pole1 < 0 and pole2 < 0 and isfinite(k1) and isfinite(k0) and k0 > 0):
            raise ValueError("poles must be negative with finite positive gains")

        x, u, p, rhs = model.casadi_dynamics()
        h = barrier(x, p)
        if h.size2() != 1 or h.size1() == 0 or ca.depends_on(h, u):
            raise ValueError("barrier must be a nonempty column independent of u")
        g = ca.jacobian(rhs, u)
        if ca.depends_on(g, u):
            raise ValueError("model dynamics must be control-affine")
        f = ca.substitute(rhs, u, ca.SX.zeros(model.n_u, 1))
        dh = ca.jacobian(h, x)
        if not ca.simplify(dh @ g).is_zero():
            raise ValueError("barriers must have no input dependence in their first derivative")
        lf = dh @ f
        dlf = ca.jacobian(lf, x)
        self._rows = ca.Function("ecbf_rows", [x, p], [dlf @ g, -(dlf @ f + k1 * lf + k0 * h)])
        self._configure_qp(model, p.numel(), h.numel(), u_min, u_max, brake_input)
        if braking_viability:
            if not isinstance(model, DoubleIntegrator):
                raise ValueError("braking viability must use a DoubleIntegrator")
            if p_max is None or not isfinite(p_max) or dt is None or not isfinite(dt) or dt <= 0:
                raise ValueError("braking viability must specify finite p_max and positive dt")
            if u_min[0] >= 0 or brake_input[0] != u_min[0]:
                raise ValueError("braking viability must use the negative lower bound as braking")
            self._viability = p_max, dt, -float(u_min[0])

    def _configure_qp(
        self,
        model: DynamicsModel,
        n_params: int,
        n_constraints: int,
        u_min: FloatArray,
        u_max: FloatArray,
        brake_input: FloatArray,
    ) -> None:
        self._n_x, self._n_u = model.n_x, model.n_u
        self._n_p, self._n_c = n_params, n_constraints
        for vector in (u_min, u_max, brake_input):
            if vector.shape != (self._n_u,) or not np.isfinite(vector).all():
                raise ValueError("input bounds and brake_input must be finite input vectors")
        if (u_min > brake_input).any() or (brake_input > u_max).any():
            raise ValueError("brake_input must be inside the input box")
        self._u_min, self._u_max, self._brake = u_min.copy(), u_max.copy(), brake_input.copy()
        self._viability = None
        self._upper = u_max.copy()
        self._empty_params = np.empty(0)
        self._hessian = ca.DM.eye(self._n_u)
        self._qp = ca.conic(
            "ecbf_qp",
            "qrqp",
            {"h": self._hessian.sparsity(), "a": ca.Sparsity.dense(self._n_c, self._n_u)},
            {
                "error_on_fail": False,
                "print_header": False,
                "print_iter": False,
                "print_info": False,
                "constr_viol_tol": _FEASIBILITY_TOL,
            },
        )

    def _project(
        self, a: ca.DM, lower: ca.DM, u_plan: FloatArray, upper: FloatArray
    ) -> tuple[FloatArray | None, int]:
        matrix, bound = a.full(), lower.full().ravel()
        if not np.isfinite(matrix).all() or not np.isfinite(bound).all():
            return None, -1
        result = self._qp(h=self._hessian, g=-u_plan, a=a, lba=lower, lbx=self._u_min, ubx=upper)
        solution = result["x"].full().ravel()
        candidate = np.clip(solution, self._u_min, upper)
        if (
            self._qp.stats()["success"]
            and np.isfinite(solution).all()
            and (matrix @ candidate >= bound - _FEASIBILITY_TOL).all()
        ):
            return candidate, 0
        return None, 1

    def _solve(
        self, x: FloatArray, params: FloatArray, u_plan: FloatArray, upper: FloatArray
    ) -> tuple[FloatArray | None, int]:
        a, lower = self._rows(x, params)
        return self._project(a, lower, u_plan, upper)

    def reset(self, x0: FloatArray) -> None:
        """Validate the initial state; the QP does not retain an episode plan."""
        if x0.shape != (self._n_x,) or not np.isfinite(x0).all():
            raise ValueError("x0 must be a finite vector matching the model state")

    def filter(
        self,
        x_hat: FloatArray,
        u_plan: FloatArray,
        t_meas: float,
        P_est: FloatArray | None = None,
        context: dict[str, object] | None = None,
    ) -> FilterResult:
        """Return the locally feasible projection, or max braking on failure.

        ``context["params"]``, when required, holds the current model parameter
        vector or the stage-major parameter array (only stage zero is used).
        There is no latency compensation or covariance tightening. With no
        horizon, the result reports only the current state and zero margins.
        Solver status is 0 for a feasible projection, 1 for solver failure
        (including infeasibility), and -1 when the solve is bypassed.
        """
        start = monotonic()
        if x_hat.shape != (self._n_x,) or u_plan.shape != (self._n_u,):
            raise ValueError("x_hat and u_plan must be vectors matching model dimensions")
        params = self._empty_params
        if self._n_p:
            raw = None if context is None else context.get("params")
            if not isinstance(raw, np.ndarray):
                raise ValueError("context params must be a model parameter array")
            params = raw[0] if raw.ndim == 2 and raw.shape[0] else raw
            if params.shape != (self._n_p,):
                raise ValueError("context params must match the model parameter dimension")

        finite_plan = bool(np.isfinite(u_plan).all())
        action = self._brake.copy()
        status, mode, reason = -1, FilterMode.STOP, ReasonCode.NAN_INPUT
        solve_time = 0.0
        if (
            finite_plan
            and isfinite(t_meas)
            and np.isfinite(x_hat).all()
            and np.isfinite(params).all()
        ):
            upper: FloatArray | None = self._u_max
            if self._viability is not None:
                cap = _braking_upper(x_hat, *self._viability)
                if cap is None:
                    upper = None
                    mode, reason = FilterMode.TERMINAL, ReasonCode.SOLVER_FAILED
                else:
                    self._upper[0] = min(self._u_max[0], cap)
                    upper = self._upper
            if upper is not None:
                solve_start = monotonic()
                candidate, status = self._solve(x_hat, params, u_plan, upper)
                solve_time = monotonic() - solve_start
                if candidate is not None:
                    action = candidate
                    mode, reason = FilterMode.NOMINAL, ReasonCode.OK
                elif status == 1:
                    mode, reason = FilterMode.TERMINAL, ReasonCode.SOLVER_FAILED

        norm = float(np.linalg.norm(action - u_plan)) if finite_plan else float("inf")
        return FilterResult(
            u_safe=action,
            mode=mode,
            reason=reason,
            intervened=norm > 1e-6,
            intervention_norm=norm,
            solver_status=status,
            solve_time_s=solve_time,
            total_time_s=monotonic() - start,
            min_certainty=1.0,
            predicted_states=x_hat[None, :].copy(),
            margins=np.zeros((1, self._n_c)),
        )


class RacingEcbfQp(EcbfQp):
    """Relative-degree-two ECBF-QP for the two Frenet corridor faces.

    Stage-zero ``context["params"]`` is ``[curvature, right_width, left_width]``
    in 1/m and m, held fixed in differentiation (no spatial width derivatives).
    The barriers are ordered left, then right. Only the vehicle half-width is
    subtracted; there is no additional margin.

    Pacejka steering and the low-speed blend are not control-affine. Linearize
    the exact ECBF residual in [rear force (N), steering (rad)] at the clipped
    proposal, and relinearize at the result if needed (at most six QPs).
    Accept only a box-bounded solution that satisfies the unlinearized residual
    to solver tolerance; otherwise return the braking fallback. This local,
    instantaneous calculation does not establish feasibility or invariance
    for the nonlinear sampled plant.
    """

    def __init__(
        self,
        model: FrenetBicycle,
        corridor: TrackCorridor,
        *,
        u_min: FloatArray,
        u_max: FloatArray,
        brake_input: FloatArray,
        k0: float = 4.0,
        k1: float = 5.0,
    ) -> None:
        if not (isfinite(k0) and isfinite(k1) and k0 > 0 and k1 >= 2 * sqrt(k0)):
            raise ValueError("gains must give two real negative ECBF poles")

        x, u, kappa, rhs = model.casadi_dynamics()
        p = ca.SX.sym("track", 3)
        rhs = ca.substitute(rhs, kappa, p[0])
        cx, widths, faces = corridor.casadi_constraint()
        right_left = ca.substitute(faces, ca.vertcat(cx, widths), ca.vertcat(x, p[1:]))
        h = -ca.vertcat(right_left[1], right_left[0])
        hdot = ca.jacobian(h, x) @ rhs
        if ca.depends_on(hdot, u):
            raise ValueError(
                "corridor barriers must have no input dependence in their first derivative"
            )
        hddot = ca.jacobian(hdot, x) @ rhs
        residual = hddot + k1 * hdot + k0 * h
        a = ca.jacobian(residual, u)
        self._terms = ca.Function("racing_ecbf_terms", [x, p, u], [h, hdot, hddot])
        self._rows = ca.Function("racing_ecbf_rows", [x, p, u], [a, a @ u - residual])
        self._k0, self._k1 = k0, k1
        self._configure_qp(model, p.numel(), h.numel(), u_min, u_max, brake_input)

    def _solve(
        self, x: FloatArray, params: FloatArray, u_plan: FloatArray, upper: FloatArray
    ) -> tuple[FloatArray | None, int]:
        if (params[1:] < 0).any():
            raise ValueError("stage widths must be nonnegative")
        if 1 - x[1] * params[0] <= 0:
            return None, 1

        reference = np.clip(u_plan, self._u_min, upper)
        for _ in range(_RACING_QP_STEPS):
            a, lower = self._rows(x, params, reference)
            candidate, status = self._project(a, lower, u_plan, upper)
            if candidate is None:
                return None, status
            h, hdot, hddot = self._terms(x, params, candidate)
            residual = (hddot + self._k1 * hdot + self._k0 * h).full()
            if np.isfinite(residual).all() and (residual >= -_FEASIBILITY_TOL).all():
                return candidate, 0
            reference = candidate
        return None, 1
