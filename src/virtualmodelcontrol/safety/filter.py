"""SafetyFilter: corrects a controller's torques as little as needed for its barriers to hold."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike

from ..core.params import Binding
from ..core.signals import Signals
from ..dynamics import compile_dynamics
from ..mechanisms import Mechanism
from ..mechanisms.coordinates.base import Context
from ..system import VirtualMechanismSystem
from .barriers import Barrier
from .nearest import nearest

NAME = "safety"
"""The first part of the names of the barriers' Params: ``safety.<barrier>.<param>``."""
SMALL = 1e-9


@dataclass
class FilterStatus:
    """What the filter did at its last step.

    ``force`` holds, for each barrier that pushed, its largest force along its coordinate [N, or
    N·m for an angle], and ``slack`` by how much it missed its condition [the coordinate's unit/s²].
    A slack above rounding means that the torque limits, or another barrier, left no way to keep it.
    ``power`` [W] is what the correction adds to the robot, negative when it takes energy.
    ``limited`` is true when a torque is at its limit, ``solved`` false if the small optimization
    stopped early (its torques still respect the limits).
    """

    force: dict[str, float] = field(default_factory=dict)
    slack: dict[str, float] = field(default_factory=dict)
    power: float = 0.0
    limited: bool = False
    solved: bool = True


class SafetyFilter:
    """An output stage that keeps ``barriers`` with the smallest change of the motion.

    Used as ``VMCController(compiled, output=[filter])``, as the last stage. At each step it takes
    the controller's torques u₀, the state and the dynamics of ``robot``, and returns the u whose
    acceleration is the nearest to that of u₀, with the distance (a − a₀)ᵀ M (a − a₀), under one
    linear condition per margin of each barrier (see ``Barrier``) and ``|u| ≤ torque_limit`` [N·m].
    With the robot's inertia M as the measure (Gauss's principle of least constraint), the
    correction is Jᵀ λ with λ ≥ 0: each barrier pushes along its own coordinate, as an ideal
    one-sided contact, and only as much as needed. Torques that already keep every barrier are
    returned as they are.

    ``barriers`` maps names to barriers. ``torque_limit`` is a number or one per motor; by default
    it is the robot's Param ``limits.torque``, if it has one. The limits always hold; a
    barrier that they make impossible is missed by as little as possible, and ``status`` tells it
    (``penalty`` is the force that a miss of 1 m/s² is worth [N per m/s²]).

    ``step`` [s] is how long a command is held. A robot that is light for its stiffness and damping
    (a soft arm, a finger) settles within one period: give it the period, and the filter looks at
    the mean acceleration over it, with the robot's own springs and dampers taken implicitly, as
    ``Dynamics.step``. With 0, the default, it is the acceleration of the instant, which is enough
    for an arm with motors on its joints.

    ``robot`` needs masses, and the forces that act on the real robot: with the weight if the
    commands carry it, without it if the arm compensates it itself. ``read(meas)`` returns the state
    (q, v); by default it comes from the motors, or from ``meas["q"]`` and ``meas["v"]`` when the
    robot has fewer motors than coordinates. ``stage`` Params and those that match ``runtime`` can
    be changed with ``set`` (``safety.<barrier>.<param>``). Time counts from the first call after a
    ``reset``, as in the controller.

    The filter knows the model, not the world: an unknown mass or a push that the model does not
    have moves the robot closer to a barrier than it planned. It may add energy, so a passive
    controller with a filter is not passive by construction.
    """

    def __init__(
        self,
        robot: Mechanism,
        barriers: Mapping[str, Barrier],
        torque_limit: ArrayLike | None = None,
        *,
        step: float = 0.0,
        penalty: float = 1e6,
        runtime: Iterable[str] = (),
        read: Callable[[Signals], tuple[Any, Any]] | None = None,
    ) -> None:
        if not barriers:
            raise ValueError("a SafetyFilter needs at least one barrier")
        mechanism = Mechanism(NAME)
        for name, barrier in barriers.items():
            if not hasattr(barrier, "margin"):
                raise TypeError(f"{name!r} is not a barrier: {barrier!r}")
            mechanism.add(name, barrier)
        self.robot, self.barriers = robot, dict(barriers)
        self.step, self.penalty = float(step), float(penalty)
        system = VirtualMechanismSystem(robot, mechanism)
        runtime = tuple(runtime)
        params = system.params
        self._binding = Binding(params, params.select(patterns=runtime, scopes=["stage"]))
        self.params = self._binding.values()
        self._space, self._actuation = robot.space, system.actuation
        self._build(runtime)
        self.torque_limit = self._limits(torque_limit)
        self._read = self._reader() if read is None else read
        self.status = FilterStatus()
        self._t0: float | None = None
        self._held: list[int] = []

    def _build(self, runtime: tuple[str, ...]) -> None:
        """The CasADi functions: the margins, and the rows of the conditions on the torques."""
        space, binding = self._space, self._binding
        dynamics = compile_dynamics(self.robot, runtime, actuation=self._actuation)
        q, v, t = ca.SX.sym("q", space.nq), ca.SX.sym("v", space.nv), ca.SX.sym("t")
        a = ca.SX.sym("a", space.nv)
        ctx, G = Context(q, binding, t=t), space.velocity_map(q)

        def rate(x: Any) -> Any:
            """ẋ along the motion, with the acceleration a."""
            along = ca.jtimes(x, q, ca.mtimes(G, v)) + ca.jacobian(x, t)
            return along + ca.jtimes(x, v, a)

        margins: list[Any] = []
        conditions: list[Any] = []
        self._slices: dict[str, slice] = {}
        for name, barrier in self.barriers.items():
            y = ctx.value(barrier.coord)
            h = barrier.margin(ctx, y, rate(y))
            decay = ctx.param(barrier.decay)
            dh = rate(h)
            if ca.depends_on(h, v):
                condition = dh + decay * h
            else:
                condition = rate(dh) + 2 * decay * dh + decay**2 * h
            start = sum(int(m.numel()) for m in margins)
            self._slices[name] = slice(start, start + int(h.numel()))
            margins.append(h)
            conditions.append(condition)
        h, condition = ca.vertcat(*margins), ca.vertcat(*conditions)

        # Conditions C a + d ≥ 0, with M a = B u - r: the solve is numeric, in ``rows``
        live = [ca.vec(binding(dynamics.params[name])) for name in dynamics.live]
        p = ca.vertcat(ca.SX.zeros(0, 1), *live)
        u = ca.SX.sym("u", dynamics.n_u)
        zero = ca.SX.zeros(space.nv)
        M, r = dynamics.mass(q, p), dynamics.residual(q, v, zero, u, p, t)
        self._shape = (int(h.numel()), space.nv, dynamics.n_u)
        C, d = ca.jacobian(condition, a), ca.substitute(condition, a, zero)
        still = ca.SX.zeros(dynamics.n_u)
        B, r = -ca.jacobian(r, u), ca.substitute(r, u, still)
        if self.step:
            f = dynamics.forces(q, v, still, p, t)
            K = ca.mtimes(ca.jacobian(f, q), G)
            M = M - self.step * ca.jacobian(f, v) - self.step**2 * K
            r = r - self.step * ca.mtimes(K, v)
        x, options = ca.vertcat(q, v, binding.p, t), {"cse": True}
        out = ca.vertcat(*[ca.vec(ca.densify(e)) for e in (M, r, B, C, d)])
        self._rows = ca.Function("rows", [x], [out], ["x"], ["rows"], options)
        self._margins = ca.Function("margins", [x], [ca.densify(h)], ["x"], ["h"], options)
        theta, theta_dot = self._actuation.motor_angles, self._actuation.motor_rates
        pa = binding.view(self._actuation.params)
        motors = [ca.densify(theta(q, pa)), ca.densify(theta_dot(q, v, pa))]
        self._motors = ca.Function("motors", [q, v, binding.p], motors, options)
        self._direct = bool(ca.is_equal(B, ca.SX.eye(space.nv), 2)) if B.is_square() else False
        mass = np.array(dynamics.mass(space.neutral(), dynamics.live_values()))
        if not np.linalg.matrix_rank(mass) == space.nv:
            raise ValueError(
                f"the filter needs the dynamics of {self.robot.name!r}, and some of its joints "
                "move no mass"
            )

    def _limits(self, given: ArrayLike | None) -> np.ndarray:
        n_u = self._shape[2]
        if given is None:
            mine = self.robot.params
            given = mine["limits.torque"].value if "limits.torque" in mine else np.inf
        limit = np.array(np.broadcast_to(np.asarray(given, dtype=float).ravel(), n_u))
        if not np.all(limit > 0.0):
            raise ValueError(f"torque limits are positive, got {limit}")
        return limit

    def _reader(self) -> Callable[[Signals], tuple[Any, Any]]:
        """How to read the state by default: through the motors, if they tell all of it."""
        space, actuation = self._space, self._actuation
        n_angles, n_rates = actuation.motor_sizes(space)
        if n_rates < space.nv:
            return lambda meas: (meas["q"], meas["v"])
        theta, theta_dot = ca.SX.sym("theta", n_angles), ca.SX.sym("theta_dot", n_rates)
        pa = self._binding.view(actuation.params)
        q = actuation.config_from_motors(theta, pa)
        v = actuation.velocity_from_motors(q, theta_dot, pa)
        if ca.is_equal(q, theta) and ca.is_equal(v, theta_dot):  # the motors are the joints
            return lambda meas: (meas["motor_position"], meas["motor_velocity"])
        state = ca.Function("state", [theta, theta_dot, self._binding.p], [q, v])

        def through_the_motors(meas: Signals) -> tuple[Any, Any]:
            q, v = state(meas["motor_position"], meas["motor_velocity"], self.params)
            return np.array(q).ravel(), np.array(v).ravel()

        return through_the_motors

    def reset(self) -> None:
        """Time counts from the next call; the controller calls it."""
        self._t0 = None
        self._held = []
        self.status = FilterStatus()

    def set(self, values: Mapping[str, ArrayLike] | None = None, **kwargs: ArrayLike) -> None:
        """Change live Params (``safety.<barrier>.<param>``) at once."""
        new, live, offset = self.params.copy(), {}, 0
        for name in self._binding.live:
            size = self._binding.params[name].size
            live[name] = slice(offset, offset + size)
            offset += size
        for name, value in {**(values or {}), **kwargs}.items():
            if name not in live:
                raise KeyError(
                    f"{name!r} is not a live Param here: make the filter with runtime=[{name!r}] "
                    f"to change it while running; live now: {list(live)}"
                )
            if np.size(value) != new[live[name]].size:
                raise ValueError(f"{name!r} has {new[live[name]].size} entries")
            new[live[name]] = np.ravel(np.asarray(value, dtype=float), order="F")
        self.params = new

    def margins(self, q: ArrayLike, v: ArrayLike, t: float = 0.0) -> dict[str, np.ndarray]:
        """Each barrier's margins h at a state: positive where it holds."""
        h = np.array(self._margins(np.concatenate([q, v, self.params, [t]]))).ravel()
        return {name: h[where] for name, where in self._slices.items()}

    def rows(self, q: ArrayLike, v: ArrayLike, t: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The conditions A u ≥ b on the torques [N·m] at a state, one row per margin."""
        A, b, _ = self._conditions(q, v, t)
        return A, b

    def _conditions(self, q: Any, v: Any, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A, b and the metric S = (Bᵀ M⁻¹ B)⁻¹: a push f on the torques moves them by S f."""
        m, nv, nu = self._shape
        out = np.asarray(self._rows(np.concatenate([q, v, self.params, [t]]))).ravel()
        if not np.isfinite(out).all():
            raise ValueError("the state holds NaN or infinity: no safe torque exists")
        M, r, B, C, d = np.split(out, np.cumsum([nv * nv, nv, nv * nu, m * nv]))
        mass, drive, C = M.reshape(nv, nv).T, B.reshape(nu, nv).T, C.reshape(nv, m).T
        solved = np.linalg.solve(mass, np.column_stack([drive, r]))
        if self._direct:
            metric = 0.5 * (mass + mass.T)
        else:  # torques that move nothing (more motors than joints) stay as they are
            H = drive.T @ solved[:, :nu]
            H = 0.5 * (H + H.T)
            metric = np.linalg.inv(H + SMALL * np.diag(H.diagonal()))
        return C @ solved[:, :nu], C @ solved[:, nu] - d, metric

    def __call__(self, u: np.ndarray, meas: Signals) -> np.ndarray:
        """The corrected torques [N·m]."""
        if self._t0 is None:
            self._t0 = meas.t
        q, v = self._read(meas)
        u = np.asarray(u, dtype=float)
        if not np.isfinite(u).all():
            raise ValueError("the command holds NaN or infinity")
        A, b, metric = self._conditions(q, v, meas.t - self._t0)
        limit = self.torque_limit
        safe, force, self._held, solved = nearest(u, A, b, metric, limit, self.penalty, self._held)
        if not self._held:
            self.status = FilterStatus()
            return u
        slack = np.maximum(b - A @ safe, 0.0)
        pushing = {n: where for n, where in self._slices.items() if force[where].max() > 0.0}
        self.status = FilterStatus(
            force={name: float(force[where].max()) for name, where in pushing.items()},
            slack={name: float(slack[where].max()) for name, where in pushing.items()},
            power=float((safe - u) @ np.array(self._motors(q, v, self.params)[1]).ravel()),
            limited=bool(np.any(np.abs(safe) >= limit)),
            solved=solved,
        )
        return safe
