"""TorqueFilter: a barrier filter on the torques themselves, the usual one, for comparisons."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike

from ..core.params import Binding
from ..core.signals import Signals
from ..mechanisms import Mechanism
from ..system import VirtualMechanismSystem
from .barriers import Barrier
from .model import Model, barrier_mechanism, state_reader
from .nearest import nearest

SMALL = 1e-9


@dataclass
class TorqueFilterStatus:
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


class TorqueFilter:
    """An output stage that keeps ``barriers`` by changing the motor torques.

    It is the usual barrier filter, here to compare with. **What it sends is not the torque of the
    virtual mechanism any more**: the springs and dampers do not explain what the robot does, and
    their energy does not bound what it takes. ``SafetyFilter`` keeps the barriers through the
    virtual mechanism.

    Used as ``VMCController(compiled, output=[filter])``, as the last stage. At each step it takes
    the controller's torques u₀, the state and the dynamics of ``robot``, and returns the u whose
    acceleration is the nearest to that of u₀, with the distance (a − a₀)ᵀ M (a − a₀), under one
    linear condition per margin of each barrier (see ``Barrier``) and ``|u| ≤ torque_limit`` [N·m].
    With the robot's inertia M as the measure (Gauss's principle of least constraint), the
    correction is Jᵀ λ with λ ≥ 0: each barrier pushes along its own coordinate, as an ideal
    one-sided contact, and only as much as needed. Torques that already keep every barrier are
    returned as they are.

    ``barriers`` maps names to barriers on the robot's motion. ``torque_limit`` is a number or one
    per motor; by default it is the robot's Param ``limits.torque``, if it has one. The limits
    always hold; a barrier that they make impossible is missed by as little as possible, and
    ``status`` tells it (``penalty`` is the force that a miss of 1 m/s² is worth [N per m/s²], for a
    barrier of ``weight`` 1).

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
        self.robot, self.barriers = robot, dict(barriers)
        self.step, self.penalty = float(step), float(penalty)
        system = VirtualMechanismSystem(robot, barrier_mechanism(robot, self.barriers))
        params, actuation = system.params, system.actuation
        self._binding = Binding(params, params.select(patterns=runtime, scopes=["stage"]))
        self.params = self._binding.values()
        self._build(Model(robot, actuation, self.barriers, self._binding, self.step))
        self.torque_limit = self._limits(torque_limit)
        by_the_motors = state_reader(robot, actuation, self._binding, lambda: self.params)
        self._read = by_the_motors if read is None else read
        self.status = TorqueFilterStatus()
        self._t0: float | None = None
        self._held: list[int] = []

    def _build(self, model: Model) -> None:
        """The CasADi functions: the margins, and the rows of the conditions on the torques."""
        self._slices, robot = model.slices, self.robot
        for name, where in model.slices.items():
            if model.direct[where].any():
                raise ValueError(
                    f"{name!r}: a TorqueFilter keeps barriers on the motion of the robot, not on "
                    "torques or on the energy of the virtual mechanism"
                )
        self._shape = (int(model.h.numel()), robot.space.nv, model.n_u)
        x, options = [model.x], {"cse": True}
        parts = (model.M, model.r, model.B, model.C, model.c0, model.weights, model.rates)
        out = ca.vertcat(*[ca.vec(ca.densify(e)) for e in parts])
        self._rows = ca.Function("rows", x, [out], ["x"], ["rows"], options)
        self._margins = ca.Function("margins", x, [model.h], ["x"], ["h"], options)
        one = ca.SX.eye(robot.space.nv)
        self._direct = model.B.is_square() and bool(ca.is_equal(model.B, one, 2))

    def _limits(self, given: ArrayLike | None) -> np.ndarray:
        n_u = self._shape[2]
        if given is None:
            mine = self.robot.params
            given = mine["limits.torque"].value if "limits.torque" in mine else np.inf
        limit = np.array(np.broadcast_to(np.asarray(given, dtype=float).ravel(), n_u))
        if not np.all(limit > 0.0):
            raise ValueError(f"torque limits are positive, got {limit}")
        return limit

    def reset(self) -> None:
        """Time counts from the next call; the controller calls it."""
        self._t0 = None
        self._held = []
        self.status = TorqueFilterStatus()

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
        A, b, *_ = self._conditions(q, v, t)
        return A, b

    def _conditions(self, q: Any, v: Any, t: float) -> list[np.ndarray]:
        """A, b, the metric S = (Bᵀ M⁻¹ B)⁻¹ (a push f on the torques moves them by S f), the
        barriers' weights and the motors' rates."""
        m, nv, nu = self._shape
        out = np.asarray(self._rows(np.concatenate([q, v, self.params, [t]]))).ravel()
        if not np.isfinite(out).all():
            raise ValueError("the state holds NaN or infinity: no safe torque exists")
        sizes = [nv * nv, nv, nv * nu, m * nv, m, m]
        M, r, B, C, d, weights, rates = np.split(out, np.cumsum(sizes))
        mass, drive, C = M.reshape(nv, nv).T, B.reshape(nu, nv).T, C.reshape(nv, m).T
        solved = np.linalg.solve(mass, np.column_stack([drive, r]))
        if self._direct:
            metric = 0.5 * (mass + mass.T)
        else:  # torques that move nothing (more motors than joints) stay as they are
            H = drive.T @ solved[:, :nu]
            H = 0.5 * (H + H.T)
            metric = np.linalg.inv(H + SMALL * np.diag(H.diagonal()))
        return [C @ solved[:, :nu], C @ solved[:, nu] - d, metric, weights, rates]

    def __call__(self, u: np.ndarray, meas: Signals) -> np.ndarray:
        """The corrected torques [N·m]."""
        if self._t0 is None:
            self._t0 = meas.t
        q, v = self._read(meas)
        u = np.asarray(u, dtype=float)
        if not np.isfinite(u).all():
            raise ValueError("the command holds NaN or infinity")
        A, b, metric, weights, rates = self._conditions(q, v, meas.t - self._t0)
        limit, give = self.torque_limit, 1.0 / (self.penalty * weights)
        safe, force, self._held, solved = nearest(u, A, b, metric, -limit, limit, give, self._held)
        if not self._held:
            self.status = TorqueFilterStatus()
            return u
        slack = np.maximum(b - A @ safe, 0.0)
        pushing = {n: where for n, where in self._slices.items() if force[where].max() > 0.0}
        self.status = TorqueFilterStatus(
            force={name: float(force[where].max()) for name, where in pushing.items()},
            slack={name: float(slack[where].max()) for name, where in pushing.items()},
            power=float((safe - u) @ rates),
            limited=bool(np.any(np.abs(safe) >= limit)),
            solved=solved,
        )
        return safe
