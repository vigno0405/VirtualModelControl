"""QuasiStatic: the closed loop without inertia, from the measured configuration to rest."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike

from ..mechanisms.coordinates.references import Ref
from .builder import Builder
from .shooting import ShootingTrajectory, add_steps, pack_steps
from .virtual import NO_Z

NEWTON = 30  # at most, per node of the starting path


@dataclass
class QuasiStaticTrajectory(ShootingTrajectory):
    """The nodes of a quasi-static path. Their times are ``t``: the last step, to rest, is
    longer than the others. ``guess`` (x, p) → (q, v) is the path a solve starts from when no
    warm start gives one."""

    guess: Callable[[Any, Any], tuple[np.ndarray, np.ndarray]] | None = None

    @property
    def times(self) -> list[Any]:
        """The node times [s]."""
        return [float(tk) for tk in self.t]

    @property
    def horizon(self) -> Any:
        """The time from the first node to the last [s], the rest node included."""
        return float(self.t[-1])


class QuasiStatic:
    """The closed loop's path from ``q0`` with its inertia left out: at every node the robot's
    forces, the controller's included, balance (``Dynamics.forces`` is zero).

    The path has ``nodes`` nodes over ``horizon`` [s]. Its velocities are the backward
    differences of the nodes, an implicit Euler step that is stable for any step size, so a
    few nodes cover a long motion. The damping, the robot's own or the controller's dampers,
    sets how fast the path goes; without damping on a coordinate the velocity is not defined,
    and the build says so. ``rest`` adds one node more, one step of ``rest`` × ``horizon``
    after the last (at ``rest_time``): a step that long lands where the robot settles. Put the
    task's cost there, ``Cost(..., t_from=rest_time)``. Where the springs make several rest
    poses (obstacle springs do), put it on the path's last node too, ``t_from=horizon``: one
    long step may land in a basin the path never enters, a rest the robot does not reach.
    ``rest=None`` leaves it out.

    ``steps`` names live Params (glob patterns) that the plan tunes: each takes one value for
    the whole path, applied at its start, and ``Result.steps`` gives it (one row). Declare them
    as parameters, and each solve starts from the values they have now; ``Retuner`` does it.
    ``q0`` is a parameter of the program when the problem declares ``quasistatic.q0``.
    ``scales`` are the typical sizes of q and v.

    ``guess`` is the path a solve starts from when its warm start gives none: ``"rollout"``, the
    path the Params give from ``q0``, node by node with Newton steps on the balance (each at most
    the size of q in ``scales``), then the rest node; ``"rest"``, every node at ``q0``. From a node
    where Newton does not converge on, the rollout holds the node before it; a configuration
    space with quaternions starts from ``"rest"``.

    The controller's time at a node is the node's time. A controller with virtual states is not
    supported.
    """

    name = "quasistatic"
    motion = True

    def __init__(
        self,
        q0: ArrayLike,
        horizon: float,
        nodes: int,
        *,
        steps: Sequence[str] = (),
        rest: float | None = 10.0,
        scales: tuple[float, float] = (1.0, 1.0),
        guess: str = "rollout",
    ) -> None:
        if nodes < 2:
            raise ValueError("a quasi-static path needs at least 2 nodes")
        if horizon <= 0.0:
            raise ValueError("the horizon must be positive")
        if rest is not None and rest <= 0.0:
            raise ValueError("rest is a positive multiple of the horizon, or None")
        if len(scales) != 2 or min(scales) <= 0.0:
            raise ValueError("scales are two positive numbers: the sizes of q and v")
        if guess not in ("rollout", "rest"):
            raise ValueError(f"guess is 'rollout' or 'rest', not {guess!r}")
        self.guess = guess
        q0 = np.asarray(q0, dtype=float).ravel()
        self._q0 = Ref("q0", q0.size, q0, unit="")
        self.horizon, self.nodes = float(horizon), int(nodes)
        self.steps, self.scales = tuple(steps), scales
        self.rest = None if rest is None else float(rest)

    @property
    def rest_time(self) -> float:
        """The time [s] of the rest node."""
        if self.rest is None:
            raise ValueError("this path has no rest node: it was made with rest=None")
        return self.horizon * (1.0 + self.rest)

    def coordinates(self) -> tuple[Any, ...]:
        """The start, as a reference: the Param ``quasistatic.q0``."""
        return (self._q0,)

    def build(self, builder: Builder) -> None:
        """Add the nodes, the steps, the balance of forces and the trajectory."""
        space = builder.plant.model.space
        nq, nv = space.nq, space.nv
        q_now = self._q0.param.value
        if q_now.size != nq:
            raise ValueError(f"q0 needs {nq} entries, got {q_now.size}")
        compiled, dynamics = builder.compiled, builder.dynamics
        if np.asarray(compiled.z0).size:
            raise ValueError("a quasi-static path takes no controller with virtual states")
        h = self.horizon / (self.nodes - 1)
        t = np.arange(self.nodes) * h
        if self.rest is not None:
            t = np.append(t, self.rest_time)
        n = t.size
        sq, sv = self.scales
        inf = np.inf
        Q = builder.variables.add("q", n * nq, -inf, inf, np.tile(q_now, n), sq)
        V = builder.variables.add("v", n * nv, -inf, inf, np.zeros(n * nv), sv)
        qs = [Q[k * nq : (k + 1) * nq] for k in range(n)]
        vs = [V[k * nv : (k + 1) * nv] for k in range(n)]

        stepped, steps = add_steps(builder, self.steps, 1)
        now = builder.pack(compiled.params, compiled.live)
        law_params = pack_steps(builder, steps, 0)
        p_dyn = builder.pack(dynamics.params, dynamics.live)
        self._check_damping(builder, q_now, law_params, p_dyn)

        us, balance, rates = [], [], []
        for k in range(n):
            tk = float(t[k])
            u, _ = builder.command(compiled, qs[k], vs[k], NO_Z, law_params, tk)
            us.append(u)
            balance.append(dynamics.forces(qs[k], vs[k], u, p_dyn, tk))
            if k:
                step = float(t[k] - t[k - 1])
                rates.append(vs[k] - space.difference(qs[k], qs[k - 1]) / step)
        start = space.difference(qs[0], builder.value(self._q0.param))
        builder.constrain("start", start, 0.0, 0.0)
        builder.constrain("path", ca.vertcat(*rates), 0.0, 0.0)
        builder.constrain("balance", ca.vertcat(*balance), 0.0, 0.0)
        on_manifold = ca.vertcat(*[space.on_manifold(q) for q in qs])
        if on_manifold.shape[0]:  # the nodes of a quaternion are unit ones
            builder.constrain("manifold", on_manifold, 0.0, 0.0)
        zeros = [ca.DM.zeros(nv, 1)] * n
        builder.output("u", ca.horzcat(*us))
        builder.output("a", ca.MX(ca.DM.zeros(nv, n)))
        builder.output("horizon", ca.MX(self.horizon))
        builder.trajectory = QuasiStaticTrajectory(
            t=t,
            dt=h,
            q=qs,
            v=vs,
            a=zeros,
            u=us,
            blend=np.ones(n),
            shapes={"q": (n, nq), "v": (n, nv)},
            evaluate=builder.evaluate,
            z=[NO_Z] * n,
            stepped=stepped,
            steps=steps,
            params=[law_params],
            now=now,
            dissipated=[],
            guess=self._guess(builder, t, law_params, p_dyn),
        )

    def _guess(self, builder: Builder, t: np.ndarray, p_law: Any, p_dyn: Any) -> Any:
        """The starting path (x, p) → (q, v), nodes × size: the rollout, or every node at q0."""
        space = builder.plant.model.space
        nq, n = space.nq, t.size
        x, p = builder.variables.x, builder._p
        known = x.shape[0]  # terms add their variables after these: the guess does not need them
        start = ca.Function("start", [x, p], [builder.value(self._q0.param)])

        def at_rest(xv: Any, pv: Any) -> tuple[np.ndarray, np.ndarray]:
            q0 = np.array(start(xv[:known], pv)).ravel()
            return np.tile(q0, (n, 1)), np.zeros((n, space.nv))

        manifold = space.on_manifold(ca.MX.sym("q", nq)).shape[0]
        if self.guess == "rest" or nq != space.nv or manifold:
            return at_rest
        compiled, dynamics = builder.compiled, builder.dynamics
        q, v = ca.MX.sym("q", nq), ca.MX.sym("v", nq)
        h, tk = ca.MX.sym("h"), ca.MX.sym("t")
        u, _ = builder.command(compiled, q, v, NO_Z, p_law, tk)
        left = dynamics.forces(q, v, u, p_dyn, tk)
        # the balance at a node, and its derivatives by q (with v = (q - before) / h) and by v
        slope = [ca.jacobian(left, q) + ca.jacobian(left, v) / h, ca.jacobian(left, v)]
        balance = ca.Function("balance", [q, v, h, tk, x, p], [left, *slope])
        try:  # faster, when every part has a scalar form
            balance = balance.expand()
        except RuntimeError:
            pass
        largest, tol = self.scales[0], 1e-9 * self.scales[0]

        def rolled(xv: Any, pv: Any) -> tuple[np.ndarray, np.ndarray]:
            xv = xv[:known]
            qs, vs = at_rest(xv, pv)
            r, _, dv = (np.array(a) for a in balance(qs[0], vs[0], 1.0, 0.0, xv, pv))
            vs[0] = -np.linalg.solve(dv, r.ravel())  # at the first node the velocity balances
            for k in range(1, n):
                step, tn, qk = float(t[k] - t[k - 1]), float(t[k]), qs[k - 1].copy()
                for _ in range(NEWTON):
                    r, dq, _ = (
                        np.array(a) for a in balance(qk, (qk - qs[k - 1]) / step, step, tn, xv, pv)
                    )
                    move = -np.linalg.solve(dq, r.ravel())
                    size = float(np.max(np.abs(move)))
                    qk = qk + move * min(1.0, largest / (size + 1e-12))
                    if not size >= tol:  # converged, or not finite
                        break
                if not size < tol:  # from here on the rollout holds the node before
                    qs[k:], vs[k:] = qs[k - 1], 0.0
                    break
                qs[k], vs[k] = qk, (qk - qs[k - 1]) / step
            return qs, vs

        return rolled

    def _check_damping(self, builder: Builder, q0: np.ndarray, p_law: Any, p_dyn: Any) -> None:
        """Raise if the closed loop has no damping along some direction at ``q0``: the
        derivative of the forces by the velocity, the controller's dampers included."""
        space = builder.plant.model.space
        q, v = ca.MX.sym("q", space.nq), ca.MX.sym("v", space.nv)
        u, _ = builder.command(builder.compiled, q, v, NO_Z, p_law, 0.0)
        damping = ca.jacobian(builder.dynamics.forces(q, v, u, p_dyn, 0.0), v)
        variables = builder.variables
        function = ca.Function("damping", [q, v, variables.x, builder._p], [damping])
        p = np.zeros(builder._p.numel())
        for name, where in builder._p_slices.items():
            p[where] = builder.params[name].value.ravel(order="F")
        matrix = np.array(function(q0, np.zeros(space.nv), variables.init, p))
        values = np.linalg.svd(matrix, compute_uv=False)
        if values.size and values.min() <= 1e-9 * max(float(values.max()), 1.0):
            raise ValueError(
                "the quasi-static path needs damping on every coordinate: the robot's own or "
                "the controller's dampers"
            )
