"""The robot's dynamics and the barriers' conditions as CasADi expressions, for the filters."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import casadi as ca
import numpy as np

from ..core.params import Binding, ParamSet
from ..core.signals import Signals
from ..dynamics import compile_dynamics
from ..mechanisms import Mechanism
from ..mechanisms.coordinates.base import Context
from ..models.actuation import Direct
from .barriers import Barrier, State

NAME = "safety"
"""The first part of the names of the barriers' Params: ``safety.<barrier>.<param>``."""


def barrier_mechanism(robot: Mechanism, barriers: Mapping[str, Barrier]) -> Mechanism:
    """The barriers as a mechanism, whose ``params`` are those of the barriers and of the
    coordinates they read."""
    if not barriers:
        raise ValueError("a filter needs at least one barrier")
    space, out = robot.space, Mechanism(NAME)
    actuation: Any = Direct() if robot.actuation is None else robot.actuation
    n_u = actuation.motor_sizes(space)[1]
    for name, barrier in barriers.items():
        if not isinstance(barrier, Barrier):
            raise TypeError(f"{name!r} is not a barrier: {barrier!r}")
        barrier.prepare(space.nq, space.nv, n_u)
        out.add(name, barrier)
    return out


class Model:
    """M a = B ``u`` − r, and a condition c ≥ 0 for each margin h, which is linear in the
    acceleration ``a``.

    The Params that are live in ``binding`` are symbols, the rest numbers. ``step`` [s] is how long
    a command is held: a is then the mean acceleration over it, with the robot's own springs and
    dampers implicit, as in ``Dynamics.step`` (with 0, that of the instant).
    ``energy`` holds two symbols, the energy of the virtual mechanism with the Params chosen now and
    with those of the last step. A margin that depends on ``u``, on ``energy`` or on ``chosen`` (the
    symbols of other quantities that a filter chooses) is ``direct``: its condition is h ≥ 0. Over
    a step the kinetic energy also grows by ½ ``step`` aᵀ M a per second, with M the ``mass``: it is
    left out of the conditions of the rows that are ``braked``.
    """

    def __init__(
        self,
        robot: Mechanism,
        actuation: Any,
        barriers: Mapping[str, Barrier],
        binding: Binding,
        step: float = 0.0,
        chosen: Any = None,
    ) -> None:
        mine, live = ParamSet(), {id(binding.params[name]) for name in binding.live}
        for params in (robot.params, actuation.params):
            mine.merge(params, robot.name)
        runtime = [name for name, param in mine.items() if id(param) in live]
        dynamics = compile_dynamics(robot, runtime, actuation=actuation)
        space, self.n_u = robot.space, dynamics.n_u
        q, v, t = ca.SX.sym("q", space.nq), ca.SX.sym("v", space.nv), ca.SX.sym("t")
        a, u, energy = ca.SX.sym("a", space.nv), ca.SX.sym("u", self.n_u), ca.SX.sym("E", 2)
        self.a, self.u, self.energy = a, u, energy
        self.x = ca.vertcat(q, v, binding.p, t)
        ctx, G = Context(q, binding, t=t), space.velocity_map(q)
        known = [
            ca.vec(binding(param)) if binding.params.has(param) else ca.DM(param.value.ravel("F"))
            for param in (dynamics.params[name] for name in dynamics.live)
        ]
        p = ca.vertcat(ca.SX.zeros(0, 1), *known)
        zero, still = ca.SX.zeros(space.nv), ca.SX.zeros(self.n_u)
        M, r = dynamics.mass(q, p), dynamics.residual(q, v, zero, u, p, t)

        def rate(x: Any) -> Any:
            """ẋ along the motion, with the acceleration a."""
            along = ca.jtimes(x, q, ca.mtimes(G, v)) + ca.jacobian(x, t)
            return along + ca.jtimes(x, v, a)

        state = State(
            ctx,
            ctx.value,
            lambda coord: rate(ctx.value(coord)),
            q=q,
            v=v,
            t=t,
            kinetic=0.5 * ca.dot(v, ca.mtimes(M, v)),
            torque=u,
            stored=energy[0],
            power=(energy[0] - energy[1]) / (step or 1.0),
        )
        self.chosen = ca.SX.zeros(0, 1) if chosen is None else chosen
        choice = ca.vertcat(u, energy, self.chosen)
        margins, conditions, weights, direct, braked = [], [], [], [], []
        self.slices: dict[str, slice] = {}
        start = 0
        for name, barrier in barriers.items():
            h, decay = barrier.margins(state), ctx.param(barrier.decay)
            if barrier.brake is not None:
                if ca.depends_on(h, ca.vertcat(v, t, choice)):
                    raise ValueError(
                        f"{name!r}: brake is for a bound on the robot's configuration that does "
                        "not move"
                    )
                force = ctx.param(barrier.brake)
                h, onwards = force * h - state.kinetic, force * ca.jtimes(h, q, ca.mtimes(G, a))
            chosen_now = bool(ca.depends_on(h, choice))
            if chosen_now:
                condition = h
            elif barrier.brake is not None:  # at the mean velocity over the step, v + a step / 2
                condition = rate(h) + decay * h + 0.5 * step * onwards
            elif ca.depends_on(h, v):
                condition = rate(h) + decay * h
            else:
                dh = rate(h)
                condition = rate(dh) + 2 * decay * dh + decay**2 * h
            self.slices[name] = slice(start, start + int(h.numel()))
            start += int(h.numel())
            margins.append(h)
            conditions.append(condition)
            weights.append(ctx.param(barrier.weight) * ca.SX.ones(h.numel(), 1))
            direct += [chosen_now] * int(h.numel())
            braked += [barrier.brake is not None] * int(h.numel())
        self.h, self.condition = ca.vertcat(*margins), ca.vertcat(*conditions)
        self.weights, self.direct = ca.vertcat(*weights), np.array(direct)
        self.braked, self.mass = np.array(braked), M

        self.B, r = -ca.jacobian(r, u), ca.substitute(r, u, still)
        if step:
            f = dynamics.forces(q, v, still, p, t)
            K = ca.mtimes(ca.jacobian(f, q), G)
            M = M - step * ca.jacobian(f, v) - step**2 * K
            r = r - step * ca.mtimes(K, v)
        self.M, self.r = M, r
        self.rates = actuation.motor_rates(q, v, binding.view(actuation.params))
        self.C, self.c0 = ca.jacobian(self.condition, a), ca.substitute(self.condition, a, zero)
        mass = np.array(dynamics.mass(space.neutral(), dynamics.live_values()))
        if not np.linalg.matrix_rank(mass) == space.nv:
            raise ValueError(
                f"the filter needs the dynamics of {robot.name!r}, and some of its joints "
                "move no mass"
            )


def state_reader(
    robot: Mechanism, actuation: Any, binding: Binding, params: Callable[[], np.ndarray]
) -> Callable[[Signals], tuple[Any, Any]]:
    """How to read the state (q, v) of a measurement: through the motors, if they tell all of it,
    with the live ``params``, else ``meas["q"]`` and ``meas["v"]``."""
    space = robot.space
    n_angles, n_rates = actuation.motor_sizes(space)
    if n_rates < space.nv:
        return lambda meas: (meas["q"], meas["v"])
    theta, theta_dot = ca.SX.sym("theta", n_angles), ca.SX.sym("theta_dot", n_rates)
    pa = binding.view(actuation.params)
    q = actuation.config_from_motors(theta, pa)
    v = actuation.velocity_from_motors(q, theta_dot, pa)
    if ca.is_equal(q, theta) and ca.is_equal(v, theta_dot):  # the motors are the joints
        return lambda meas: (meas["motor_position"], meas["motor_velocity"])
    state = ca.Function("state", [theta, theta_dot, binding.p], [q, v])

    def through_the_motors(meas: Signals) -> tuple[Any, Any]:
        q, v = state(meas["motor_position"], meas["motor_velocity"], params())
        return np.array(q).ravel(), np.array(v).ravel()

    return through_the_motors
