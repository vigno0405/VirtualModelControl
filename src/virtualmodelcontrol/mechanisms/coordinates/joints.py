"""Joint coordinates of the robot, and states of virtual degrees of freedom."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike

from .base import Context, Coordinate


def as_indices(index: Any) -> list[int]:
    """An int (a numpy integer too) or a sequence of them, as a list of ints."""
    try:
        return [operator.index(index)]
    except TypeError:
        return [int(i) for i in index]


def select_indices(index: Any, n: int, what: str = "coordinates") -> list[int]:
    """The entries an index (an int, a slice or a list of ints) picks out of ``n``, negative ones
    counting from the end; a ValueError when one is out of range."""
    if isinstance(index, slice):
        for bound in (index.start, index.stop):
            if bound is not None and not -n <= bound <= n:
                raise ValueError(f"{index} is out of range: there are {n} {what}")
        return list(range(*index.indices(n)))
    picked = as_indices(index)
    for i in picked:
        if not -n <= i < n:
            raise ValueError(f"index {i} is out of range: there are {n} {what}")
    return [i % n for i in picked]


class Joint(Coordinate):
    """Entries of the robot's generalized coordinates q: an index, a slice or a list of indices.

    Built by hand, a slice needs a non-negative stop; ``robot.joint`` also counts from the end.
    """

    def __init__(self, index: int | slice | Sequence[int], unit: str = "") -> None:
        if isinstance(index, slice):
            if index.stop is None:
                raise ValueError("a Joint slice needs an explicit stop")
            if index.stop < 0 or (index.start or 0) < 0:
                raise ValueError(
                    "give a non-negative stop (and start): a Joint does not know how many "
                    "coordinates there are, but robot.joint counts from the end"
                )
            indices = list(range(index.stop))[index]
        else:
            indices = as_indices(index)
        super().__init__(len(indices), unit)
        self.indices = indices

    def value(self, ctx: Context) -> Any:
        """Selected entries of q."""
        return ca.vertcat(*[ctx.q[i] for i in self.indices])

    def __repr__(self) -> str:
        return f"Joint({self.indices}, unit={self.unit!r})"


class MotorAngle(Coordinate):
    """Entries of the robot's motor angles θ(q) [rad], as its actuation gives them: positive when a
    motor pulls a tendon. A limit on how far a motor may turn acts on this."""

    def __init__(self, actuation: Any, indices: Sequence[int]) -> None:
        super().__init__(len(indices), "rad")
        self.actuation = actuation
        self.indices = [int(i) for i in indices]

    def value(self, ctx: Context) -> Any:
        """Selected entries of θ(q)."""
        theta = self.actuation.motor_angles(ctx.q, ctx.view(self.actuation.params))
        return ca.vertcat(*[theta[i] for i in self.indices])

    def __repr__(self) -> str:
        return f"MotorAngle({self.indices})"


EFFICIENCY_EPS = 1e-12  # [m²] keeps η_y at 1 where no motor moves the coordinate


def efficiency_matrix(actuation: Any, q: Any, p: dict[str, Any], n: int) -> Any:
    """The torques ``n`` motors deliver per commanded one at small torques, (n, n): the linear
    part of the ``actuation``'s efficiency, as motor torques (diagonal for motors that drive their
    own coordinates), at q with the actuation's Params ``p``."""
    u: Any = (ca.MX.sym if isinstance(q, ca.MX) else ca.SX.sym)("u", n)
    delivered = actuation.allocate(actuation.generalized_force(u, q, p), q, p)
    return ca.substitute(ca.jacobian(delivered, u), u, ca.DM.zeros(n))


def motor_efficiency(robot: Any, q: ArrayLike) -> np.ndarray:
    """``efficiency_matrix`` of the ``robot``'s actuation at the configuration ``q``, as numbers at
    its Params' values: the identity when it has no actuation."""
    from ...core.params import constants

    actuation = robot.actuation
    n = robot.model.space.nv if actuation is None else actuation.motor_sizes(robot.model.space)[1]
    if actuation is None:
        return np.eye(n)
    q = ca.DM(np.asarray(q, dtype=float))
    return np.array(ca.evalf(efficiency_matrix(actuation, q, constants(actuation.params), n)))


def projected_efficiency(robot: Any, q: ArrayLike, tau: ArrayLike) -> float:
    """``ProjectedEfficiency`` as a number: the efficiency of the ``robot``'s motors seen along
    the generalized force ``tau`` at the configuration ``q`` (any scale or sign)."""
    from ...core.params import constants

    actuation = robot.actuation
    if actuation is None:
        return 1.0
    qd, p = ca.DM(np.asarray(q, dtype=float)), constants(actuation.params)
    a = np.array(ca.evalf(actuation.allocate(ca.DM(np.asarray(tau, dtype=float)), qd, p))).ravel()
    E = motor_efficiency(robot, q)
    return float((a @ E @ a + EFFICIENCY_EPS) / (a @ a + EFFICIENCY_EPS))


class ProjectedEfficiency(Coordinate):
    """The efficiency of the robot's motors seen along a scalar coordinate y,

        η_y = aᵀ E a / aᵀ a,

    with a the motor torques that push y with a unit force (the actuation's ``allocate`` of
    ∂y/∂q) and E the motors' efficiency at small torques (``efficiency_matrix``): each motor's
    efficiency weighted by the square of its share of the push. It lies between the smallest and
    the largest efficiency, and is 1 where no motor moves y or the robot has no efficiency. A
    spring on y scaled by 1/η_y (``Scaled``) presses on the surroundings with its own force,
    while the controller still sends the torques it computes.
    """

    def __init__(self, robot: Any, coord: Coordinate) -> None:
        if coord.dim != 1:
            raise ValueError(f"the efficiency is seen along a scalar coordinate, not {coord.dim}")
        super().__init__(1, "")
        self.robot, self.coord = robot, coord

    def children(self) -> tuple[Coordinate, ...]:
        """The coordinate the efficiency is seen along."""
        return (self.coord,)

    def value(self, ctx: Context) -> Any:
        """aᵀ E a / aᵀ a."""
        actuation = self.robot.actuation
        if actuation is None:
            return ca.DM.ones(1, 1)
        y = ctx.value(self.coord)
        space = self.robot.model.space
        tau = ca.mtimes(ca.jacobian(y, ctx.q), space.velocity_map(ctx.q)).T
        p = ctx.view(actuation.params)
        a = actuation.allocate(tau, ctx.q, p)
        E = efficiency_matrix(actuation, ctx.q, p, a.numel())
        return (ca.dot(a, ca.mtimes(E, a)) + EFFICIENCY_EPS) / (ca.dot(a, a) + EFFICIENCY_EPS)

    def __repr__(self) -> str:
        return f"ProjectedEfficiency({self.coord!r})"


class State(Coordinate):
    """Position of a virtual degree of freedom owned by a controller (part of its state z)."""

    def __init__(self, name: str, dim: int = 1, unit: str = "", initial: ArrayLike = 0.0) -> None:
        super().__init__(dim, unit)
        self.name = name
        self.initial = np.broadcast_to(np.asarray(initial, dtype=float), (dim,)).copy()

    def value(self, ctx: Context) -> Any:
        """Slice of z."""
        return ctx.state(self)

    def __repr__(self) -> str:
        return f"State({self.name!r}, dim={self.dim}, unit={self.unit!r})"
