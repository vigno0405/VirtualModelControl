"""Barriers: what a ``SafetyFilter`` keeps true, each on one coordinate of the robot."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import casadi as ca
import numpy as np

from ..core.params import Param
from ..core.registry import register
from ..mechanisms import Coordinate, Custom, Mechanism, Stack
from ..mechanisms.components.base import Component
from ..mechanisms.coordinates.base import Context

DECAY = 10.0
"""The default ``decay`` of a barrier [1/s]."""


@register("barrier", "bounds")
class Barrier(Component):
    """Keeps a coordinate y between ``minimum`` and ``maximum`` (one of them, or both), in its unit.

    The margins h are y − ``minimum`` and ``maximum`` − y. A ``SafetyFilter`` keeps them positive
    by asking ḧ + 2λ ḣ + λ² h ≥ 0, with λ the ``decay`` [1/s]: at a distance h from the bound, y
    approaches it no faster than λ h. A large decay corrects late and hard, a small one early and
    gently. Bounds are scalars or have one entry per entry of y; one that is infinite when the
    filter is made is left out. Everything is an ``episode`` Param.

    A new kind of barrier is a subclass with its own ``margin``. When the margin contains the rate
    ẏ, the filter asks ḣ + λ h ≥ 0.
    """

    kind = "barrier"

    def __init__(
        self, coord: Coordinate, minimum: Any = None, maximum: Any = None, *, decay: Any = DECAY
    ) -> None:
        super().__init__(coord)
        self.minimum, self.maximum = (
            None
            if bound is None
            else self._param(name, bound, unit=unit, scope="episode", bounds=(-np.inf, np.inf))
            for name, bound, unit in (
                ("minimum", minimum, self._unit()),
                ("maximum", maximum, self._unit()),
            )
        )
        for bound in (self.minimum, self.maximum):
            if bound is not None and bound.size not in (1, coord.dim):
                raise ValueError(f"{bound.name}: 1 or {coord.dim} entries, got {bound.size}")
        self.decay = self._param("decay", decay, unit="1/s", scope="episode")

    def _unit(self) -> str:
        return self.coord.unit

    def margin(self, ctx: Context, y: Any, yd: Any) -> Any:
        """The margins h (a column) that must stay positive, from the coordinate's value ``y`` and
        its rate ``yd``."""
        return self.bounded(ctx, y)

    def bounded(self, ctx: Context, x: Any) -> Any:
        """x − ``minimum`` and ``maximum`` − x, for the bounds that are finite."""
        rows = []
        for bound, sign in ((self.minimum, 1.0), (self.maximum, -1.0)):
            if bound is None:
                continue
            finite = np.broadcast_to(np.isfinite(np.ravel(bound.value)), self.coord.dim)
            value = ca.vec(ctx.param(bound))
            for i in np.flatnonzero(finite):
                rows.append(sign * (x[int(i)] - value[int(i) if bound.size > 1 else 0]))
        if not rows:
            raise ValueError(f"{type(self).__name__} needs a finite minimum or maximum")
        return ca.vertcat(*rows)


@register("barrier", "speed")
class SpeedBarrier(Barrier):
    """Keeps the rate ẏ of a coordinate between ``minimum`` and ``maximum``, in its unit per second.

    ``SpeedBarrier(joints, -2.0, 2.0)`` limits the joints' rates on both sides. The rate approaches
    a bound no faster than λ h, with h the distance to it and λ the ``decay`` [1/s].
    """

    def _unit(self) -> str:
        return f"{self.coord.unit}/s"

    def margin(self, ctx: Context, y: Any, yd: Any) -> Any:
        """The distance of the rate to its bounds."""
        return self.bounded(ctx, yd)


def _limit(robot: Mechanism, name: str) -> Param:
    try:
        return robot.params[f"limits.{name}"]
    except KeyError:
        raise ValueError(
            f"the robot {robot.name!r} has no Param 'limits.{name}' (a robot from a URDF has "
            "them): add it with robot.add_param, or make a barrier with your own bounds"
        ) from None


def joint_limits(robot: Mechanism, margin: float = 0.0, *, decay: Any = DECAY) -> Barrier:
    """The joints between the robot's ``limits.lower`` and ``limits.upper``, at least ``margin``
    [rad, or m] from both."""
    lower, upper = _limit(robot, "lower").value, _limit(robot, "upper").value
    return Barrier(robot.joint(slice(None)), lower + margin, upper - margin, decay=decay)


def speed_limits(robot: Mechanism, fraction: float = 1.0, *, decay: Any = DECAY) -> SpeedBarrier:
    """The joints' rates within ``fraction`` of the robot's ``limits.velocity``."""
    if robot.space.nq != robot.space.nv:
        raise ValueError(
            "a robot with a floating base or a ball joint has rates that are not those of q: "
            "use a SpeedBarrier on the joints to limit"
        )
    speed = fraction * _limit(robot, "velocity").value
    return SpeedBarrier(robot.joint(slice(None)), -speed, speed, decay=decay)


def clearance(
    robot: Mechanism, points: Iterable[Any], surface: Callable[[Coordinate], Coordinate]
) -> Coordinate:
    """The distances [m] of spheres on the robot to a surface, one entry each, for a ``Barrier``.

    ``points`` are (site, offset [m], radius [m]), as ``robots.franka.link_points`` or
    ``robots.urdf.link_points`` give them. ``surface`` makes the distance of a point:
    ``lambda p: vmc.SphereDistance(p, center, 0.1)``. With ``center`` a Param (or a ``Ref`` that
    is subtracted from p), all the points see the same obstacle, and one change moves it.
    """

    def gap(site: str, offset: Any, radius: float) -> Coordinate:
        distance = surface(robot.point(site, offset=offset))
        return Custom(lambda d: d - radius, [distance], dim=1, unit="m")

    gaps = [gap(*point) for point in points]
    if not gaps:
        raise ValueError("no points to keep clear")
    return Stack(*gaps)
