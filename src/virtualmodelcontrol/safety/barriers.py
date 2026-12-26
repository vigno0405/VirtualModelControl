"""Barriers: what a ``SafetyFilter`` keeps true, each on one quantity of the robot."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import casadi as ca
import numpy as np

from ..core.params import Param
from ..core.registry import register
from ..core.units import force_unit
from ..mechanisms import Coordinate, Custom, Mechanism, Stack
from ..mechanisms.components.base import Component
from ..mechanisms.coordinates.base import Context

DECAY = 10.0
"""The default ``decay`` of a barrier [1/s]."""
FREE = (-np.inf, np.inf)


class State:
    """What the function of a ``Barrier`` reads, as CasADi expressions.

    ``q``, ``v`` and ``t`` [s] are the robot's state and the time; ``s(coord)`` and
    ``s.rate(coord)`` the value and the rate of a coordinate; ``kinetic`` [J] the kinetic energy of
    the robot. The others depend on what the filter chooses: ``torque``, the motor torques of the
    virtual mechanism [N·m]; ``stored`` [J], its energy; and ``power`` [W], the energy that the
    filter's change of the Params adds to it, per second.
    """

    def __init__(
        self,
        ctx: Context,
        value: Callable[[Coordinate], Any],
        rate: Callable[[Coordinate], Any],
        **quantities: Any,
    ) -> None:
        self.ctx, self._value, self._rate = ctx, value, rate
        self.q, self.v, self.t = quantities["q"], quantities["v"], quantities["t"]
        self.kinetic, self.stored = quantities["kinetic"], quantities["stored"]
        self.torque, self.power = quantities["torque"], quantities["power"]

    def __call__(self, coord: Coordinate) -> Any:
        """The value of a coordinate, a column."""
        return self._value(coord)

    def rate(self, coord: Coordinate) -> Any:
        """The rate of a coordinate, a column."""
        return self._rate(coord)


@register("barrier", "bounds")
class Barrier(Component):
    """Keeps a quantity y between ``minimum`` and ``maximum`` (one of them, or both), in its unit.

    ``quantity`` is a coordinate, or a function of the ``State`` s written with CasADi operations:
    ``lambda s: s.kinetic``. The margins h are y − ``minimum`` and ``maximum`` − y. How a filter
    keeps them positive depends on what they are made of, which it finds by itself:

    - of the configuration, as a distance: ḧ + 2λ ḣ + λ² h ≥ 0, with λ the ``decay`` [1/s]. At a
      distance h from the bound, y approaches it no faster than λ h. A large decay corrects late and
      hard, a small one early and gently.
    - of the velocity, as a speed or the kinetic energy: ḣ + λ h ≥ 0.
    - of what the filter chooses, as a torque or the power: h ≥ 0.

    With ``brake`` F [N, or N·m on an angle], a distance is kept through the energy: the kinetic
    energy of the robot stays below F h, the work of the force F over the distance that is left. It
    needs no accelerations, and is only for bounds that do not move.

    When the barriers cannot all hold, a miss of one with a larger ``weight`` costs more. Bounds are
    scalars or have one entry per entry of y; one that is infinite when the filter is made is left
    out. Everything is an ``episode`` Param.

    A new kind of barrier is a function, or a subclass with its own ``margin``.
    """

    kind = "barrier"

    def __init__(
        self,
        quantity: Coordinate | Callable[[State], Any],
        minimum: Any = None,
        maximum: Any = None,
        *,
        decay: Any = DECAY,
        weight: Any = 1.0,
        brake: Any = None,
    ) -> None:
        if not (isinstance(quantity, Coordinate) or callable(quantity)):
            raise TypeError(
                f"a barrier is on a coordinate or on a function of the state, got {quantity!r}"
            )
        super().__init__(quantity)  # type: ignore[arg-type]
        self._function: Callable[[State], Any] | None = None
        self._reads: tuple[Coordinate, ...] = ()
        self._dim = 0  # of a function: known once a filter has run it
        if isinstance(quantity, Coordinate):
            self._reads, self._dim = (quantity,), quantity.dim
        else:
            self._function = quantity
        self.minimum, self.maximum = (
            None
            if bound is None
            else self._param(name, bound, unit=self._unit(), scope="episode", bounds=FREE)
            for name, bound in (("minimum", minimum), ("maximum", maximum))
        )
        if self._dim:
            self._check()
        self.decay = self._param("decay", decay, unit="1/s", scope="episode")
        self.weight = self._param("weight", weight, unit="", scope="episode")
        unit = force_unit(getattr(quantity, "unit", ""))
        self.brake = (
            None if brake is None else self._param("brake", brake, unit=unit, scope="episode")
        )

    def _unit(self) -> str:
        return getattr(self.coord, "unit", "")

    def _check(self) -> None:
        for bound in (self.minimum, self.maximum):
            if bound is not None and bound.size not in (1, self._dim):
                raise ValueError(f"{bound.name}: 1 or {self._dim} entries, got {bound.size}")

    def reads(self) -> tuple[Coordinate, ...]:
        """The coordinates that the quantity is made of."""
        return self._reads

    def prepare(self, nq: int, nv: int, n_u: int) -> None:
        """Run the function once on free symbols, to know its size and the coordinates it reads."""
        if self._function is None:
            return
        found: list[Coordinate] = []

        def free(coord: Coordinate) -> Any:
            if not isinstance(coord, Coordinate):
                raise TypeError(f"s(...) takes a coordinate, got {coord!r}")
            found.append(coord)
            return ca.SX.sym("y", coord.dim)

        sizes = {"q": nq, "v": nv, "t": 1, "torque": n_u, "kinetic": 1, "stored": 1, "power": 1}
        symbols = {name: ca.SX.sym(name, size) for name, size in sizes.items()}
        y = _column(self._function(State(None, free, free, **symbols)))  # type: ignore[arg-type]
        self._reads, self._dim = tuple(found), int(y.numel())
        self._check()

    def margins(self, s: State) -> Any:
        """The margins h (a column) in the state ``s``."""
        if self._function is None:
            h = self.margin(s.ctx, s(self.coord), s.rate(self.coord))
        else:
            h = self.margin(s.ctx, _column(self._function(s)), None)
        return ca.densify(h)

    def margin(self, ctx: Context, y: Any, yd: Any) -> Any:
        """The margins h (a column) that must stay positive, from the quantity's value ``y`` and
        its rate ``yd`` (of a coordinate)."""
        return self.bounded(ctx, y)

    def bounded(self, ctx: Context, x: Any) -> Any:
        """x − ``minimum`` and ``maximum`` − x, for the bounds that are finite."""
        rows = []
        for bound, sign in ((self.minimum, 1.0), (self.maximum, -1.0)):
            if bound is None:
                continue
            finite = np.broadcast_to(np.isfinite(np.ravel(bound.value)), self._dim)
            value = ca.vec(ctx.param(bound))
            for i in np.flatnonzero(finite):
                rows.append(sign * (x[int(i)] - value[int(i) if bound.size > 1 else 0]))
        if not rows:
            raise ValueError(f"{type(self).__name__} needs a finite minimum or maximum")
        return ca.vertcat(*rows)


def _column(x: Any) -> Any:
    return ca.vec(ca.densify(ca.SX(ca.vertcat(*x) if isinstance(x, (list, tuple)) else x)))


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


def joint_limits(robot: Mechanism, margin: float = 0.0, **options: Any) -> Barrier:
    """The joints between the robot's ``limits.lower`` and ``limits.upper``, at least ``margin``
    [rad, or m] from both. ``options`` are those of ``Barrier``."""
    lower, upper = _limit(robot, "lower").value, _limit(robot, "upper").value
    return Barrier(robot.joint(slice(None)), lower + margin, upper - margin, **options)


def speed_limits(robot: Mechanism, fraction: float = 1.0, **options: Any) -> SpeedBarrier:
    """The joints' rates within ``fraction`` of the robot's ``limits.velocity``. ``options`` are
    those of ``Barrier``."""
    if robot.space.nq != robot.space.nv:
        raise ValueError(
            "a robot with a floating base or a ball joint has rates that are not those of q: "
            "use a SpeedBarrier on the joints to limit"
        )
    speed = fraction * _limit(robot, "velocity").value
    return SpeedBarrier(robot.joint(slice(None)), -speed, speed, **options)


def torque_limits(robot: Mechanism, fraction: float = 1.0, **options: Any) -> Barrier:
    """The torques of the virtual mechanism within ``fraction`` of the robot's ``limits.torque``.
    ``options`` are those of ``Barrier``."""
    most = fraction * _limit(robot, "torque").value
    return Barrier(lambda s: s.torque, -most, most, **options)


def clearance(
    robot: Mechanism, points: Iterable[Any], surface: Callable[[Coordinate], Coordinate]
) -> Coordinate:
    """The distances [m] of spheres on the robot to a surface, one entry each, for a ``Barrier`` and
    for the ``SurfaceGaussianSpring`` that keeps it.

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
