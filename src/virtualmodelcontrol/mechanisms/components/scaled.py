"""A spring or a damper scaled by a positive coordinate of the configuration, still passive."""

from __future__ import annotations

from typing import Any

import casadi as ca

from ...core.params import Param
from ..coordinates.base import Context, Coordinate
from ..coordinates.ops import Stack
from .base import Component


class Scaled(Component):
    """``component`` with its force and energy times a positive ``gain``, a scalar coordinate
    g(q, z, p, t) (``Gated`` does the same with a Param).

    A spring's energy is g V(y). It acts on the stacked coordinate (y, g), so its force is the
    whole gradient, g f on y and −V on g: it stays a potential, and passive, for any g. The part
    on g is the torque −V ∂g/∂q, small where g changes slowly. A damper's force is g f(y, ẏ),
    which only dissipates while g > 0. ``ProjectedEfficiency`` gives the gain of a spring that
    presses with its own force through motors that lose some of their torque.
    """

    def __init__(self, component: Component, gain: Coordinate) -> None:
        if component.kind not in ("storage", "dissipation"):
            raise TypeError(f"Scaled takes a spring or a damper, not a {component.kind} component")
        if gain.dim != 1:
            raise ValueError(f"the gain is a scalar coordinate, not one of {gain.dim} entries")
        super().__init__(Stack(component.coord, gain))
        self.component, self.gain = component, gain
        self.kind = component.kind

    def params(self) -> dict[str, Param]:
        """The element's Params."""
        return self.component.params()

    def reads(self) -> tuple[Coordinate, ...]:
        """What the element reads: (y, g), and what the element reads besides y."""
        return (self.coord, *self.component.reads()[1:])

    def energy(self, ctx: Context, y: Any) -> Any:
        """g V(y)."""
        n = self.component.coord.dim
        return y[n] * self.component.energy(ctx, y[:n])

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """(g f, −V) for a spring, (g f, 0) for a damper."""
        n = self.component.coord.dim
        f = y[n] * self.component.force(ctx, y[:n], yd[:n])
        if self.kind == "storage":
            return ca.vertcat(f, -self.component.energy(ctx, y[:n]))
        return ca.vertcat(f, 0.0 * y[n])

    def __repr__(self) -> str:
        return f"Scaled({self.component!r}, gain={self.gain!r})"
