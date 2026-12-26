"""Neural components: springs, dampers and inertances whose laws are small networks.

The network gives an energy, a damping matrix or an inertia, never a force. So for any weights a
spring stores what it gives back, a damper takes energy and an inertia is positive, and a
mechanism with networks is a port-Hamiltonian system by construction, trained or not. The weights
are Params, ``W1``, ``b1``, ``W2``, ... in each component (``vmc.learning`` trains them).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import casadi as ca
import numpy as np

from ...core.params import Param
from ...core.registry import register
from ...core.units import damping_unit, inertance_unit, stiffness_unit
from ..coordinates.base import Context, Coordinate
from .base import Component, scaled

HIDDEN = (16, 16)
"""The default number of neurons of each hidden layer."""


class Neural(Component):
    """A component with a network N(x) of its input x = ``on`` (by default, its own coordinate y).

    The network has tanh neurons, ``hidden`` of them in each layer, and a linear last layer.
    ``scale`` [the unit of x] is the change of x that bends it: a typical size of the motion, one
    value or one per entry. ``seed`` draws the starting weights, and the network starts near
    ``start``, one value per output.
    """

    def __init__(
        self,
        coord: Coordinate,
        outputs: int = 1,
        hidden: Sequence[int] = HIDDEN,
        on: Coordinate | None = None,
        scale: Any = 1.0,
        seed: int = 0,
        *,
        bias: bool = True,
        start: Any = 0.0,
    ) -> None:
        super().__init__(coord)
        self.on = coord if on is None else on
        self.scale = self._param("scale", scale, unit=self.on.unit, scope="fixed")
        rng = np.random.default_rng(seed)
        self._layers: list[tuple[Param, Param | None]] = []
        sizes = [self.on.dim, *(int(n) for n in hidden), outputs]
        free = (-np.inf, np.inf)
        for k, (n, m) in enumerate(pairwise(sizes), start=1):
            last = k == len(sizes) - 1
            W = rng.normal(size=(m, n)) / np.sqrt(n) * (0.1 if last else 1.0)
            weights = self._param(f"W{k}", W, unit="", scope="episode", bounds=free)
            offset = None
            if bias or not last:
                b = start * np.ones(m) if last else rng.uniform(-1.0, 1.0, m)
                offset = self._param(f"b{k}", b, unit="", scope="episode", bounds=free)
            self._layers.append((weights, offset))

    def reads(self) -> tuple[Coordinate, ...]:
        """The coordinate it acts on and the network's input."""
        return (self.coord,) if self.on is self.coord else (self.coord, self.on)

    def network(self, ctx: Context, x: Any) -> Any:
        """N(x), a column."""
        out = x / ctx.param(self.scale)
        for k, (weights, offset) in enumerate(self._layers):
            W = ca.reshape(ctx.param(weights), *weights.shape)
            out = ca.mtimes(W, out if k == 0 else ca.tanh(out))
            if offset is not None:
                out = out + ctx.param(offset)
        return out

    def _input(self, ctx: Context, y: Any) -> Any:
        return y if self.on is self.coord else ctx.value(self.on)

    def _square(self, ctx: Context, y: Any) -> Any:
        """L Lᵀ, with L the lower triangular matrix that the network fills."""
        n, entries = self.coord.dim, self.network(ctx, self._input(ctx, y))
        L: Any = ca.SX.zeros(n, n) if isinstance(entries, ca.SX) else ca.MX.zeros(n, n)
        k = 0
        for i in range(n):
            for j in range(i + 1):
                L[i, j] = entries[k]
                k += 1
        return ca.mtimes(L, L.T)


def _identity(n: int) -> np.ndarray:
    """The entries of a triangular L = I. The matrices L Lᵀ start there, at their given size: at
    L = 0 their gradient is zero, and a training would hardly move them."""
    return np.concatenate([np.eye(n)[i, : i + 1] for i in range(n)])


@register("component", "neural_spring")
class NeuralSpring(Neural):
    """A spring with a learned energy, V(y) = ½ yᵀ K y + ½ E ‖N(y) − N(0)‖².

    The energy is zero at y = 0 and never negative, and grows without end with the ``stiffness`` K
    (scalar, or one value per axis): y = 0 stays the goal for any weights. ``energy`` E [J] is the
    size of the learned part.
    """

    kind = "storage"

    def __init__(
        self,
        coord: Coordinate,
        stiffness: Any,
        energy: Any = 1.0,
        *,
        hidden: Sequence[int] = HIDDEN,
        scale: Any = 1.0,
        seed: int = 0,
    ) -> None:
        *inner, outputs = hidden
        super().__init__(coord, outputs, inner, None, scale, seed, bias=False)
        unit = stiffness_unit(coord.unit)
        self.stiffness = self._param("stiffness", stiffness, unit=unit, scope="stage")
        self.size = self._param("energy", energy, unit="J", scope="episode")

    def energy(self, ctx: Context, y: Any) -> Any:
        """½ yᵀ K y + ½ E ‖N(y) − N(0)‖²."""
        away = self.network(ctx, y) - self.network(ctx, ca.DM.zeros(self.coord.dim, 1))
        spring = ca.dot(y, scaled(ctx.param(self.stiffness), y))
        return 0.5 * spring + 0.5 * ctx.param(self.size) * ca.dot(away, away)


@register("component", "neural_potential")
class NeuralPotential(Neural):
    """A learned potential energy V(y) = E N(y), with no goal: a weight, a cable, magnets.

    The network has one output, and its neurons saturate, so V is bounded: the component gives
    back only what it took, and at most a finite amount more. ``energy`` E [J] is its size.
    """

    kind = "storage"

    def __init__(
        self,
        coord: Coordinate,
        energy: Any = 1.0,
        *,
        hidden: Sequence[int] = HIDDEN,
        scale: Any = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__(coord, 1, hidden, None, scale, seed, bias=False)
        self.size = self._param("energy", energy, unit="J", scope="episode")

    def energy(self, ctx: Context, y: Any) -> Any:
        """E N(y)."""
        return ctx.param(self.size) * self.network(ctx, y)


@register("component", "neural_damper")
class NeuralDamper(Neural):
    """A learned damper, f = −(D₀ + D L(x) L(x)ᵀ) ẏ: it takes energy for any weights.

    ``damping`` D is the size of the learned part, near which it starts, and ``minimum`` D₀ ≥ 0 what
    is always there [N·s/m, or N·m·s/rad on angles]. The network fills the triangular L, from
    ``on``: another coordinate x, on which the damping depends (by default y itself).
    """

    kind = "dissipation"

    def __init__(
        self,
        coord: Coordinate,
        damping: Any = 1.0,
        minimum: Any = 0.0,
        *,
        on: Coordinate | None = None,
        hidden: Sequence[int] = HIDDEN,
        scale: Any = 1.0,
        seed: int = 0,
    ) -> None:
        start = _identity(coord.dim)
        super().__init__(coord, start.size, hidden, on, scale, seed, start=start)
        unit = damping_unit(coord.unit)
        self.damping = self._param("damping", damping, unit=unit, scope="episode")
        self.minimum = self._param("minimum", minimum, unit=unit, scope="episode")

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """−(D₀ + D L Lᵀ) ẏ."""
        learned = ctx.param(self.damping) * ca.mtimes(self._square(ctx, y), yd)
        return -scaled(ctx.param(self.minimum), yd) - learned


@register("component", "neural_inertance")
class NeuralInertance(Neural):
    """A learned inertia M₀ + M L(x) L(x)ᵀ, positive for any weights.

    ``inertance`` M is the size of the learned part, near which it starts, and ``minimum`` M₀ > 0
    what is always there [kg, or kg·m² on angles]. The network fills the triangular L, from ``on``:
    another coordinate x, on which the inertia depends (by default y itself).
    """

    kind = "inertance"

    def __init__(
        self,
        coord: Coordinate,
        inertance: Any = 1.0,
        minimum: Any = 1e-3,
        *,
        on: Coordinate | None = None,
        hidden: Sequence[int] = HIDDEN,
        scale: Any = 1.0,
        seed: int = 0,
    ) -> None:
        start = _identity(coord.dim)
        super().__init__(coord, start.size, hidden, on, scale, seed, start=start)
        unit = inertance_unit(coord.unit)
        self.inertia = self._param("inertance", inertance, unit=unit, scope="episode")
        self.minimum = self._param("minimum", minimum, unit=unit, scope="episode")

    def inertance(self, ctx: Context, y: Any) -> Any:
        """M₀ + M L Lᵀ."""
        least = ca.diag(ctx.param(self.minimum) * ca.DM.ones(self.coord.dim, 1))
        return least + ctx.param(self.inertia) * self._square(ctx, y)
