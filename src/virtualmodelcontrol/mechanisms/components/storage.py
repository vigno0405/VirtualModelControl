"""Storage components: springs with an energy V(y) ≥ 0 and the force f = −∂V/∂y.

The deflection is y = x − x_ref, so a spring pulls x towards x_ref. Gains are Params: ``stage``
scope (live) for stiffnesses and shapes, ``episode`` for limits and exponents.
"""

from __future__ import annotations

from typing import Any

import casadi as ca
import numpy as np

from ...core.registry import register
from ...core.symbolic import logcosh, quad, smooth_norm
from ...core.units import stiffness_unit
from ..coordinates.base import Context, Coordinate
from .base import Component, scaled


@register("component", "linear_spring")
class LinearSpring(Component):
    """Linear spring, V = ½ yᵀ K y and f = −K y.

    ``stiffness`` K is a scalar, one value per axis, or a matrix (its symmetric part acts)
    [N/m, or N·m/rad on angles].
    """

    kind = "storage"

    def __init__(self, coord: Coordinate, stiffness: Any) -> None:
        super().__init__(coord)
        matrix = np.ndim(getattr(stiffness, "value", stiffness)) == 2
        self.stiffness = self._param(
            "stiffness",
            stiffness,
            unit=stiffness_unit(coord.unit),
            scope="stage",
            bounds=(-np.inf, np.inf) if matrix else (0.0, np.inf),
        )

    def energy(self, ctx: Context, y: Any) -> Any:
        """½ yᵀ K y."""
        return 0.5 * ca.dot(y, scaled(ctx.param(self.stiffness), y))

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """−K y (symmetric part of K for a matrix)."""
        K = ctx.param(self.stiffness)
        if K.shape[1] == 1:
            return -K * y
        return -0.5 * (ca.mtimes(K, y) + ca.mtimes(K.T, y))


@register("component", "tanh_spring")
class TanhSpring(Component):
    """Saturating spring: per axis, f = −F tanh(k y / F), within ±F on each axis; or, without
    ``element_wise``, along y, f = −F tanh(k‖y‖/F) y/‖y‖, within F in every direction.

    ``stiffness`` k is the slope at y = 0, a scalar or (per axis) one value per axis;
    ``max_force`` F [N]. Along y, the pull is at most F however y points, and sideways the
    spring is as stiff as its pull over ‖y‖. ``max_power`` P [W], optional, limits the power the
    spring gives: its force is scaled by P / (P + max(0, f·ẏ)). What it absorbs is not limited,
    so it gives back less than it stored, and stays passive.
    """

    kind = "storage"

    def __init__(
        self,
        coord: Coordinate,
        stiffness: Any,
        max_force: Any,
        *,
        element_wise: bool = True,
        max_power: Any = None,
    ) -> None:
        super().__init__(coord)
        self.stiffness = self._param(
            "stiffness", stiffness, unit=stiffness_unit(coord.unit), scope="stage"
        )
        self.max_force = self._param("max_force", max_force, unit="N", scope="stage")
        self.max_power = (
            None
            if max_power is None
            else self._param("max_power", max_power, unit="W", scope="stage")
        )
        self.element_wise = element_wise
        if not element_wise and np.size(self.stiffness.value) != 1:
            raise ValueError("a TanhSpring along y has one stiffness, not one per axis")

    def energy(self, ctx: Context, y: Any) -> Any:
        """Σ (F²/k) log cosh(k y / F), or (F²/k) log cosh(k‖y‖/F); zero where k = 0."""
        F = ctx.param(self.max_force)
        if not self.element_wise:
            k = ctx.param(self.stiffness)
            return ca.if_else(k > 0, F**2 / k * logcosh(k * smooth_norm(y) / F), 0.0)
        k = ctx.param(self.stiffness) * ca.DM.ones(self.coord.dim, 1)
        zero = ca.DM.zeros(self.coord.dim, 1)
        return ca.sum1(ca.if_else(k > 0, F**2 / k * logcosh(k * y / F), zero))

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """−F tanh(k y / F), or −F tanh(k‖y‖/F) y/‖y‖; with ``max_power``, scaled by
        P / (P + max(0, f·ẏ))."""
        k, F = ctx.param(self.stiffness), ctx.param(self.max_force)
        if not self.element_wise:
            d = smooth_norm(y)
            f = -F * ca.tanh(k * d / F) * y / d
        else:
            f = -F * ca.tanh(k * y / F)
        if self.max_power is not None:
            P = ctx.param(self.max_power)
            f = f * P / (P + ca.fmax(ca.dot(f, yd), 0.0))
        return f


@register("component", "gaussian_spring")
class GaussianSpring(Component):
    """Repulsive Gaussian, V = A σ² exp(−‖y‖²/2σ²) and f = A exp(−‖y‖²/2σ²) y.

    With y = x − x_obstacle it pushes x away from the obstacle. ``strength`` A [N/m], ``sigma``
    σ in the coordinate's unit.
    """

    kind = "storage"

    def __init__(self, coord: Coordinate, strength: Any, sigma: Any) -> None:
        super().__init__(coord)
        self.strength = self._param(
            "strength", strength, unit=stiffness_unit(coord.unit), scope="stage"
        )
        self.sigma = self._param("sigma", sigma, unit=coord.unit, scope="stage")

    def energy(self, ctx: Context, y: Any) -> Any:
        """A σ² exp(−‖y‖²/2σ²)."""
        A, s = ctx.param(self.strength), ctx.param(self.sigma)
        return A * s**2 * ca.exp(-ca.sumsqr(y) / (2 * s**2))

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """A exp(−‖y‖²/2σ²) y."""
        A, s = ctx.param(self.strength), ctx.param(self.sigma)
        return A * ca.exp(-ca.sumsqr(y) / (2 * s**2)) * y


@register("component", "surface_gaussian_spring")
class SurfaceGaussianSpring(Component):
    """Repulsive Gaussian measured from a surface: on a point's signed distance d to it (a
    ``SurfaceDistance``, negative inside), V = A σ² exp(−(d + σ)²/2σ²) and
    f = A (d + σ) exp(−(d + σ)²/2σ²).

    It pushes hardest, A σ e^(−½), at the surface, whatever the size of the obstacle, less inside
    it and away from it, and only along the surface's normal: a point that slides along the
    surface does no work against it. ``GaussianSpring`` on a point's offset from a center is the
    case of a sphere of radius σ. ``strength`` A [N/m], ``sigma`` σ [m].

    On several distances (a ``Stack``, or a ``safety.clearance``) it is one repulsor each, with one
    strength per distance and one ``sigma``, or one each.
    """

    kind = "storage"

    def __init__(self, distance: Coordinate, strength: Any, sigma: Any) -> None:
        super().__init__(distance)
        self.strength = self._param(
            "strength", strength, unit=stiffness_unit(distance.unit), scope="stage"
        )
        self.sigma = self._param("sigma", sigma, unit=distance.unit, scope="stage")
        if self.strength.size != distance.dim or self.sigma.size not in (1, distance.dim):
            raise ValueError(
                "a SurfaceGaussianSpring acts on a distance, a coordinate of one entry "
                "(SphereDistance, BoxDistance, ...), or on several with one strength each: got "
                f"{distance.dim} entries, {self.strength.size} strengths and {self.sigma.size} "
                "sigmas"
            )

    def energy(self, ctx: Context, y: Any) -> Any:
        """A σ² exp(−(d + σ)²/2σ²), summed over the distances."""
        A, s = ctx.param(self.strength), ctx.param(self.sigma)
        return ca.sum1(A * s**2 * ca.exp(-((y + s) ** 2) / (2 * s**2)))

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """A (d + σ) exp(−(d + σ)²/2σ²), on each distance."""
        A, s = ctx.param(self.strength), ctx.param(self.sigma)
        return A * ca.exp(-((y + s) ** 2) / (2 * s**2)) * (y + s)


@register("component", "sigmoid_spring")
class SigmoidSpring(Component):
    """Spring stiffening with distance: f = −k(d) y, k(d) = k_min + (k_max − k_min) σ(α(d − d₀)).

    d is each axis' magnitude (``element_wise``) or the norm ‖y‖. The energy has no closed form
    and is integrated by Gauss–Legendre quadrature with ``nodes`` points; the force is exact.
    """

    kind = "storage"

    def __init__(
        self,
        coord: Coordinate,
        k_min: Any,
        k_max: Any,
        threshold: Any,
        alpha: Any,
        *,
        element_wise: bool = True,
        nodes: int = 32,
    ) -> None:
        super().__init__(coord)
        unit = stiffness_unit(coord.unit)
        self.k_min = self._param("k_min", k_min, unit=unit, scope="stage")
        self.k_max = self._param("k_max", k_max, unit=unit, scope="stage")
        self.threshold = self._param("threshold", threshold, unit=coord.unit, scope="stage")
        inv = f"1/{coord.unit}" if coord.unit else ""
        self.alpha = self._param("alpha", alpha, unit=inv, scope="stage")
        self.element_wise = element_wise
        self.nodes = nodes

    def _stiffness(self, ctx: Context, d: Any) -> Any:
        k0, k1 = ctx.param(self.k_min), ctx.param(self.k_max)
        d0, a = ctx.param(self.threshold), ctx.param(self.alpha)
        return k0 + (k1 - k0) / (1 + ca.exp(-a * (d - d0)))

    def _distance(self, y: Any) -> Any:
        return ca.fabs(y) if self.element_wise else smooth_norm(y)

    def energy(self, ctx: Context, y: Any) -> Any:
        """Σ ∫₀^d k(r) r dr, by quadrature."""
        d = self._distance(y)
        integral = quad(lambda t: self._stiffness(ctx, d * t) * t, 0.0, 1.0, self.nodes)
        return ca.sum1(d**2 * integral)

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """−k(d) y."""
        return -self._stiffness(ctx, self._distance(y)) * y


@register("component", "polynomial_spring")
class PolynomialSpring(Component):
    """Spring with stiffness k = K (d / d₀)^n: f = −k y, V = K d^(n+2) / ((n+2) d₀ⁿ).

    d is each axis' magnitude (``element_wise``) or the norm ‖y‖. ``stiffness`` K is the
    stiffness at d = d₀.
    """

    kind = "storage"

    def __init__(
        self,
        coord: Coordinate,
        stiffness: Any,
        order: Any,
        dist_norm: Any,
        *,
        element_wise: bool = True,
    ) -> None:
        super().__init__(coord)
        self.stiffness = self._param(
            "stiffness", stiffness, unit=stiffness_unit(coord.unit), scope="stage"
        )
        self.order = self._param("order", order, unit="", scope="episode")
        self.dist_norm = self._param("dist_norm", dist_norm, unit=coord.unit, scope="stage")
        self.element_wise = element_wise

    def _distance(self, y: Any) -> Any:
        return ca.fabs(y) if self.element_wise else smooth_norm(y)

    def energy(self, ctx: Context, y: Any) -> Any:
        """Σ K d^(n+2) / ((n+2) d₀ⁿ)."""
        K, n, d0 = ctx.param(self.stiffness), ctx.param(self.order), ctx.param(self.dist_norm)
        return ca.sum1(K * self._distance(y) ** (n + 2) / ((n + 2) * d0**n))

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """−K (d / d₀)ⁿ y."""
        K, n, d0 = ctx.param(self.stiffness), ctx.param(self.order), ctx.param(self.dist_norm)
        return -K * (self._distance(y) / d0) ** n * y


@register("component", "limit_spring")
class LimitSpring(Component):
    """Zero force inside [lower, upper] and linear outside, per axis (a joint-limit spring).

    V = ½ k (max(0, lower − y)² + max(0, y − upper)²).

    ``width`` (in the coordinate's unit) rounds each max(0, ·) over that distance, as
    w ln(1 + e^(x/w)): the force is then smooth, for a plan whose solver would otherwise step
    back and forth across a limit. At the limit it pushes ½ k w ln 2 already; a few widths
    inside or past it, it pushes as the sharp spring does. The default 0 is the sharp spring.
    """

    kind = "storage"

    def __init__(
        self, coord: Coordinate, stiffness: Any, lower: Any, upper: Any, width: float = 0.0
    ) -> None:
        super().__init__(coord)
        if not width >= 0.0:
            raise ValueError(f"width must be zero or positive, got {width}")
        self.stiffness = self._param(
            "stiffness", stiffness, unit=stiffness_unit(coord.unit), scope="stage"
        )
        free = (-np.inf, np.inf)
        self.lower = self._param("lower", lower, unit=coord.unit, scope="episode", bounds=free)
        self.upper = self._param("upper", upper, unit=coord.unit, scope="episode", bounds=free)
        self.width = float(width)

    def _past(self, x: Any) -> tuple[Any, Any]:
        """How far past a limit (``x`` > 0 is past), and its slope by ``x`` where it is not 0."""
        w = self.width
        if w == 0.0:
            return ca.fmax(0, x), 1.0
        past = ca.fmax(0, x) + w * ca.log(1 + ca.exp(-ca.fabs(x) / w))
        return past, 0.5 + 0.5 * ca.tanh(x / (2 * w))

    def energy(self, ctx: Context, y: Any) -> Any:
        """½ k (max(0, lower − y)² + max(0, y − upper)²)."""
        k = ctx.param(self.stiffness)
        below, _ = self._past(ctx.param(self.lower) - y)
        above, _ = self._past(y - ctx.param(self.upper))
        return ca.sum1(0.5 * k * (below**2 + above**2))

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """k (max(0, lower − y) − max(0, y − upper)): −∂V/∂y."""
        k = ctx.param(self.stiffness)
        below, d_below = self._past(ctx.param(self.lower) - y)
        above, d_above = self._past(y - ctx.param(self.upper))
        return k * (below * d_below - above * d_above)


@register("component", "gravity")
class Gravity(Component):
    """Gravity on a robot's point masses: V = −Σ m_i gᵀ p_i, f_i = m_i g (a physical component).

    Unlike a spring, V has no lower bound. ``gravity`` g [m/s², base frame] defaults to the
    robot's ``gravity`` Param.
    """

    kind = "storage"

    def __init__(self, robot: Any, gravity: Any = None) -> None:
        from ..coordinates.ops import Stack
        from .inertance import PointMass

        masses = [c for c in robot.components.values() if isinstance(c, PointMass)]
        if not masses:
            raise ValueError(f"robot {robot.name!r} has no PointMass components")
        super().__init__(Stack(*[m.coord for m in masses]))
        self.masses = masses
        if gravity is None:
            if "gravity" not in robot.params:
                raise ValueError(f"robot {robot.name!r} has no 'gravity' Param; pass gravity=...")
            gravity = robot.params["gravity"]
        self.gravity = self._param(
            "gravity", gravity, unit="m/s^2", scope="design", bounds=(-np.inf, np.inf)
        )

    def _weights(self, ctx: Context) -> Any:
        g = ca.reshape(ctx.param(self.gravity), 3, 1)
        return ca.vertcat(*[ctx.param(m.mass) * g for m in self.masses])

    def energy(self, ctx: Context, y: Any) -> Any:
        """−Σ m_i gᵀ p_i."""
        return -ca.dot(self._weights(ctx), y)

    def force(self, ctx: Context, y: Any, yd: Any) -> Any:
        """m_i g on each mass, stacked."""
        return self._weights(ctx)


def _penetration(d: Any, smoothing: Any) -> Any:
    """Smooth max(0, −d): softplus of width ``smoothing`` (exact max for smoothing = 0)."""
    return ca.if_else(
        smoothing > 0,
        smoothing * ca.log1p(ca.exp(-ca.fabs(d) / ca.fmax(smoothing, 1e-300))) + ca.fmax(-d, 0.0),
        ca.fmax(-d, 0.0),
    )


@register("component", "contact_spring")
class ContactSpring(Component):
    """One-sided spring on a signed distance d: pushes out only when d < 0 (contact).

    V = ½ k δ², f = k δ ∂δ/∂(−d) with penetration δ = max(0, −d), smoothed over ``smoothing`` [m]
    (softplus) so that very stiff contacts stay smooth. ``stiffness`` k [N/m].
    """

    kind = "storage"

    def __init__(self, coord: Coordinate, stiffness: Any, smoothing: Any = 0.0) -> None:
        super().__init__(coord)
        self.stiffness = self._param(
            "stiffness", stiffness, unit=stiffness_unit(coord.unit), scope="stage"
        )
        self.smoothing = self._param("smoothing", smoothing, unit=coord.unit, scope="episode")

    def energy(self, ctx: Context, y: Any) -> Any:
        """½ k δ²."""
        delta = _penetration(y, ctx.param(self.smoothing))
        return ca.sum1(0.5 * ctx.param(self.stiffness) * delta**2)
