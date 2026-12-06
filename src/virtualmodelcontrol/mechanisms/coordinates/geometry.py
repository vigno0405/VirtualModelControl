"""Signed distances from a point to surfaces: positive outside, negative when penetrating."""

from __future__ import annotations

from typing import Any

import casadi as ca
import numpy as np

from ...core.params import Param, Scope, as_param
from ...core.symbolic import smooth_norm
from .base import Context, Coordinate


class SurfaceDistance(Coordinate):
    """A signed distance [m] from a point to a surface; ``unit_normal`` is where it grows."""

    def __init__(self, point: Coordinate) -> None:
        super().__init__(1, "m")
        self.point = point

    def children(self) -> tuple[Coordinate, ...]:
        """The point."""
        return (self.point,)

    def surface(self, p: Any, ctx: Context) -> Any:
        """The distance of the point ``p`` (3, 1), as a function of the point."""
        raise NotImplementedError

    def value(self, ctx: Context) -> Any:
        """The distance of the point."""
        return self.surface(ctx.value(self.point), ctx)

    def unit_normal(self, ctx: Context) -> Any:
        """The unit vector (3, 1) along which the distance grows at the point."""
        s = ca.SX.sym("p", 3)
        gradient = ca.substitute(ca.gradient(self.surface(s, ctx), s), s, ctx.value(self.point))
        return gradient / ca.sqrt(ca.dot(gradient, gradient) + 1e-18)


class PlaneDistance(SurfaceDistance):
    """Signed distance [m] from a point to a plane: d = n̂ᵀ (p − p₀), positive on the normal's side.

    ``normal`` and ``origin`` (a point on the plane [m]) are ``episode`` Params.
    """

    def __init__(
        self,
        point: Coordinate,
        normal: Any,
        origin: Any = (0.0, 0.0, 0.0),
        scope: Scope = "episode",
    ) -> None:
        super().__init__(point)
        free = (-np.inf, np.inf)
        self.normal = as_param(normal, "normal", scope=scope, bounds=free)
        self.origin = as_param(origin, "origin", unit="m", scope=scope, bounds=free)

    def params(self) -> dict[str, Param]:
        """Normal and origin."""
        return {"normal": self.normal, "origin": self.origin}

    def surface(self, p: Any, ctx: Context) -> Any:
        """n̂ᵀ (p − p₀)."""
        n = ca.reshape(ctx.param(self.normal), 3, 1)
        p0 = ca.reshape(ctx.param(self.origin), 3, 1)
        return ca.dot(n, p - p0) / ca.norm_2(n)


class SphereDistance(SurfaceDistance):
    """Signed distance [m] from a point to a sphere's surface: d = ‖p − c‖ − r, negative inside.

    ``center`` [m] and ``radius`` [m] are ``episode`` Params.
    """

    def __init__(
        self, point: Coordinate, center: Any, radius: Any, scope: Scope = "episode"
    ) -> None:
        super().__init__(point)
        self.center = as_param(center, "center", unit="m", scope=scope, bounds=(-np.inf, np.inf))
        self.radius = as_param(radius, "radius", unit="m", scope=scope, bounds=(0.0, np.inf))

    def params(self) -> dict[str, Param]:
        """Center and radius."""
        return {"center": self.center, "radius": self.radius}

    def surface(self, p: Any, ctx: Context) -> Any:
        """‖p − c‖ − r."""
        c = ca.reshape(ctx.param(self.center), 3, 1)
        return smooth_norm(p - c) - ctx.param(self.radius)


class CapsuleDistance(SurfaceDistance):
    """Signed distance [m] from a point to a capsule's surface: the distance to the segment from
    ``a`` to ``b`` [m], less ``radius`` [m]; negative inside. A capsule with a = b is a sphere.
    """

    def __init__(
        self, point: Coordinate, a: Any, b: Any, radius: Any, scope: Scope = "episode"
    ) -> None:
        super().__init__(point)
        free = (-np.inf, np.inf)
        self.a = as_param(a, "a", unit="m", scope=scope, bounds=free)
        self.b = as_param(b, "b", unit="m", scope=scope, bounds=free)
        self.radius = as_param(radius, "radius", unit="m", scope=scope, bounds=(0.0, np.inf))

    def params(self) -> dict[str, Param]:
        """The segment's ends and the radius."""
        return {"a": self.a, "b": self.b, "radius": self.radius}

    def surface(self, p: Any, ctx: Context) -> Any:
        """‖p − (a + h (b − a))‖ − r, with h the closest point of the segment."""
        a = ca.reshape(ctx.param(self.a), 3, 1)
        ab = ca.reshape(ctx.param(self.b), 3, 1) - a
        h = ca.fmax(0.0, ca.fmin(1.0, ca.dot(p - a, ab) / ca.fmax(ca.dot(ab, ab), 1e-18)))
        return smooth_norm(p - a - h * ab) - ctx.param(self.radius)


class BoxDistance(SurfaceDistance):
    """Signed distance [m] from a point to the surface of a box with its sides along the base
    frame's axes: ``center`` [m] and ``half_sizes`` [m], the half of its three sides; negative
    inside.

    With ``width`` w [m] (a Param, at most the smallest half side) the box's edges and corners
    are rounded with radius w, and its outer sides stay where they were: the distance to the box
    whose half sides are w shorter, less w. Its normal then turns smoothly around an edge, so a
    contact spring or a plan that passes an edge or a corner stays smooth. Without ``width``
    (None, the default) the box is sharp, and has no ``width`` Param.
    """

    def __init__(
        self,
        point: Coordinate,
        center: Any,
        half_sizes: Any,
        scope: Scope = "episode",
        *,
        width: Any = None,
    ) -> None:
        super().__init__(point)
        self.center = as_param(center, "center", unit="m", scope=scope, bounds=(-np.inf, np.inf))
        self.half_sizes = as_param(
            half_sizes, "half_sizes", unit="m", scope=scope, bounds=(0.0, np.inf)
        )
        self.width = None
        if width is not None:
            self.width = as_param(width, "width", unit="m", scope=scope, bounds=(0.0, np.inf))
            w, h = float(self.width.value), np.asarray(self.half_sizes.value, dtype=float)
            if not 0.0 <= w <= h.min():
                raise ValueError(
                    f"width must be between 0 and the smallest half side, {h.min()}, got {w}"
                )

    def params(self) -> dict[str, Param]:
        """Center and half sides, and the width of the rounded edges if given."""
        out = {"center": self.center, "half_sizes": self.half_sizes}
        if self.width is not None:
            out["width"] = self.width
        return out

    def surface(self, p: Any, ctx: Context) -> Any:
        """The distance to the box, or minus the distance to its nearest face from inside."""
        c = ca.reshape(ctx.param(self.center), 3, 1)
        h = ca.reshape(ctx.param(self.half_sizes), 3, 1)
        if self.width is None:
            q = ca.fabs(p - c) - h
            return smooth_norm(ca.fmax(q, 0.0)) + ca.fmin(ca.fmax(ca.fmax(q[0], q[1]), q[2]), 0.0)
        w = ctx.param(self.width)
        q = ca.fabs(p - c) - (h - w)
        inner = ca.fmin(ca.fmax(ca.fmax(q[0], q[1]), q[2]), 0.0)
        return smooth_norm(ca.fmax(q, 0.0)) + inner - w


class TorusDistance(SurfaceDistance):
    """Signed distance [m] from a point to the surface of a torus, exact: ``center`` [m], the
    ``axis`` it turns about (a direction), the radius ``R`` [m] of the circle through the tube's
    center and the tube's radius ``r`` [m]; negative inside the tube.

    d = √((ρ − R)² + z²) − r, with z the height along the axis and ρ the distance from it.
    """

    def __init__(
        self,
        point: Coordinate,
        center: Any,
        axis: Any,
        R: Any,
        r: Any,
        scope: Scope = "episode",
    ) -> None:
        super().__init__(point)
        free = (-np.inf, np.inf)
        self.center = as_param(center, "center", unit="m", scope=scope, bounds=free)
        self.axis = as_param(axis, "axis", scope=scope, bounds=free)
        self.R = as_param(R, "R", unit="m", scope=scope, bounds=(0.0, np.inf))
        self.r = as_param(r, "r", unit="m", scope=scope, bounds=(0.0, np.inf))

    def params(self) -> dict[str, Param]:
        """Center, axis and the two radii."""
        return {"center": self.center, "axis": self.axis, "R": self.R, "r": self.r}

    def surface(self, p: Any, ctx: Context) -> Any:
        """√((ρ − R)² + z²) − r."""
        n = ca.reshape(ctx.param(self.axis), 3, 1)
        n = n / ca.norm_2(n)
        w = p - ca.reshape(ctx.param(self.center), 3, 1)
        z = ca.dot(w, n)
        rho = smooth_norm(w - z * n)
        return smooth_norm(ca.vertcat(rho - ctx.param(self.R), z)) - ctx.param(self.r)


class SuperquadricDistance(SurfaceDistance):
    """Approximate signed distance [m] from a point to the surface of a superquadric.

    ``sizes`` (a, b, c) [m] are its half sizes along its own axes and ``exponents`` (e1, e2) its
    shape: 1 and 1 give an ellipsoid, small ones a box with rounded edges, 2 and 2 an octahedron.
    Its frame is at ``center`` [m], turned by ``rotation`` (3x3, its axes in the base frame). With
    the inside-outside function F(x) = (|x/a|^(2/e2) + |y/b|^(2/e2))^(e2/e1) + |z/c|^(2/e1) of the
    point x in that frame, the distance is the radial one,

        d = ‖x‖ (1 − F(x)^(−e1/2)),

    the distance to the surface along the ray from the center through the point: exact for a
    sphere, too large where the ray meets the surface at a slant (near the edges of a box-like
    shape). It is zero exactly on the surface, positive outside and negative inside; its gradient
    comes from automatic differentiation. Absolute values are smoothed (√(x² + ε)), and F^(e1/2)
    is computed as two norms, one inside the other, so that no power over- or underflows.
    """

    def __init__(
        self,
        point: Coordinate,
        sizes: Any,
        exponents: Any,
        center: Any = (0.0, 0.0, 0.0),
        rotation: Any = None,
        scope: Scope = "episode",
    ) -> None:
        super().__init__(point)
        free = (-np.inf, np.inf)
        self.sizes = as_param(sizes, "sizes", unit="m", scope=scope, bounds=(0.0, np.inf))
        self.exponents = as_param(exponents, "exponents", scope=scope, bounds=(0.05, 4.0))
        self.center = as_param(center, "center", unit="m", scope=scope, bounds=free)
        rotation = np.eye(3) if rotation is None else rotation
        self.rotation = as_param(rotation, "rotation", scope=scope, bounds=free)

    def params(self) -> dict[str, Param]:
        """Sizes, exponents, center and rotation."""
        return {
            "sizes": self.sizes,
            "exponents": self.exponents,
            "center": self.center,
            "rotation": self.rotation,
        }

    def surface(self, p: Any, ctx: Context) -> Any:
        """‖x‖ (1 − F(x)^(−e1/2))."""
        R = ca.reshape(ctx.param(self.rotation), 3, 3)
        x = ca.mtimes(R.T, p - ca.reshape(ctx.param(self.center), 3, 1))
        s = ca.reshape(ctx.param(self.sizes), 3, 1)
        e = ca.reshape(ctx.param(self.exponents), 2, 1)
        u = ca.sqrt((x / s) ** 2 + 1e-18)  # |x/a|, |y/b|, |z/c|, smooth at zero

        def norm(a: Any, b: Any, e: Any) -> Any:
            """(a^(2/e) + b^(2/e))^(e/2), scaled by the larger of a and b."""
            m = ca.fmax(a, b)
            return m * ((a / m) ** (2 / e) + (b / m) ** (2 / e)) ** (e / 2)

        N = norm(norm(u[0], u[1], e[1]), u[2], e[0])  # F^(e1/2)
        r = ca.norm_2(s * u)  # ‖x‖
        return r - r / N


class CylinderDistance(SurfaceDistance):
    """Signed distance [m] from a point to the surface of a solid cylinder: ``center`` [m], the
    ``axis`` along its length (any length, a direction), ``radius`` [m] and ``half_height`` [m];
    negative inside."""

    def __init__(
        self,
        point: Coordinate,
        center: Any,
        axis: Any,
        radius: Any,
        half_height: Any,
        scope: Scope = "episode",
    ) -> None:
        super().__init__(point)
        free = (-np.inf, np.inf)
        self.center = as_param(center, "center", unit="m", scope=scope, bounds=free)
        self.axis = as_param(axis, "axis", scope=scope, bounds=free)
        self.radius = as_param(radius, "radius", unit="m", scope=scope, bounds=(0.0, np.inf))
        self.half_height = as_param(
            half_height, "half_height", unit="m", scope=scope, bounds=(0.0, np.inf)
        )

    def params(self) -> dict[str, Param]:
        """Center, axis, radius and half height."""
        return {
            "center": self.center,
            "axis": self.axis,
            "radius": self.radius,
            "half_height": self.half_height,
        }

    def surface(self, p: Any, ctx: Context) -> Any:
        """The distance to the cylinder, or minus the distance to its nearest surface inside."""
        n = ca.reshape(ctx.param(self.axis), 3, 1)
        n = n / ca.norm_2(n)
        w = p - ca.reshape(ctx.param(self.center), 3, 1)
        z = ca.dot(w, n)
        d = ca.vertcat(
            smooth_norm(w - z * n) - ctx.param(self.radius),
            ca.fabs(z) - ctx.param(self.half_height),
        )
        return smooth_norm(ca.fmax(d, 0.0)) + ca.fmin(ca.fmax(d[0], d[1]), 0.0)
