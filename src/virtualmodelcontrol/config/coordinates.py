"""Coordinates in a configuration: a name, or a mapping of one registered kind to its arguments.

Each kind is a builder ``(args, scope, path) -> Coordinate`` registered as ``"coordinate"``, so a
plugin adds its own. Builders record which Param holds which value of the file, so the file can
be written back with the Params' current values.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.params import Param
from ..core.registry import get, register
from ..mechanisms import (
    BoxDistance,
    CapsuleDistance,
    Coordinate,
    CylinderDistance,
    Difference,
    FrameRotation,
    FromFrame,
    InFrame,
    Norm,
    OrientationError,
    PlaneDistance,
    Projection,
    Ref,
    Slice,
    SphereDistance,
    Stack,
    Sum,
    SuperquadricDistance,
    TorusDistance,
)
from ..mechanisms.coordinates.base import as_coordinate
from .spec import Location, check_keys, where


class Scope:
    """What a coordinate is built from: the robot, the coordinates and states known by name, and
    ``record``, the Param behind each value of the file (by its path)."""

    def __init__(
        self, robot: Any, names: dict[str, Coordinate], record: list[tuple[Location, Param]]
    ) -> None:
        self.robot, self.names, self.record = robot, names, record

    def build(self, spec: Any, path: Location) -> Coordinate:
        """The coordinate ``spec``: a known name, or ``{kind: arguments}``."""
        if isinstance(spec, str):
            if spec not in self.names:
                raise KeyError(
                    f"{where(path)}: no coordinate or state named {spec!r}; known: "
                    f"{sorted(self.names)}"
                )
            return self.names[spec]
        if isinstance(spec, dict) and len(spec) == 1:
            kind, args = next(iter(spec.items()))
            return get("coordinate", kind)(args, self, (*path, kind))
        raise ValueError(
            f"{where(path)}: a coordinate is a name or a mapping of one kind to its arguments, "
            f"such as {{point: {{s: 1.0}}}}; got {spec!r}"
        )

    def operand(self, spec: Any, path: Location, like: Coordinate) -> Coordinate:
        """A coordinate, or a plain list: a live reference named ``ref`` shaped like ``like``."""
        if _plain(spec):
            ref = as_coordinate(spec, like)
            if not isinstance(ref, Ref):
                raise TypeError(f"{where(path)}: expected a reference, got {ref!r}")
            self.track(ref.param, path)
            return ref
        return self.build(spec, path)

    def track(self, param: Param, path: Location) -> None:
        """Remember that ``param`` holds the value at ``path``."""
        self.record.append((tuple(path), param))


def _plain(spec: Any) -> bool:
    return isinstance(spec, (list, tuple, int, float, np.ndarray))


@register("coordinate", "point")
def point(args: Any, scope: Scope, path: Location) -> Coordinate:
    """A point of the robot: a site's name, or ``{at, s, offset}`` as in ``robot.point``."""
    if isinstance(args, str):
        return scope.robot.point(args)
    check_keys(args, path, ("at", "s", "offset"))
    p = scope.robot.point(args.get("at"), s=args.get("s"), offset=args.get("offset"))
    if p.s is not None:
        scope.track(p.s, (*path, "s"))
    if p.offset is not None:
        scope.track(p.offset, (*path, "offset"))
    return p


@register("coordinate", "joint")
def joint(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Entries of the robot's q: an index, a list of indices, or ``{start, stop, step}``."""
    if isinstance(args, dict):
        check_keys(args, path, ("start", "stop", "step"), required=("stop",))
        return scope.robot.joint(slice(args.get("start", 0), args["stop"], args.get("step")))
    return scope.robot.joint(args)


@register("coordinate", "state")
def state(args: Any, scope: Scope, path: Location) -> Coordinate:
    """A virtual state of the controller, by name."""
    return scope.build(args, path)


@register("coordinate", "ref")
def ref(args: Any, scope: Scope, path: Location) -> Coordinate:
    """A live reference held in a Param: ``{name, value, unit (m), scope (stage)}``."""
    check_keys(args, path, ("name", "value", "unit", "scope"), required=("name", "value"))
    r = Ref(
        args["name"],
        value=args["value"],
        unit=args.get("unit", "m"),
        scope=args.get("scope", "stage"),
    )
    scope.track(r.param, (*path, "value"))
    return r


@register("coordinate", "difference")
def difference(args: Any, scope: Scope, path: Location) -> Coordinate:
    """a − b; a plain list on either side is a live reference named ``ref``."""
    if not (isinstance(args, list) and len(args) == 2):
        raise ValueError(f"{where(path)}: a difference takes two coordinates, got {args!r}")
    if _plain(args[0]):
        b = scope.build(args[1], (*path, 1))
        return Difference(scope.operand(args[0], (*path, 0), like=b), b)
    a = scope.build(args[0], (*path, 0))
    return Difference(a, scope.operand(args[1], (*path, 1), like=a))


@register("coordinate", "projection")
def projection(args: Any, scope: Scope, path: Location) -> Coordinate:
    """The length of a coordinate along a direction: ``{of, direction, scope (episode)}``."""
    check_keys(args, path, ("of", "direction", "scope"), required=("of", "direction"))
    coord = scope.build(args["of"], (*path, "of"))
    out = Projection(coord, args["direction"], scope=args.get("scope", "episode"))
    scope.track(out.direction, (*path, "direction"))
    return out


@register("coordinate", "sum")
def sum_(args: Any, scope: Scope, path: Location) -> Coordinate:
    """a + b; a plain list on either side is a live reference named ``ref``."""
    if not (isinstance(args, list) and len(args) == 2):
        raise ValueError(f"{where(path)}: a sum takes two coordinates, got {args!r}")
    if _plain(args[0]):
        b = scope.build(args[1], (*path, 1))
        return Sum(scope.operand(args[0], (*path, 0), like=b), b)
    a = scope.build(args[0], (*path, 0))
    return Sum(a, scope.operand(args[1], (*path, 1), like=a))


@register("coordinate", "rotation")
def rotation(args: Any, scope: Scope, path: Location) -> Coordinate:
    """The rotation matrix of a frame of the robot, row by row: ``{at, s}`` as for a point."""
    check_keys(args, path, ("at", "s"))
    out = FrameRotation(scope.robot.model, args.get("at"), s=args.get("s"))
    if out.s is not None:
        scope.track(out.s, (*path, "s"))
    return out


@register("coordinate", "orientation_error")
def orientation_error(args: Any, scope: Scope, path: Location) -> Coordinate:
    """The rotation vector of a frame of the robot from a goal: ``{at, s, goal}``."""
    check_keys(args, path, ("at", "s", "goal"))
    out = OrientationError(
        scope.robot.model, args.get("at"), s=args.get("s"), goal=args.get("goal", (0.0, 0.0, 0.0))
    )
    scope.track(out.goal, (*path, "goal"))
    if out.s is not None:
        scope.track(out.s, (*path, "s"))
    return out


def _in_frame(cls: Any, args: Any, scope: Scope, path: Location) -> Coordinate:
    check_keys(args, path, ("of", "at", "s"), required=("of",))
    out = cls(
        scope.build(args["of"], (*path, "of")), scope.robot.model, args.get("at"), s=args.get("s")
    )
    if out.s is not None:
        scope.track(out.s, (*path, "s"))
    return out


@register("coordinate", "in_frame")
def in_frame(args: Any, scope: Scope, path: Location) -> Coordinate:
    """A vector along the axes of a frame of the robot: ``{of, at, s}``."""
    return _in_frame(InFrame, args, scope, path)


@register("coordinate", "from_frame")
def from_frame(args: Any, scope: Scope, path: Location) -> Coordinate:
    """A vector given along the axes of a frame of the robot, in the base frame: ``{of, at, s}``."""
    return _in_frame(FromFrame, args, scope, path)


@register("coordinate", "norm")
def norm(args: Any, scope: Scope, path: Location) -> Coordinate:
    """The length of a coordinate."""
    return Norm(scope.build(args, path))


@register("coordinate", "slice")
def slice_(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Some entries of a coordinate: ``{of, index}`` with an index or a list of indices."""
    check_keys(args, path, ("of", "index"), required=("of", "index"))
    return Slice(scope.build(args["of"], (*path, "of")), args["index"])


@register("coordinate", "stack")
def stack(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Coordinates stacked into one: a list."""
    if not isinstance(args, list):
        raise ValueError(f"{where(path)}: a stack takes a list of coordinates, got {args!r}")
    return Stack(*(scope.build(spec, (*path, i)) for i, spec in enumerate(args)))


@register("coordinate", "plane_distance")
def plane_distance(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Signed distance from a point to a plane: ``{point, normal, origin (0, 0, 0)}``."""
    check_keys(args, path, ("point", "normal", "origin"), required=("point", "normal"))
    out = PlaneDistance(
        scope.build(args["point"], (*path, "point")),
        args["normal"],
        args.get("origin", (0.0, 0.0, 0.0)),
    )
    scope.track(out.normal, (*path, "normal"))
    if "origin" in args:
        scope.track(out.origin, (*path, "origin"))
    return out


@register("coordinate", "sphere_distance")
def sphere_distance(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Signed distance from a point to a sphere's surface: ``{point, center, radius}``."""
    check_keys(args, path, ("point", "center", "radius"), required=("point", "center", "radius"))
    out = SphereDistance(
        scope.build(args["point"], (*path, "point")), args["center"], args["radius"]
    )
    scope.track(out.center, (*path, "center"))
    scope.track(out.radius, (*path, "radius"))
    return out


@register("coordinate", "box_distance")
def box_distance(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Signed distance from a point to a box's surface: ``{point, center, half_sizes, width}``,
    ``width`` the radius of its rounded edges (sharp without it)."""
    keys = ("point", "center", "half_sizes")
    check_keys(args, path, (*keys, "width"), required=keys)
    out = BoxDistance(
        scope.build(args["point"], (*path, "point")),
        args["center"],
        args["half_sizes"],
        width=args.get("width"),
    )
    scope.track(out.center, (*path, "center"))
    scope.track(out.half_sizes, (*path, "half_sizes"))
    if out.width is not None:
        scope.track(out.width, (*path, "width"))
    return out


@register("coordinate", "torus_distance")
def torus_distance(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Signed distance from a point to a torus's surface: ``{point, center, axis, R, r}``, ``R``
    the radius of the circle through the tube's center and ``r`` the tube's."""
    keys = ("point", "center", "axis", "R", "r")
    check_keys(args, path, keys, required=keys)
    out = TorusDistance(
        scope.build(args["point"], (*path, "point")),
        args["center"],
        args["axis"],
        args["R"],
        args["r"],
    )
    for name in ("center", "axis", "R", "r"):
        scope.track(getattr(out, name), (*path, name))
    return out


@register("coordinate", "superquadric_distance")
def superquadric_distance(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Approximate signed distance from a point to a superquadric's surface:
    ``{point, sizes, exponents, center (0, 0, 0), rotation (the identity)}``."""
    keys = ("point", "sizes", "exponents", "center", "rotation")
    check_keys(args, path, keys, required=("point", "sizes", "exponents"))
    out = SuperquadricDistance(
        scope.build(args["point"], (*path, "point")),
        args["sizes"],
        args["exponents"],
        args.get("center", (0.0, 0.0, 0.0)),
        args.get("rotation"),
    )
    for name in ("sizes", "exponents"):
        scope.track(getattr(out, name), (*path, name))
    for name in ("center", "rotation"):
        if name in args:
            scope.track(getattr(out, name), (*path, name))
    return out


@register("coordinate", "capsule_distance")
def capsule_distance(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Signed distance from a point to a capsule's surface: ``{point, a, b, radius}``, the
    segment from ``a`` to ``b`` and its radius."""
    keys = ("point", "a", "b", "radius")
    check_keys(args, path, keys, required=keys)
    out = CapsuleDistance(
        scope.build(args["point"], (*path, "point")), args["a"], args["b"], args["radius"]
    )
    for name in ("a", "b", "radius"):
        scope.track(getattr(out, name), (*path, name))
    return out


@register("coordinate", "cylinder_distance")
def cylinder_distance(args: Any, scope: Scope, path: Location) -> Coordinate:
    """Signed distance from a point to a cylinder's surface:
    ``{point, center, axis, radius, half_height}``."""
    keys = ("point", "center", "axis", "radius", "half_height")
    check_keys(args, path, keys, required=keys)
    out = CylinderDistance(
        scope.build(args["point"], (*path, "point")),
        args["center"],
        args["axis"],
        args["radius"],
        args["half_height"],
    )
    for name in ("center", "axis", "radius", "half_height"):
        scope.track(getattr(out, name), (*path, name))
    return out
