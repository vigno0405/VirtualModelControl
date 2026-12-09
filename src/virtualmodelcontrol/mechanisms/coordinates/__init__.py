"""Coordinates: what components act on, built from q, the virtual states z, Params and time."""

from .base import Context, Coordinate, as_coordinate, walk
from .frames import FramePoint, FrameRotation, FromFrame, InFrame, OrientationError
from .geometry import (
    BoxDistance,
    CapsuleDistance,
    CylinderDistance,
    PlaneDistance,
    SphereDistance,
    SuperquadricDistance,
    SurfaceDistance,
    TorusDistance,
)
from .joints import (
    Joint,
    MotorAngle,
    ProjectedEfficiency,
    State,
    efficiency_matrix,
    projected_efficiency,
)
from .ops import Custom, Difference, Norm, Projection, Slice, Stack, Sum
from .references import Ref, Time

__all__ = [
    "BoxDistance",
    "CapsuleDistance",
    "Context",
    "Coordinate",
    "Custom",
    "CylinderDistance",
    "Difference",
    "FramePoint",
    "FrameRotation",
    "FromFrame",
    "InFrame",
    "Joint",
    "MotorAngle",
    "Norm",
    "OrientationError",
    "PlaneDistance",
    "ProjectedEfficiency",
    "Projection",
    "Ref",
    "Slice",
    "SphereDistance",
    "Stack",
    "State",
    "Sum",
    "SuperquadricDistance",
    "SurfaceDistance",
    "Time",
    "TorusDistance",
    "as_coordinate",
    "efficiency_matrix",
    "projected_efficiency",
    "walk",
]
