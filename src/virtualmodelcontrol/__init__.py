"""Virtual Model Control: robots and controllers as mechanisms of springs, dampers, inertances."""

import importlib
from typing import TYPE_CHECKING, Any

from . import adaptation, estimation, grasp, identification, learning, math, optimization, sim
from .compiler import Compiled, compile
from .control import VMCController
from .core import SO2, Euclidean, Param, ParamSet, Product, Quaternion, Signals, register
from .dynamics import Dynamics, compile_dynamics
from .mechanisms import (
    BoxDistance,
    CapsuleDistance,
    ConstrainedGaussianSpring,
    ConstrainedLinearDamper,
    ConstrainedLinearSpring,
    ConstrainedTanhDamper,
    ConstrainedTanhSpring,
    ContactDamper,
    ContactFriction,
    ContactSpring,
    Custom,
    CylinderDistance,
    DiodeDamper,
    ForceSource,
    FramePoint,
    FrameRotation,
    FromFrame,
    Gated,
    GaussianSpring,
    Gravity,
    GravityCompensation,
    Inertance,
    InFrame,
    Joint,
    LimitSpring,
    LinearDamper,
    LinearSpring,
    Mechanism,
    MotorAngle,
    Norm,
    OrientationError,
    PhaseSpring,
    PlaneDistance,
    PointMass,
    PolynomialSpring,
    ProjectedEfficiency,
    Projection,
    Ref,
    RotationalInertia,
    Scaled,
    SigmoidSpring,
    SpeedRegulator,
    SphereDistance,
    Stack,
    Sum,
    SuperquadricDistance,
    SurfaceGaussianSpring,
    TanhDamper,
    TanhSpring,
    Time,
    TorusDistance,
)
from .models import Efficiency, Kinematics
from .system import VirtualMechanismSystem

try:
    from ._version import __version__
except ImportError:  # a source tree that was never installed
    __version__ = "0.0.0+unknown"

if TYPE_CHECKING:
    from . import config, hardware, testing, viz


def __getattr__(name: str) -> Any:
    # ``vmc.viz`` (matplotlib), ``vmc.hardware``, ``vmc.config`` and ``vmc.testing`` load
    # only when first used.
    if name in ("viz", "hardware", "config", "testing"):
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SO2",
    "BoxDistance",
    "CapsuleDistance",
    "Compiled",
    "ConstrainedGaussianSpring",
    "ConstrainedLinearDamper",
    "ConstrainedLinearSpring",
    "ConstrainedTanhDamper",
    "ConstrainedTanhSpring",
    "ContactDamper",
    "ContactFriction",
    "ContactSpring",
    "Custom",
    "CylinderDistance",
    "DiodeDamper",
    "Dynamics",
    "Efficiency",
    "Euclidean",
    "ForceSource",
    "FramePoint",
    "FrameRotation",
    "FromFrame",
    "Gated",
    "GaussianSpring",
    "Gravity",
    "GravityCompensation",
    "InFrame",
    "Inertance",
    "Joint",
    "Kinematics",
    "LimitSpring",
    "LinearDamper",
    "LinearSpring",
    "Mechanism",
    "MotorAngle",
    "Norm",
    "OrientationError",
    "Param",
    "ParamSet",
    "PhaseSpring",
    "PlaneDistance",
    "PointMass",
    "PolynomialSpring",
    "Product",
    "ProjectedEfficiency",
    "Projection",
    "Quaternion",
    "Ref",
    "RotationalInertia",
    "Scaled",
    "SigmoidSpring",
    "Signals",
    "SpeedRegulator",
    "SphereDistance",
    "Stack",
    "Sum",
    "SuperquadricDistance",
    "SurfaceGaussianSpring",
    "TanhDamper",
    "TanhSpring",
    "Time",
    "TorusDistance",
    "VMCController",
    "VirtualMechanismSystem",
    "__version__",
    "adaptation",
    "compile",
    "compile_dynamics",
    "config",
    "estimation",
    "grasp",
    "hardware",
    "identification",
    "learning",
    "math",
    "optimization",
    "register",
    "sim",
    "testing",
    "viz",
]
