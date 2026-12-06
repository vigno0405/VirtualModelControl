"""Grasp templates from the GRASP taxonomy: data compiled into virtual mechanisms.

``compile(family, hand, obj)`` gives a ``Template``: a mechanism of passive elements, the gates
of its element groups over the phase z, and an approach pose. ``PhaseController`` runs it.
"""

from . import taxonomy
from .allocation import MU, Allocation, allocate, contact_force, rest_offset
from .data import (
    Environment,
    Family,
    HandMap,
    Object,
    Phase,
    Plane,
    Primitive,
    environment,
    family,
    hand_map,
    object_entry,
)
from .feasible import Feasibility, cylinder_offsets, feasibility, sphere_centers
from .fit import Fit, fit, fit_primitive
from .phase import PhaseController
from .template import Approach, Template, compile

__all__ = [
    "MU",
    "Allocation",
    "Approach",
    "Environment",
    "Family",
    "Feasibility",
    "Fit",
    "HandMap",
    "Object",
    "Phase",
    "PhaseController",
    "Plane",
    "Primitive",
    "Template",
    "allocate",
    "compile",
    "contact_force",
    "cylinder_offsets",
    "environment",
    "family",
    "feasibility",
    "fit",
    "fit_primitive",
    "hand_map",
    "object_entry",
    "rest_offset",
    "sphere_centers",
    "taxonomy",
]
