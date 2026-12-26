"""The controller of the Franka arm. No ROS here: the same file runs in a simulation."""

import casadi as ca
import numpy as np

import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety
from virtualmodelcontrol.robots import franka

ARM = franka.arm(gravity=None)  # the real arm holds its own weight
TABLE, MARGIN = 0.15, 0.1  # [m] over the base, [rad] from the ends of the joints


def off(entries, most, unit):
    """The strengths of a repulsor: zero, until the filter needs them."""
    return vmc.Param("strength", np.zeros(entries), unit=unit, bounds=(0.0, most), scope="stage")


def make_controller():
    """A weak spring on the flange, dampers on the joints, and repulsors for the limits."""
    flange, joints = ARM.point("flange"), ARM.joint(slice(None))
    goal = vmc.Ref("goal", value=[0.3, 0.0, 0.6], unit="m")  # set again at the start
    height = flange[2] - TABLE
    low = ARM.params["limits.lower"].value + MARGIN
    high = ARM.params["limits.upper"].value - MARGIN
    ends = vmc.Custom(lambda q: ca.vertcat(q - low, high - q), [joints], dim=14, unit="rad")

    ctrl = vmc.Mechanism("ctrl")
    pull = vmc.Param("max_force", 10.0, unit="N", bounds=(0.0, 10.0), scope="stage")
    ctrl.add("reach", vmc.TanhSpring(flange - goal, 200.0, pull))
    ctrl.add("damp", vmc.LinearDamper(joints, [5, 5, 5, 5, 1, 0.5, 0.02]))
    ctrl.add("table", vmc.SurfaceGaussianSpring(height, off(1, 300.0, "N/m"), 0.15))
    ctrl.add("ends", vmc.SurfaceGaussianSpring(ends, off(14, 100.0, "N*m/rad"), 0.2))
    law = vmc.compile(vmc.VirtualMechanismSystem(ARM, ctrl))

    barriers = {
        "table": safety.Barrier(height, minimum=0.0),
        "joints": safety.Barrier(ends, minimum=0.0),
        "speeds": safety.speed_limits(ARM, fraction=0.2),
    }
    tune = {
        "ctrl.table.strength": 100.0,
        "ctrl.ends.strength": 10.0,
        "ctrl.reach.max_force": 10.0,
    }
    return safety.SafetyFilter(vmc.VMCController(law), barriers, tune)
