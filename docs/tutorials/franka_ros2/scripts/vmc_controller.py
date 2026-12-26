"""The controller of the Franka arm. No ROS here: the same file runs in a simulation."""

import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety
from virtualmodelcontrol.robots import franka

ARM = franka.arm(gravity=None)  # the real arm holds its own weight
LIMITS = [30.0, 30.0, 30.0, 30.0, 8.0, 8.0, 8.0]  # [N·m], as in torque_relay.yaml


def make_controller():
    """A weak spring on the flange, dampers on the joints, and the filter for the limits."""
    flange, joints = ARM.point("flange"), ARM.joint(slice(None))
    goal = vmc.Ref("goal", value=[0.3, 0.0, 0.6], unit="m")  # set again at the start
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.TanhSpring(flange - goal, 200.0, 10.0))  # at most 10 N
    ctrl.add("damp", vmc.LinearDamper(joints, [5, 5, 5, 5, 1, 0.5, 0.02]))
    barriers = {
        "joints": safety.joint_limits(ARM, margin=0.1),  # [rad]
        "speeds": safety.speed_limits(ARM, fraction=0.2),
        "table": safety.Barrier(flange[2], minimum=0.15),  # [m]
    }
    keep = safety.SafetyFilter(ARM, barriers, torque_limit=LIMITS)
    law = vmc.compile(vmc.VirtualMechanismSystem(ARM, ctrl))
    return vmc.VMCController(law, output=[keep])
