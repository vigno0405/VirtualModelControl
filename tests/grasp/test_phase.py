"""The phase controller: z over time or from a live Param, and gate changes paid by a tank."""

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol import grasp
from virtualmodelcontrol.robots import adapt

BALL = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}


@pytest.fixture(scope="module")
def parts():
    robot = adapt.hand()
    hand = adapt.hand_map(robot)
    template = grasp.compile("precision_pad", hand, BALL, vf2=["index", "middle"])
    compiled = vmc.compile(vmc.VirtualMechanismSystem(robot, template.mechanism))
    return template, compiled


def meas(t=0.0):
    return vmc.Signals(t, motor_position=np.zeros(13), motor_velocity=np.zeros(13))


def test_z_is_a_quintic_of_time(parts):
    template, compiled = parts
    controller = grasp.PhaseController(vmc.VMCController(compiled), template, duration=2.0)
    assert controller.value(5.0) == 0.0  # the first call starts the clock
    assert controller.value(6.0) == pytest.approx(0.5)
    assert controller.value(5.4) == pytest.approx(vmc.control.blending.blend_weight(0.4, 2.0))
    assert controller.value(9.0) == 1.0


def test_z_from_a_live_param(parts):
    template, compiled = parts
    controller = grasp.PhaseController(vmc.VMCController(compiled), template, duration=None)
    controller.z_live.value = 0.5
    out = controller.step(0.0, meas())
    assert float(out["phase"][0]) == 0.5
    assert float(out["gate/contact"][0]) == pytest.approx(0.5)
    assert "force/thumb.tip" in out.names


def test_gate_changes_are_paid_by_the_tank(parts):
    template, compiled = parts
    rich = grasp.PhaseController(
        vmc.VMCController(compiled), template, None, level=5.0, capacity=5.0
    )
    poor = grasp.PhaseController(vmc.VMCController(compiled), template, None, level=0.0)
    for controller in (rich, poor):
        controller.step(0.0, meas())  # z = 0: the contact springs off
        controller.set({"gate.contact": 1.0})
    # at q = 0 the fingers are far from the ball: turning the contact springs on costs energy
    assert float(rich.live_params()["precision_pad.gate.contact"]) == pytest.approx(1.0)
    assert rich.tank.level < 5.0
    assert float(poor.live_params()["precision_pad.gate.contact"]) == pytest.approx(0.0, abs=1e-9)
    assert poor.tank.level >= -1e-12


def test_set_takes_template_names_through_the_tank(parts):
    template, compiled = parts
    controller = grasp.PhaseController(vmc.VMCController(compiled), template, duration=None)
    controller.step(0.0, meas())
    controller.set(squeeze=1.2)
    assert float(controller.live_params()["precision_pad.squeeze"]) == pytest.approx(1.2)


def test_a_grasp_run_balances_with_the_tank():
    """Over a run, the tank pays exactly for what the gate changes put into the controller: its
    level ends at its start, plus what the dampers took, less what the changes injected."""
    robot = adapt.add_dynamics(adapt.hand(), damping=0.01)
    hand = adapt.hand_map(robot)
    template = grasp.compile("precision_pad", hand, BALL, vf2=["index", "middle"])
    center = template.params["pose.position"].value
    for name, site in hand.sites.items():
        pad = robot.point(site.site, offset=site.offset)
        gap = vmc.SphereDistance(pad, center, 0.02 + site.skin)
        robot.add(f"ball.{name}", vmc.ContactSpring(gap, 3000.0))
    compiled = vmc.compile(vmc.VirtualMechanismSystem(robot, template.mechanism))
    controller = grasp.PhaseController(vmc.VMCController(compiled), template, duration=1.5)
    clock = vmc.sim.SimClock(dt=1 / 330)
    log = vmc.sim.run(vmc.sim.ModelPlant(robot), controller, clock, T=2.5, record=["energy"])
    balance = vmc.sim.energy_balance(log)
    injected, dissipated = balance["injected"][-1], balance["dissipated"][-1]
    assert log.arrays()["gate/contact"][-1, 0] == 1.0
    assert injected > 0.1  # turning the contact springs on stretched them
    expected = 1.0 + dissipated - injected  # the tank starts with 1 J
    assert controller.tank.level == pytest.approx(expected, abs=0.02 * injected)
