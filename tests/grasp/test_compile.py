"""Templates compiled from a family, a hand map and an object, and run through their phases."""

import collections

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol import grasp
from virtualmodelcontrol.core.params import constants
from virtualmodelcontrol.robots import adapt

BALL = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}  # 40 mm, 50 g
TWO = ["index", "middle"]


@pytest.fixture(scope="module")
def hand():
    return adapt.hand_map(adapt.add_dynamics(adapt.hand(), damping=0.01))


def test_the_default_vf2_is_the_most_fingers_that_hold_the_object(hand):
    large = {"primitive": {"type": "sphere", "size": [0.03]}, "mass": 0.05}  # 60 mm
    assert grasp.compile("precision_pad", hand, large).vf2 == ("index", "middle", "ring", "pinky")
    assert len(grasp.compile("precision_pad", hand, BALL).vf2) == 3
    tiny = {"primitive": {"type": "sphere", "size": [0.01]}, "mass": 0.01}  # 20 mm
    assert len(grasp.compile("precision_pad", hand, tiny).vf2) < 3


def test_a_template_has_live_params_for_every_number(hand):
    template = grasp.compile("precision_pad", hand, BALL, vf2=TWO)
    names = set(template.params)
    for name in (
        "gate.contact",
        "gate.shape",
        "squeeze",
        "lambda",
        "split",
        "pose.rotation",
        "pose.position",
        "object.radius",
        "contact.stiffness",
        "contact.max_force",
    ):
        assert name in names
        assert template.params[name].scope == "stage"
    assert template.sites == ("thumb.tip", "index.tip", "middle.tip")
    assert "palm" not in " ".join(template.mechanism.components)  # the palm has no element
    forces = template.forces()
    assert forces["thumb.tip"] == pytest.approx(template.allocation.lam)
    assert forces["index.tip"] == pytest.approx(template.allocation.lam / 2)
    assert template.forces({"squeeze": 1.5})["thumb.tip"] == pytest.approx(
        1.5 * forces["thumb.tip"]
    )
    for site, rest in template.rests().items():
        assert grasp.contact_force(rest, 60.0, 2.0) == pytest.approx(forces[site])


def test_the_gates_follow_the_phases(hand):
    template = grasp.compile("precision_pad", hand, BALL, vf2=TWO)
    at = {z: template.targets(z) for z in (0.0, 0.3, 0.5, 0.7, 1.0)}
    assert [float(at[z]["gate.contact"]) for z in at] == pytest.approx([0, 0, 0.5, 1, 1])
    assert [float(at[z]["gate.shape"]) for z in at] == pytest.approx([1, 1, 0.5, 0, 0])
    assert float(at[0.5]["gate.posture"]) == 1.0  # a group no phase names stays on
    assert template.phase(0.5).name == "close"


def test_overrides_and_limits_are_checked(hand):
    stiff = grasp.compile("precision_pad", hand, BALL, vf2=TWO, contact={"k": 80.0})
    assert float(stiff.params["contact.stiffness"].value) == 80.0
    with pytest.raises(ValueError, match="force limit"):
        grasp.compile("precision_pad", hand, BALL, vf2=TWO, contact={"F": 4.0})
    with pytest.raises(ValueError, match="cannot press with"):
        heavy = {**BALL, "mass": 0.2}  # 3.9 N on the thumb, F = 2 N
        grasp.compile("precision_pad", hand, heavy, vf2=TWO)
    with pytest.raises(ValueError, match="neither an option"):
        grasp.compile("precision_pad", hand, BALL, colour="red")
    with pytest.raises(ValueError, match="cannot press with"):
        grasp.compile("precision_pad", hand, BALL, vf2=TWO, squeeze=3.0)  # 2.9 N on the thumb
    with pytest.raises(ValueError, match="cannot press with"):
        grasp.compile("precision_pad", hand, BALL, vf2=TWO, squeeze=-1.0)
    with pytest.raises(ValueError, match="contact: unknown keys"):
        grasp.compile("precision_pad", hand, BALL, vf2=TWO, contact={"stiffness": 80.0})
    with pytest.raises(ValueError, match="holds a sphere 1000 mm across"):
        big = {"primitive": {"type": "sphere", "size": [0.5]}, "mass": 0.01}
        grasp.compile("precision_pad", hand, big)


def test_the_approach_pose_is_the_inverse_of_the_object_pose(hand):
    template = grasp.compile("precision_pad", hand, BALL, vf2=TWO)
    R = template.params["pose.rotation"].value
    t = template.params["pose.position"].value
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    assert np.allclose(template.approach.pose @ T, np.eye(4), atol=1e-12)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)


def test_the_groups_of_a_family_may_have_any_name(hand):
    spec = grasp.family("precision_pad").to_dict()
    names = {"contact": "press", "shape": "preshape"}
    spec["elements"] = {names.get(k, k): v for k, v in spec["elements"].items()}
    spec["elements"]["preshape"]["target"] = "open"
    for phase in spec["phases"]:
        phase["gates"] = {names.get(k, k): v for k, v in phase["gates"].items()}
    template = grasp.compile(spec, hand, BALL, vf2=TWO)
    usual = grasp.compile("precision_pad", hand, BALL, vf2=TWO)
    assert template.rests() == usual.rests()
    softer = template.rests({"press.stiffness": 30.0})
    assert softer["thumb.tip"] == pytest.approx(2 * usual.rests()["thumb.tip"])
    assert (usual.approach.posture, template.approach.posture) == ("pregrasp", "open")


def test_the_hand_is_drawn_around_the_objects_live_size(hand):
    template = grasp.compile("precision_pad", hand, BALL, vf2=TWO)
    center = np.ravel(template.params["pose.position"].value)
    kin, site = vmc.Kinematics(hand.robot), hand.sites["thumb.tip"]
    for radius in (0.02, 0.03):
        template.params["object.radius"].value = radius
        p = kin.position(template.grasped(), site.site, offset=site.offset)
        assert np.linalg.norm(p - center) - site.skin == pytest.approx(radius, abs=2.5e-3)


def test_every_family_compiles_on_the_adapt_hand(hand):
    can = {"primitive": {"type": "cylinder", "size": [0.025, 0.06]}, "mass": 0.1}
    for name in ("power_palm_abducted", "power_palm_adducted"):
        template = grasp.compile(name, hand, can)
        assert len(template.sites) > 0
    pad = grasp.compile(
        "power_pad", hand, {"primitive": {"type": "sphere", "size": [0.04]}, "mass": 0.05}
    )
    assert all(s.split(".")[1] in ("tip", "middle") for s in pad.sites)


class Delayed:
    """A simulated plant that applies each command ``delay`` [s] late."""

    def __init__(self, plant, delay, dt):
        self.plant = plant
        self.queue = collections.deque([np.zeros_like(plant.u)] * max(1, round(delay / dt)))

    @property
    def t(self):
        return self.plant.t

    def read(self):
        return self.plant.read()

    def write(self, cmd):
        self.queue.append(np.array(cmd["motor_torque"], dtype=float))
        self.plant.write(vmc.Signals(self.t, motor_torque=self.queue.popleft()))

    def advance(self, dt):
        self.plant.advance(dt)

    def close(self):
        self.plant.close()


@pytest.mark.parametrize("efficiency", [1.0, adapt.HAND_MOTOR_EFFICIENCY])
def test_a_precision_grasp_presses_with_the_allocated_forces(efficiency):
    """Through motors that lose some of their torque too: the template then scales its contact
    elements by 1/η, and only then."""
    robot = adapt.add_dynamics(adapt.hand(efficiency=efficiency), damping=0.01)
    hand = adapt.hand_map(robot)
    template = grasp.compile("precision_pad", hand, BALL, vf2=TWO)
    elements = template.mechanism.components.items()
    contact = [c.component for n, c in elements if n.startswith(("contact.", "surface_damping."))]
    assert len(contact) == 6  # a spring and a damper on each of the three pads
    assert all(isinstance(c, vmc.Scaled) == (efficiency != 1.0) for c in contact)
    center = template.params["pose.position"].value
    k_ball = 3000.0  # [N/m]
    for name, site in hand.sites.items():
        point = robot.point(site.site, offset=site.offset)
        ball = vmc.SphereDistance(point, center, 0.02 + site.skin)
        robot.add(f"ball.{name}", vmc.ContactSpring(ball, k_ball))
    compiled = vmc.compile(vmc.VirtualMechanismSystem(robot, template.mechanism))
    controller = grasp.PhaseController(vmc.VMCController(compiled), template, duration=1.5)
    dt = 1 / 330
    plant = Delayed(vmc.sim.ModelPlant(robot), hand.loop_delay.value, dt)
    log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=dt), T=2.5)
    rows = log.arrays()
    assert rows["phase"][-1] == pytest.approx(1.0)
    assert rows["gate/contact"][-1, 0] == pytest.approx(1.0)
    model, pm = robot.model, constants(robot.model.params)
    q = ca.DM(rows["q"][-1])
    for name in template.sites:
        site = hand.sites[name]
        R, p = model.frame(q, site.site, pm)
        p = np.array(ca.evalf(p + R @ ca.DM(site.offset))).ravel()
        press = k_ball * max(0.0, 0.02 + site.skin - np.linalg.norm(p - center))
        # the template's spring gives a little as the ball does: k δ less
        assert press == pytest.approx(template.forces()[name], rel=0.05)
