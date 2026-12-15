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
        "pose.rotation",
        "pose.position",
        "object.radius",
        "contact.max_force",
        "contact.stiffness.thumb.tip",
        "contact.d_ref.thumb.tip",
        "contact.stiffness.index.tip",
        "contact.d_ref.index.tip",
    ):
        assert name in names
        assert template.params[name].scope == "stage"
    assert not {"lambda", "split", "contact.stiffness"} & names  # λ only starts the springs
    assert template.sites == ("thumb.tip", "index.tip", "middle.tip")
    assert "palm" not in " ".join(template.mechanism.components)  # the palm has no element
    lam, rests, forces = template.allocation.lam, template.rests(), template.forces()
    assert rests["thumb.tip"] == pytest.approx(lam / 60.0)  # d_ref = f/k, no skin
    assert rests["index.tip"] == pytest.approx(lam / 2 / 60.0)
    for site, rest in rests.items():
        assert forces[site] == pytest.approx(grasp.contact_force(rest, 60.0, 8.0))
    squeezed = template.forces({"squeeze": 1.5})["thumb.tip"]
    assert squeezed == pytest.approx(grasp.contact_force(1.5 * rests["thumb.tip"], 60.0, 8.0))
    deeper = template.forces({"contact.d_ref.index.tip": 0.02})  # one site's penetration
    assert deeper["index.tip"] == pytest.approx(grasp.contact_force(0.02, 60.0, 8.0))
    assert deeper["thumb.tip"] == forces["thumb.tip"]


def test_the_gates_follow_the_phases(hand):
    template = grasp.compile("precision_pad", hand, BALL, vf2=TWO)
    at = {z: template.targets(z) for z in (0.0, 0.3, 0.5, 0.7, 1.0)}
    assert [float(at[z]["gate.contact"]) for z in at] == pytest.approx([0, 0, 0.5, 1, 1])
    assert [float(at[z]["gate.shape"]) for z in at] == pytest.approx([1, 1, 0.5, 0, 0])
    assert float(at[0.5]["gate.posture"]) == 1.0  # a group no phase names stays on
    assert template.phase(0.5).name == "close"


def test_overrides_and_limits_are_checked(hand):
    stiff = grasp.compile("precision_pad", hand, BALL, vf2=TWO, contact={"k": 80.0})
    assert float(stiff.params["contact.stiffness.thumb.tip"].value) == 80.0
    with pytest.raises(ValueError, match="force limit"):
        grasp.compile("precision_pad", hand, BALL, vf2=TWO, contact={"F": 9.0})
    heavy = {**BALL, "mass": 2.0}  # 39 N asked of the thumb: compiled, the spring capped at F
    assert 7.9 < grasp.compile("precision_pad", hand, heavy, vf2=TWO).forces()["thumb.tip"] < 8.0
    with pytest.raises(ValueError, match="neither an option"):
        grasp.compile("precision_pad", hand, BALL, colour="red")
    with pytest.raises(ValueError, match="squeeze must be at least 0"):
        grasp.compile("precision_pad", hand, BALL, vf2=TWO, squeeze=-1.0)
    limited = grasp.compile("precision_pad", hand, BALL, vf2=TWO, contact={"max_power": 0.1})
    assert float(limited.params["contact.max_power"].value) == 0.1
    assert "contact.max_power" not in stiff.params.by_name()  # no limit unless asked
    with pytest.raises(ValueError, match="must be at least 0"):
        grasp.compile("precision_pad", hand, BALL, vf2=TWO, contact={"max_power": -1.0})
    placed = grasp.compile("precision_pad", hand, heavy, vf2=TWO, contact={"d_ref": 0.01})
    assert set(placed.rests().values()) == {0.01}  # whatever the mass
    with pytest.raises(ValueError, match="reaches the middle"):  # of the ball, 20 mm deep
        grasp.compile("precision_pad", hand, BALL, vf2=TWO, contact={"d_ref": 0.02})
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
    softer = template.forces({"press.stiffness.thumb.tip": 30.0})
    rest = usual.rests()["thumb.tip"]
    assert softer["thumb.tip"] == pytest.approx(grasp.contact_force(rest, 30.0, 8.0))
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
        # the ball stops the pad a skin out: the spring presses from its rest to the site's depth
        depth = 0.02 - np.linalg.norm(p - center)
        assert press == pytest.approx(
            grasp.contact_force(template.rests()[name] - depth, 60.0, 8.0), rel=0.05
        )
