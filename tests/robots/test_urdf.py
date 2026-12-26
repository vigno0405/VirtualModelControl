"""Robots from a URDF: what is read, what is refused, and the dynamics against MuJoCo."""

from pathlib import Path

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from helpers import compare_with_mujoco
from virtualmodelcontrol.config import Experiment
from virtualmodelcontrol.models import LinearCoupling, RigidTree, evaluate_frame
from virtualmodelcontrol.robots import planar, urdf
from virtualmodelcontrol.testing import check_model

FILE = Path(__file__).parents[1] / "data" / "branched.urdf"
JOINTS = ("waist", "right_shoulder", "finger_a_joint", "left_shoulder", "left_lift")

PENDULUM = """
<robot name="pendulum">
  <link name="base"/>
  <link name="rod"><inertial><origin xyz="0 0 -0.5"/><mass value="2"/></inertial></link>
  <joint name="hinge" type="{kind}">
    <origin xyz="0 0 1"/><parent link="base"/><child link="{child}"/><axis xyz="0 1 0"/>{more}
  </joint>
</robot>"""
ROUND = '<inertia ixx="1" iyy="1" izz="1"/>'


def pendulum(kind="continuous", child="rod", more=""):
    return PENDULUM.format(kind=kind, child=child, more=more)


def test_a_pendulum_from_text_has_the_textbook_dynamics():
    robot = urdf.load(pendulum())
    dynamics = vmc.compile_dynamics(robot)
    for q, u in ((0.3, 0.0), (-1.2, 0.7), (2.5, -0.2)):
        a = float(dynamics.forward(q, 0.4, u, dynamics.live_values(), 0.0))
        assert a == pytest.approx((u - 2 * 9.81 * 0.5 * np.sin(q)) / (2 * 0.5**2), abs=1e-12)


def test_the_joints_go_from_the_base_outwards_whatever_their_order_in_the_file():
    robot = urdf.load(FILE)
    assert isinstance(robot.model, LinearCoupling)  # finger_b follows finger_a
    assert robot.model.joint_names == JOINTS
    assert isinstance(robot.model.model, RigidTree)
    assert robot.name == "branched"
    limits = {name: robot.params[f"limits.{name}"].value for name in ("lower", "upper", "torque")}
    np.testing.assert_array_equal(limits["lower"], [-np.inf, -1.5, 0, -1.2, 0])
    np.testing.assert_array_equal(limits["upper"], [np.inf, 1.8, 1, 2.0, 0.2])
    np.testing.assert_array_equal(limits["torque"], [50, 30, 2, 30, 80])
    np.testing.assert_array_equal(robot.params["limits.velocity"].value, [2, 3, 5, 3, 0.5])
    np.testing.assert_array_equal(robot.params["friction"].value, [0, 0.05, 0, 0, 0])


def test_joints_are_found_by_name():
    robot = urdf.load(FILE)
    assert robot.joint("left_lift").indices == [4]
    assert robot.joint(["waist", "left_shoulder"]).indices == [0, 3]
    with pytest.raises(KeyError, match="unknown joint 'elbow'"):
        robot.joint("elbow")
    with pytest.raises(ValueError, match="have no names"):
        planar.arm().joint("waist")


def test_a_joint_that_follows_moves_with_its_multiplier_and_offset():
    held = urdf.load(FILE, lock={"finger_a_joint": 0.6})
    free = urdf.load(FILE)
    assert "finger_a_joint" not in held.model.joint_names
    q = np.array([0.3, -0.4, 0.6, 0.8, 0.1])
    for link in ("finger_a", "finger_b", "left_slide"):
        for a, b in zip(
            evaluate_frame(free.model, q, link),
            evaluate_frame(held.model, np.delete(q, 2), link),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, atol=1e-14)
    # finger_b turns by 0.1 − 0.8 q about the axis of finger_a
    R_a, _ = evaluate_frame(free.model, q, "finger_a")
    R_b, _ = evaluate_frame(free.model, q, "finger_b")
    angle = np.arccos((np.trace(R_a.T @ R_b) - 1) / 2)
    assert angle == pytest.approx(0.6 - (0.1 - 0.8 * 0.6), abs=1e-12)


def test_the_robot_keeps_the_model_contract():
    check_model(urdf.load(FILE), at=["left_slide", "finger_b"], energy=False)
    # a robot without dampers keeps its energy
    text = FILE.read_text().replace('damping="0.2"', "").replace('damping="0.4"', "")
    check_model(urdf.load(text), at=["finger_b"], samples=1)


def test_named_points_are_sites():
    robot = urdf.load(FILE, sites={"palm": ("right_upper", [0, 0, -0.25]), "tool": "left_slide"})
    q = np.array([0.3, -0.4, 0.6, 0.8, 0.1])
    R, p = evaluate_frame(robot.model, q, "right_upper")
    np.testing.assert_allclose(
        evaluate_frame(robot.model, q, "palm")[1], p + R @ [0, 0, -0.25], atol=1e-14
    )
    for bad, message in (({"palm": "wrist"}, "no link"), ({"torso": "torso"}, "name of a link")):
        with pytest.raises(ValueError, match=message):
            urdf.load(FILE, sites=bad)


def test_without_gravity_there_is_no_weight():
    robot = urdf.load(FILE, gravity=None)
    assert "weight" not in robot.components
    assert np.all(robot.params["gravity"].value == 0.0)


def test_a_configuration_names_the_file():
    robot = {"template": "urdf", "path": str(FILE), "lock": {"left_lift": 0.1}}
    damper = {"type": "linear_damper", "coordinate": {"joint": "waist"}, "damping": 1.0}
    experiment = Experiment({"robot": robot, "controller": {"elements": {"brake": damper}}})
    assert experiment.robot.model.space.nq == 4
    assert experiment.mechanism.components["brake"].coord.indices == [0]


def test_a_floating_base():
    robot = urdf.load(pendulum("floating"))
    assert (robot.model.space.nq, robot.model.space.nv) == (7, 6)
    q = np.array([0, 0, 0, 1.0, 0, 0, 0])
    text = pendulum("floating").replace("</inertial>", f"{ROUND}</inertial>")
    dynamics = vmc.compile_dynamics(urdf.load(text), actuation=vmc.models.Passive(6))
    a = np.array(dynamics.forward(q, np.zeros(6), [], dynamics.live_values(), 0.0)).ravel()
    np.testing.assert_allclose(a, [0, 0, -9.81, 0, 0, 0], atol=1e-12)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (pendulum("planar"), "'planar', which the library does not have"),
        (pendulum(child="wheel"), "names no link 'wheel'"),
        (pendulum("fixed"), "no joint of this robot moves"),
        ("<mujoco/>", "starts with <robot>"),
        ("<robot>", "not an XML file"),
        ('<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:arm/></robot>', "xacro file"),
        ('<robot><link name="a"/><link name="b"/></robot>', "one base link"),
        (pendulum(more='<mimic joint="hinge"/>'), "follows itself"),
        (pendulum(more='<mimic joint="elbow"/>'), "not in the file"),
    ],
)
def test_what_cannot_be_read_says_why(text, message):
    with pytest.raises(ValueError, match=message):
        urdf.load(text)


def test_locking_an_unknown_joint_lists_the_others():
    with pytest.raises(ValueError, match=r"no joint 'elbow' to lock.*waist"):
        urdf.load(FILE, lock={"elbow": 0.0})
    with pytest.raises(ValueError, match="lock that one"):
        urdf.load(FILE, lock={"finger_b_joint": 0.0})


def test_spheres_cover_the_shapes_of_the_moving_links():
    points = urdf.link_points(FILE, spacing=0.1)
    count = {link: sum(p.link == link for p in points) for link in {p.link for p in points}}
    assert count == {"torso": 4, "left_upper": 3, "left_slide": 1}
    rod = [p for p in points if p.link == "left_upper"]
    np.testing.assert_allclose([p.offset[2] for p in rod], [-0.25, -0.15, -0.05], atol=1e-15)
    assert rod[0].radius == pytest.approx(np.hypot(0.04, 0.05))
    # every corner of the torso's box is inside a sphere
    corners = np.array(np.meshgrid([-0.05, 0.05], [-0.1, 0.1], [0.0, 0.4])).reshape(3, -1).T
    torso = [p for p in points if p.link == "torso"]
    for corner in corners:
        assert any(np.linalg.norm(corner - p.offset) <= p.radius + 1e-12 for p in torso)


def test_the_dynamics_are_those_of_mujoco():
    pytest.importorskip("mujoco")
    lock = {"finger_a_joint": 0.6}
    robot = urdf.load(FILE, lock=lock)
    text = urdf.text(urdf.lock(FILE, lock))
    plant = vmc.sim.MujocoPlant(text, joints=robot.model.joint_names)
    compare_with_mujoco(robot, plant, ["left_slide", "finger_b", "torso"])
