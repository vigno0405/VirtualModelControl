"""The hand template against values recorded from the original hand kinematics and controller."""

from pathlib import Path

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol.models import evaluate_frame
from virtualmodelcontrol.robots import adapt

DATA = np.load(Path(__file__).parents[1] / "data" / "hand.npz")
FINGER_LINKS = ("Spread", "MCP", "PIP", "DIP")
THUMB_LINKS = ("CMC1", "CMC2", "MCP", "IP")


def test_fingertips_match_the_recorded_hand():
    recorded = dict.fromkeys(adapt.HAND_DIGITS, (0.0, 0.0, 0.0175))  # [m] the tips up to 2.5.0
    model = adapt.hand(tip_offsets=recorded).model
    for i, q in enumerate(DATA["q"]):
        for digit in adapt.HAND_DIGITS:
            np.testing.assert_allclose(
                evaluate_frame(model, q, f"{digit}/tip")[1], DATA[f"{digit}_tip"][i], atol=1e-15
            )


@pytest.mark.parametrize("digit", adapt.HAND_DIGITS)
def test_each_tip_is_at_the_end_of_its_last_phalanx(digit):
    tip = np.array(adapt.HAND_TIP_OFFSETS[digit])
    length = np.linalg.norm(tip)
    assert length == pytest.approx(0.025 if digit == "thumb" else 0.0175, abs=5e-5)
    bone = np.array(adapt.HAND_JOINTS[digit][-1][1])  # the phalanx before it, at q = 0
    mass = np.array(adapt.HAND_LINK_COGS[f"{digit}_distal"])  # its own center of gravity
    for along in (bone, mass):
        assert tip @ along > np.cos(np.radians(15.0)) * length * np.linalg.norm(along)
    assert 0.4 < tip @ mass / length**2 < 0.65  # about halfway to the tip


@pytest.mark.parametrize("finger", adapt.FINGERS)
def test_a_fingers_bone_and_its_two_axes_are_at_right_angles(finger):
    """The tip is along the bone, and the pads face at right angles to their phalanx and to the
    flexion axis (adapt.hand_pad_normals), within 0.15° of the spread axis."""
    spread, _, _, (_, bone, flexion) = adapt.HAND_JOINTS[finger]
    tip = np.array(adapt.HAND_TIP_OFFSETS[finger])
    np.testing.assert_allclose(np.cross(bone, tip) / np.linalg.norm(bone), 0.0, atol=1e-4)
    pad = np.cross(flexion, bone) / np.linalg.norm(bone)
    np.testing.assert_allclose(pad, spread[2], atol=2e-3)
    sites = adapt.hand_map().sites
    np.testing.assert_allclose(sites[f"{finger}.middle"].normal, pad / np.linalg.norm(pad))
    for name in (f"{finger}.tip", f"{finger}.middle"):
        np.testing.assert_allclose(sites[name].normal, spread[2], atol=3e-3)


def test_joint_frames_match_the_recorded_hand():
    model = adapt.hand().model
    chains = adapt.hand_coupling() @ DATA["q"].T  # joint angles (20, n)
    for digit, links, row in [("thumb", THUMB_LINKS, 0)] + [
        (f, FINGER_LINKS, 4 + 4 * k) for k, f in enumerate(("index", "middle", "ring", "pinky"))
    ]:
        chain = model.model.parts[digit]
        params = vmc.core.constants(chain.params)
        for i in range(len(DATA["q"])):
            joints = chains[row : row + 4, i]
            points = [np.array(p).ravel() for p in chain.joint_points(joints, params)]
            for k, link in enumerate(links):
                np.testing.assert_allclose(points[k], DATA[f"{digit}_{link}_p"][i], atol=1e-15)


def test_gravity_and_limit_torques_match_the_recorded_controller():
    robot, ctrl = adapt.hand(), vmc.Mechanism("ctrl")
    ctrl.add("gravity", vmc.GravityCompensation(robot))
    gravity = vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl)))
    ctrl2 = vmc.Mechanism("ctrl")
    # [rad] the recorded controller's ranges
    recorded = {"thumb_CMC2": (-0.5, 0.5), "thumb_IP": (0.0, 1.2)}
    ctrl2.add("limits", adapt.hand_joint_limit_spring(robot, limits=recorded))
    limits = vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl2)))
    for i, q in enumerate(DATA["q"]):
        meas = vmc.Signals(0.0, motor_position=q, motor_velocity=np.zeros(13))
        np.testing.assert_allclose(
            gravity.step(0.0, meas)["motor_torque"],
            DATA["gravity_torque"][i],
            rtol=1e-10,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            limits.step(0.0, meas)["motor_torque"], DATA["limit_torque"][i], rtol=1e-10, atol=1e-15
        )


def test_the_thumb_cmc2_range_is_minus_70_to_30_degrees():
    np.testing.assert_allclose(np.degrees(adapt.HAND_JOINT_LIMITS["thumb_CMC2"]), (-70.0, 30.0))
    spring = adapt.hand_joint_limit_spring(adapt.hand())
    lower, upper = (np.degrees(np.ravel(p.value)) for p in (spring.lower, spring.upper))
    np.testing.assert_allclose((lower[1], upper[1]), (-70.0, 30.0))  # the thumb's second joint


def test_the_thumb_ip_range_is_0_to_90_degrees():
    np.testing.assert_allclose(np.degrees(adapt.HAND_JOINT_LIMITS["thumb_IP"]), (0.0, 90.0))
    spring = adapt.hand_joint_limit_spring(adapt.hand())
    lower, upper = (np.degrees(np.ravel(p.value)) for p in (spring.lower, spring.upper))
    np.testing.assert_allclose((lower[3], upper[3]), (0.0, 90.0))  # the thumb's fourth joint


def test_joint_frame_rotations_match_the_recorded_hand():
    model = adapt.hand().model
    # each link's mass site rides on one joint frame: compare that frame's rotation
    frames = {"thumb": {"2dof_joint": "CMC1", "proximal": "CMC2", "middle": "MCP", "distal": "IP"}}
    for f in ("index", "middle", "ring", "pinky"):
        frames[f] = {"proximal": "MCP", "middle": "PIP", "distal": "DIP"}
    for i, q in enumerate(DATA["q"]):
        for digit, links in frames.items():
            for link, joint in links.items():
                R = evaluate_frame(model, q, f"{digit}/{link}_cog")[0]
                np.testing.assert_allclose(R, DATA[f"{digit}_{joint}_R"][i], atol=1e-14)


def test_hand_simulates_closing_under_joint_springs():
    hand = adapt.add_dynamics(adapt.hand(), damping=0.01)
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("close", vmc.LinearSpring(hand.joint(slice(0, 13)) - np.full(13, 0.4), 0.05))
    ctrl.add("limits", adapt.hand_joint_limit_spring(hand))
    ctrl.add("gravity", vmc.GravityCompensation(hand))
    controller = vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(hand, ctrl)))
    plant = vmc.sim.ModelPlant(hand)
    log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=1 / 330), T=0.5)
    q = log.arrays()["q"]
    assert np.all(np.isfinite(q)) and np.all(np.isfinite(plant.q))
    assert np.linalg.norm(plant.q - 0.4) < np.linalg.norm(q[0] - 0.4)  # moved towards the goal
