"""The FR3: Franka's own numbers, and its dynamics against MuJoCo."""

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from helpers import compare_with_mujoco
from virtualmodelcontrol.robots import franka
from virtualmodelcontrol.testing import check_model


def test_the_ready_pose_is_the_one_of_franka():
    """Flange and tool center point at the ready pose, from Franka's table of the arm (d1 0.333,
    d3 0.316, a4 0.0825, d5 0.384, a7 0.088, flange 0.107, tool center point 0.1034 m further)."""
    x = 0.316 * np.sin(-np.pi / 4) + 0.0825 * np.cos(np.pi / 4)  # up to joint 4
    z = 0.333 + 0.316 * np.cos(np.pi / 4) + 0.0825 * np.sin(np.pi / 4)
    x, z = x + 0.384, z + 0.0825  # the forearm is level
    x, z = x + 0.088, z - 0.107  # the hand points down
    kin = vmc.Kinematics(franka.arm(hand=True))
    np.testing.assert_allclose(kin.position(franka.HOME, "flange"), [x, 0, z], atol=1e-9)
    np.testing.assert_allclose(kin.position(franka.HOME, "tcp"), [x, 0, z - 0.1034], atol=1e-9)
    down = kin.rotation(franka.HOME, "flange")[:, 2]
    np.testing.assert_allclose(down, [0, 0, -1], atol=1e-9)


def test_the_limits_are_those_of_the_description():
    params = franka.arm().params
    np.testing.assert_allclose(params["limits.torque"].value, [87, 87, 87, 87, 12, 12, 12])
    np.testing.assert_allclose(
        params["limits.upper"].value, [2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508]
    )
    np.testing.assert_allclose(
        params["limits.lower"].value, [-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508]
    )
    np.testing.assert_allclose(
        params["limits.velocity"].value, [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]
    )
    home = np.array(franka.HOME)
    assert np.all(home > params["limits.lower"].value)
    assert np.all(home < params["limits.upper"].value)


def test_the_arm_keeps_the_model_contract():
    check_model(franka.arm(), at=["flange"], samples=1, energy=False)


@pytest.mark.parametrize("hand", [False, True])
def test_the_dynamics_are_those_of_mujoco(hand):
    pytest.importorskip("mujoco")
    plant = vmc.sim.MujocoPlant(franka.urdf(hand))
    links = ["fr3_link4", "fr3_link8", *(["fr3_leftfinger"] if hand else [])]
    compare_with_mujoco(franka.arm(hand=hand), plant, links)


def test_the_fingers_open_to_a_width():
    kin = vmc.Kinematics(franka.arm(hand=True, opening=0.03))
    gap = kin.position(franka.HOME, "fr3_leftfinger") - kin.position(franka.HOME, "fr3_rightfinger")
    assert np.linalg.norm(gap) == pytest.approx(0.03, abs=1e-12)
    with pytest.raises(ValueError, match="opens from 0 to"):
        franka.arm(hand=True, opening=0.2)


def test_the_real_arm_has_no_weight_to_compensate():
    assert "weight" not in franka.arm(gravity=None).components


def test_spheres_cover_the_arm():
    points = franka.link_points()
    assert {p.link for p in points} == {f"fr3_link{i}" for i in (1, 2, 3, 4, 5, 6, 7)}
    assert all(0.02 < p.radius < 0.1 for p in points)
    assert len(franka.link_points(hand=True)) > len(points)
