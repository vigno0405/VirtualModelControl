"""MujocoPlant: the same motion as the library's own simulator, contacts, and what it refuses."""

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import franka
from virtualmodelcontrol.sim import ModelPlant, MujocoPlant, SimClock, run

mujoco = pytest.importorskip("mujoco")

SLIDER = """
<robot name="slider">
  <link name="base"/>
  <link name="ball">
    <inertial>
      <mass value="2"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
    <visual><geometry><mesh filename="package://nowhere/ball.stl"/></geometry></visual>
    <collision><geometry><sphere radius="0.1"/></geometry></collision>
  </link>
  <joint name="slide" type="prismatic">
    <origin xyz="0 0 1"/><parent link="base"/><child link="ball"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" velocity="10" effort="100"/>
  </joint>
</robot>"""


def reach(robot):
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.TanhSpring(robot.point("flange") - [0.5, 0.2, 0.4], 400.0, 30.0))
    damping = [8, 8, 8, 8, 1, 0.5, 0.02]
    ctrl.add("damp", vmc.LinearDamper(robot.joint(slice(None)), damping))
    ctrl.add("gravity", vmc.GravityCompensation(robot))
    return vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl)))


def test_the_same_motion_as_the_library_simulates():
    robot = franka.arm()
    controller = reach(robot)
    a = run(ModelPlant(robot, q0=franka.HOME), controller, SimClock(1e-3), 1.0).arrays()["q"]
    plant = MujocoPlant(franka.urdf(), q0=franka.HOME)
    plant.model.dof_frictionloss[:] = 0.0  # the library does not simulate dry friction
    b = run(plant, controller, SimClock(1e-3), 1.0).arrays()["q"]
    assert np.ptp(a, axis=0).max() > 0.8
    np.testing.assert_allclose(a, b, atol=3e-3)


def test_a_free_fall_until_the_floor():
    scene = MujocoPlant.scene(SLIDER)
    scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1])
    plant = MujocoPlant(scene, max_step=1e-4)
    plant.advance(0.3)
    assert plant.t == pytest.approx(0.3)
    np.testing.assert_allclose(plant.q, -0.5 * 9.81 * 0.3**2, atol=2e-4)
    plant.advance(3.0)
    np.testing.assert_allclose(plant.q, -0.9, atol=2e-3)  # the ball rests on the floor


def test_the_torque_is_held_and_acts_on_the_joint():
    plant = MujocoPlant(SLIDER, v0=[0.5], max_step=1e-4)
    plant.write(vmc.Signals(0.0, motor_torque=[2 * 9.81 + 3.0]))
    plant.advance(0.2)
    plant.advance(0.2)
    np.testing.assert_allclose(plant.v, 0.5 + 1.5 * 0.4, atol=1e-9)
    plant.reset()
    assert (plant.t, plant.q[0], plant.v[0]) == (0.0, 0.0, 0.5)
    np.testing.assert_array_equal(plant.u, [0.0])
    with pytest.raises(ValueError, match="1 joints, but 2 torques"):
        plant.write(vmc.Signals(0.0, motor_torque=[1.0, 2.0]))


def test_joints_are_chosen_by_name_and_actuators_are_off(tmp_path):
    file = tmp_path / "scene.xml"
    file.write_text("""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <body><joint name="a" axis="0 0 1"/><geom size="0.1" mass="1"/></body>
        <body pos="1 0 0"><joint name="b" axis="0 0 1"/><geom size="0.1" mass="1"/></body>
        <body pos="0 1 1"><freejoint name="loose"/><geom size="0.1"/></body>
      </worldbody>
      <actuator><motor joint="a" ctrlrange="-1 1"/></actuator>
    </mujoco>""")
    assert MujocoPlant(file).joints == ("a", "b")
    plant = MujocoPlant(str(file), joints=["b", "a"], q0=[0.2, 0.1])
    np.testing.assert_array_equal(plant.q, [0.2, 0.1])
    plant.data.ctrl[:] = 1.0
    plant.write(vmc.Signals(0.0, motor_torque=[0.0, 0.0]))
    plant.advance(0.1)
    np.testing.assert_array_equal(plant.v, [0.0, 0.0])
    with pytest.raises(ValueError, match=r"named \['loose'\]"):
        MujocoPlant(file, joints=["loose"])


def test_joints_that_follow_others_are_refused():
    mimic = SLIDER.replace("</joint>", '<mimic joint="other"/></joint>')
    with pytest.raises(ValueError, match="follow others"):
        MujocoPlant(mimic)
    with pytest.raises(ValueError, match="neither a URDF nor an MJCF"):
        MujocoPlant("<robot")
