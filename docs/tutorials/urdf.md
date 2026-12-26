---
file_format: mystnb
kernelspec:
  name: python3
keywords: URDF, xacro, ROS, Franka, FR3, Panda, gripper, mimic, import, robot description
---

# Load a robot from its URDF

A URDF is a text file that describes a robot: its links with their masses, its joints with their
axes and limits. Most manufacturers publish one, and ROS, MuJoCo and Gazebo read it. The library
reads it too, so a new arm doesn't have to be [described by hand](build-a-robot.md).

This tutorial loads a small robot to show what comes out of the file. Then it loads a Franka arm,
which is already in the library, and gives it a controller.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## A small robot

This is the URDF of a two-joint arm with a camera at its end. The origins are in meters, and each
one is written in the frame of the parent link:

```{code-cell} python
source = """<robot name="lamp">
  <link name="base"/>
  <link name="upper">
    <inertial>
      <origin xyz="0 0 0.15"/> <mass value="0.8"/>
      <inertia ixx="0.006" iyy="0.006" izz="0.0004"
               ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="lower">
    <inertial>
      <origin xyz="0 0 0.12"/> <mass value="0.5"/>
      <inertia ixx="0.003" iyy="0.003" izz="0.0002"
               ixy="0" ixz="0" iyz="0"/>
    </inertial>
  </link>
  <link name="camera"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/> <child link="upper"/>
    <origin xyz="0 0 0.10"/> <axis xyz="0 1 0"/>
    <limit lower="-1.8" upper="1.8" velocity="3" effort="12"/>
    <dynamics damping="0.05"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/> <child link="lower"/>
    <origin xyz="0 0 0.30"/> <axis xyz="0 1 0"/>
    <limit lower="0" upper="2.6" velocity="4" effort="6"/>
  </joint>
  <joint name="mount" type="fixed">
    <parent link="lower"/> <child link="camera"/>
    <origin xyz="0 0 0.25"/>
  </joint>
</robot>"""
```

`urdf.load` takes the path of a file, or the text itself as here. The result is a `Mechanism`, like
every other robot of the library:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import urdf

lamp = urdf.load(source)
print("joints:", lamp.model.joint_names)
print("sites: ", lamp.model.sites)
print("parts: ", *lamp.components)
```

What comes out of the file is this:

- **The joints** that move are the entries of $q$, from the base outwards. A joint can be called by
  its name, as in `lamp.joint("elbow")`.
- **The links** are the sites. `lamp.point("camera")` is the origin of that link, and
  `lamp.point("lower", offset=[0, 0, 0.1])` is a point 10 cm along its $z$ axis.
- **The masses and inertias** become components of the robot, together with the damping of the
  joints and the weight. So the robot can be [simulated](first-controller.md) and its gravity
  compensated, without adding anything.
- **The limits** become Params: `limits.lower` and `limits.upper` for the positions,
  `limits.velocity` and `limits.torque`.

```{code-cell} python
for name in ("lower", "upper", "velocity", "torque"):
    print(f"{name:9}", lamp.params[f"limits.{name}"].value)
```

The limits are only numbers, and neither the simulation nor the controller applies them by itself.
[Keep the robot within limits](safety.md) shows how to do it.

Every number of the file is now a [Param](parameters.md). Here the second link becomes heavier, for
example because of a cable:

```{code-cell} python
lamp.params["mass_lower.mass"].value = 0.6  # [kg]
```

## The Franka arm

The Franka Research 3 (FR3) is already in the library, with the masses, the inertias and the limits
of the URDF published by Franka Robotics. `franka.arm()` loads it, and `franka.HOME` is its usual
starting pose:

```{code-cell} python
from virtualmodelcontrol.robots import franka

arm = franka.arm()
kin = vmc.Kinematics(arm)
fig, ax = plt.subplots(figsize=(5.0, 5.0))
viz.draw_robot(ax, arm, franka.HOME)
viz.draw_point(ax, kin.position(franka.HOME, "flange"))
viz.label_axes(ax)
```

`flange` is the end of the arm. With `franka.arm(hand=True)` there is also the Franka Hand, and the
site `tcp` is the point between its fingertips. `opening` is the distance between the fingers, which
are held still.

A controller is written as for any other robot. This one pulls the flange to a goal with a spring,
and another spring keeps it pointing down, as it does at the start:

```{code-cell} python
from scipy.spatial.transform import Rotation

flange, joints = arm.point("flange"), arm.joint(slice(None))
goal = [0.50, 0.0, 0.25]  # [m]
start = Rotation.from_matrix(kin.rotation(franka.HOME, "flange"))
tilt = vmc.OrientationError(arm.model, "flange", goal=start.as_rotvec())

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.TanhSpring(flange - goal, 600.0, 40.0))
ctrl.add("point_down", vmc.LinearSpring(tilt, 20.0))  # [N·m/rad]
ctrl.add("damp", vmc.LinearDamper(joints, [8, 8, 8, 8, 1, 0.5, 0.02]))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))
plant = vmc.sim.ModelPlant(arm, q0=franka.HOME)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(0.001), T=3.0)
```

```{code-cell} python
:tags: [remove-output]
viz.animate(arm, log, "urdf.mp4", springs=[("flange", goal)],
            trace="flange")
```

```{video} urdf.mp4
:caption: The Franka arm pulled to a goal (red cross) by one spring, while another keeps the flange pointing down.
```

```{code-cell} python
:tags: [remove-cell]
last = log.arrays()["q"][-1]
off = np.linalg.norm(kin.position(last, "flange") - goal)
turned = (start.inv() * Rotation.from_matrix(kin.rotation(last, "flange"))).magnitude()
assert off < 0.01 and turned < np.radians(2), (off, turned)
wrist = vmc.compile_dynamics(arm).mass(franka.HOME, vmc.compile_dynamics(arm).live_values())
inertia = np.diag(np.array(wrist))
assert inertia[6] < 1e-3 < inertia[0]
glue("shoulder", float(inertia[0]), display=False)
glue("wrist", float(1e5 * inertia[6]), display=False)
```

The damping of the last joints is much smaller than that of the first ones, and this is necessary.
The first joint turns the whole arm, {glue:text}`shoulder:.1f` kg·m² in this pose. The last one
turns only the flange, about {glue:text}`wrist:.0f`·10⁻⁵ kg·m², because a URDF doesn't contain the
inertia of the motors. A strong damper on such a light joint makes the loop [unstable](tuning.md).

## Joints that don't move, or move together

A robot often has joints that the controller should not see, for example the fingers of a gripper.
`lock` holds them at a given position. The masses beyond them stay, in the right place:

```{code-cell} python
fixed = urdf.load(source, lock={"elbow": 1.2})  # [rad]
fixed.model.joint_names
```

Some joints follow another one, for example the second finger of a gripper. In the file they have
the tag `<mimic>`. They have no entry in $q$ of their own, and move with the joint that they follow.

A robot can also have several branches, like the fingers of a hand or the two arms of a humanoid.
The whole tree is loaded.

## Options

- **Your own points.** `sites` gives names to other points. A site is a link, or a link with a
  position in its frame: `urdf.load(source, sites={"lens": ("camera", [0, 0, 0.04])})`.
- **Gravity.** The $z$ axis of the base points up, unless `gravity` says otherwise, for example
  `gravity=(0, 0, 9.81)` for an arm that hangs from the ceiling. Some arms compensate their own
  weight, like the real Franka. For these use `gravity=None`, and leave out `GravityCompensation`.
- **Files.** In a [configuration file](configurations.md) the robot is
  `{template: urdf, path: robot.urdf}`, or `{template: franka.arm, hand: true}`.

## What is not read

- **Xacro.** A `.urdf.xacro` file is a program that writes a URDF. Run it first, in a terminal with
  ROS: `xacro robot.urdf.xacro > robot.urdf`.
- **Meshes.** They are not needed to move the robot. The figures show the skeleton.
- **Dry friction.** The library has no model of it. The value of the file is in the Param
  `friction`, so that [friction compensation](friction.md) can use it.
- **Planar joints.** Replace them with two prismatic joints and a revolute one.

Not all the files that can be found are correct. A quick check is to read the masses and the limits,
and to draw the robot in a known pose. [`check_model`](build-a-robot.md#the-tests-a-new-robot-needs)
looks for errors in the model:

```{code-cell} python
from virtualmodelcontrol.testing import check_model

worst = check_model(urdf.load(source, gravity=(0, 0, -9.81)),
                    at=["camera"])
{name: f"{error:.0e}" for name, error in worst.items()}
```

## Where to go next

- [Keep the robot within limits](safety.md) uses the limits of the file.
- [Simulate in MuJoCo](mujoco.md) gives the same URDF to another simulator, with objects to touch.
- [The Franka and an obstacle](../examples/franka.md) is a complete task with this arm, and [Run on
  the real Franka](franka-real.md) explains what is different on the hardware.
