---
file_format: mystnb
kernelspec:
  name: python3
keywords: ADAPT, fingers, object
---

# Hand: grasp, and the hand on a UR5

In this example the ADAPT hand holds a ball with three fingertips, using one virtual spring for
each. Then the hand is mounted on a UR5 arm, and the controller computes the torques that hold its
weight in any pose of the arm.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The robot

The ADAPT hand has a thumb and four fingers, moved by tendons with 13 motors. Four motors are for
the thumb, and one spreads the fingers. Each finger then has two more, one for its first joint (MCP)
and one for its last two joints (PIP and DIP), which move together. $q$ contains the angles of the
motors in radians, in this order:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import adapt

adapt.HAND_MOTORS
```

```{code-cell} python
:tags: [remove-input]
from schematics import hand as schematic
schematic.figure();
```

Here is the hand from the front at $q = 0$, with $z$ pointing up. Next to each joint is the index of
its motor. The motor that spreads the fingers turns the index, the ring and the pinky (dashed),
while the middle finger stays where it is.

Every number of the model is a `Param`, for example:

```{code-cell} python
:tags: [remove-input]
from myst_nb import glue
from schematics import params
glue("friction", adapt.HAND_COMPENSATION[0], display=False)
glue("fade", adapt.HAND_COMPENSATION[1], display=False)
glue("limit", adapt.HAND_TORQUE_LIMIT, display=False)
params.table(adapt.hand(), {
    "coupling": "joint angles per motor angle",
    "index.j2.axis": "axis of the index MCP joint at $q = 0$ (`j1` is the spread)",
    "m_index_proximal.mass": "mass of the index's first phalanx",
    "gravity": "gravity in the hand's base frame, hand upright",
})
```

For a slightly different hand, give only the values that change, and `adapt.hand` keeps the others.
This gives the thumb a different tip, whose position is written in the frame of its last joint:

```{code-cell} python
custom = adapt.hand(tip_offsets={"thumb": (-0.030, 0.0, 0.0)})  # [m]
for robot in (adapt.hand(), custom):
    print(vmc.Kinematics(robot).position(np.zeros(13), "thumb/tip"))
```

The real hand also needs `adapt.hand_output_stage()`, which is left out in the simulation. It
compensates friction with {glue:text}`friction:.1f` N·m, less and less above about
{glue:text}`fade:.2f` rad/s, and limits the torques to ±{glue:text}`limit:.1f` N·m. Also remember
that the tendons of the real hand can only pull, while in the model every motor turns in both
directions.

Part of the torque of the motors is lost. The efficiencies are in `adapt.HAND_MOTOR_EFFICIENCY`. The
MCP and PIP motors of the fingers, and the MCP and IP motors of the thumb, have the two values
measured on a finger. The others have 1. The simulation doesn't include them, for the reason
explained in the [finger example](finger.md). To include them, write
`adapt.hand(efficiency=adapt.HAND_MOTOR_EFFICIENCY)`.

## Grasp a ball

A ball is in front of the palm. It belongs to the robot and not to the controller, so the simulator
feels it, but the controller doesn't know that it is there (see [Contact](../tutorials/contact.md)).
The controller only has springs that pull three fingertips towards the center of the ball. The
fingertips can't get there, because the surface stops them, and so they press.

The damping of the motors and the stiffness of the ball are only examples.

```{code-cell} python
center, radius = np.array([-0.02, 0.08, 0.035]), 0.03  # [m]
k_ball = 5000.0  # [N/m], stiffness of the ball's surface
digits = ("thumb", "index", "middle")

hand = adapt.add_dynamics(adapt.hand(), damping=0.01)  # [N·m·s/rad]
ctrl = vmc.Mechanism("ctrl")
for d in digits:
    tip = hand.point(f"{d}/tip")
    ball = vmc.SphereDistance(tip, center=center, radius=radius)
    hand.add(f"ball_{d}", vmc.ContactSpring(ball, k_ball))
    ctrl.add(f"grasp_{d}", vmc.LinearSpring(tip - center, 40.0))  # [N/m]
    ctrl.add(f"damp_{d}", vmc.LinearDamper(tip, 0.2))  # [N·s/m]
ctrl.add("limits", adapt.hand_joint_limit_spring(hand))
ctrl.add("gravity", vmc.GravityCompensation(hand))
system = vmc.VirtualMechanismSystem(hand, ctrl)
controller = vmc.VMCController(vmc.compile(system))
plant = vmc.sim.ModelPlant(hand)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=1 / 330), T=2.5)
```

```{code-cell} python
kin = vmc.Kinematics(hand)
rows = log.arrays()
fig, ax = plt.subplots()
for d in digits:
    tips = np.array([kin.position(q, f"{d}/tip") for q in rows["q"]])
    gap = np.linalg.norm(tips - center, axis=1) - radius  # [m]
    ax.plot(rows["t"], k_ball * np.maximum(-gap, 0.0), label=d)
ax.set_xlabel("time [s]")
ax.set_ylabel("contact force [N]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
t, force = rows["t"].ravel(), [line.get_ydata() for line in ax.get_lines()]  # [s], [N]
first = [t[np.argmax(f > 0)] for f in force]
assert first[0] < min(first[1:]), "the thumb no longer touches first"
glue("fingers", 1000 * float(max(t[np.argmax(f > 0)] for f in force[1:])), display=False)
glue("thumb", 1000 * float(t[np.argmax(force[0] > 0)]), display=False)
glue("force", float(np.mean([f[-1] for f in force])), display=False)
glue("pull", float(ctrl.params["grasp_index.stiffness"].value) * radius, display=False)
```

The thumb touches the ball first, after {glue:text}`thumb:.0f` ms, and the index and the middle
finger have arrived after {glue:text}`fingers:.0f` ms. Each of them then presses with
{glue:text}`force:.2f` N.

This number can be predicted. At the surface, each spring is stretched by the radius of the ball, so
it pulls with its stiffness times the radius, which is {glue:text}`pull:.1f` N. The real value is
slightly smaller, because the ball gives way a little.

```{code-cell} python
:tags: [remove-output]
def draw(ax, row):
    disc = plt.Circle(center[1:], radius, color=viz.PALETTE[1], alpha=0.3)
    ax.add_patch(disc)

viz.animate(hand, log, "hand-grasp.mp4", plane="yz", draw=draw,
            springs=[(f"{d}/tip", center) for d in digits])
```

```{video} hand-grasp.mp4
:caption: The hand seen from the side: springs (green) pull three fingertips to the center of the ball (red), whose surface stops them.
```

In this example the springs were chosen by hand. For a real object, a [grasp
template](../tutorials/first-grasp.md) can do it. It starts from the shape and the mass of the
object, and computes where the object should be and how hard each finger has to press.

## The hand on a UR5

Now the hand is mounted on the flange of a UR5. The arm has six joints, described by its
Denavit-Hartenberg table. For a different arm, pass another table with
`ur5.arm(d=..., a=..., alpha=...)`.

```{code-cell} python
:tags: [remove-input]
from schematics import ur5 as arm_schematic
arm_schematic.figure()
plt.show()
arm_schematic.dh_table()
```

`ur5.with_hand` puts the arm and the hand together in one robot. $q$ contains first the six joints
of the arm and then the motors of the hand. `mounting_position` (in meters) and `mounting_angle` (in
radians, around the $z$ axis of the flange) say how the hand is mounted.

Why is the arm in the model? Because when the arm turns the hand, the weight of the fingers acts in
another direction, and the compensation has to follow. The arm isn't controlled with torques. It has
its own position controller, and only its joint angles are read. For this reason the model has no
masses for the arm, and there is nothing to simulate here. This computes the torques for one pose:

```{code-cell} python
from virtualmodelcontrol.robots import ur5

robot = ur5.with_hand()  # the hand centered on the flange, not turned
ctrl = vmc.Mechanism("ctrl")
ctrl.add("gravity", vmc.GravityCompensation(robot))
system = vmc.VirtualMechanismSystem(robot, ctrl)
controller = vmc.VMCController(vmc.compile(system))

arm = [np.pi, -1.2, 1.4, -np.pi / 2 - 0.2, -np.pi / 2, -np.pi / 2]  # [rad]
x = np.concatenate([arm, np.zeros(13)])
meas = vmc.Signals(0.0, motor_position=x, motor_velocity=np.zeros(19))
u = controller.step(0.0, meas)["motor_torque"]
u[6:].round(4)  # the hand's 13 motor torques [N·m], sent to the hand
```

The torques are a few mN·m each. This is what it takes to hold the weight of the fingers, and the
controller doesn't do anything else.

This is the pose:

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.4, 5.0))
viz.draw_robot(ax, robot, x)
lines = viz.skeleton(robot, x)  # the arm, then the five digits
for digit in lines[1:]:  # the palm: from the flange to each digit
    ax.plot(*viz.project([lines[0][-1], digit[0]]), color="0.6", lw=3)
viz.label_axes(ax);
```

The flange points down, so the hand is upside down.

Other robots can be mounted on each other in the same way, as shown in [Soft arms and
assemblies](../tutorials/soft-and-assemblies.md).
