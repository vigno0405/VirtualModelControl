---
file_format: mystnb
kernelspec:
  name: python3
keywords: new robot, model, DH, masses, gravity, simulate
---

# Build a robot

A robot that is not among those of the library can be described with a few lines. This tutorial does
it for a simple arm with two links. It writes the geometry, adds the masses and simulates the arm.
Then it turns the code into a function that can build arms of any size, tests that the model is
correct, and shows what is needed to control the real one.

If the robot has a URDF, [load it](urdf.md) instead. For other kinds of robots, continue with
[Joints and bodies](joints.md) and [Soft arms and assemblies](soft-and-assemblies.md).

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## A rigid arm from its DH table

With the Denavit-Hartenberg table of the robot, this is the quickest way. `SerialChain.from_dh`
takes the table in the standard convention, and calls the last frame `tool`. The two links are 0.30
m and 0.25 m long, and both joints turn about $z$, so the arm moves in the $x$-$y$ plane:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.models import SerialChain

dh = SerialChain.from_dh(d=[0.0, 0.0], a=[0.30, 0.25], alpha=[0.0, 0.0])
dh.sites
```

## The same arm by product of exponentials

Without a table, the arm can be described directly. Put all the joints at zero, and for each one
write the direction of its axis and a point that the axis passes through. This is called the product
of exponentials, and the library uses it internally for every chain.

Then the points of interest get a name, and are called sites. Each site needs the last joint that
moves it, counting from 1, and its position when all the joints are at zero. This way both the elbow
and the tip have a name:

```{code-cell} python
chain = SerialChain(
    ["revolute", "revolute"],
    axes=[[0, 0, 1], [0, 0, 1]],  # at q = 0
    points=[[0, 0, 0], [0.30, 0, 0]],  # [m], one point on each axis
    sites={"elbow": (1, [0.30, 0, 0]), "tip": (2, [0.55, 0, 0])},
)
q = np.array([0.4, 0.9])  # [rad]
a = vmc.Kinematics(dh).position(q, "tool")
b = vmc.Kinematics(chain).position(q, "tip")
np.abs(a - b).max()  # [m], the two descriptions agree
```

## Masses, gravity, simulation

So far there is only the geometry. A robot is a `Mechanism` that contains this geometry and its
physical components. Here they are two point masses, gravity, and a little damping in the joints.
Gravity needs to know its direction, which depends on how the arm is mounted, so the first step is a
Param called `gravity`.

The controller is built as in [A first controller](first-controller.md), and then everything is
simulated.

```{code-cell} python
arm = vmc.Mechanism("arm", model=chain)
arm.add_param(vmc.Param("gravity", [0.0, -9.81, 0.0], unit="m/s^2"))
arm.add("m1", vmc.PointMass(arm.point("elbow"), 1.0))  # [kg]
arm.add("m2", vmc.PointMass(arm.point("tip"), 0.8))
arm.add("gravity", vmc.Gravity(arm))
joints = arm.joint([0, 1])
arm.add("damping", vmc.LinearDamper(joints, 0.05))  # [N·m·s/rad]

goal = np.array([0.25, 0.30, 0.0])  # [m]
ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(arm.point("tip") - goal, 200.0))
ctrl.add("damp", vmc.LinearDamper(arm.point("tip"), 30.0))  # [N·s/m]
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))

plant = vmc.sim.ModelPlant(arm, q0=[-1.2, 0.3])
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=1 / 500), T=2.0)
```

```{code-cell} python
:tags: [remove-output]
viz.animate(arm, log, "build-a-robot.mp4", plane="xy",
            springs=[("tip", goal)], trace="tip")
```

```{video} build-a-robot.mp4
:caption: The two-link arm, built on this page, pulled from below to its goal.
```

## A template

For arms of different sizes, the code should not be written again each time. A template is simply a
function that takes the geometry as arguments and returns the robot. Every number also becomes a
`Param`, so it can be changed later or chosen by an optimization.

```{code-cell} python
def two_link(lengths=(0.30, 0.25), masses=(1.0, 0.8),
             gravity=(0.0, -9.81, 0.0), name="arm"):
    """A planar two-link arm; lengths [m], masses [kg], gravity [m/s²]."""
    a, b = lengths
    model = SerialChain(
        ["revolute", "revolute"],
        axes=[[0, 0, 1], [0, 0, 1]],
        points=[[0, 0, 0], [a, 0, 0]],
        sites={"elbow": (1, [a, 0, 0]), "tip": (2, [a + b, 0, 0])},
    )
    robot = vmc.Mechanism(name, model=model)
    robot.add_param(vmc.Param("gravity", gravity, unit="m/s^2"))
    robot.add("m1", vmc.PointMass(robot.point("elbow"), masses[0]))
    robot.add("m2", vmc.PointMass(robot.point("tip"), masses[1]))
    return robot

long = two_link(lengths=(0.4, 0.3))
vmc.Kinematics(long).position([0.0, 0.0], "tip")  # [m]
```

The robots in `virtualmodelcontrol.robots` are written in the same way. They have a separate
function, `add_dynamics`, for what only the simulator needs. The controller needs only the point
masses and the `gravity` Param, to compensate the weight.

:::{note}
The library has no model of the friction in the motors. A [fit of the stiffness and the
damping](fit.md) of the robot includes its effect. On the real robot an output stage can compensate
friction, as explained in [Friction compensation](friction.md).
:::

## The tests a new robot needs

A new model should be tested before it is trusted. A sign that is wrong in the geometry is hard to
see in a plot, and it can be dangerous on the hardware. `check_model` does the most important checks
in one call:

- the derivatives agree with finite differences;
- the rotations are really rotations;
- nothing becomes infinite in the singular poses;
- the model is still the same after saving it with `to_dict` and loading it again;
- without friction and control, the energy stays constant.

```{code-cell} python
from virtualmodelcontrol.testing import check_model

free = two_link()
free.add("gravity", vmc.Gravity(free))  # masses and gravity, no friction
worst = check_model(free)
{name: f"{error:.0e}" for name, error in worst.items()}
```

The output is the worst error of each check. If one of them were too large, `check_model` would stop
with an `AssertionError` that lists what failed, so here everything is fine. It is a good idea to
call it in the tests of the project that uses the model.

The checks are done at the neutral pose, where arms are often singular, and at a few random ones,
for every site. The sites can be chosen with `at=`. For a soft body, `s=` chooses the points along
it, and their positions must not jump. The energy needs a more careful check, because the simulator
itself loses a little energy at every step. The simulation runs twice, the second time with steps
four times smaller, and the loss must become smaller too. If it does, the printed number is 0.

## Take it to the robot

The controller built above can drive a real arm. It doesn't need anything from the simulator. At
every period of the control loop, read the motors and call `step`. This arm has no transmission, so
the motors directly give the angles and the speeds of the joints:

```{code-cell} python
reading = vmc.Signals(0.0, motor_position=np.array([-1.2, 0.3]),  # [rad]
                      motor_velocity=np.zeros(2))  # [rad/s]
controller.reset(0.0, reading)  # start from the first reading
controller.step(0.0, reading)["motor_torque"]  # [N·m], what the loop writes
```

With tendons or gears between the motors and the joints, the measurements and the commands are those
of the motors, and the library does the conversion. [Soft arms and
assemblies](soft-and-assemblies.md#take-the-soft-arm-to-the-robot) shows how. Before trying it on
the hardware, read [Real-time runs](real-time.md). If the computer of the robot can't have CasADi,
the model can be exported as numpy or PyTorch code, as explained in [Use a model outside
CasADi](outside.md).
