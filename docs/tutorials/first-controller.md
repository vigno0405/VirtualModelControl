---
file_format: mystnb
kernelspec:
  name: python3
keywords: beginner, start, example, reach, goal, simulate
---

# A first controller

This tutorial builds a controller for a soft arm. It looks at the torques, runs the controller on a
simulated arm, and ends with a plot and a video. It needs the library
[installed](../installation.md), and a place to type the code. A Jupyter notebook is the most
comfortable one, and [Run the examples](../installation.md#run-the-examples) explains the
alternatives.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The robot

The robot is the soft arm of the [soft-arm example](../examples/soft-arm.md). It has three segments,
and three tendons bend each of them, so there are nine motors. `helyx.arm` contains its kinematics,
its motors and its masses. This is enough for a controller. The simulation also needs the stiffness
of the arm itself, its damping and gravity, and `helyx.add_dynamics` adds them.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
list(arm.components)
```

These are the components of the robot. `m1` to `m3` are the masses of the three segments, each
concentrated in the middle of its segment. The other three are the stiffness of the arm, its damping
and gravity.

:::{note}
The string `"145-145-145"` contains the lengths of the three segments in millimeters. This arm is
mounted on its side, with gravity along $-y$. Two more are ready: `"145-290-290"` hangs from its
base, and `"290-145-145"` points up. For an arm with other lengths, give them in meters, as in
`helyx.arm(lengths=[0.10, 0.20, 0.20])`.
:::

## A controller

Now the virtual elements can be attached. A spring pulls the tip to the goal, a damper slows the tip
down, and gravity compensation cancels the weight of the segments.

```{code-cell} python
goal = np.array([0.08, 0.0, 0.40])  # [m]

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(arm.point(s=1.0) - goal, 300.0))  # [N/m]
ctrl.add("damp", vmc.LinearDamper(arm.point(s=1.0), 5.0))  # [N·s/m]
ctrl.add("gravity", vmc.GravityCompensation(arm))

system = vmc.VirtualMechanismSystem(arm, ctrl)  # robot and controller
controller = vmc.VMCController(vmc.compile(system))
```

`arm.point(s=1.0)` is a point along the arm, where `s` goes from 0 at the base to 1 at the tip.
Subtracting the goal from it gives the vector from the goal to the tip, and this is what the spring
tries to bring to zero.

In the last two lines, `VirtualMechanismSystem` puts the robot and the controller together, and
`compile` turns them into one fast function. `VMCController` is the object that calls it.

## One control step

The controller can now be called. At every step the controller receives the time and the measured
angles and speeds of the motors, and returns the torques. Here the arm is assumed to be straight and
at rest:

```{code-cell} python
meas = vmc.Signals(0.0, motor_position=np.zeros(9),
                   motor_velocity=np.zeros(9))
controller.step(0.0, meas)["motor_torque"].round(3)  # [N·m]
```

The result is nine torques, one for each motor. A positive torque pulls its tendon and a negative
one lets it out, so it is normal that some of them are negative. The tendons on one side pull while
those on the other side give way.

On the real arm this same call is made at every control cycle, with the measured angles. The time
appears twice because `Signals` records when the measurement was taken, while `step` wants the time
of the step. In a simple loop they are the same.

## The loop

A controller never talks to a robot directly. Between them there is a loop, which repeats the same
actions at every control step. It reads the measurements from the *plant*, asks the controller for
the torques, sends them to the plant, and waits for the next step. The plant can be a simulator or
the real robot, and nothing else changes between the two.

```{code-cell} python
:tags: [remove-input]
from schematics import control_loop
control_loop.figure();
```

The figure shows two more blocks. The guard sends zero torque if a measurement is missing or is not
a valid number. The output stages are optional corrections that only real hardware needs, such as
friction compensation or a torque limit.

## Run

`ModelPlant` is the simulated arm, and `run` is the loop. It runs at 330 Hz for two seconds. It
returns a log with everything that happened.

```{code-cell} python
plant = vmc.sim.ModelPlant(arm)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=1 / 330), T=2.0)
rows = log.arrays()
sorted(rows)
```

Each of these names is an array with one row per step. `t` is the time, and `motor_position` and
`motor_velocity` are the measurements. `q` and `v` are the configuration of the arm and its
velocity. `motor_torque` is what was sent to the motors, and `law_torque` what the controller asked
for before the output stages, which here is the same. [Run logs](run-logs.md) explains what else can
be recorded, and how to save a run and replay it.

## Plot

Did the tip reach the goal? The code below computes its position at every step and plots its
distance from the goal, together with the torques.

```{code-cell} python
kin = vmc.Kinematics(arm)
tip = np.array([kin.position(q, 1.0) for q in rows["q"]])

fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
top.plot(rows["t"], 100 * np.linalg.norm(tip - goal, axis=1))
top.set_ylabel("tip to goal [cm]")
bottom.plot(rows["t"], rows["motor_torque"])
bottom.set_xlabel("time [s]")
bottom.set_ylabel(r"torques [N$\cdot$m]");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

distance = 100 * np.linalg.norm(tip - goal, axis=1)  # [cm]
travel = distance[0] - distance
t = rows["t"].ravel()
outside = np.abs(travel - travel[-1]) > 0.01 * travel[-1]  # more than 1 % off the end
assert distance.min() > distance[-1] - 1e-6  # it never goes past its final place
norms = np.abs(rows["motor_torque"]).max(axis=1)
assert norms[:50].max() > 10 * norms[-1]  # the torques peak at first, then settle
glue("start", float(distance[0]), display=False)
glue("end", float(distance[-1]), display=False)
glue("fast", 1000 * float(t[np.argmax(travel >= 0.9 * travel[-1])]), display=False)
glue("slow", float(t[np.nonzero(outside)[0][-1] + 1]), display=False)
```

The tip starts {glue:text}`start:.1f` cm from the goal. It covers nine tenths of the way in the
first {glue:text}`fast:.0f` ms, and settles in about {glue:text}`slow:.1f` s without overshooting.
The torques have a peak when the spring starts to pull, and then they decrease to the small values
that hold the arm in place.

The tip stops {glue:text}`end:.1f` cm before the goal. This is not an error. The controller cancels
the weight of the arm but not its own stiffness, which pulls it back towards its straight shape. The
arm stops where the two springs, the virtual one and the physical one, balance each other. With a
stiffer virtual spring, the tip stops closer.

## Animate

A video often tells more than a plot. `viz.animate` draws the run and saves it. `springs` also draws
the virtual spring, and `trace` the path of the tip. Since this arm lies on its side, the view is
from above.

```{code-cell} python
:tags: [remove-output]
from virtualmodelcontrol import viz

viz.animate(arm, log, "first-controller.mp4", springs=[(1.0, goal)],
            trace=1.0)
```

```{video} first-controller.mp4
:caption: The soft arm pulled towards the goal (red cross) by a virtual spring.
```

For a GIF or an animated WebP, end the name of the file with `.gif` or `.webp`.

## Where to go next

This is the whole procedure, and every other controller in this documentation follows the same
steps. To go on:

- [Coordinates](coordinates.md) and [Components](components.md) show what else can be attached, and
  where.
- [Parameters](parameters.md) explains which numbers can change while the arm runs.
- [Run logs](run-logs.md) shows how to save a run and replay it.
