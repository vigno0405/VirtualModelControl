---
file_format: mystnb
kernelspec:
  name: python3
keywords: control barrier function, CBF, safety filter, joint limits, speed limit, collision, table
---

# Keep the robot within limits

A spring pulls the robot to its goal along whatever path it finds. If the goal is under a table, the
robot hits the table. A repulsive spring on the table helps, but it is a compromise. If it is soft
the robot goes through it, and if it is stiff it pushes the robot away long before.

A *safety filter* solves this in another way. It looks at the torques of the controller just before
they are sent. If they are fine, it doesn't touch them. If they would bring the robot past a limit,
it changes them as little as possible, so that the limit holds. Each limit is written as a *control
barrier function*, or simply a barrier. This tutorial puts a few of them on a Franka arm.
[Control barrier functions](../concepts/barriers.md) explains the equations.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## A goal under the table

The arm is the [Franka FR3](../examples/franka.md). The controller is an ordinary one: a spring that
pulls the flange with at most 40 N, a damper on each joint, and the compensation of gravity. But the
goal is 10 cm below the base, and the table is at the height of the base:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety, viz
from virtualmodelcontrol.robots import franka

arm = franka.arm()
flange, joints = arm.point("flange"), arm.joint(slice(None))
goal = [0.45, 0.0, -0.10]  # [m]

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.TanhSpring(flange - goal, 400.0, 40.0))
ctrl.add("damp", vmc.LinearDamper(joints, [8, 8, 8, 8, 1, 0.5, 0.02]))
ctrl.add("gravity", vmc.GravityCompensation(arm))
law = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))
```

## Add a barrier

`Barrier` takes a coordinate and its bounds. Any [coordinate](coordinates.md) of the library works.
Here it is the height of the flange, which has to stay above 10 cm. `SafetyFilter` takes the robot
and a dictionary of barriers, and becomes the last output stage of the controller:

```{code-cell} python
height = safety.Barrier(flange[2], minimum=0.10)  # [m]
keep = safety.SafetyFilter(arm, {"height": height})
controller = vmc.VMCController(law, output=[keep])
```

Nothing else changes. Here is the same motion without the filter and with it:

```{code-cell} python
clock, kin = vmc.sim.SimClock(dt=0.001), vmc.Kinematics(arm)


def simulate(controller, T=2.5):
    plant = vmc.sim.ModelPlant(arm, q0=franka.HOME)
    return vmc.sim.run(plant, controller, clock, T)


def heights(log):  # [m]
    return [kin.position(q, "flange")[2] for q in log.arrays()["q"]]


free, kept = simulate(vmc.VMCController(law)), simulate(controller)
fig, ax = plt.subplots()
for log, label in ((free, "controller alone"), (kept, "with the filter")):
    ax.plot(log.arrays()["t"], heights(log), label=label)
ax.axhline(0.10, color="k", ls="--", lw=2)
ax.set_xlabel("time [s]")
ax.set_ylabel("height of the flange [m]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
low, lowest = min(heights(free)), min(heights(kept))
torque = [log.arrays()["motor_torque"] for log in (free, kept)]
same = int(np.argmax(np.abs(torque[0] - torque[1]).max(axis=1) > 1e-9))
assert low < -0.08 and 0.0999 < lowest < 0.101 and same > 100
assert np.array_equal(torque[0][:same], torque[1][:same])
glue("below", float(-100 * low), display=False)
glue("same", float(free.arrays()["t"].ravel()[same]), display=False)
```

Alone, the controller brings the flange {glue:text}`below:.0f` cm below the table. With the filter
the flange slows down, stops at 10 cm and stays there. The first {glue:text}`same:.2f` s are
identical in the two runs, because the filter had no reason to act.

At the end the spring still pulls down. The filter tells what it is doing in `status`, which is
updated at every step:

```{code-cell} python
keep.status
```

```{code-cell} python
:tags: [remove-cell]
status, end = keep.status, kin.position(kept.arrays()["q"][-1], "flange")
pull = 40.0 * np.tanh(400.0 * np.linalg.norm(end - goal) / 40.0)
down = pull * (end[2] - goal[2]) / np.linalg.norm(end - goal)
assert abs(status.force["height"] - down) < 0.05 * down, (status, down)
glue("push", status.force["height"], display=False)
```

The barrier pushes up with {glue:text}`push:.0f` N, which is the vertical part of the pull of the
spring. This is what a real table would do. But there is no table, and the push starts before the
flange arrives. Of the other fields, `slack` says by how much a barrier was missed (here nothing
except rounding), `power` is the power that the filter adds to the robot, and `limited` is true when
a motor is at its limit.

```{code-cell} python
:tags: [remove-output]
def table(ax, row):
    ax.axhline(0.10, color="k", ls="--", lw=2)


viz.animate(arm, kept, "safety.mp4", springs=[("flange", goal)],
            trace="flange", draw=table)
```

```{video} safety.mp4
:caption: The spring pulls the flange to a goal under the table. The filter stops it at 10 cm (dashed), and there it slides towards the point above the goal.
```

## When it starts to brake

How far from the limit should the robot slow down? This is the `decay` of the barrier, in 1/s. At a
distance $h$ from the limit, the filter lets the robot approach with a speed of at most
$\text{decay} \cdot h$. So the robot comes to the limit like $e^{-\text{decay}\cdot t}$. The default
is 10:

```{code-cell} python
fig, ax = plt.subplots()
slowed = {}
for decay in (2.0, 5.0, 30.0):
    barrier = safety.Barrier(flange[2], minimum=0.10, decay=decay)
    stage = safety.SafetyFilter(arm, {"height": barrier})
    slowed[decay] = simulate(vmc.VMCController(law, output=[stage]))
    t = slowed[decay].arrays()["t"]
    ax.plot(t, heights(slowed[decay]), label=f"decay {decay:.0f}/s")
ax.axhline(0.10, color="k", ls="--", lw=2)
ax.set_xlabel("time [s]")
ax.set_ylabel("height of the flange [m]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
at = {d: np.interp(1.0, r.arrays()["t"].ravel(), heights(r)) for d, r in slowed.items()}
assert at[2.0] > at[5.0] > at[30.0] and min(min(heights(r)) for r in slowed.values()) > 0.0999
```

A small value brakes early and gently. A large one lets the controller work almost until the end,
and then brakes hard, which needs a more accurate model and stronger motors. The limit holds in all
three cases.

## Joints, speeds and torques

A robot from a [URDF](urdf.md) knows its limits, so its barriers need no numbers. `joint_limits`
keeps the joints within their range, with an optional margin, and `speed_limits` keeps their speeds
within a fraction of the largest one. The torques need no barrier: the filter takes the limits of
the motors from the robot, and never exceeds them.

```{code-cell} python
keep = safety.SafetyFilter(arm, {
    "height": height,
    "joints": safety.joint_limits(arm, margin=0.05),  # [rad]
    "speeds": safety.speed_limits(arm, fraction=0.2),
})
slow = simulate(vmc.VMCController(law, output=[keep]))
fig, ax = plt.subplots()
for log, label in ((free, "controller alone"), (slow, "with the filter")):
    speed = np.abs(log.arrays()["v"][:, 1])
    ax.plot(log.arrays()["t"], speed, label=label)
ax.axhline(0.2 * arm.params["limits.velocity"].value[1], color="k",
           ls="--", lw=2)
ax.set_xlabel("time [s]")
ax.set_ylabel("speed of joint 2 [rad/s]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
bound = 0.2 * arm.params["limits.velocity"].value
over = np.abs(slow.arrays()["v"]) - bound
assert over.max() < 0.01 * bound.min() and np.abs(free.arrays()["v"][:, 1]).max() > 1.5 * bound[1]
assert min(heights(slow)) > 0.0999
glue("fastest", float(np.abs(free.arrays()["v"][:, 1]).max()), display=False)
```

Without the filter the second joint reaches {glue:text}`fastest:.1f` rad/s. With it, the joint stays
at the limit until the goal is near. The controller is still the same spring. It doesn't have to be
made softer to go slower.

There is also `SpeedBarrier`, which bounds the speed of any coordinate, for example that of the
flange along $x$ with `safety.SpeedBarrier(flange[0], -0.25, 0.25)`.

## The whole arm, and obstacles

Until now only the flange was protected, and the elbow could still hit something. `clearance`
covers the arm with spheres and gives the distance of each of them from a surface.
`franka.link_points()` returns the spheres of the FR3. For another robot,
`urdf.link_points(path)` takes them from the collision shapes of its URDF:

```{code-cell} python
ball = [0.45, 0.0, 0.35]  # [m]
spheres = franka.link_points()
gaps = safety.clearance(
    arm, spheres, lambda p: vmc.SphereDistance(p, ball, 0.10, "stage"))
keep = safety.SafetyFilter(arm, {"ball": safety.Barrier(gaps, 0.02)})
nearest = keep.margins(franka.HOME, np.zeros(7))["ball"].min()
print(f"{len(spheres)} spheres, the nearest at {1000 * nearest:.0f} mm")
```

`margins` gives the distance from the limits in any state, which is also useful to check a planned
motion. Any surface of [Contact](contact.md) can be used: a sphere, a plane, a capsule.

If the obstacle moves, its position can be updated at every step. The center was declared as a
`stage` Param, so it is live, and `set` changes it:

```{code-cell} python
keep.set({"safety.ball.center": [0.60, 0.20, 0.30]})  # [m]
```

The filter then sees an obstacle that jumps from one position to the next, and doesn't know its
speed. This is enough for a slow obstacle and a margin of a few centimeters. If the motion is known
in advance, a [`Custom` coordinate](extend.md#a-new-coordinate) of the point and of `vmc.Time()`
gives the distance as a function of time, and the filter takes the speed of the obstacle into
account.

[The Franka and an obstacle](../examples/franka.md) shows a complete case, in MuJoCo.

## What it can't do

A filter is only as good as what it knows. Before using it on a robot, keep in mind that:

- **It needs a correct model.** The filter predicts the acceleration with the masses of the robot.
  If the hand holds a tool that is not in the model, or somebody pushes the arm, the robot gets a
  little closer to the limit than planned. Keep a margin.
- **It needs a fast loop.** The filter computes the acceleration at the beginning of a step, and
  then the torques stay constant until the next one. The period has to be short compared to
  1/`decay`. At 1 kHz the error in the runs above can't be seen in the figures.
- **Limits can contradict each other.** If the motors are too weak to stop the arm in time, no
  torque respects every barrier. The torque limits always hold. The barriers are missed by as little
  as possible, and `status.slack` says by how much. A smaller `decay` starts to brake earlier, and
  avoids most of these cases.
- **It can add energy.** A controller made of springs and dampers is
  [passive](../concepts/passivity.md). The filter changes its torques, so with a filter this is no
  longer guaranteed. `status.power` shows what the filter adds.
- **It is not a certified safety function.** The limits and the reflexes of the robot itself, and
  the emergency stop, stay in place.

## Robots with light joints

The FR3 is heavy, and its state changes little in one millisecond. A soft arm or a finger is the
opposite. Its mass is small compared to its stiffness and its damping, so its acceleration changes
completely within one period. For these robots, tell the filter how long each command is held, with
`step`. It then uses the mean acceleration over the period:

```{code-cell} python
from virtualmodelcontrol.robots import helyx

soft = helyx.add_dynamics(helyx.arm("145-145-145"))
tip = soft.point(s=1.0)
ctrl = vmc.Mechanism("ctrl")
target = [0.15, 0.0, 0.40]  # [m]
ctrl.add("reach", vmc.TanhSpring(tip - target, 100.0, 1.0))
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))
ctrl.add("gravity", vmc.GravityCompensation(soft))
wall = {"wall": safety.Barrier(tip[0], maximum=0.05)}  # [m]
period = 1 / 330  # [s]
keep = safety.SafetyFilter(soft, wall, step=period)
law = vmc.compile(vmc.VirtualMechanismSystem(soft, ctrl))
log = vmc.sim.run(vmc.sim.ModelPlant(soft), vmc.VMCController(law, [keep]),
                  vmc.sim.SimClock(period), T=2.0)
at = vmc.Kinematics(soft).position(log.arrays()["q"][-1], 1.0)
print(f"the tip stops at x = {1000 * at[0]:.2f} mm")
```

```{code-cell} python
:tags: [remove-cell]
reached = [vmc.Kinematics(soft).position(q, 1.0)[0] for q in log.arrays()["q"][::5]]
assert abs(at[0] - 0.05) < 1e-4 and max(reached) < 0.0501
```

## Where to go next

- [Control barrier functions](../concepts/barriers.md) explains the equations, and why the push of a
  barrier is that of an ideal contact.
- [The Franka and an obstacle](../examples/franka.md) uses the filter in a complete task.
- [Extend the library](extend.md#a-new-barrier) shows how to write another kind of barrier.
