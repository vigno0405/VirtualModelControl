---
file_format: mystnb
kernelspec:
  name: python3
keywords: >-
  control barrier function, CBF, safety filter, virtual table, joint limits, speed limit, kinetic
  energy, power, collision
---

# Keep the robot within limits

A spring pulls the robot to its goal along whatever path it finds. If the goal is under a table, the
robot hits the table. A repulsive spring on the table helps, but which strength should it have? If
it is weak the robot goes through it, and if it is strong it pushes the robot away long before.

The strength doesn't have to be a constant. A *safety filter* computes it at every step, just large
enough for the robot to stay above the table, and zero when the table is far. More generally, the
filter changes the numbers of the virtual mechanism that it is allowed to change, as little as
possible, so that a list of limits holds. Each limit is written as a *control barrier function*, or
simply a barrier.

The filter never changes a torque. The robot always feels the springs and the dampers of the virtual
mechanism, with the values that they have at that moment. [Control barrier
functions](../concepts/barriers.md) explains the equations.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## A virtual table

The arm is the [Franka FR3](../examples/franka.md). The controller is an ordinary one: a spring that
pulls the flange with at most 40 N, a damper on each joint, and the compensation of gravity. The
goal is 10 cm below the base, but the flange should stay 10 cm above it.

So the mechanism gets one more element, a repulsor on the height of the flange over this limit. It
starts with a strength of zero, and can go up to 3000 N/m:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety, viz
from virtualmodelcontrol.robots import franka

arm = franka.arm()
flange, joints = arm.point("flange"), arm.joint(slice(None))
goal = [0.45, 0.0, -0.10]  # [m]
height = flange[2] - 0.10  # [m], over the virtual table

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.TanhSpring(flange - goal, 400.0, 40.0))
ctrl.add("damp", vmc.LinearDamper(joints, [8, 8, 8, 8, 1, 0.5, 0.02]))
ctrl.add("gravity", vmc.GravityCompensation(arm))
strength = vmc.Param("strength", 0.0, unit="N/m", bounds=(0.0, 3000.0),
                     scope="stage")
ctrl.add("table", vmc.SurfaceGaussianSpring(height, strength, 0.15))
system = vmc.VirtualMechanismSystem(arm, ctrl)
law = vmc.compile(system, runtime=["ctrl.reach.max_force"])
```

(`runtime` lets the largest force of the spring change too. It is used further down.)

`Barrier` takes a [coordinate](coordinates.md) and its bounds. `SafetyFilter` takes the controller,
a dictionary of barriers, and in `tune` the names of the Params that it may change. It is then used
in the place of the controller:

```{code-cell} python
table = safety.Barrier(height, minimum=0.0)  # [m]
controller = safety.SafetyFilter(
    vmc.VMCController(law), {"table": table},
    tune=["ctrl.table.strength"])
```

Here is the same motion without the filter and with it:

```{code-cell} python
clock, kin = vmc.sim.SimClock(dt=0.001), vmc.Kinematics(arm)


def simulate(controller, T=2.5):
    plant = vmc.sim.ModelPlant(arm, q0=franka.HOME)
    return vmc.sim.run(plant, controller, clock, T,
                       record=["params", "elements", "energy"])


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
rows, alone = kept.arrays(), free.arrays()
low, lowest = min(heights(free)), min(heights(kept))
push = rows["param/ctrl.table.strength"].ravel()
start = int(np.argmax(push > 0.0))
assert low < -0.08 and 0.0999 < lowest < 0.1005 and start > 100
np.testing.assert_allclose(rows["motor_torque"][:start], alone["motor_torque"][:start], atol=1e-9)
parts = sum(rows[f"element/{name}/torque"] for name in law.component_names)
np.testing.assert_allclose(parts, rows["motor_torque"], atol=1e-9)
glue("below", float(-100 * low), display=False)
glue("same", float(rows["t"].ravel()[start]), display=False)
```

Alone, the controller brings the flange {glue:text}`below:.0f` cm below the base. With the filter
the flange slows down, stops at 10 cm and stays there. For the first {glue:text}`same:.2f` s the two
runs are identical, because the filter had no reason to act.

This is the strength that the filter chose, and the force of the repulsor:

```{code-cell} python
t = rows["t"]
fig, (above, below) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 5.6))
above.plot(t, rows["param/ctrl.table.strength"])
above.set_ylabel("strength [N/m]")
below.plot(t, rows["element/ctrl.table/force"])
below.set_xlabel("time [s]")
below.set_ylabel("force [N]");
```

```{code-cell} python
:tags: [remove-cell]
end = kin.position(rows["q"][-1], "flange")
pull = 40.0 * np.tanh(400.0 * np.linalg.norm(end - goal) / 40.0)
down = pull * (end[2] - goal[2]) / np.linalg.norm(end - goal)
force = float(rows["element/ctrl.table/force"][-1].item())
assert abs(force - down) < 0.05 * down, (force, down)
glue("push", force, display=False)
glue("strength", float(push[-1]), display=False)
```

At the end the repulsor pushes up with {glue:text}`push:.0f` N, which is the vertical part of the
pull of the spring. This is what a real table would do. A constant strength of
{glue:text}`strength:.0f` N/m would hold the flange at the same height, but only for this goal and
this spring, and it would also push when nobody goes near the table.

`status` tells what the filter did at the last step:

```{code-cell} python
controller.status
```

`holding` names the barriers that changed something, and `missed` those that could not be kept, with
the amount. `power` is explained [below](#the-energy-and-the-power). `controller.tuned` gives the
values in use.

```{code-cell} python
:tags: [remove-output]
def draw_table(ax, row):
    ax.axhline(0.10, color="k", ls="--", lw=2)


viz.animate(arm, kept, "safety.mp4", springs=[("flange", goal)],
            trace="flange", draw=draw_table)
```

```{video} safety.mp4
:caption: The spring pulls the flange to a goal under the virtual table (dashed). The repulsor stops it there, and the flange slides towards the point above the goal.
```

## When it starts to push

How far from the limit should the robot slow down? This is the `decay` of the barrier, in 1/s. At a
distance $h$ from the limit, the filter lets the robot approach with a speed of at most
$\text{decay} \cdot h$. So the robot comes to the limit like $e^{-\text{decay}\cdot t}$. The default
is 10:

```{code-cell} python
fig, ax = plt.subplots()
slowed = {}
for decay in (5.0, 10.0, 30.0):
    barrier = safety.Barrier(height, minimum=0.0, decay=decay)
    keep = safety.SafetyFilter(vmc.VMCController(law), {"table": barrier},
                               tune=["ctrl.table.strength"])
    slowed[decay] = simulate(keep)
    t = slowed[decay].arrays()["t"]
    ax.plot(t, heights(slowed[decay]), label=f"decay {decay:.0f}/s")
ax.axhline(0.10, color="k", ls="--", lw=2)
ax.set_xlabel("time [s]")
ax.set_ylabel("height of the flange [m]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
at = {d: np.interp(0.8, r.arrays()["t"].ravel(), heights(r)) for d, r in slowed.items()}
assert at[5.0] > at[10.0] > at[30.0] and min(min(heights(r)) for r in slowed.values()) > 0.0999
```

A small value pushes early and gently. A large one lets the spring work almost until the end, and
then brakes hard, which needs a more accurate model and stronger motors. The limit holds in all
three cases.

The repulsor has to be able to do what the filter asks. Its force is largest at the surface and
fades away over about three times its width, here 15 cm. A narrow repulsor can't brake a fast robot
in time, so its width should be similar to the distance over which the robot brakes.

(the-energy-and-the-power)=
## Any quantity: the energy and the power

A barrier can be on more than a coordinate. In the place of the coordinate it takes a function of
the state `s`, written with CasADi operations. Here are two examples. The first one limits the
kinetic energy of the arm to 0.5 J. The second one limits the power that the filter itself puts into
the mechanism to 5 W:

```{code-cell} python
barriers = {
    "table": table,
    "motion": safety.Barrier(lambda s: s.kinetic, maximum=0.5),  # [J]
    "power": safety.Barrier(lambda s: s.power, maximum=5.0),  # [W]
}
```

The repulsor alone can't slow down the arm far from the table. For this, the filter also gets the
largest force of the spring. The two Params have different units, so `tune` becomes a dictionary
with the typical size of a change of each:

```{code-cell} python
tune = {"ctrl.table.strength": 100.0,  # [N/m]
        "ctrl.reach.max_force": 10.0}  # [N]
calm = simulate(safety.SafetyFilter(vmc.VMCController(law), barriers, tune))
dynamics = vmc.compile_dynamics(arm)


def kinetic(log):  # [J]
    rows, p = log.arrays(), dynamics.live_values()
    return [float(dynamics.energy(q, v, p, 0.0)[0])
            for q, v in zip(rows["q"], rows["v"])]


fig, ax = plt.subplots()
for log, label in ((kept, "table only"), (calm, "with the energy")):
    ax.plot(log.arrays()["t"], kinetic(log), label=label)
ax.axhline(0.5, color="k", ls="--", lw=2)
ax.set_xlabel("time [s]")
ax.set_ylabel("kinetic energy [J]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
rows = calm.arrays()
assert max(kinetic(calm)) < 0.501 and max(kinetic(kept)) > 3.0 and min(heights(calm)) > 0.0999
force = rows["param/ctrl.reach.max_force"].ravel()
assert force.min() < 12 and 15 < force[-1] < 25
glue("rest", float(force[-1]), display=False)
glue("fast", float(max(kinetic(kept))), display=False)
glue("least", float(force.min()), display=False)
```

Without this barrier the arm reaches {glue:text}`fast:.1f` J. With it, the spring pulls more gently
while the arm is moving, with as little as {glue:text}`least:.0f` N. At the table the filter uses
both Params: the repulsor pushes up, and the spring pulls with {glue:text}`rest:.0f` N instead of 40.

The power needs a word. When the filter changes the strength of the repulsor, the energy stored in
the repulsor changes at once, by $\Delta E$. This energy comes from the controller, and not from the
robot. `s.power` is $\Delta E$ divided by the duration of a step, and `status.power` reports it. A
[passive](../concepts/passivity.md) controller stays passive as long as nothing is added, so a limit
on this power, or on the energy, says how far from passive the filter can go. These are ordinary
barriers, and nothing else in the library depends on them.

The state `s` offers these quantities:

| | |
|---|---|
| `s.q`, `s.v`, `s.t` | The configuration, the velocity, and the time [s] |
| `s(coord)`, `s.rate(coord)` | The value and the rate of any coordinate |
| `s.kinetic` | The kinetic energy of the robot [J] |
| `s.torque` | The motor torques of the virtual mechanism [N·m] |
| `s.stored` | The energy of the virtual mechanism [J] |
| `s.power` | The power that the filter adds to it [W] |

The filter finds by itself whether a quantity depends on the position, on the velocity or directly
on what it can change, and treats each case accordingly.

## Joints, speeds and torques

A robot from a [URDF](urdf.md) knows its limits, so its barriers need no numbers. `joint_limits`
keeps the joints within their range, with an optional margin, `speed_limits` keeps their speeds
within a fraction of the largest one, and `torque_limits` does the same with the torques:

```{code-cell} python
barriers = {
    "table": table,
    "speeds": safety.speed_limits(arm, fraction=0.2),
    "torques": safety.torque_limits(arm),
}
slow = simulate(safety.SafetyFilter(vmc.VMCController(law), barriers, tune))
fig, ax = plt.subplots()
for log, label in ((kept, "table only"), (slow, "with the speeds")):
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
assert over.max() < 0.01 * bound.min() and np.abs(kept.arrays()["v"][:, 1]).max() > 1.5 * bound[1]
assert min(heights(slow)) > 0.0999
glue("fastest", float(np.abs(kept.arrays()["v"][:, 1]).max()), display=False)
```

Without the limit the second joint reaches {glue:text}`fastest:.1f` rad/s. With it, the joint stays
at the limit until the goal is near.

The rule is always the same: **a barrier needs an element that can act on it**. A limit on a speed
needs something that can pull less, and a limit on a joint needs a repulsor on that joint.
[Run on the real Franka](franka-real.md) has one on both ends of every joint. When no element can
help, the filter does what it can, and `status.missed` says what is missing.

There is also `SpeedBarrier`, which bounds the speed of any coordinate, for example that of the
flange along $x$ with `safety.SpeedBarrier(flange[0], -0.25, 0.25)`.

## The whole arm, and obstacles

Until now only the flange was protected, and the elbow could still hit something. `clearance` covers
the arm with spheres and gives the distance of each of them from a surface. `franka.link_points()`
returns the spheres of the FR3. For another robot, `urdf.link_points(path)` takes them from the
collision shapes of its URDF. The distances are used twice, by a repulsor with one strength for each
sphere, and by the barrier:

```{code-cell} python
spheres = franka.link_points()
center = vmc.Param("center", [0.45, 0.0, 0.35], unit="m", scope="stage")
gaps = safety.clearance(
    arm, spheres, lambda p: vmc.SphereDistance(p, center, 0.10))

around = vmc.Mechanism("ctrl")
for name in ("reach", "damp", "gravity"):
    around.add(name, ctrl.components[name])
strengths = vmc.Param("strength", np.zeros(len(spheres)), unit="N/m",
                      bounds=(0.0, 3000.0), scope="stage")
around.add("push", vmc.SurfaceGaussianSpring(gaps, strengths, 0.10))
keep = safety.SafetyFilter(
    vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(arm, around))),
    {"ball": safety.Barrier(gaps, minimum=0.02)},
    tune=["ctrl.push.strength"])
nearest = keep.margins(franka.HOME, np.zeros(7))["ball"].min()
print(f"{len(spheres)} spheres, the nearest at {1000 * nearest:.0f} mm")
```

`margins` gives the distance from the limits in any state, which is also useful to check a planned
motion. Any surface of [Contact](contact.md) can be used: a sphere, a plane, a capsule.

If the obstacle moves, its position can be updated at every step. The repulsor and the barrier share
the same Param, so one `set` moves the obstacle for both:

```{code-cell} python
keep.set({"ctrl.push.center": [0.60, 0.20, 0.30]})  # [m]
```

The filter then sees an obstacle that jumps from one position to the next, and doesn't know its
speed. If the obstacle comes at a speed $v$, the arm stays behind by up to $2v/\text{decay}$, which
is 2 cm at 10 cm/s. This has to be part of the margin. If the motion is known in advance, a
[`Custom` coordinate](extend.md#a-new-coordinate) of the point and of `vmc.Time()` gives the
distance as a function of time, and the filter takes the speed into account.

[The Franka and an obstacle](../examples/franka.md) shows a complete case, in MuJoCo.

## When the limits contradict each other

Two barriers can ask for opposite things, or the bounds of a Param can leave no way to keep one of
them. The filter then misses each of them a little, and `status.missed` says by how much. The
`weight` of a barrier says how much it matters. It is 1 by default, and a larger one is missed less:

```{code-cell} python
table = safety.Barrier(height, minimum=0.0, weight=1000.0)
```

The bounds of the Params always hold. They are also a good protection against surprises. Far from
the surface a repulsor hardly pushes, and without a bound the filter could ask for an enormous
strength there.

## A barrier on the energy

The filter keeps a distance by looking at the acceleration of the robot. There is another way, which
looks at the energy. With `brake`, a force in newtons, the kinetic energy of the robot has to stay
below the work that this force can do over the distance that is left:

```{code-cell} python
braked = safety.Barrier(height, minimum=0.0, brake=50.0)  # [N]
keep = safety.SafetyFilter(vmc.VMCController(law), {"table": braked},
                           tune=["ctrl.table.strength"])
print(f"lowest point: {min(heights(simulate(keep))):.3f} m")
```

```{code-cell} python
:tags: [remove-cell]
assert 0.0999 < min(heights(simulate(keep))) < 0.101
```

It is the more careful of the two, because it counts all the kinetic energy, also that of a motion
that goes along the surface. It is only for limits that don't move.
[Two ways to keep a distance](../concepts/barriers.md#two-ways-to-keep-a-distance) compares them.

## What it can't do

A filter is only as good as what it knows. Before using it on a robot, keep in mind that:

- **It needs a correct model.** The filter predicts the acceleration with the masses of the robot.
  If the hand holds a tool that is not in the model, if the joints have dry friction, or if somebody
  pushes the arm, the robot gets a little closer to the limit than planned. Keep a margin.
- **It needs a fast loop.** The filter chooses the values at the beginning of a step, and then the
  torques stay constant until the next one. The period has to be short compared to 1/`decay`. At
  1 kHz the error in the runs above can't be seen in the figures.
- **It can add energy.** The mechanism stays made of springs and dampers, but changing their values
  can put energy into it. `status.power` shows it, and a barrier can limit it.
- **It doesn't plan.** The filter looks only at the present. If an obstacle is exactly between the
  robot and the goal, the robot stops in front of it.
- **It is not a certified safety function.** The limits and the reflexes of the robot itself, and
  the emergency stop, stay in place.

## Robots with light joints

The filter needs to know how long each command is held. This is `step`, 1 ms by default. It matters
for a soft arm or a finger, whose mass is small compared to its stiffness and its damping, so that
its acceleration changes completely within one period:

```{code-cell} python
from virtualmodelcontrol.robots import helyx

soft = helyx.add_dynamics(helyx.arm("145-145-145"))
tip = soft.point(s=1.0)
room = 0.05 - tip[0]  # [m], to a wall at x = 5 cm
ctrl = vmc.Mechanism("ctrl")
target = [0.15, 0.0, 0.40]  # [m], beyond the wall
ctrl.add("reach", vmc.TanhSpring(tip - target, 100.0, 1.0))
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))
ctrl.add("gravity", vmc.GravityCompensation(soft))
strength = vmc.Param("strength", 0.0, unit="N/m", bounds=(0.0, 1000.0),
                     scope="stage")
ctrl.add("wall", vmc.SurfaceGaussianSpring(room, strength, 0.03))
law = vmc.compile(vmc.VirtualMechanismSystem(soft, ctrl))
period = 1 / 330  # [s]
keep = safety.SafetyFilter(
    vmc.VMCController(law), {"wall": safety.Barrier(room, minimum=0.0)},
    tune=["ctrl.wall.strength"], step=period)
log = vmc.sim.run(vmc.sim.ModelPlant(soft), keep,
                  vmc.sim.SimClock(period), T=2.0)
at = vmc.Kinematics(soft).position(log.arrays()["q"][-1], 1.0)
print(f"the tip stops at x = {1000 * at[0]:.2f} mm")
```

```{code-cell} python
:tags: [remove-cell]
reached = [vmc.Kinematics(soft).position(q, 1.0)[0] for q in log.arrays()["q"][::5]]
assert abs(at[0] - 0.05) < 1e-4 and max(reached) < 0.0501
```

## The usual filter, for comparison

Most of the works on control barrier functions correct the torques directly. `TorqueFilter` does
this, as an output stage of the controller:
`vmc.VMCController(law, output=[safety.TorqueFilter(arm, barriers)])`. It needs no repulsor, and it
is useful to compare with. But the torque that it sends is no longer the one of the virtual
mechanism, so its springs and dampers don't explain what the robot does any more.

## Where to go next

- [Control barrier functions](../concepts/barriers.md) explains the equations.
- [The Franka and an obstacle](../examples/franka.md) uses the filter in a complete task.
- [Extend the library](extend.md#a-new-barrier) shows how to write another kind of barrier.
