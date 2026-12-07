---
file_format: mystnb
kernelspec:
  name: python3
keywords: Helyx, continuum
---

# Soft arm: reach past an obstacle, limit the force, shape the body

This example simulates the Helyx soft arm mounted on its side, in three experiments. First, the tip
reaches for a target while the body stays away from an obstacle. Then it pulls on a string without
ever exceeding a certain force. Finally, two springs give the whole arm a shape.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The robot

The arm is made of three soft segments of 145 mm. Three tendons run along each segment, and each has
its own motor, so there are nine motors.

Each segment is assumed to bend like an arc of a circle. Its configuration is then
$\Delta = (D_x, D_y, D_l)$, in meters. The first two numbers are the differences in tendon length
that bend it, and the third is how much it gets longer.

```{code-cell} python
:tags: [remove-input]
from schematics import helyx as schematic
schematic.figure("145-145-145");
```

The arm is mounted on its side. Gravity acts along $-y$, out of the drawing, so the arm bends in a
horizontal plane. A point of the body is chosen with a number $s$ that goes from 0 at the base to 1
at the tip. `arm.point(s=0.5)`, for example, is the middle of the arm at rest.

Here are the cross-sections of the segments, seen along their $z$ axes, with the positions of the
tendons. The number next to each tendon is the index of its motor. When the angle of a motor is
positive, it pulls its tendon.

```{code-cell} python
:tags: [remove-input]
from virtualmodelcontrol.robots import helyx
schematic.sections(helyx.arm("145-145-145").params);
```

Every number of the model is a `Param` that can be changed. These are the most important ones:

```{code-cell} python
:tags: [remove-input]
from myst_nb import glue
from schematics import params

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
glue("eta", 100 * helyx.EFFICIENCY, display=False)
glue("pretension", helyx.PRETENSION_WEIGHTS, display=False)
params.table(arm, {
    "seg1.L0": "rest length of segment 1 (also `seg2.L0`, `seg3.L0`)",
    "seg1.d": "distance of the tendons from the backbone",
    "seg1.delta": "angles of the three tendons around segment 1",
    "seg1.r": "spool radius of the motors",
    "efficiency.c1": "linear coefficient of the delivered over commanded motor torque",
    "gravity": "gravity in the base frame, as mounted",
    "m1.mass": "mass of segment 1, lumped at its middle",
    "m1.s": "where that mass sits on the arm",
    "stiffness.stiffness": "stiffness of the arm in $\\Delta$, one value per axis",
    "damping.damping": "damping of the arm in $\\Delta$, one value per axis",
}, degrees=("seg1.delta",))
```

The stiffness and the damping were identified on a real Helyx arm, and only the simulator uses them.
That identification used the torques that were sent to the motors, so the losses in the tendons are
already included. This is why the efficiency of the simulated arm is 1, as in all the models of the
library.

The real efficiency of the tendons, measured with a load cell, is {glue:text}`eta:.0f` %
(`helyx.EFFICIENCY`). It matters for the force that the real arm exerts on something.
[Efficiency](../concepts/efficiency.md) explains when to use it.

For the real arm, the motors with their IDs and signs are in `helyx.hardware("145-145-145")`. The
real arm also needs `helyx.output_stage()`, which adds a small pretension to the commands
({glue:text}`pretension:.3f` N·m per radian of motor angle). These simulations don't need it.

A tendon can only pull. If a motor is asked to push, it unwinds its tendon without end. And this
does happen, because when a virtual spring bends the arm, it asks the tendons on the outer side of
the bend to push. There are two ways to avoid it:

- **`helyx.tension_stage()`** is an output stage that raises the torques of the three tendons of a
  segment together, until the lowest is `helyx.TENSION_FLOOR`. Three equal torques only compress the
  segment, so the bend doesn't change, and all the tendons stay taut.
- **`helyx.unwind_limit(arm)`** is a spring on the motor angles. It pushes a motor back when it has
  unwound by more than `helyx.UNWIND_LIMIT` from where it started.

Both are optional and can be tuned. They can also be included in the plan of a motion. The stage
goes in `Problem(system, output=helyx.tension_stage())`, and the spring is simply a part of the
controller.

## Reach past an obstacle

The target is behind an obstacle. A spring pulls the tip towards it, while two repulsive fields push
the body away from the obstacle. The fields are attached at one third and at two thirds of the arm,
and there is a damper at the tip and at each of these two points.

In each run the fields grow during the first 5 s. Then the target moves from the tip to its final
place at 10 cm/s, and stays there for 3 s. The experiment is repeated with four different strengths
of the fields.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
kin = vmc.Kinematics(arm)
tip = arm.point(s=1.0)
rest = kin.position(np.zeros(9), 1.0)  # the tip at rest [m]
target = np.array([-0.50, 0.0, 0.38])  # [m]
obstacle = np.array([-0.15, 0.0, 0.2175])  # [m]

goal = vmc.Ref("goal", value=rest)  # moved while running
ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(tip - goal, 30.0))  # [N/m]
ctrl.add("damp", vmc.LinearDamper(tip, 1.0))  # [N·s/m]
for name, s in (("near", 1 / 3), ("far", 2 / 3)):
    point = arm.point(s=s)
    ctrl.add(name, vmc.GaussianSpring(point - obstacle, 0.0, 0.06))
    ctrl.add(f"damp_{name}", vmc.LinearDamper(point, 1.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
law = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))
```

This is the same loop as in `vmc.sim.run`. It is written out because the fields and the target
change at every step, with `set`:

```{code-cell} python
def reach(strength, dt=1 / 330):
    controller = vmc.VMCController(law)
    plant = vmc.sim.ModelPlant(arm)
    controller.reset(plant.t, plant.read())
    walk = np.linalg.norm(target - rest) / 0.10  # [s], at 10 cm/s
    for _ in range(round((5.0 + walk + 3.0) / dt)):
        ramp = min(plant.t / 5.0, 1.0)
        along = min(max(plant.t - 5.0, 0.0) / walk, 1.0)
        controller.set({
            "ctrl.near.strength": ramp * strength,
            "ctrl.far.strength": ramp * strength,
            "ctrl.reach.goal": rest + along * (target - rest),
        })
        meas = plant.read()
        plant.write(controller.step(plant.t, meas))
        plant.advance(dt)
    return plant.read()["q"]

strengths = (0.0, 200.0, 600.0, 1000.0)  # [N/m]
final = {k: reach(k) for k in strengths}
```

```{code-cell} python
fig, ax = plt.subplots(figsize=(5.6, 5.6))
viz.draw_robot(ax, arm, np.zeros(9), color="0.85")
for (k, q), color in zip(final.items(), viz.PALETTE):
    viz.draw_robot(ax, arm, q, color=color, label=f"{k:.0f} N/m")
ax.plot(obstacle[0], obstacle[2], "o", color="0.3", ms=10, label="obstacle")
viz.draw_goal(ax, target, label="target")
viz.label_axes(ax)
ax.legend(loc="lower left", fontsize=14);
```

```{code-cell} python
:tags: [remove-cell]
def clearance(q):  # the body's closest point to the obstacle [cm]
    body = [kin.position(q, s) for s in np.linspace(0.0, 1.0, 61)]
    return 100 * min(np.linalg.norm(p - obstacle) for p in body)

def miss(q):  # the tip's distance to the target [cm]
    return 100 * np.linalg.norm(kin.position(q, 1.0) - target)

gaps = [clearance(q) for q in final.values()]
misses = [miss(q) for q in final.values()]
assert np.all(np.diff(gaps) > 0) and np.all(np.diff(misses) > 0)
for k, (gap, m) in enumerate(zip(gaps, misses)):
    glue(f"gap{k}", float(gap), display=False)
    glue(f"miss{k}", float(m), display=False)
```

With stronger fields, the arm stays farther from the obstacle but also reaches less far. Without
them, the body passes {glue:text}`gap0:.1f` cm from the obstacle. With the three strengths, up to
1000 N/m, the distance becomes {glue:text}`gap1:.1f`, {glue:text}`gap2:.1f` and
{glue:text}`gap3:.1f` cm.

At the same time, the distance between the tip and the target changes from {glue:text}`miss0:.1f` cm
to {glue:text}`miss1:.1f`, {glue:text}`miss2:.1f` and {glue:text}`miss3:.1f` cm. The target is too
far for this arm, so the tip doesn't arrive there even without the fields.

## Limit the force

Now a string ties the tip to the place where it rests, and the experiment measures how hard it
pulls. In the simulation the string is a stiff spring that acts only along $x$. It belongs to the
robot and not to the controller.

A virtual spring pulls the tip towards a goal, and every 3 s the goal moves 5 cm farther along $-x$,
up to 50 cm. The plot compares two springs with the same stiffness of 10 N/m. The linear spring
pulls harder the more it is stretched. The tanh spring starts in the same way, but it never pulls
with more than 1.33 N.

```{code-cell} python
tied = helyx.add_dynamics(helyx.arm("145-145-145"))
k_string = 2000.0  # [N/m]
string = vmc.ConstrainedLinearSpring(tied.point(s=1.0) - rest, k_string,
                                     normal=[1.0, 0.0, 0.0])  # along x
tied.add("string", string)
steps = -np.arange(0.05, 0.51, 0.05)  # [m], the goal's moves along x

def pull(spring, dt=1 / 330):
    goal = vmc.Ref("goal", value=rest)
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("pull", spring(tied.point(s=1.0) - goal))
    ctrl.add("damp", vmc.LinearDamper(tied.point(s=1.0), 1.5))
    ctrl.add("gravity", vmc.GravityCompensation(tied))
    system = vmc.VirtualMechanismSystem(tied, ctrl)
    controller = vmc.VMCController(vmc.compile(system))
    plant = vmc.sim.ModelPlant(tied)
    controller.reset(plant.t, plant.read())
    force = []  # the string's pull at the end of each step [N]
    for x in steps:
        controller.set({"ctrl.pull.goal": rest + [x, 0.0, 0.0]})
        for _ in range(round(3.0 / dt)):
            meas = plant.read()
            plant.write(controller.step(plant.t, meas))
            plant.advance(dt)
        tip_x = vmc.Kinematics(tied).position(plant.read()["q"], 1.0)[0]
        force.append(k_string * abs(tip_x - rest[0]))
    return np.array(force)

linear = pull(lambda y: vmc.LinearSpring(y, 10.0))
tanh = pull(lambda y: vmc.TanhSpring(y, 10.0, 1.33))

fig, ax = plt.subplots()
ax.plot(-100 * steps, linear, "o-", label="linear")
ax.plot(-100 * steps, tanh, "s-", label="tanh")
ax.axhline(1.33, color="0.6", ls=":", label="maximum force")
ax.set_xlabel("goal moved [cm]")
ax.set_ylabel("pull on the string [N]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
assert tanh[-1] < 1.33 < linear[-1] and np.all(np.diff(tanh) >= 0)
glue("linear_end", float(linear[-1]), display=False)
glue("tanh_end", float(tanh[-1]), display=False)
```

With the linear spring, the pull keeps growing, up to {glue:text}`linear_end:.2f` N when the goal is
50 cm away. With the tanh spring it stops at {glue:text}`tanh_end:.2f` N, just below the maximum,
and it doesn't matter how far away the goal is. This is useful whenever the exact place of the
contact is unknown.

On the real arm the string would feel less in both cases, because part of the torque is lost in the
tendons, as explained in [Efficiency](../concepts/efficiency.md).

## Shape the body with a constrained spring

A spring can pull on any point of the arm, not only on the tip. More than one can decide the shape
of the whole body.

Here a linear spring pulls the middle of the arm ($s = 0.5$) to a point, marked with a cross. A
second spring pulls the tip towards the dashed line at $z = 0.38$ m. This one is a *constrained*
spring, which acts only in one direction, here along $z$. It feels how far the tip is from the line,
but not where it is along the line.

```{code-cell} python
middle = np.array([-0.05, 0.0, 0.2])  # [m]
on_line = np.array([0.0, 0.0, 0.38])  # [m], a point of the line

ctrl = vmc.Mechanism("ctrl")
ctrl.add("middle", vmc.LinearSpring(arm.point(s=0.5) - middle, 600.0))
ctrl.add("line", vmc.ConstrainedLinearSpring(tip - on_line, 600.0,
                                             normal=[0.0, 0.0, 1.0]))
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))
clock = vmc.sim.SimClock(dt=1 / 330)
log = vmc.sim.run(vmc.sim.ModelPlant(arm), controller, clock, T=3.0)
q = log.arrays()["q"][-1]

fig, ax = plt.subplots(figsize=(4.4, 5.2))
viz.draw_robot(ax, arm, np.zeros(9), color="0.85")
viz.draw_robot(ax, arm, q)
viz.draw_goal(ax, middle, label="goal of the middle")
ax.axhline(on_line[2], color=viz.PALETTE[2], ls="--",
           label="line for the tip")
viz.label_axes(ax)
ax.legend(loc="lower left");
```

```{code-cell} python
:tags: [remove-cell]
glue("middle_off", 100 * float(np.linalg.norm(kin.position(q, 0.5) - middle)), display=False)
glue("z_off", 100 * float(kin.position(q, 1.0)[2] - on_line[2]), display=False)
```

The middle of the arm stops {glue:text}`middle_off:.1f` cm from the cross, and the tip
{glue:text}`z_off:.1f` cm above the line. They don't arrive exactly, because the arm is elastic and
resists. Nothing pulls the tip along the line, so its position there is simply a consequence of the
shape of the body.
