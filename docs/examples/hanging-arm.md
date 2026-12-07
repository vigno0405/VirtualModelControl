---
file_format: mystnb
kernelspec:
  name: python3
---

# Hanging soft arm: identify it, reach around an obstacle

This example simulates a Helyx soft arm that hangs from its base. First a simple experiment finds
its stiffness and its damping, as on a real arm. Then the tip reaches a target without touching an
obstacle on the way.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The robot

The arm is made of three soft segments of 145, 290 and 290 mm. Three tendons run along each segment,
and each has its own motor, so there are nine motors.

Each segment is assumed to bend like an arc of a circle. Its configuration is then
$\Delta = (D_x, D_y, D_l)$, in meters. The first two numbers are the differences in tendon length
that bend it, and the third is how much it gets longer. Since the arm hangs from its base, $z$
points down:

```{code-cell} python
:tags: [remove-input]
from schematics import helyx as schematic
schematic.figure("145-290-290");
```

A point of the body is chosen with a number $s$ that goes from 0 at the base to 1 at the tip, as in
`arm.point(s=...)`. Here are the cross-sections of the segments, seen along their $z$ axes, with the
positions of the tendons. The number next to each tendon is the index of its motor. When the angle
of a motor is positive, it pulls its tendon.

```{code-cell} python
:tags: [remove-input]
from virtualmodelcontrol.robots import helyx
schematic.sections(helyx.arm("145-290-290").params);
```

Every number of the model is a `Param` that can be changed. These are the most important ones:

```{code-cell} python
:tags: [remove-input]
from schematics import params

arm = helyx.add_dynamics(helyx.arm("145-290-290"))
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
library. For the real arm, the motors with their IDs and signs are in
`helyx.hardware("145-290-290")`.

## Identify its stiffness and damping

The idea of the experiment is to pull the tendons with known torques and watch how the arm moves.
All the motors keep a small torque of 0.03 N·m, so that the tendons are always taut. Then each
motor, one after the other, pulls with 0.04 N·m more for 2 s, and rests for 2 s. After that, the
three motors of each segment pull together.

At the end there are three more pulls of a different size. The fit doesn't use them. They are kept
to check the result.

`Steps` is a controller that does this experiment, and it runs on any plant. Here the plant is the
simulated arm. Then the log goes to `fit_stiffness_damping`. It already knows the masses and
gravity, which are never fitted, and finds the stiffness and the damping of every coordinate with
least squares, starting from the arm at rest.

If the experiment doesn't contain enough information for one of the values, for example because a
motor never pulled, the result is NaN with a warning instead of a wrong number.

Since the arm is simulated, the true values are known and can be compared:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.identification import (
    Steps, fit_stiffness_damping, validate)
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-290-290"))

base = 0.03  # [N·m], on every motor
pulls = [([m], 0.04) for m in range(9)]  # [motors], [N·m] more
pulls += [([0, 1, 2], 0.04), ([3, 4, 5], 0.04), ([6, 7, 8], 0.04)]
held_out = [([0], 0.06), ([4], 0.06), ([8], 0.06)]
steps = Steps(base, pulls, held_out, hold=2.0, rest=2.0)

plant = vmc.sim.ModelPlant(arm)
clock = vmc.sim.SimClock(dt=1 / 330)
vmc.sim.run(plant, Steps(base), clock, T=3.0)  # settle under the baseline
log = vmc.sim.run(plant, steps, clock, T=steps.duration)

known = helyx.arm("145-290-290")  # masses and gravity, no stiffness
known.add("gravity", vmc.Gravity(known))
K, D = fit_stiffness_damping(known, [log], smoothing=11)
```

```{code-cell} python
names = [rf"$D_{{{c},{i}}}$" for i in (1, 2, 3) for c in "xyl"]
x = np.arange(9)
fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
top.bar(x - 0.2, helyx.SIM_STIFFNESS, 0.4, label="simulator")
top.bar(x + 0.2, K, 0.4, label="fitted")
top.set_ylabel("stiffness [N/m]")
top.legend(fontsize=14)
bottom.bar(x - 0.2, helyx.SIM_DAMPING, 0.4)
bottom.bar(x + 0.2, D, 0.4)
bottom.set_ylabel(r"damping [N$\cdot$s/m]")
bottom.set_xticks(x, names);
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

rows = log.arrays()
trained = rows["train"].ravel() > 0
glue("k_err", 100 * float(np.abs(K / helyx.SIM_STIFFNESS - 1).max()), display=False)
glue("d_err", 100 * float(np.abs(D / helyx.SIM_DAMPING - 1).max()), display=False)
glue("duration", float(rows["t"][trained][-1, 0] - rows["t"][0, 0]), display=False)
```

The experiment lasts {glue:text}`duration:.0f` s. All the stiffnesses are right within
{glue:text}`k_err:.1f` %, and all the dampings within {glue:text}`d_err:.1f` %.

On a real arm, run the same `Steps` on its own plant, as in [Real-time
runs](../tutorials/real-time.md). Make sure that all the tendons stay taut during the pulls. A slack
tendon doesn't transmit anything, and then the model is no longer valid.

### Check it on the held-out steps

Is the identified arm a good model? The three pulls that were kept aside can tell. `validate`
simulates the identified arm with the same torques, starting from the same configuration, and
compares its motion with the recorded one.

```{code-cell} python
model = helyx.add_dynamics(helyx.arm("145-290-290"), stiffness=K, damping=D)
check = validate(model, log)

rows = log.arrays()  # the logged motion over the same time
inside = (rows["t"] >= check["t"][0]) & (rows["t"] <= check["t"][-1])
real = rows["q"][inside.ravel()]
t, sim = check["t"] - check["t"][0], check["q"]
moved = np.sort(np.argsort(np.ptp(real, axis=0))[-3:])  # the biggest three

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for color, i in zip(viz.PALETTE, moved):
    ax.plot(t, 1e3 * (real[:, i] - real[0, i]), color=color, label=names[i])
    ax.plot(t, 1e3 * (sim[:, i] - real[0, i]), "--", color="k")
ax.set_xlabel("time [s]")
ax.set_ylabel("change of configuration [mm]")
ax.legend(fontsize=14);
```

```{code-cell} python
:tags: [remove-cell]
glue("rms", 1e3 * float(check["rms"].max()), display=False)
glue("left", 100 * float(1 - check["vaf"][moved].min()), display=False)
```

The solid lines are the recorded motion of the three coordinates that move the most, and the dashed
lines are the identified arm. They are almost the same. For every coordinate the error is at most
{glue:text}`rms:.2f` mm (root mean square).

`check["vaf"]` says how much of the motion the model explains, as a share of the variance. For these
three coordinates it is everything except {glue:text}`left:.3f` %.

## Reach around an obstacle

Now the arm has to reach a target. A tanh spring pulls the tip with at most 2 N, and a damper slows
it down. Next to the path there is an obstacle with a radius of 2 cm, and the arm should stay at
least 2 cm away from it.

For this there are two Gaussian fields that push the arm away from the center of the obstacle. One
is attached at $s = 0.6$ and the other at the tip, because the part between them is the one that has
to pass the obstacle.

```{code-cell} python
target = np.array([0.20, 0.0, 0.66])  # [m]
obstacle, radius = np.array([0.155, 0.0, 0.50]), 0.02  # [m]
tip = arm.point(s=1.0)

def reach(fields):
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.TanhSpring(tip - target, 60.0, 2.0))  # [N/m], [N]
    ctrl.add("damp", vmc.LinearDamper(tip, 1.0))  # [N·s/m]
    if fields:
        for i, s in enumerate((0.6, 1.0)):
            away = arm.point(s=s) - obstacle
            ctrl.add(f"avoid{i}", vmc.GaussianSpring(away, 140.0, 0.06))
    ctrl.add("gravity", vmc.GravityCompensation(arm))
    system = vmc.VirtualMechanismSystem(arm, ctrl)
    controller = vmc.VMCController(vmc.compile(system))
    clock = vmc.sim.SimClock(dt=1 / 330)
    return vmc.sim.run(vmc.sim.ModelPlant(arm), controller, clock, T=5.0)

free, avoid = reach(False), reach(True)
```

```{code-cell} python
:tags: [remove-output]
def draw(ax, row=None):
    disc = plt.Circle((obstacle[0], obstacle[2]), radius, color="0.4")
    ax.add_patch(disc)

viz.animate(arm, avoid, "hanging-arm-avoid.mp4",
            springs=[(1.0, target)], trace=1.0, draw=draw,
            invert=True)
```

```{video} hanging-arm-avoid.mp4
:caption: The tip reaches for the target while two repulsive fields keep the arm clear of the obstacle (gray).
```

```{code-cell} python
fig, ax = plt.subplots(figsize=(4.6, 5.6))
kin = vmc.Kinematics(arm)
viz.draw_robot(ax, arm, np.zeros(9), color="0.85")
viz.draw_robot(ax, arm, free.arrays()["q"][-1],
               color=viz.PALETTE[5], label="reach")
viz.draw_robot(ax, arm, avoid.arrays()["q"][-1],
               label="reach and avoid")
viz.draw_goal(ax, target, label="target")
draw(ax)
ax.invert_yaxis()  # the arm hangs: z points down
viz.label_axes(ax)
ax.legend(loc="lower left", fontsize=14);
```

```{code-cell} python
:tags: [remove-cell]
def closest(log):  # the body's closest approach to the obstacle's surface [cm]
    points = [kin.position(q, s) for q in log.arrays()["q"][::10]
              for s in np.linspace(0.0, 1.0, 41)]
    return 100 * (min(np.linalg.norm(p - obstacle) for p in points) - radius)

def miss(log):  # the tip's final distance to the target [cm]
    return 100 * np.linalg.norm(kin.position(log.arrays()["q"][-1], 1.0) - target)

assert closest(free) < 2.0 < closest(avoid)  # the 2 cm clearance
assert miss(avoid) > miss(free)
glue("free_gap", float(closest(free)), display=False)
glue("avoid_gap", float(closest(avoid)), display=False)
glue("free_miss", float(miss(free)), display=False)
glue("avoid_miss", float(miss(avoid)), display=False)
```

Without the fields, the body passes {glue:text}`free_gap:.1f` cm from the surface of the obstacle,
which is too close, and the tip stops {glue:text}`free_miss:.1f` cm from the target. With the
fields, the body stays at least {glue:text}`avoid_gap:.1f` cm away, and the tip stops at
{glue:text}`avoid_miss:.1f` cm. So the distance from the obstacle costs a little reach. The strength
of the fields and their attachment points change this compromise.
