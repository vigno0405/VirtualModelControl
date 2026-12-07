---
file_format: mystnb
kernelspec:
  name: python3
keywords: Param, gains, live, change, bounds
---

# Parameters

A controller is full of numbers: lengths, masses, stiffnesses, goals. Some of them have to change
while the robot runs, and others should never change. This tutorial looks at the parameters of a
soft arm and its controller, shows which ones can change and when, and moves a goal while the arm
follows it.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Read and change a Param

Every number of a robot or a controller is a `Param`. Besides its value, it has a unit, some bounds,
and a *scope* that says when it may change. Here is the length at rest of the first segment of the
arm:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
length = arm.params["seg1.L0"]  # arm.params maps names to Params
length, length.bounds
```

A Param is changed by writing its `value`. `vmc.Kinematics` always uses the current values. So if
the first segment becomes 5 mm longer, the tip of the straight arm moves by 5 mm:

```{code-cell} python
kin = vmc.Kinematics(arm)
before = kin.position(np.zeros(9), 1.0)  # the tip [m]
length.value = 0.150  # [m]
after = kin.position(np.zeros(9), 1.0)
length.value = 0.145  # back to the real arm
1000 * (after - before)  # [mm]
```

## Scopes

Not all the numbers should change equally often. The length of a segment changes only with the
hardware, while a goal may change at every instant. This is what the scope is for:

| Scope | When the value may change | Examples |
| --- | --- | --- |
| `fixed` | Never | The coupling between the joints of a hand in a grasp |
| `design` | When the hardware changes | Lengths, masses, transmissions |
| `episode` | Between one run and the next | Attachment points, directions, ranges of the joints |
| `stage` | At any control step | Stiffnesses, dampings, goals |

The scopes don't have to be set by hand, because each component already gives them to its Params:

```{code-cell} python
goal = vmc.Ref("goal", value=[0.0, 0.0, 0.40])  # a named goal [m]
tip = arm.point(s=1.0)  # s: the arc parameter, 0 at the base, 1 at the tip

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(tip - goal, 600.0))  # [N/m]
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))  # [N·s/m]
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
{name: p.scope for name, p in system.params.items() if "ctrl" in name}
```

The names are made of the mechanism, the component and the parameter, as in `ctrl.reach.stiffness`.
Two of them may be surprising. The position of the tip along the arm, `s`, belongs to `reach`,
because it is the first component that uses that point. And gravity compensation uses the same
`gravity` as the robot, so that Param keeps the robot's name, `arm.gravity`.

## What compile keeps live

In a compiled controller, the `stage` Params remain inputs of the function. They are called *live*.
All the others are written into the function as constants, with the value they have at that moment.
This makes the function faster, but it also means that changing one of them has no effect until the
next `compile`.

```{code-cell} python
law = vmc.compile(system)
law.live
```

To make more Params live, name them with `runtime=`. Patterns work too. This one selects all the
attachment points called `s`. There are two of them, the tip used by `reach` and the position of the
robot's first mass, `arm.m1.s`, which gravity compensation acts on:

```{code-cell} python
vmc.compile(system, runtime=["ctrl.*.s"]).live
```

## Change a value while running

While the robot runs, `controller.set` changes the live values. Several of them can change together,
and they all take effect at the same instant. `set` also returns how much the energy of the
controller has jumped, which is useful to know: a large jump means that the robot will feel a kick.
Since the energy depends on where the robot is, the controller first has to do one step.

```{code-cell} python
controller = vmc.VMCController(law)
plant = vmc.sim.ModelPlant(arm)
controller.step(plant.t, plant.read())  # the arm at rest, straight
stored = controller.energy()  # [J]
jump = controller.set({"ctrl.reach.stiffness": 1200.0})
stored, jump
```

```{code-cell} python
:tags: [remove-cell]
assert abs(jump - stored) < 1e-6 * stored  # doubling K doubles the stored energy
```

The stiffness is doubled, so the energy of the stretched spring doubles too. This is why the jump is
equal to the energy that was stored before.

Note that `set` changes the values inside this controller only. The `Param` objects stay as they
were, and a new controller starts again from them.

Goals are live as well. A goal written as a plain list becomes a Param called `ref`:

```{code-cell} python
other = vmc.Mechanism("ctrl")
other.add("reach", vmc.LinearSpring(tip - [0.0, 0.0, 0.40], 600.0))
list(other.params)
```

In a system, its full name is `ctrl.reach.ref`. For a goal that will move, it is clearer to give it
a name with `vmc.Ref("goal", ...)`, as above. Then it is called `ctrl.reach.goal`.

## Move the goal

The next example uses all this. The goal moves from side to side while the arm runs. This needs an
explicit control loop. It does the same as `vmc.sim.run`, except for the
[guard](first-controller.md#the-loop), which is left out to keep it short. The only new line is the
`set` before each step. The goal is recorded too, for the plot.

```{code-cell} python
controller = vmc.VMCController(law)  # a new controller: 600 N/m again
plant = vmc.sim.ModelPlant(arm)
log = vmc.sim.RunLog()
dt = 1 / 330  # [s]
controller.reset(plant.t, plant.read())  # start from a measured state
for _ in range(round(4.0 / dt)):
    target = [0.12 * np.sin(np.pi * plant.t), 0.0, 0.40]  # [m]
    controller.set({"ctrl.reach.goal": target})
    meas = plant.read()
    plant.write(controller.step(plant.t, meas))
    log.step(t=plant.t, q=meas["q"], goal=target)
    plant.advance(dt)
```

This is the result, from side to side:

```{code-cell} python
rows = log.arrays()
tip_x = [kin.position(q, 1.0)[0] for q in rows["q"]]

fig, ax = plt.subplots()
ax.plot(rows["t"], 100 * rows["goal"][:, 0], label="goal")
ax.plot(rows["t"], 100 * np.array(tip_x), "--", label="tip")
ax.set_xlabel("time [s]")
ax.set_ylabel("$x$ [cm]")
ax.legend(loc="lower left", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

t = rows["t"].ravel()
paths = np.array([kin.position(q, 1.0) for q in rows["q"]])
second = t >= 2.0  # the second swing, after the start
peak_goal = t[second][np.argmax(rows["goal"][second, 0])]
peak_tip = t[second][np.argmax(paths[second, 0])]
gap = np.linalg.norm(paths - rows["goal"], axis=1)[second]
glue("lag", 1000 * float(peak_tip - peak_goal), display=False)
glue("gap", 100 * float(gap.max()), display=False)
off = np.abs((paths - rows["goal"])[second])  # the miss along x, y and z
assert off[:, 2].max() > off[:, 0].max() and off[:, 2].max() > off[:, 1].max()
```

The tip follows the goal with a delay of about {glue:text}`lag:.0f` ms, and stays within
{glue:text}`gap:.1f` cm of it. Most of this distance is along $z$, so it doesn't appear in the plot.
As in [A first controller](first-controller.md), the tip stops a little before the goal, where the
virtual spring balances the stiffness of the arm.

## Animate

To show the moving goal in the video, `viz.animate` takes a function `draw`. It is called at every
frame, with the values recorded at that step.

```{code-cell} python
:tags: [remove-output]
def draw(ax, row):
    viz.draw_spring(ax, kin.position(row["q"], 1.0), row["goal"])
    viz.draw_goal(ax, row["goal"])

viz.animate(arm, log, "parameters.mp4", draw=draw, trace=1.0)
```

```{video} parameters.mp4
:caption: The goal (red cross), moved by controller.set at every step, and the tip following it on its spring.
```
