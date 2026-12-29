---
file_format: mystnb
kernelspec:
  name: python3
keywords: YAML, config, configuration
---

# Experiments in files

With many experiments, it is easier to keep each one in a file than in a script. A file can be read
at a glance, changed in one number, and kept next to the results. This tutorial describes an
experiment with the soft arm in a YAML file and runs it. Then the goal and the controller change
during the run, and the experiment is saved again with a new stiffness.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The file

A file has a few sections. `robot` says which robot to build and with which arguments. `coordinates`
gives a name to the coordinates used below. `controller` lists the virtual elements, and for each
one it says its `type`, the `coordinate` it acts on, and its values. This controller is like the one
of [A first controller](first-controller.md), with another goal:

```{literalinclude} reach.yaml
:language: yaml
:end-before: swaps:
```

A coordinate can be a name from the section `coordinates`, or a direct description. The description
has its kind and then its arguments, as in Python. These are the most common ones:

- `point` is a point of the robot: `{s: 1.0}`, the name of a site, or `{at, s, offset}`.
- `joint` is an index, a list of indices, or `{start, stop}`.
- `ref` is a goal that can move while the robot runs, with its `name` and `value`.
- `difference`, `norm`, `projection` (`{of, direction}`), `slice` (`{of, index}`) and `stack`
  combine other coordinates.
- `plane_distance` and `sphere_distance` are distances from a surface.
- `state` is a virtual state of the controller.

The full list is [at the end of this page](#what-a-file-can-name). A plain list in a difference
becomes a goal called `ref`, exactly like `tip - [0.1, 0.0, 0.40]` in Python.

## Run it

Download
[reach.yaml](https://github.com/CREATE-Lab-EPFL/VirtualModelControl/blob/main/docs/tutorials/reach.yaml)
into the folder where the code runs. It contains two more sections, `swaps` and `experiment`,
explained below. The order of the sections doesn't matter.

`vmc.config.load` reads the file and builds everything: the robot, the controllers and the plant.
`run` then runs the experiment from the beginning and returns the log. If the file has a `run`
setting, the log is also saved, as shown in [Run logs](run-logs.md).

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc

experiment = vmc.config.load("reach.yaml")
rows = experiment.run().arrays()
sorted(rows)
```

The result consists of normal objects of the library. `experiment.robot`, `experiment.mechanism` and
`experiment.controller` are the same as those built in Python, so everything in the other tutorials
works with them too.

## Change values on a schedule

The section `experiment` says how to run. This one has a simulated arm (with its own stiffness,
damping and gravity, from `helyx.add_dynamics`), the control rate in Hz, the duration in seconds,
and a schedule. Real hardware also needs a list called `output`, with the output stages. For this
arm it would contain its pretension, `{type: helyx.output_stage}`.

```{literalinclude} reach.yaml
:language: yaml
:start-at: "experiment:"
```

The first entry of the schedule moves the goal. It names the parameter as in `controller.set`
([Parameters](parameters.md)), so `ctrl.reach.goal` is the goal of the element `reach`. Then it
lists some `points`, each with a time in seconds and a value. Between two points the value moves in
a straight line, or jumps with `interpolation: step`. Before the first point the parameter keeps its
original value, and after the last point it stays there. Here the goal waits for half a second, and
then walks to one side and to the other.

The second entry is a `swap`. It replaces the controller with another one, gradually, over its
`duration`. The other controllers are listed in the section `swaps`, each with a name, and they must
have the same elements as the first one. Behind the scenes this uses `vmc.control.SwapController`.
To schedule a parameter of one of these controllers, use its name instead of `ctrl`, which here is
`gentle`.

```{literalinclude} reach.yaml
:language: yaml
:start-at: "swaps:"
:end-before: "experiment:"
```

The gentle controller pulls the tip towards the middle with at most 0.5 N along each axis. The plot
shows the tip along $x$ and $z$. The gray band is the swap:

```{code-cell} python
from virtualmodelcontrol.control import Schedule

kin = vmc.Kinematics(experiment.robot)
tip = np.array([kin.position(q, 1.0) for q in rows["q"]])
t = rows["t"].ravel()
walk, swap = experiment.spec["experiment"]["schedule"]
path = Schedule("goal", walk["points"])
start = np.array([0.0, 0.0, 0.435])  # [m], the goal before the walk
middle = np.array([0.0, 0.0, 0.40])  # [m], the gentle spring's goal


def goal_at(time):  # [m], the goal pulling the tip at a time [s]
    if time >= swap["at"]:
        return middle
    return path.value(time) if time >= walk["points"][0][0] else start


goal = np.array([goal_at(x) for x in t])
walking = (t >= walk["points"][0][0]) & (t < swap["at"])

fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
for ax, k, axis in zip(axes, (0, 2), "xz"):
    ax.axvspan(swap["at"], swap["at"] + swap["duration"], color="0.9")
    ax.plot(t, 100 * goal[:, k], label="goal")
    ax.plot(t, 100 * tip[:, k], "--", label="tip")
    ax.set_ylabel(f"${axis}$ [cm]")
axes[0].legend(loc="upper right", fontsize=18)
axes[1].set_xlabel("time [s]");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue
from virtualmodelcontrol.robots import helyx

first_gap = 100 * float(np.abs(tip[walking, 0] - goal[walking, 0]).max())  # [cm]
glue("gap", first_gap, display=False)
glue("z_end", 100 * float(tip[-1, 2] - middle[2]), display=False)
assert abs(tip[-1, 0]) < 1e-3, "the tip is not back in the middle along x: rewrite"
assert (tip[walking, 2] > goal[walking, 2]).all() and tip[-1, 2] > middle[2]  # above

# The same experiment written in Python gives the same run, bit for bit.
arm = helyx.add_dynamics(helyx.arm("145-145-145"))
point = arm.point(s=1.0)
ctrl, gentle = vmc.Mechanism("ctrl"), vmc.Mechanism("gentle")
ctrl.add("reach", vmc.LinearSpring(point - vmc.Ref("goal", value=start), 300.0))
gentle.add("reach", vmc.TanhSpring(point - [0.0, 0.0, 0.40], 300.0, 0.5))
for m in (ctrl, gentle):
    m.add("damp", vmc.LinearDamper(point, 5.0))
    m.add("gravity", vmc.GravityCompensation(arm))
first, second = (
    vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(arm, m))) for m in (ctrl, gentle)
)
python = vmc.control.ScheduledController(
    first, [Schedule("ctrl.reach.goal", walk["points"])], swaps=[(4.0, second, 1.0)]
)
again = vmc.sim.run(vmc.sim.ModelPlant(arm), python, vmc.sim.SimClock(1 / 330), T=6.0)
for name, values in again.arrays().items():
    assert np.array_equal(values, rows[name]), name
```

While the goal walks, the tip follows it within {glue:text}`gap:.1f` cm along $x$. Along $z$ it
stays above the goal, because the arm resists being bent and shortened, as in [A first
controller](first-controller.md).

At 4 s the gentle controller starts to take over, and after one second it is alone. It brings the
tip back to the middle along $x$. But 0.5 N are not enough to shorten the arm, so along $z$ the tip
stops {glue:text}`z_end:.1f` cm above the goal.

```{code-cell} python
:tags: [remove-output]
from virtualmodelcontrol import viz

def draw(ax, row):
    viz.draw_goal(ax, goal_at(row["t"]))

viz.animate(experiment.robot, rows, "configurations.mp4", draw=draw,
            trace=1.0)
```

```{video} configurations.mp4
:caption: The goal (red cross) walks from side to side and the tip follows it; from 4 s the gentle controller pulls the tip towards the middle.
```

## Save it back

Suppose that a few trials in Python have given a better value. `save` writes the experiment to a new
file, with the current values. This doubles the stiffness of the spring, saves, and loads the new
file to check:

```{code-cell} python
experiment.mechanism.components["reach"].stiffness.value = 600.0  # [N/m]
experiment.save("reach-stiffer.yaml")
stiffer = vmc.config.load("reach-stiffer.yaml")
stiffer.spec["controller"]["elements"]["reach"]
```

```{code-cell} python
tip = np.array([kin.position(q, 1.0) for q in stiffer.run().arrays()["q"]])
gap = 100 * np.abs(tip[walking, 0] - goal[walking, 0]).max()  # [cm], x
float(gap)
```

```{code-cell} python
:tags: [remove-cell]
assert gap < first_gap, "the stiffer spring does not follow closer: rewrite the text"
```

With the stiffer spring the tip follows the goal more closely, as expected.

:::{note}
`save` writes a new file, without the comments of the original. It saves the values of the Params,
like the one changed here. A value changed with `controller.set` exists only inside the running
controller, and doesn't reach the file.
:::

## A grasp

A [grasp](first-grasp.md) can be described in the same way. Instead of `controller` there is a
section `grasp`, with the family of the grasp, the hand, the object and the time it takes to close.
It also accepts the options of `vmc.grasp.compile`, such as `vf2`. In the plant, `object` puts the
object in the simulated hand. It is simulated as a stiff spring at each point of contact, which can
only push. This file is {download}`grasp.yaml`:

```{literalinclude} grasp.yaml
:language: yaml
```

```{code-cell} python
grasp = vmc.config.load("grasp.yaml")
rows = grasp.run().arrays()
pressing = grasp.plant.elements()  # the robot's own elements, at the end
for site in grasp.template.sites:
    print(f"{site:10s} promised {rows[f'force/{site}'][-1, 0]:.2f} N, "
          f"presses {pressing[f'object.{site}']['force'][0]:.2f} N")
```

For each fingertip, the output shows the force that the template promises and the force that the
fingertip really applies. The second is about 0.5 N larger: the pad stops a skin's width before
its site reaches the surface, where the spring is stretched 8 mm more.
[A first grasp](first-grasp.md) explains this in more detail.

```{code-cell} python
:tags: [remove-cell]
for site in grasp.template.sites:
    promised = rows[f"force/{site}"][-1, 0]
    skin = grasp.template.hand.sites[site].skin
    assert promised < pressing[f"object.{site}"]["force"][0] < promised + 60.0 * skin, site
```

## What a file can name

All the names in a file come from a registry in the library. Registered robots, elements and
coordinates can be used in a file too, as shown in [Extend the library](extend.md). These are the
names that are already there:

```{code-cell} python
:tags: [remove-input]
from IPython.display import Markdown
from virtualmodelcontrol.core import registry

kinds = {
    "robot": "A robot's `template`",
    "dynamics": "A simulation's `dynamics`",
    "output": "An `output` stage",
    "controller": "A controller's `template`",
    "hand": "A grasp's `hand` map",
    "initial_state": "`z0`, the virtual state from the first reading",
    "component": "An element's `type`",
    "coordinate": "A coordinate's kind",
}
lines = []
for kind, where in kinds.items():
    names = ", ".join(f"`{name}`" for name in registry.names(kind))
    lines.append(f"- {where}: {names}.")
Markdown("\n".join(lines))
```
