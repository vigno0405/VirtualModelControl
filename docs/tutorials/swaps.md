---
file_format: mystnb
kernelspec:
  name: python3
keywords: switch, blend, change, schedule
---

# Swaps and schedules

If a stiff controller is suddenly replaced with a soft one, the torques jump and the robot jerks.
This tutorial shows two ways to change a controller smoothly while it runs. A *swap* blends one
controller into another, and a *schedule* moves a parameter through some values over time. Both work
in the same way in simulation and on a robot.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The blend

During a swap both controllers run, and their torques are mixed. If $u_\mathrm{old}$ are the torques
of the first and $u_\mathrm{new}$ those of the second, the command over a duration $T$ is

$$
u = (1 - w)\,u_\mathrm{old} + w\,u_\mathrm{new}, \qquad
w = 10 s^3 - 15 s^4 + 6 s^5, \quad s = t / T .
$$

The weight $w$ goes from 0 to 1, and it starts and ends very gently. Its first and second
derivatives are zero at both ends, as the plot shows:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.control import blend_weight

T = 1.0  # [s]
t = np.linspace(0.0, T, 2001)
s = t / T
w = np.array([blend_weight(x, T) for x in t])
dw = (30 * s**2 - 60 * s**3 + 30 * s**4) / T  # [1/s]
ddw = (60 * s - 180 * s**2 + 120 * s**3) / T**2  # [1/s^2]

fig, axes = plt.subplots(3, 1, figsize=(6.4, 7.2), sharex=True)
labels = ("$w$", r"$\dot w$", r"$\ddot w$")
for ax, y, label in zip(axes, (w, dw, ddw), labels):
    ax.plot(t, y)
    ax.set_ylabel(label)
axes[-1].set_xlabel("time [s]");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

ends = [w[0], w[-1] - 1.0, dw[0], dw[-1], ddw[0], ddw[-1]]
assert max(abs(x) for x in ends) < 1e-12, ends
assert np.allclose(np.gradient(w, t)[1:-1], dw[1:-1], atol=1e-3)  # the derivatives are w's
```

The optimizer uses the same `blend_weight` when it [plans a swap](optimize-motion.md). In this way it plans
exactly what the controller will do.

## A swap on the soft arm

The soft arm shows the difference. The file `reach.yaml` of [Experiments in
files](configurations.md) contains two controllers, a stiff one and a gentle one that never pulls
with more than 0.5 N. Download it as explained there. It starts with the stiff controller and
changes to the gentle one after 1 s. This is done twice, first at once and then over one second:

```{code-cell} python
spec = vmc.config.read("reach.yaml")
del spec["experiment"]["schedule"]  # swapped in code here
experiment = vmc.config.load(spec)
stiff, gentle = (experiment.controllers[k] for k in ("ctrl", "gentle"))
stiff.set({"ctrl.reach.goal": [0.08, 0.0, 0.40]})


def run(duration):
    swaps = [(1.0, gentle, duration)]  # at 1 s, to the gentle controller
    swapped = vmc.control.ScheduledController(stiff, swaps=swaps)
    plant = vmc.sim.ModelPlant(experiment.robot)
    return vmc.sim.run(plant, swapped, vmc.sim.SimClock(1 / 330), T=3.0)


hard, soft = run(0.0), run(1.0)
```

```{code-cell} python
fig, ax = plt.subplots()
for name, log in (("at once", hard), ("blended over 1 s", soft)):
    rows = log.arrays()
    later = rows["t"].ravel() > 0.5  # after the start
    norm = np.linalg.norm(rows["motor_torque"][later], axis=1)
    ax.plot(rows["t"][later], norm, label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel(r"torques [N$\cdot$m]")
ax.legend(loc="upper right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
jump = {}
for name, log in (("hard", hard), ("soft", soft)):
    rows = log.arrays()
    u = rows["motor_torque"][rows["t"].ravel() > 0.5]  # after the start
    jump[name] = float(np.linalg.norm(np.diff(u, axis=0), axis=1).max())
assert jump["hard"] > 10 * jump["soft"], jump
glue("hard", jump["hard"], display=False)
glue("soft", jump["soft"], display=False)
```

With the immediate change, the torques jump by {glue:text}`hard:.2f` N·m from one step to the next.
With the blend, the largest change from one step to the next is {glue:text}`soft:.1e` N·m.

Here the time of the swap was known in advance, so the code uses
`ScheduledController(controller, schedules, swaps)`. Each swap has a time, a controller and a
duration. To decide during the run, use `vmc.control.SwapController(controller)` and call
`swap(other, duration)` when needed. If a blend is still going on, the new one waits for it to end.

Both controllers must be compiled for the same robot. Each keeps its own values, so a stiffness
changed with `controller.set` is still the same after swapping away and back.

## Schedules

A `Schedule` describes how one parameter changes over time. The parameter has to be
[live](parameters.md#what-compile-keeps-live). A schedule is a list of points, each with a time from
the start of the run and a value. Between two points the value moves in a straight line (`linear`)
or stays constant and then jumps (`step`). After the last point it doesn't change any more:

```{code-cell} python
from virtualmodelcontrol.control import Schedule

points = [(0.5, 100.0), (1.5, 300.0), (2.5, 200.0)]
linear, step = Schedule("k", points), Schedule("k", points, "step")
time = np.linspace(0.0, 3.0, 601)

fig, ax = plt.subplots()
shown = (("linear", linear, "-"), ("step", step, "--"))
for name, schedule, style in shown:
    values = [schedule.value(x) for x in time]
    values = [np.nan if v is None else v for v in values]  # None: unset
    ax.plot(time, values, style, label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("stiffness [N/m]")
ax.legend(loc="lower right", fontsize=18);
```

Before the first point the schedule does nothing, and the parameter keeps its own value. This is why
both curves start at 0.5 s.

To use a schedule, give it to a `ScheduledController`. Here the stiffness decreases from 300 to 100
N/m between 0.5 s and 1.5 s:

```{code-cell} python
fall = Schedule("ctrl.reach.stiffness", [(0.5, 300.0), (1.5, 100.0)])
scheduled = vmc.control.ScheduledController(stiff, [fall])
plant = vmc.sim.ModelPlant(experiment.robot)
run_log = vmc.sim.run(plant, scheduled, vmc.sim.SimClock(1 / 330), T=2.0)
stiff.live_params()["ctrl.reach.stiffness"]  # where the schedule left it
```

```{code-cell} python
:tags: [remove-cell]
assert abs(float(stiff.live_params()["ctrl.reach.stiffness"]) - 100.0) < 1e-9
```

If the parameter is not live, the error comes immediately when the controller is built, and not in
the middle of a run. After `reset` on the `ScheduledController`, a new run starts from the original
values.

Swaps and schedules can also be written in a [configuration
file](configurations.md#change-values-on-a-schedule).
