---
file_format: mystnb
kernelspec:
  name: python3
keywords: simulate, simulation, plot, save, record, video
---

# Run logs

A run usually leaves some questions. Which spring was pulling at that moment? Does the model behave
like the real arm? What was the stiffness that day? A run log answers them. This tutorial records a
run in detail, saves it and loads it again. Then it replays the run on another model to compare the
two, and lets a configuration file save every run automatically.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## What a run records

`vmc.sim.run` returns a `RunLog`, with one row per control step for every signal. The controller is
the one of [A first controller](first-controller.md), and `record` asks for everything that can be
recorded:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
goal = np.array([0.08, 0.0, 0.40])  # [m]
ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(arm.point(s=1.0) - goal, 300.0))
ctrl.add("damp", vmc.LinearDamper(arm.point(s=1.0), 5.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))

plant = vmc.sim.ModelPlant(arm)
clock = vmc.sim.SimClock(dt=1 / 330)  # [s]
log = vmc.sim.run(plant, controller, clock, T=2.0,
                  record=vmc.sim.RECORDS)
rows = log.arrays()
len(rows["t"])
```

Without `record`, the log contains the basic signals:

- `t` is the time of the step [s].
- `motor_position` and `motor_velocity` are the measured angles [rad] and speeds [rad/s] of the
  motors.
- `q` and `v` are the configuration and the velocity of the robot, if the plant knows them. A
  simulator does.
- `motor_torque` contains the torques sent to the motors [N·m].
- `law_torque` contains the torques that the virtual elements asked for, before the output stages
  [N·m].
- `z` contains the virtual states of the controller, if it has any.

`record` can add four more groups:

- `"params"` adds the value of each live Param, as `param/<name>`.
- `"elements"` adds what each virtual element does. For the element `reach`, the coordinate, its
  rate of change and the force are in `element/ctrl.reach/y`, `ydot` and `force`.
  `element/ctrl.reach/torque` is its part of the motor torques [N·m], before the output stages.
- `"energy"` adds the energy stored in the controller and its kinetic energy, `energy/stored` and
  `energy/kinetic` [J], and its powers, `power/port`, `power/dissipation` and `power/source` [W].
- `"robot"` adds the same four signals for the springs, the dampers and the contacts of the
  simulated robot itself, as `robot/<component>/y` and so on. A real robot can't report them.

In a grasp, the `PhaseController` also adds `phase`, `gate/<group>` and `force/<site>`, which are
explained in [Phases](phase.md).

```{code-cell} python
:tags: [remove-cell]
named = {"t", "motor_position", "motor_velocity", "q", "v", "motor_torque",
         "law_torque"}
elements = {f"element/ctrl.{e}/{k}" for e in ("reach", "damp", "gravity")
            for k in ("y", "ydot", "force", "torque")}
params = {"param/ctrl.reach.stiffness", "param/ctrl.reach.ref",
          "param/ctrl.damp.damping"}
energy = {"energy/stored", "energy/kinetic", "power/port",
          "power/dissipation", "power/source"}
robot = {f"robot/{c}/{k}" for c in ("stiffness", "damping", "gravity")
         for k in ("y", "ydot", "force", "torque")}
assert set(rows) == named | elements | params | energy | robot, "out of date"
```

Since the log says what each element does, it is possible to look inside the controller. The plots
show the forces of the spring and the damper, and then how the torque of one motor is divided among
the elements:

```{code-cell} python
t = rows["t"].ravel()
spring = np.linalg.norm(rows["element/ctrl.reach/force"], axis=1)
damper = np.linalg.norm(rows["element/ctrl.damp/force"], axis=1)

fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
top.plot(t, spring, label="spring")
top.plot(t, damper, "--", label="damper")
top.set_ylabel("force [N]")
top.legend(loc="upper right", fontsize=18)
for element in ("reach", "damp", "gravity"):
    share = rows[f"element/ctrl.{element}/torque"][:, 2]
    bottom.plot(t, 1000 * share, label=element)
bottom.plot(t, 1000 * rows["law_torque"][:, 2], "k:", label="sum")
bottom.set_xlabel("time [s]")
bottom.set_ylabel(r"motor 2 [mN$\cdot$m]")
bottom.legend(loc="lower right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

shares = sum(rows[f"element/ctrl.{e}/torque"] for e in ("reach", "damp", "gravity"))
add_up = float(np.abs(shares - rows["law_torque"]).max())
glue("add_up", add_up, display=False)
assert add_up < 1e-12, "the shares no longer add up: rewrite"
stretch = rows["element/ctrl.reach/y"]
assert np.allclose(rows["element/ctrl.reach/force"], -300.0 * stretch)
glue("spring_start", float(spring[0]), display=False)
glue("spring_end", float(spring[-1]), display=False)
glue("damper_peak", float(damper.max()), display=False)
glue("damper_at", 1000 * float(t[np.argmax(damper)]), display=False)
glue("gravity_end", -1000 * float(rows["element/ctrl.gravity/torque"][-1, 2]),
     display=False)
glue("law_end", -1000 * float(rows["law_torque"][-1, 2]), display=False)
```

At the beginning the spring pulls with {glue:text}`spring_start:.0f` N. Then it settles at
{glue:text}`spring_end:.1f` N, because the stiffness of the arm keeps the tip a little away from the
goal. The damper works mostly during the first movement, with up to {glue:text}`damper_peak:.1f` N
after {glue:text}`damper_at:.0f` ms.

In the lower plot, the three parts add up to the torque of the motor (within {glue:text}`add_up:.0e`
N·m). At the end, {glue:text}`gravity_end:.1f` of the {glue:text}`law_end:.1f` mN·m are there only
to carry the weight of the arm.

:::{note}
Every signal always has one row per step. If a signal doesn't exist for part of the run, for example
because its controller took over later, those rows contain NaN. The same happens when the
[guard](first-controller.md#the-loop) stops the controller. In that case the log contains the zero
torque that was sent.
:::

A custom control loop can fill a log with `log.step(t=..., q=...)`.

## Save and load

`save` writes the log to a compressed NumPy file, and `RunLog.load` reads it again:

```{code-cell} python
path = log.save("reach.npz", overwrite=True)  # runs again without error
again = vmc.sim.RunLog.load(path)
again.meta["params"]["ctrl.reach.stiffness"]
```

```{code-cell} python
:tags: [remove-cell]
for name, values in rows.items():
    np.testing.assert_array_equal(again.arrays()[name], values, err_msg=name)
assert again.meta == log.meta and list(again.meta) == ["library", "start", "params"]
```

Besides the signals, the file contains `meta`, which describes the run. It contains the version of
the library, the time when the run started, and the values of all the Params at that moment. So it
is always possible to go back and see which stiffness was used, as above. If the plant has a
hardware profile in `plant.profile`, it is saved too. For a run in real time there is also `info`,
with the number of steps, the rate and the delays.

`save` doesn't overwrite an existing file, except with `overwrite=True` as here. And if it is
interrupted, it never leaves half a file.

A log can be read without the library. It is a normal NumPy archive, so `np.load("reach.npz")["q"]`
works anywhere.

## Export to CSV

To open the run in a spreadsheet or in another program, use `to_csv`. It writes one line per step
and one column per number. The columns of a vector are called `name_0`, `name_1` and so on, and
those of a matrix `name_0_0`, `name_0_1` and so on.

```{code-cell} python
log.to_csv("reach.csv")
header = open("reach.csv").readline().strip().split(",")
header[:3], len(header)
```

The CSV contains only the signals. `meta` and `info` are in the `.npz` file.

## Replay and compare

How good is the model of a robot? One way to find out is to take the torques that were sent to the
real robot, send them to the simulator, and see whether it moves in the same way. `replay` does
this, and `compare` measures the difference.

First a check. A replay on the same model that produced the run should give the same run:

```{code-cell} python
same = vmc.sim.replay(log, vmc.sim.ModelPlant(arm))
check = vmc.sim.compare(log, same, names=["motor_position", "q"])
max(entry["max"] for entry in check.values())
```

Now suppose that the log comes from the real arm, and that the model is wrong. Its joints are 30 %
stiffer than the real ones:

```{code-cell} python
stiff = helyx.add_dynamics(helyx.arm("145-145-145"),
                           stiffness=1.3 * helyx.SIM_STIFFNESS)
replayed = vmc.sim.replay(log, vmc.sim.ModelPlant(stiff))
vmc.sim.compare(log, replayed, names=["motor_position"])
```

For each signal, `compare` gives the largest difference (`max`) and the root mean square (`rms`).
This comparison is only about the angles of the motors. A log of a real arm doesn't contain `q` and
`v`, and in that case `replay` computes the starting configuration from the first angles of the
motors.

```{code-cell} python
fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
angle = rows["motor_position"][:, 0]
model = replayed.arrays()["motor_position"][:, 0]
top.plot(t, angle, label="arm")
top.plot(t, model, "--", label="model")
top.set_ylabel("motor 0 [rad]")
top.legend(loc="lower right", fontsize=18)
bottom.plot(t, model - angle)
bottom.set_xlabel("time [s]")
bottom.set_ylabel("difference [rad]");
```

```{code-cell} python
:tags: [remove-cell]
gap = vmc.sim.compare(log, replayed, names=["motor_position"])["motor_position"]
glue("true_gap", float(max(entry["max"] for entry in check.values())), display=False)
glue("gap_max", gap["max"], display=False)
glue("gap_rms", gap["rms"], display=False)
glue("travel", float(np.ptp(rows["motor_position"], axis=0).max()), display=False)
assert check["q"]["max"] < 1e-9 and gap["max"] > 1e3 * check["q"]["max"]
assert np.abs(model).max() < np.abs(angle).max()  # the model turns less
```

With the correct model the largest difference was {glue:text}`true_gap:.0e`. With the wrong one the
arm is held back by its stiffer joints, and the motors turn up to {glue:text}`gap_max:.2f` rad less
({glue:text}`gap_rms:.2f` rad RMS), on a movement of {glue:text}`travel:.1f` rad. A difference like
this shows what to correct. [The hanging arm](../examples/hanging-arm.md) shows how to find the
stiffness and the damping from recorded runs.

## Runs from a configuration file

Experiments described in [configuration files](configurations.md) can save every run automatically.
Add these lines to the section `experiment`:

```{literalinclude} run-settings.yaml
:language: yaml
```

`name` is the name of the log, and without it the starting time is used. `folder` is relative to the
configuration file. `record` lists the groups of signals to add.

To try it, download
[reach.yaml](https://github.com/CREATE-Lab-EPFL/VirtualModelControl/blob/main/docs/tutorials/reach.yaml)
and
[run-settings.yaml](https://github.com/CREATE-Lab-EPFL/VirtualModelControl/blob/main/docs/tutorials/run-settings.yaml)
into the folder where the code runs. The next piece of code adds these lines to the end of
`reach.yaml`, and runs the result:

```{code-cell} python
:tags: [remove-cell]
import pathlib

pathlib.Path("logs/walk.npz").unlink(missing_ok=True)  # left by an earlier build
```

```{code-cell} python
from pathlib import Path

settings = Path("run-settings.yaml").read_text()
Path("walk.yaml").write_text(Path("reach.yaml").read_text() + settings)
experiment = vmc.config.load("walk.yaml")
walk = experiment.run()
sorted(path.name for path in Path("logs").iterdir())
```

A second run gives a `FileExistsError`, and nothing moves. This is on purpose, because otherwise a
finished run could be lost by mistake. To replace the old file, write `overwrite: true` in the
settings.

The log also contains the configuration it started from. If the file has changed since then, the
original experiment can still be recovered:

```{code-cell} python
Path("again.yaml").write_text(walk.meta["configuration"])
before = vmc.config.load("again.yaml")  # the experiment of the log
```

```{code-cell} python
:tags: [remove-cell]
assert before.to_dict() == experiment.to_dict()
```

In this experiment the goal moves, and at 4 s a gentler controller starts to take over, which takes
one second. Both are in the log:

```{code-cell} python
saved = vmc.sim.RunLog.load("logs/walk.npz")
walked = saved.arrays()
time = walked["t"].ravel()

fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
top.plot(time, 100 * walked["param/ctrl.reach.goal"][:, 0])
top.set_ylabel("goal $x$ [cm]")
for name in ("ctrl", "gentle"):
    force = np.linalg.norm(walked[f"element/{name}.reach/force"], axis=1)
    bottom.plot(time, force, label=name)
bottom.set_xlabel("time [s]")
bottom.set_ylabel("spring force [N]")
bottom.legend(loc="upper left", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
first = np.isfinite(walked["element/ctrl.reach/force"][:, 0])
second = np.isfinite(walked["element/gentle.reach/force"][:, 0])
assert (first ^ second).all() and not (first & second).any()
assert np.isnan(walked["param/ctrl.reach.goal"][second]).all()
glue("handover", float(time[second][0]), display=False)
glue("peak", float(np.linalg.norm(walked["element/ctrl.reach/force"][first],
                                  axis=1).max()), display=False)
```

The log follows the first controller until {glue:text}`handover:.1f` s, when the change is complete,
and the gentle one from then on. The first spring pulls with up to {glue:text}`peak:.0f` N, while
the gentle one always stays small.
