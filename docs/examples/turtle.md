---
file_format: mystnb
kernelspec:
  name: python3
keywords: crawl, gait, locomotion, oscillator
---

# Turtle: two cranks and a virtual flywheel

The turtle robot crawls by turning two cranks, and the two have to stay in step. In this example a
*virtual flywheel* does it, a wheel that exists only in the controller, and that both cranks follow.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The robot

The turtle has a crank on the left and one on the right, each with its own motor. (There is a third
motor, for an actuator with variable stiffness. It is controlled in position, so it isn't part of
this controller.) The model `turtle.robot()` contains only the two angles of the cranks, $q$ =
(left, right), in radians. It has no geometry and no masses.

The flywheel has its own angle $\varphi$ and its own inertia, and the controller simulates it while
it runs. Each crank is connected to it with a spring and a damper. The left crank follows the angle
$\varphi$, and the right crank follows $\varphi - \delta$, so $\delta$ decides how far behind it is.
A regulator brings the flywheel to the desired speed $\bar\omega$, and a constant torque can be
added to both cranks.

```{code-cell} python
:tags: [remove-input]
from schematics import turtle as schematic
schematic.figure();
```

When both angles increase, both cranks turn forward. The right motor is mounted as in a mirror, so
its sign is −1. On the real robot, multiply both the readings and the commands by
`turtle.MOTOR_SIGNS` (see [Conventions](../concepts/conventions.md)).

The arguments of `turtle.controller` set all the parameters of the controller. The defaults are only
a starting point, and haven't been tuned:

```{code-cell} python
:tags: [remove-input]
from IPython.display import Markdown
from virtualmodelcontrol.robots import turtle

params = turtle.controller(turtle.robot()).params
meanings = {  # keyword: (the Param it sets, its meaning)
    "stiffness": ("spring_left.stiffness", "$K$, the spring from each crank to the flywheel"),
    "damping": ("damper_left.damping", "$C$, the damper beside each spring"),
    "inertia": ("flywheel.inertance", "$J_v$, inertia of the flywheel"),
    "flywheel_damping": ("drive.gain", "$b_v$, gain of the speed regulator"),
    "speed": ("drive.speed", r"$\bar\omega$, the speed it drives the flywheel to"),
    "phase": ("spring_right.phase", r"$\delta$, how far the right crank runs behind"),
    "ramp_time": ("drive.ramp_time", r"time to ramp $\bar\omega$ up from zero"),
    "torque_bias": ("bias.force", r"$\tau_b$, a constant torque on both cranks"),
}
rows = ["| Keyword | Default | Unit | Meaning |", "|---|---|---|---|"]
for key, value in turtle.DEFAULTS.items():
    name, meaning = meanings[key]
    unit = params[name].unit.replace("*", "·").replace("^2", "²")
    rows.append(f"| `{key}` | {value:g} | {unit} | {meaning} |")
Markdown("\n".join(rows))
```

## Simulate the cranks

Since the model has no masses, the simulation adds an inertia and some friction to the cranks, with
values that are only examples. They belong to the robot, so the simulator uses them and the
controller doesn't. The speed is higher than the default, with half a turn between the two cranks.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import turtle

robot = turtle.robot()
cranks = robot.joint([0, 1])
robot.add("inertia", vmc.Inertance(cranks, 1e-3))  # [kg·m²]
robot.add("friction", vmc.LinearDamper(cranks, 1e-2))  # [N·m·s/rad]

ctrl = turtle.controller(robot, speed=2.0, phase=np.pi, ramp_time=1.0)
system = vmc.VirtualMechanismSystem(robot, ctrl)
controller = vmc.VMCController(vmc.compile(system))
plant = vmc.sim.ModelPlant(robot)
z0 = turtle.initial_state(plant.read())
clock = vmc.sim.SimClock(dt=1 / turtle.CONTROL_RATE)
log = vmc.sim.run(plant, controller, clock, T=8.0, z0=z0)
```

`initial_state` puts the flywheel at the angle of the left crank, with zero speed. The log contains
the angle and the speed of the flywheel as `z`, and the angles of the cranks as `q`:

```{code-cell} python
rows = log.arrays()
t, q, z = rows["t"].ravel(), rows["q"], rows["z"]

fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
top.plot(t, q[:, 0], label="left crank")
top.plot(t, q[:, 1], label="right crank")
top.plot(t, z[:, 0], "--", label="flywheel")
top.set_ylabel("angle [rad]")
top.legend()
bottom.plot(t, q[:, 0] - q[:, 1], label="left minus right")
bottom.axhline(np.pi, color=viz.PALETTE[9], ls="--", label="commanded")
bottom.set_xlabel("time [s]")
bottom.set_ylabel("phase [rad]")
bottom.legend();
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

p = system.params
b, w, c = (float(np.ravel(p[n].value)[0])
           for n in ("ctrl.drive.gain", "ctrl.drive.speed", "turtle.friction.damping"))
off = np.abs(q[:, 0] - q[:, 1] - np.pi) > 0.02 * np.pi
glue("settled", float(t[np.flatnonzero(off)[-1] + 1]), display=False)
glue("speed", float(z[-1, 1]), display=False)
glue("commanded", w, display=False)
glue("predicted", b * w / (b + 2 * c), display=False)
```

At the beginning the two cranks have the same angle. The spring pulls the right one back by half a
turn. It goes too far, swings a little, and after about {glue:text}`settled:.1f` s it stays half a
turn behind the left one, as requested. The left crank follows the flywheel so well that the two
lines coincide.

The flywheel turns at {glue:text}`speed:.2f` rad/s and not at {glue:text}`commanded:.0f`. The reason
is the friction $c$ of the two cranks, which slows the flywheel down through the springs. The
regulator and the friction are in equilibrium when $b_v(\bar\omega - \omega) = 2c\,\omega$, and this
gives {glue:text}`predicted:.2f` rad/s.

## Animate

The robot has no geometry, so `animate` doesn't know how to draw it. The function `draw` does it,
with a bar for each crank and a disc for the flywheel. `limits` chooses the visible part of the
plane.

```{code-cell} python
:tags: [remove-output]
def bar(ax, x, angle, **style):
    ax.plot([x, x + 0.6 * np.cos(angle)], [0, 0.6 * np.sin(angle)],
            solid_capstyle="round", **style)

def draw(ax, row):
    ax.set_axis_off()
    for x, angle, name in zip((-1.6, 1.6), row["q"], turtle.CRANKS):
        ax.add_patch(plt.Circle((x, 0), 0.6, fill=False, ec="0.7", ls="--"))
        bar(ax, x, angle, color=viz.PALETTE[3], lw=6)
        ax.text(x, -0.8, name, ha="center", va="top")
    ax.add_patch(plt.Circle((0, 0), 0.6, color=viz.PALETTE[5], alpha=0.35))
    bar(ax, 0.0, row["z"][0], color=viz.PALETTE[3], lw=3)
    ax.text(0, -0.8, "flywheel", ha="center", va="top")

viz.animate(robot, log, "turtle.mp4", draw=draw,
            limits=((-2.3, 2.3), (-1.1, 0.7)), figsize=(6.4, 3.2))
```

```{video} turtle.mp4
:caption: The two cranks follow the virtual flywheel (middle), the right one half a turn behind.
```

Here the cranks turn in the air. `turtle.crawler()` gives the turtle a simple body that lies on the
ground, with friction under its feet, to simulate how it crawls. Its numbers are only an example,
and haven't been measured on the real robot.
