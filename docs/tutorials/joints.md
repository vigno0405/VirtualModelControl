---
file_format: mystnb
kernelspec:
  name: python3
keywords: rail, rotary, prismatic, coupling, mass
---

# Joints and bodies

[Build a robot](build-a-robot.md) used only joints that turn. A `SerialChain` can have other kinds
too, which describe things that don't look like a robot arm: an object that flies, a ball joint, a
cart on a rail. This tutorial throws a brick in the air and slides a bead along a wire. In both
cases the correct motion is known from physics, so the result can be checked.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.models import SerialChain
```

## Joints with more coordinates

There are seven kinds of joints. Each takes one or more entries of the configuration $q$:

| Joint | Coordinates | Motion |
|---|---|---|
| `"revolute"` | 1 | It turns about its axis |
| `"prismatic"` | 1 | It slides along its axis |
| `("helical", pitch)` | 1 | It turns and slides together, like a screw, by `pitch` [m/rad] |
| `"spherical"` | 3 | It turns in any direction about a point (a rotation vector) |
| `"free"` | 6 | It moves and turns freely (a translation, then a rotation vector) |
| `"floating"` | 7 | The same, but it can turn any number of times (a translation, then a unit quaternion) |
| `("rail", waypoints)` | 1 | It slides along a smooth curve through the waypoints |

The last four have no axis, so `None` takes its place.

The first example throws a brick. It is connected to the ground by a `"free"` joint, which means
that it isn't connected at all. The brick is described with four point masses at its corners, and
thrown up with some spin:

```{code-cell} python
corners = {"a": [0.2, 0.0, 0.0], "b": [0.0, 0.1, 0.0],
           "c": [0.0, 0.0, 0.3], "d": [-0.1, -0.1, -0.1]}
mass = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 1.5}  # [kg]
brick = vmc.Mechanism("brick", model=SerialChain(
    ["free"], axes=[None], points=[[0, 0, 0]],
    sites={name: (1, c) for name, c in corners.items()}))
# the Param that Gravity reads
brick.add_param(vmc.Param("gravity", [0.0, 0.0, -9.81], unit="m/s^2"))
for name, m in mass.items():
    brick.add(f"m_{name}", vmc.PointMass(brick.point(name), m))
brick.add("gravity", vmc.Gravity(brick))

v0 = [0.5, 0.0, 2.0, 3.0, -2.0, 1.0]  # the translation rate, the spin
plant = vmc.sim.ModelPlant(brick, v0=v0, max_step=1e-4)
kin = vmc.Kinematics(brick)
times, path, tip = [], [], []
for _ in range(60):
    plant.advance(0.01)
    times.append(plant.t)
    path.append(sum(m * kin.position(plant.q, n)
                    for n, m in mass.items()) / sum(mass.values()))
    tip.append(kin.position(plant.q, "c"))
path, tip, times = np.array(path), np.array(tip), np.array(times)
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

com0 = sum(m * np.array(corners[n]) for n, m in mass.items()) / sum(mass.values())
start = np.array(v0[:3]) + np.cross(v0[3:], com0)  # the center's speed
fall = com0 + np.outer(times, start) + 0.5 * np.outer(times**2, [0, 0, -9.81])
error = np.abs(path - fall).max()
assert error < 1e-3 and np.linalg.norm(plant.q[3:]) > 1.0
glue("error", float(1e3 * error), display=False)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
ax.plot(path[:, 0], path[:, 2], label="center of mass")
ax.plot(tip[:, 0], tip[:, 2], label="corner c")
ax.set_xlabel("x [m]")
ax.set_ylabel("z [m]")
ax.legend();
```

The corner goes around in a complicated way, but the center of mass follows a simple parabola, like
a stone. The difference from the exact parabola is only {glue:text}`error:.2f` mm. This is the
expected result, because the only force is gravity, and the spin doesn't change how the center of
mass falls.

A `"free"` joint describes the orientation with a rotation vector, and this works until the body has
made a full turn. If it keeps spinning, use a `"floating"` joint, which uses a quaternion. Note that
$q$ then has seven entries while the velocity has six, three for the translation and three for the
angular velocity in the axes of the body. Here is the same brick with a spin of 15 rad/s:

```{code-cell} python
spinner = vmc.Mechanism("spinner", model=SerialChain(
    ["floating"], axes=[None], points=[[0, 0, 0]],
    sites={name: (1, c) for name, c in corners.items()}))
for name, m in mass.items():
    spinner.add(f"m_{name}", vmc.PointMass(spinner.point(name), m))

plant = vmc.sim.ModelPlant(spinner, v0=[0, 0, 0, 0, 15.0, 0], max_step=1e-4)
rate = []
for _ in range(50):
    plant.advance(0.02)
    rate.append(np.linalg.norm(plant.v[3:]))
plant.q.size, plant.v.size
```

```{code-cell} python
:tags: [remove-cell]
turns = np.sum(rate) * 0.02 / (2 * np.pi)
assert turns > 2 and abs(np.linalg.norm(plant.q[3:]) - 1) < 1e-12
glue("turns", float(turns), display=False)
```

In one second it turned {glue:text}`turns:.1f` times, and its quaternion still has length one.

Four masses at the corners are a simple way to describe a brick, but for a real object the known
quantities are usually the mass and the inertia. In this case use a `PointMass` at the center of
mass, and a `RotationalInertia` on the `FrameRotation` of the body. The inertia can be a 3 by 3
matrix in the axes of the body, or its three principal moments.

To see that it is the same thing, compute the inertia of the four corners, build a second brick with
it, and give both the same spin:

```{code-cell} python
names = list(corners)
weights = np.array([mass[n] for n in names])  # [kg]
r = np.array([corners[n] for n in names])
center = weights @ r / weights.sum()  # [m]
inertia = sum(mk * (x @ x * np.eye(3) - np.outer(x, x))
              for mk, x in zip(weights, r - center))  # [kg·m²]

def rigid_brick():
    """A floating brick that turns about its center of mass."""
    sites = {n: (1, c) for n, c in corners.items()}
    sites["center"] = (1, center)
    chain = SerialChain(["floating"], axes=[None], points=[center],
                        sites=sites)
    return vmc.Mechanism("brick", model=chain)

corner_masses, rigid = rigid_brick(), rigid_brick()
for n in names:
    point = corner_masses.point(n)
    corner_masses.add(f"m_{n}", vmc.PointMass(point, mass[n]))
rigid.add("mass", vmc.PointMass(rigid.point("center"), weights.sum()))
rigid.add("spin", vmc.RotationalInertia(
    vmc.FrameRotation(rigid.model, "center"), inertia))

spins = {}
for name, robot in (("four corners", corner_masses), ("one body", rigid)):
    plant = vmc.sim.ModelPlant(robot, v0=[0, 0, 0, 3.0, 12.0, -2.0],
                               max_step=1e-4)
    spin = []
    for _ in range(40):
        plant.advance(0.025)
        spin.append(plant.v[3:].copy())
    spins[name] = np.array(spin)
```

```{code-cell} python
:tags: [remove-cell]
error = np.abs(spins["four corners"] - spins["one body"]).max()
assert error < 1e-6 and np.ptp(spins["one body"][:, 0]) > 1.0
glue("rigid_error", float(error), display=False)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
time = 0.025 * np.arange(1, 41)
for i, axis_name in enumerate("xyz"):
    line, = ax.plot(time, spins["four corners"][:, i], label=f"$\\omega_{axis_name}$")
    ax.plot(time[::2], spins["one body"][::2, i], "o", color=line.get_color())
ax.set_xlabel("time [s]")
ax.set_ylabel("angular velocity [rad/s]")
ax.legend();
```

The lines are the brick with four corners and the dots the one with mass and inertia. They turn in
the same way, with a difference of {glue:text}`rigid_error:.0e` rad/s.

## A rail along a path

A rail makes a body slide along a curve. The curve is given by some points along it, the waypoints,
and the library passes a smooth line through them (a natural cubic spline). The coordinate $s$ says
where the body is, from 0 at the first waypoint to 1 at the last. The waypoints are in the frame of
the joint before the rail, and they are `design` [Params](parameters.md), so the shape of the curve
can be optimized.

There are two things to pay attention to. The coordinate advances by the same amount from each
waypoint to the next, so put them at about the same distance from each other. And the body starts
where its site is at $q = 0$, so put the site at the first waypoint.

The example is a bead on a circular wire. It should swing exactly like a pendulum. The wire is
longer than the bead needs, because near its ends the spline becomes straight:

```{code-cell} python
radius = 0.5  # [m]
phi = np.linspace(-1.75, 1.75, 17)  # the angle along the wire [rad]
wire = np.column_stack([radius * np.sin(phi), 0 * phi,
                        radius * (1 - np.cos(phi))])
bead = vmc.Mechanism("bead", model=SerialChain(
    [("rail", wire)], axes=[None], points=[[0, 0, 0]],
    sites={"bead": (1, wire[0])}))  # at the first waypoint when s = 0
bead.add_param(vmc.Param("gravity", [0.0, 0.0, -9.81], unit="m/s^2"))
bead.add("mass", vmc.PointMass(bead.point("bead"), 0.5))
bead.add("gravity", vmc.Gravity(bead))

start = 0.8  # [rad] from the bottom of the wire
plant = vmc.sim.ModelPlant(
    bead, q0=[(start + phi[-1]) / (2 * phi[-1])], max_step=1e-4)
kin = vmc.Kinematics(bead)
times, angle = np.linspace(0, 2, 81), []
for t in times:
    plant.advance(t - plant.t)
    x, _, z = kin.position(plant.q, "bead")
    angle.append(np.arctan2(x, radius - z))
```

The comparison is with the equation of a pendulum, $\ddot\varphi = -(g/R) \sin\varphi$:

```{code-cell} python
from scipy.integrate import solve_ivp

exact = solve_ivp(lambda t, y: [y[1], -9.81 / radius * np.sin(y[0])],
                  (0, 2), [start, 0.0], t_eval=times, rtol=1e-10)
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

error = np.abs(angle - exact.y[0]).max()
assert error < 2e-3 and np.ptp(exact.y[0]) > 1.0
glue("rail_error", float(1e3 * error), display=False)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
ax.plot(times, exact.y[0], label="pendulum")
ax.plot(times[::3], np.array(angle)[::3], "o", label="bead on the rail")
ax.set_xlabel("time [s]")
ax.set_ylabel("angle from the bottom [rad]")
ax.legend();
```

After two seconds the bead and the pendulum still agree within {glue:text}`rail_error:.1f` mrad.

The chain can continue after a rail, and the next joint rides on it. A revolute joint, for example,
gives a pendulum hanging from a cart. For a rail that pulls a robot along a path, see [A cart on a
rail](coordinates.md#a-cart-on-a-rail).
