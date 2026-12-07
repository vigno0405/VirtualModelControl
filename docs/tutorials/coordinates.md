---
file_format: mystnb
kernelspec:
  name: python3
keywords: points, distances, positions, orientation
---

# Coordinates

A virtual spring needs two things: a place to be attached, and a stiffness. This tutorial is about
the first. It starts with simple points of a soft arm, combines them into new quantities, and ends
with a cart that runs along a rail and pulls the arm behind it. [Components](components.md) then
shows what can be attached.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Points and joints

A coordinate is any quantity that a component can act on. The simplest ones come directly from the
robot. They are the points of its body, and the entries of its configuration $q$.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.arm("145-145-145")
tip = arm.point(s=1.0)  # the tip, 3 entries [m]
middle = arm.point(s=0.5)  # halfway along the arm
segment1 = arm.joint(slice(0, 3))  # the first segment's q, 3 entries [m]
tip, middle, segment1
```

On a soft arm, `s` says how far along the arm the point is, from 0 at the base to 1 at the tip. It
is measured on the arm at rest, so `s=0.5` is always the same piece of material, even if a segment
stretches. Rigid robots and hands have names for their points, as in `finger.point("tip")` or
`hand.point("index/tip")`. For a point close to one of these, `offset=` moves it within the same
frame.

## New coordinates from old ones

A spring is rarely attached directly to a point. More often it acts on the difference between the
point and a goal, on the distance between two points, or only on the vertical part of a motion. All
of these are combinations of coordinates, and the library computes their exact derivatives.

```{code-cell} python
goal = vmc.Ref("goal", value=[0.1, 0.0, 0.40])  # a goal [m]
reach = tip - goal  # where the tip is, minus where it should be
height = vmc.Projection(reach, [0.0, 0.0, 1.0])  # along z only
distance = vmc.Norm(middle - tip)  # [m]
wall = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, 0.45])
for c in (reach, height, distance, wall, reach[0], vmc.Stack(tip, middle)):
    print(c)
```

Some of these are vectors and others are a single number. `height`, for example, is a single number,
and a spring attached to it pulls only along $z$. `wall` is the distance from a plane, with a sign
that says on which side the point is. `PlaneDistance` and `SphereDistance` are also used for
[contacts](contact.md).

For a spring or a damper that works along one direction only, there are also ready-made ones, such
as `vmc.ConstrainedLinearSpring(reach, k, normal=n)`.

A few more things are useful to know:

- Coordinates can also be added. `tip + [0.0, 0.0, 0.05]` is the point 5 cm above the tip.
- The goal can be a plain list, as in `tip - [0.1, 0.0, 0.40]`. It can still be moved while the
  robot runs. It becomes a parameter called `ref`, so for a component called `reach` its name is
  `reach.ref` (see [Parameters](parameters.md)).
- For anything else, `vmc.Custom` turns a function into a coordinate. The function is written with
  CasADi operations, as explained in [Extend the library](extend.md).

## Virtual states

So far every coordinate belonged to the robot. But the controller can also have moving parts of its
own, which exist only in the computer. It is created with `add_state`, needs a virtual mass (an
*inertance*), and is connected to the robot with springs and dampers. Here a virtual point is tied
to the tip of the arm and follows it:

```{code-cell} python
ctrl = vmc.Mechanism("ctrl")
follower = ctrl.add_state("follower", dim=3, unit="m",
                          initial=[0.0, 0.0, 0.435])  # the tip at rest
ctrl.add("mass", vmc.Inertance(follower, 0.05))  # [kg]
ctrl.add("tether", vmc.LinearSpring(tip - follower, 25.0))  # [N/m]
ctrl.add("drag", vmc.LinearDamper(follower, 0.5))  # [N·s/m]
law = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))
law.z0  # the initial state: positions, then velocities
```

At every step the controller computes how this point moves, as if it were a real mass pulled by the
spring and slowed down by the damper. The spring also pulls the tip in the opposite direction. The
arm feels as if it were dragging a small weight on an elastic band.

## A cart on a rail

A virtual state is only a number, or a few numbers. To give it a shape in space, it can move another
model. In this example the other model is a [rail](joints.md#a-rail-along-a-path): a curve in front
of the arm, with a cart that runs along it. A spring ties the tip of the arm to the cart. Wherever
the cart goes along the curve, the tip is pulled after it.

In the code below, `("rail", curve)` is a joint that slides along a smooth curve through the points
in `curve`, and the site `"cart"` is the point that rides on it.
`vmc.FramePoint(rail, "cart", q=...)` is then the position of the cart in space. [Joints and
bodies](joints.md) explains these models. This example uses the arm that points up
(`"290-145-145"`). It is 0.58 m long, and the curve is an arc with a radius of 0.57 m around its
base.

The argument `q` says where the cart is on the rail, and there are several ways to decide it:

- With a virtual state, as above, the cart is free and the tip drags it along.
- With a `vmc.Ref`, the cart stays at a given place, and `controller.set` moves it.
- With a function of time, built from `vmc.Time()`, the cart follows a motion decided in advance.

The example uses the last one. The cart waits for 1.5 s, and then moves smoothly from one end to the
other in 4 s:

```{code-cell} python
import casadi as ca
from virtualmodelcontrol.models import SerialChain

arm_up = helyx.add_dynamics(helyx.arm("290-145-145"))  # points up
angle = np.linspace(-0.3, 0.3, 7)  # an arc about the base [rad]
curve = 0.57 * np.column_stack([np.sin(angle), 0 * angle, np.cos(angle)])
rail = SerialChain([("rail", curve)], axes=[None], points=[[0, 0, 0]],
                   sites={"cart": (1, curve[0])})  # at the first point

def ramp(t):  # 0 until 1.5 s, then 0 to 1 smoothly in 4 s
    u = ca.fmin(ca.fmax((t - 1.5) / 4.0, 0.0), 1.0)
    return 3 * u**2 - 2 * u**3

cart = vmc.FramePoint(rail, "cart", q=vmc.Custom(ramp, [vmc.Time()], dim=1))
tip_up = arm_up.point(s=1.0)
follow = vmc.Mechanism("follow")
follow.add("tie", vmc.LinearSpring(tip_up - cart, 600.0))  # [N/m]
follow.add("damp", vmc.LinearDamper(tip_up, 5.0))  # [N·s/m]
follow.add("gravity", vmc.GravityCompensation(arm_up))
system = vmc.VirtualMechanismSystem(arm_up, follow)
controller = vmc.VMCController(vmc.compile(system))

plant = vmc.sim.ModelPlant(arm_up)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(1 / 330), T=6.5)
rows = log.arrays()
kin = vmc.Kinematics(arm_up)
tip_path = np.array([kin.position(q, 1.0) for q in rows["q"]])
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

along = vmc.Kinematics(rail)
points = np.array([along.position([u], "cart") for u in np.linspace(0, 1, 200)])
away = np.array([np.linalg.norm(points - p, axis=1).min() for p in tip_path])
settled = np.ravel(rows["t"]) > 2.0  # the tip has caught up with the cart
assert away[settled].max() < 0.04 and np.ptp(tip_path[:, 0]) > 0.25
glue("rail_away", float(100 * away[settled].max()), display=False)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
ax.plot(points[:, 0], points[:, 2], "--", label="rail")
ax.plot(tip_path[:, 0], tip_path[:, 2], label="tip")
ax.set_xlabel("x [m]")
ax.set_ylabel("z [m]")
ax.set_aspect("equal")
ax.legend(fontsize=18);
```

At the beginning the tip has to catch up with the cart. After that it stays within
{glue:text}`rail_away:.1f` cm of the curve.

The curve isn't chosen at random. The arm can bend a lot but hardly stretches, so it can follow only
a curve that is about as far from its base as the arm is long.

A goal can move in the same way, without any rail. `vmc.Custom(f, [vmc.Time()], dim=3)` is a point
that follows a function $f(t)$. A damper on the difference between the tip and this point damps the
motion relative to the moving goal.
