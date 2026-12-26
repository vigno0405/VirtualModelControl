---
file_format: mystnb
kernelspec:
  name: python3
keywords: simulator, physics engine, MJCF, viewer, contact, object, Franka, URDF, push
---

# Simulate in MuJoCo

The simulator of the library, `ModelPlant`, simulates a robot and the surfaces that it touches. It
is enough to tune most controllers. But what if the robot has to push an object that moves, or if
the scene already exists for another simulator?

For these cases there is [MuJoCo](https://mujoco.org), a simulator for robots and contacts.
`MujocoPlant` puts a MuJoCo model in the place of `ModelPlant`, and the controller, the run loop and
the figures stay the same. This tutorial first compares the two simulators, and then pushes a box.

MuJoCo is optional, and is installed with `pip install virtualmodelcontrol[mujoco]`.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## The same controller in two simulators

The robot is the Franka arm of [Load a robot from its URDF](urdf.md), with its hand. The controller
pulls the point between the fingertips, `tcp`, to a goal and keeps the hand pointing down. The goal
is a [`Ref`](coordinates.md), so that it can move later:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from scipy.spatial.transform import Rotation
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import franka

arm = franka.arm(hand=True)
kin = vmc.Kinematics(arm)
tcp, joints = arm.point("tcp"), arm.joint(slice(None))
goal = vmc.Ref("goal", value=[0.36, 0.0, 0.05], unit="m")
down = Rotation.from_matrix(kin.rotation(franka.HOME, "tcp")).as_rotvec()
tilt = vmc.OrientationError(arm.model, "tcp", goal=down)

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.TanhSpring(tcp - goal, 2000.0, 40.0))
ctrl.add("point_down", vmc.LinearSpring(tilt, 40.0))
ctrl.add("damp", vmc.LinearDamper(joints, [12, 12, 12, 12, 1, 0.5, 0.02]))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))
```

`MujocoPlant` takes the URDF, as a path or as text, and is used exactly as a `ModelPlant`:

```{code-cell} python
clock = vmc.sim.SimClock(dt=0.001)
plants = {
    "ModelPlant": vmc.sim.ModelPlant(arm, q0=franka.HOME),
    "MujocoPlant": vmc.sim.MujocoPlant(franka.urdf(hand=True),
                                       q0=franka.HOME),
}
fig, ax = plt.subplots()
runs = {}
for (name, plant), style in zip(plants.items(), ("-", "--")):
    log = vmc.sim.run(plant, controller, clock, T=1.5)
    runs[name] = log.arrays()
    height = [kin.position(q, "tcp")[2] for q in runs[name]["q"]]
    ax.plot(runs[name]["t"], height, style, label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("height of the hand [m]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
def compare(a, b):  # the largest and the last distance of the hands [mm]
    gap = [np.linalg.norm(kin.position(x, "tcp") - kin.position(y, "tcp"))
           for x, y in zip(a["q"], b["q"], strict=True)]
    return 1000 * max(gap), 1000 * gap[-1]


smooth = vmc.sim.MujocoPlant(franka.urdf(hand=True), q0=franka.HOME)
smooth.model.dof_frictionloss[:] = 0.0
smooth = vmc.sim.run(smooth, controller, clock, T=1.5).arrays()
with_friction, _ = compare(runs["ModelPlant"], runs["MujocoPlant"])
without, _ = compare(runs["ModelPlant"], smooth)
assert without < 0.25 * with_friction < 10, (without, with_friction)
glue("gap", float(with_friction), display=False)
glue("smooth", float(without), display=False)
```

The two motions are almost the same, with at most {glue:text}`gap:.0f` mm between the hands. Most of
this comes from the dry friction of the joints, 0.2 N·m in this URDF. MuJoCo simulates it, and the
library doesn't. When it is switched off, with `plant.model.dof_frictionloss[:] = 0`, the distance
falls to {glue:text}`smooth:.1f` mm. So the masses, the inertias and the geometry of the two
simulators agree, although each of them reads the URDF with its own code.

## Add objects

`MujocoPlant.scene` turns the URDF into an `MjSpec`, which is MuJoCo's description of a scene.
There, [any object of MuJoCo](https://mujoco.readthedocs.io/en/stable/programming/modeledit.html)
can be added. This one gets a floor and a box of 0.5 kg that can move freely:

```{code-cell} python
import mujoco

scene = vmc.sim.MujocoPlant.scene(franka.urdf(hand=True))
floor, cube = mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_BOX
scene.worldbody.add_geom(type=floor, size=[1.0, 1.0, 0.1])
half = np.array([0.05, 0.10, 0.06])  # [m], half of each side
box = scene.worldbody.add_body(name="box", pos=[0.50, 0.0, half[2]])
box.add_freejoint()
box.add_geom(type=cube, size=half, mass=0.5);  # [kg]
```

The controller sees only the joints of the arm, listed with `joints=`. The box is part of the world.
To have its position in the log as well, a small subclass adds it to what the plant reads. The same
works for everything that MuJoCo computes, for example a force sensor:

```{code-cell} python
class Table(vmc.sim.MujocoPlant):
    def read(self):
        seen = super().read()
        seen.set("box", self.data.body("box").xpos)  # [m]
        return seen


plant = Table(scene, joints=arm.model.joint_names, q0=franka.HOME)
down_run = vmc.sim.run(plant, controller, clock, T=2.0)  # behind the box
controller.set({"ctrl.reach.goal": [0.60, 0.0, 0.05]})  # through it
push = vmc.sim.run(plant, controller, clock, T=2.0)
```

The hand first comes down behind the box. Then the goal jumps to the other side, and the hand pushes
the box along:

```{code-cell} python
rows = push.arrays()
hand = np.array([kin.position(q, "tcp")[0] for q in rows["q"]])
t = rows["t"] - rows["t"][0]
fig, ax = plt.subplots()
ax.plot(t, hand, label="hand")
ax.plot(t, rows["box"][:, 0], label="center of the box")
ax.set_xlabel("time [s]")
ax.set_ylabel("$x$ [m]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
moved = 100 * (rows["box"][-1, 0] - rows["box"][0, 0])
assert moved > 5 and abs(rows["box"][-1, 1]) < 0.02
glue("moved", float(moved), display=False)
```

```{code-cell} python
:tags: [remove-output]
def draw_box(ax, row):
    corner = row["box"][[0, 2]] - half[[0, 2]]
    ax.add_patch(plt.Rectangle(corner, 0.10, 0.12, color="0.6"))
    ax.axhline(0.0, color="k", lw=2)


viz.animate(arm, push, "mujoco.mp4", draw=draw_box, trace="tcp",
            limits=((-0.15, 0.85), (-0.05, 0.75)))
```

```{video} mujoco.mp4
:caption: The hand pushes a box of 0.5 kg over the floor, simulated by MuJoCo. The controller doesn't know that the box exists.
```

The box moves by {glue:text}`moved:.0f` cm. The spring doesn't know anything about it. It pulls the
hand, and the hand pushes what it finds.

## The window of MuJoCo

On a computer with a screen, MuJoCo can show the scene in 3D while it runs. A simulation is usually
faster than the real time, so this loop waits at every step:

```python
import time

with plant.viewer():
    controller.reset(plant.t, plant.read())
    start = time.time() - plant.t
    while plant.t < 20.0:
        plant.write(controller.step(plant.t, plant.read()))
        plant.advance(0.001)
        time.sleep(max(0.0, start + plant.t - time.time()))
```

With the mouse, the objects and the arm can be pulled while the controller works. This is a quick
way to feel how stiff a controller is.

## Good to know

- **Other formats.** `MujocoPlant` also takes a scene in MuJoCo's own format (MJCF), as a path or as
  text, and an `MjModel` that is already loaded. The names in `joints=` say which joints belong to
  the robot, in the order of $q$. The robot of the controller has to be the same robot, for example
  loaded from its URDF.
- **Torques.** The commands act directly on the joints, and the actuators of the scene are switched
  off. MuJoCo doesn't limit the torques. An output stage does, or a barrier of a [safety
  filter](safety.md).
- **Shapes.** Meshes are not loaded, so the robot touches the world with the simple shapes of its
  URDF (spheres, cylinders and boxes). The FR3 has them for every link. The robot doesn't collide
  with itself.
- **Time step.** It is the one of the model (2 ms by default), shortened when the control period is
  shorter. `max_step` sets a smaller one. Stiff contacts need it.
- **Everything else** is in `plant.model` and `plant.data`, exactly as MuJoCo documents them.

## Where to go next

- [The Franka and an obstacle](../examples/franka.md) uses MuJoCo with the safety filter.
- [Contact](contact.md) explains the contacts of the library's own simulator.
- [Run logs](run-logs.md) shows how to save a run and compare it with another.
