---
file_format: mystnb
kernelspec:
  name: python3
keywords: >-
  FR3, Franka Research 3, Panda, CBF, control barrier function, safety filter, obstacle, repulsor,
  MuJoCo
---

# Franka: past an obstacle

In this example a Franka arm moves from one side of an obstacle to the other. A spring pulls it
straight to the goal, and alone it hits the obstacle. Repulsors along the whole arm could keep it
away, but their strength is difficult to choose. Here a [safety filter](../tutorials/safety.md)
chooses it at every step, and the arm goes around the obstacle. The world is simulated by
[MuJoCo](../tutorials/mujoco.md), which has its own model of the robot, so the filter is tested on
something slightly different from what it knows.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## The controller

The arm is the FR3, a robot with seven joints controlled in torque. The spring pulls the flange with
at most 30 N. The goal starts on the right of the robot ($y < 0$):

```{code-cell} python
import mujoco
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety, viz
from virtualmodelcontrol.robots import franka

arm = franka.arm()
kin = vmc.Kinematics(arm)
flange, joints = arm.point("flange"), arm.joint(slice(None))
right, left = [0.45, -0.35, 0.45], [0.45, 0.35, 0.45]  # [m]
goal = vmc.Ref("goal", value=right, unit="m")

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.TanhSpring(flange - goal, 400.0, 30.0))
ctrl.add("damp", vmc.LinearDamper(joints, [8, 8, 8, 8, 1, 0.5, 0.02]))
ctrl.add("gravity", vmc.GravityCompensation(arm))
```

## The repulsors

The obstacle is a ball with a radius of 10 cm, fixed in front of the robot. `franka.link_points()`
gives the spheres that cover the arm, and `clearance` their distances from the ball. A repulsor acts
on each distance. They all start with a strength of zero:

```{code-cell} python
ball, radius = [0.55, 0.0, 0.45], 0.10  # [m]
center = vmc.Param("center", ball, unit="m", scope="stage")
spheres = franka.link_points()
gaps = safety.clearance(
    arm, spheres, lambda p: vmc.SphereDistance(p, center, radius))
strength = vmc.Param("strength", np.zeros(len(spheres)), unit="N/m",
                     bounds=(0.0, 3000.0), scope="stage")
ctrl.add("push", vmc.SurfaceGaussianSpring(gaps, strength, 0.10))
law = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))
```

## The filter

The barrier keeps every sphere at least 2 cm from the ball. Its
[decay](../tutorials/safety.md#when-it-starts-to-push) is 20/s. The filter can only change the
strengths of the repulsors:

```{code-cell} python
def protected():
    return safety.SafetyFilter(
        vmc.VMCController(law),
        {"ball": safety.Barrier(gaps, minimum=0.02, decay=20.0)},
        tune=["ctrl.push.strength"])
```

## The scene

In MuJoCo the ball is a solid body, and the plant also records the force between the ball and the
arm:

```{code-cell} python
class Scene(vmc.sim.MujocoPlant):
    def __init__(self, center):
        scene = self.scene(franka.urdf())
        scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                 pos=center, size=[radius, 0, 0])
        super().__init__(scene, q0=franka.HOME)

    def read(self):
        seen, one, total = super().read(), np.zeros(6), 0.0
        for i in range(self.data.ncon):  # every contact, normal force
            mujoco.mj_contactForce(self.model, self.data, i, one)
            total += one[0]
        seen.set("touch", total)  # [N]
        return seen
```

## The run

The arm first goes to the right side, and then the goal jumps to the left. The run is the same for
the two controllers:

```{code-cell} python
clock = vmc.sim.SimClock(dt=0.001)


def cross(controller, where=ball):
    controller.set({"ctrl.push.center": where, "ctrl.reach.goal": right})
    plant = Scene(where)
    vmc.sim.run(plant, controller, clock, T=2.0)
    controller.set({"ctrl.reach.goal": left})
    return vmc.sim.run(plant, controller, clock, T=3.0,
                       record=["params", "elements"]).arrays()


keep = protected()
runs = {"spring alone": cross(vmc.VMCController(law)),
        "with the filter": cross(keep)}
```

Seen from above, these are the paths of the flange and the ball:

```{code-cell} python
fig, ax = plt.subplots(figsize=(5.6, 5.6))
ax.add_patch(plt.Circle(ball[:2], radius, color="0.7"))
for (name, rows), style in zip(runs.items(), ("--", "-")):
    path = np.array([kin.position(q, "flange") for q in rows["q"][::10]])
    ax.plot(path[:, 0], path[:, 1], style, label=name)
viz.draw_goal(ax, left, plane="xy")
viz.label_axes(ax, "xy")
ax.set_xlim(0.28, 0.95)
ax.legend(loc="lower right");
```

And this is the distance between the ball and the nearest point of the arm:

```{code-cell} python
def distance(rows):  # [mm]
    near = [keep.margins(q, v)["ball"].min() + 0.02
            for q, v in zip(rows["q"], rows["v"])]
    return 1000 * np.array(near)


fig, ax = plt.subplots()
for (name, rows), style in zip(runs.items(), ("--", "-")):
    ax.plot(rows["t"] - rows["t"][0], distance(rows), style, label=name)
ax.axhline(20.0, color="k", lw=2, ls=":")
ax.set_xlabel("time [s]")
ax.set_ylabel("distance [mm]")
ax.legend(loc="center right");
```

```{code-cell} python
:tags: [remove-cell]
alone, safe = runs["spring alone"], runs["with the filter"]
parts = sum(safe[f"element/{name}/torque"] for name in law.component_names)
np.testing.assert_allclose(parts, safe["motor_torque"], atol=1e-9)
assert alone["touch"].max() > 20 and safe["touch"].max() == 0.0
arrived = {n: np.linalg.norm(kin.position(r["q"][-1], "flange") - left) for n, r in runs.items()}
assert max(arrived.values()) < 0.01, arrived
assert (np.abs(safe["motor_torque"]) <= arm.params["limits.torque"].value).all()
gap = distance(safe).min()
assert 17 < gap < 20.5
glue("force", float(alone["touch"].max()), display=False)
glue("gap", float(gap), display=False)
moved = alone["touch"].ravel() > 0
glue("contact", float(moved.mean() * 3.0), display=False)
```

Alone, the spring brings the arm against the ball, with a peak of {glue:text}`force:.0f` N, and the
two stay in contact for {glue:text}`contact:.1f` s. (The distance becomes negative because the
spheres are a little larger than the arm.) With the filter there is no contact at all. The arm
passes the ball at the distance that was asked for, and arrives at the same goal.

The smallest distance is {glue:text}`gap:.1f` mm and not exactly 20. The reason is the difference
between the two models. MuJoCo simulates the dry friction of the joints, and the filter doesn't know
about it. The light joints of the wrist feel it the most. This is a small example of what happens on
a real robot, and the reason for the margin of 2 cm. With a smaller decay the corrections are
gentler, and friction hides more of them.

```{code-cell} python
:tags: [remove-output]
def draw_ball(ax, row):
    ax.add_patch(plt.Circle(ball[:2], radius, color="0.7"))


viz.animate(arm, runs["with the filter"], "franka.mp4", plane="xy",
            springs=[("flange", left)], trace="flange", draw=draw_ball,
            limits=((-0.15, 0.80), (-0.45, 0.45)))
```

```{video} franka.mp4
:caption: From above: the spring pulls straight to the goal (red cross), and the repulsors bring the arm around the ball.
```

## Which part of the arm pushes

The controller is still a mechanism, so each force can be looked at. These are the repulsors that
push the most, with the link to which each one is attached:

```{code-cell} python
force = safe["element/ctrl.push/force"]  # [N], one column per sphere
links = np.array([site for site, _, _ in spheres])
most = {link: force[:, links == link].max(axis=1)
        for link in dict.fromkeys(links)}
fig, ax = plt.subplots()
for link in sorted(most, key=lambda k: -most[k].max())[:3]:
    ax.plot(safe["t"] - safe["t"][0], most[link],
            label=f"link {link[-1]}")
ax.set_xlabel("time [s]")
ax.set_ylabel("force of the repulsor [N]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
strongest = max(most, key=lambda k: most[k].max())
assert strongest == "fr3_link7" and 5 < most[strongest].max() < 20
glue("strongest", float(most[strongest].max()), display=False)
```

The wrist (link 7) is the nearest part, and at most {glue:text}`strongest:.0f` N on it are enough. The
repulsors of the other links do almost nothing, because the filter found no reason to use them.

## What a filter doesn't do

The filter only looks at the present. It doesn't plan. Here the arm finds its way because the spring
pulls it to the side a little. If the ball is exactly between the arm and the goal, the spring pulls
straight into it, the repulsors stop the arm, and the arm stays there. It is safe, but it doesn't
arrive:

```{code-cell} python
middle = [0.45, 0.0, 0.45]  # [m], on the straight line
rows = cross(protected(), middle)
end = kin.position(rows["q"][-1], "flange")
print(f"{100 * np.linalg.norm(end - left):.0f} cm from the goal")
```

```{code-cell} python
:tags: [remove-cell]
assert np.linalg.norm(end - left) > 0.3 and rows["touch"].max() == 0.0
```

In these cases, move the goal along a path that goes around the obstacle.
[Planning](../tutorials/optimize-obstacles.md) can compute one, and the filter then protects the arm
from what the plan didn't expect.

## On the real arm

A controller like this one can run on the real FR3 with a few changes: the arm compensates its own
weight, so it uses `franka.arm(gravity=None)`, and the torques go through ROS 2. [Run on
the real Franka](../tutorials/franka-real.md) explains it.
