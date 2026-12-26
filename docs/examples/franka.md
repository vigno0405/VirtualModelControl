---
file_format: mystnb
kernelspec:
  name: python3
keywords: >-
  FR3, Franka Research 3, Panda, CBF, control barrier function, safety filter, obstacle, MuJoCo
---

# Franka: past an obstacle

In this example a Franka arm moves from one side of an obstacle to the other. The controller is only
a spring to the goal, and it knows nothing about the obstacle. Alone, it hits it. With a [safety
filter](../tutorials/safety.md), the same spring brings the arm around it. The world is simulated by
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
law = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))
```

## The scene

The obstacle is a ball with a radius of 10 cm, fixed in front of the robot. In MuJoCo it is a solid
body, and the plant also records the force between the ball and the arm:

```{code-cell} python
ball, radius = np.array([0.55, 0.0, 0.45]), 0.10  # [m]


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

## The filter

The filter has three barriers. The first one keeps the whole arm at least 2 cm from the ball. It
uses the spheres of `franka.link_points()`, which cover the arm. The other two keep the joints
within their range, and their speeds under half of the maximum:

```{code-cell} python
def away_from(center):
    gaps = safety.clearance(
        arm, franka.link_points(),
        lambda p: vmc.SphereDistance(p, center, radius))
    return safety.Barrier(gaps, minimum=0.02)  # [m]


keep = safety.SafetyFilter(arm, {
    "ball": away_from(ball),
    "joints": safety.joint_limits(arm, margin=0.05),  # [rad]
    "speeds": safety.speed_limits(arm, fraction=0.5),
})
```

## The run

The arm first goes to the right side, and then the goal jumps to the left. The run is the same for
the two controllers:

```{code-cell} python
clock = vmc.sim.SimClock(dt=0.001)


def cross(output, center=ball):
    controller = vmc.VMCController(law, output=output)
    plant = Scene(center)
    vmc.sim.run(plant, controller, clock, T=2.0)
    controller.set({"ctrl.reach.goal": left})
    return vmc.sim.run(plant, controller, clock, T=3.0).arrays()


runs = {"spring alone": cross([]), "with the filter": cross([keep])}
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
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
alone, safe = runs["spring alone"], runs["with the filter"]
assert alone["touch"].max() > 20 and safe["touch"].max() == 0.0
arrived = {n: np.linalg.norm(kin.position(r["q"][-1], "flange") - left) for n, r in runs.items()}
assert max(arrived.values()) < 0.01, arrived
limit = arm.params["limits.torque"].value
speed = arm.params["limits.velocity"].value
assert (np.abs(safe["motor_torque"]) <= limit + 1e-9).all()
assert (np.abs(safe["v"]) <= 0.5 * speed * 1.01).all()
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

```{code-cell} python
:tags: [remove-output]
def draw_ball(ax, row):
    ax.add_patch(plt.Circle(ball[:2], radius, color="0.7"))


viz.animate(arm, runs["with the filter"], "franka.mp4", plane="xy",
            springs=[("flange", left)], trace="flange", draw=draw_ball,
            limits=((-0.15, 0.80), (-0.45, 0.45)))
```

```{video} franka.mp4
:caption: From above: the spring pulls straight to the goal (red cross), and the filter brings the arm around the ball.
```

The smallest distance is {glue:text}`gap:.1f` mm and not exactly 20. The reason is the difference
between the two models. MuJoCo simulates the dry friction of the joints, and the filter doesn't know
about it. This is a small example of what happens on a real robot, and the reason for the margin of
2 cm.

## What a filter doesn't do

The filter only looks at the present. It doesn't plan. Here the arm finds its way because the spring
pulls it to the side a little. If the ball is exactly between the arm and the goal, the spring pulls
straight into it, the filter stops the arm, and the arm stays there. It is safe, but it doesn't
arrive:

```{code-cell} python
middle = np.array([0.45, 0.0, 0.45])  # [m], on the straight line
stop = safety.SafetyFilter(arm, {"ball": away_from(middle)})
rows = cross([stop], middle)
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

The same controller and the same filter run on the real FR3 with a few changes: the arm compensates
its own weight, so both use `franka.arm(gravity=None)`, and the torques go through ROS 2. [Run on
the real Franka](../tutorials/franka-real.md) explains it.
