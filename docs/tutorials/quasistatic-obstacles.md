---
file_format: mystnb
kernelspec:
  name: python3
keywords: avoid, collision, clearance, local minimum, trapped, stuck, guess, way around
---

# Tuning around an obstacle

A ball is between the tip of the soft arm and its target. Springs push the arm away from the ball,
and the tuning chooses where to pull, so that the arm passes around it and still arrives.

The page has two parts. The first one adds the ball to the problem of the [previous
pages](quasistatic-start.md). The second one is about a limit of the method. The optimizer only
improves the solution that it starts from, so it can miss the way around. The remedy is to try a few
different ways before the arm moves, and to start with the best one.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The springs that push away

The arm and the spring at its tip are the same as before. Four new springs push four points of the
arm away from the ball. They act on the distance from its surface, and there they push with 20 N,
twice as much as the spring at the tip can pull. [Springs that can keep the
clearance](../concepts/quasistatic.md#springs-that-can-keep-the-clearance) explains these choices:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt, viz
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
kin = vmc.Kinematics(arm)
tip = arm.point(s=1.0)
rest = kin.position(np.zeros(9), 1.0)  # the tip at rest [m]
target = np.array([-0.20, 0.10, 0.34])  # [m]
ball, R = np.array([-0.11, 0.065, 0.40]), 0.04  # center, radius [m]

F, WIDTH = 10.0, 0.03  # the largest pull [N], the width of a push [m]
pull = vmc.Param("goal", rest, bounds=(-1.0, 1.0), scope="stage")
ctrl = vmc.Mechanism("ctrl")
ctrl.add("pull", vmc.TanhSpring(tip - vmc.Ref("goal", 3, pull),
                                100.0, F, element_wise=False))
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))  # [N·s/m]
gaps = [vmc.SphereDistance(arm.point(s=s), ball, R)
        for s in (0.55, 0.7, 0.85, 1.0)]
for i, gap in enumerate(gaps):
    ctrl.add(f"push{i}", vmc.SurfaceGaussianSpring(
        gap, 2 * F / (WIDTH * np.exp(-0.5)), WIDTH))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
law = vmc.compile(system)
GOAL = "ctrl.pull.goal"
```

## The problem with the ball

Two things change in the problem. A soft `Bound` asks the four points to stay at least 2 cm from the
ball. And the `Cost` acts on the end of the path, at 1.5 s, as well as on the rest node. With an
obstacle the arm may have several places to rest, and the task should be about one that the path
really reaches:

```{code-cell} python
HORIZON, LEVEL = 1.5, 2.0  # [s], the energy in the tank [J]
aim = vmc.Ref("target", 3, target)
problem = opt.Problem(system, solver="ipopt-exact")
problem.add(opt.QuasiStatic(np.zeros(9), HORIZON, 10, steps=[GOAL]))
problem.add(opt.Cost(tip - aim, 1e3, t_from=HORIZON, name="reach"))
problem.add(opt.Bound(vmc.Stack(*gaps), lower=0.02, soft=1e3,
                      name="clear"))
problem.add(opt.Change(1e-3))
problem.add(opt.TankBudget(LEVEL, name="tank"))
tuner = opt.Retuner(problem)
```

The run is the same as [before](quasistatic-online.md), with one addition. If there is a `first`
pull point, the controller uses it until the time `until`, and the tuning begins only then. The plot
compares the tuning with a pull point that simply stays on the target:

```{code-cell} python
DT = 1 / 330  # [s] the control period


def run(first=None, until=0.0, seconds=6.0):
    tank = vmc.control.Tank(vmc.VMCController(law), LEVEL, LEVEL)
    plant = vmc.sim.ModelPlant(arm)
    tank.reset(plant.t, plant.read())
    tuner.reset()
    q = []
    for i in range(round(seconds / DT)):
        meas = plant.read()
        if i % 33 == 0:  # ten times a second
            if plant.t < until:
                tank.set({GOAL: first})
            else:
                tuner.step(tank, plant.q)
        q.append(plant.q.copy())
        plant.write(tank.step(plant.t, meas))
        plant.advance(DT)
    return np.array(q)


def miss(q):  # [cm] from the tip to the target
    return 100 * np.linalg.norm(kin.position(q, 1.0) - target)


def clearance(q):  # [cm] from the arm to the surface of the ball
    body = [kin.position(q, s) for s in np.linspace(0.0, 1.0, 61)]
    return 100 * (min(np.linalg.norm(p - ball) for p in body) - R)


runs = {"pull on the target": run(first=target, until=np.inf),
        "tuned": run()}
```

```{code-cell} python
colors = {"pull on the target": "0.5", "tuned": viz.PALETTE[0],
          "best guess, then tuned": viz.PALETTE[1]}


def compare(runs):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    left.add_patch(plt.Circle(ball[:2], R, color="0.8"))
    for name, q in runs.items():
        path = np.array([kin.position(x, 1.0) for x in q[::10]])
        left.plot(path[:, 0], path[:, 1], color=colors[name])
        right.plot(DT * np.arange(len(q))[::10],
                   [miss(x) for x in q[::10]], color=colors[name],
                   label=name)
    viz.draw_goal(left, target, plane="xy")
    left.set_aspect("equal", adjustable="datalim")
    viz.label_axes(left, plane="xy")
    right.set_xlabel("time [s]")
    right.set_ylabel("tip to target [cm]")
    right.legend(fontsize=14)
    return left


compare(runs);
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

plain, tuned = runs["pull on the target"], runs["tuned"]
low = min(clearance(x) for x in tuned[::10])
assert miss(tuned[-1]) < 1.4 < 1.7 < miss(plain[-1]) and low > 2.0
glue("plain_miss", float(miss(plain[-1])), display=False)
glue("tuned_miss", float(miss(tuned[-1])), display=False)
glue("tuned_low", float(low), display=False)
```

On the left are the paths of the tip, seen along the arm, with the ball in grey and the target as a
cross. With the pull point on the target, the tip stops {glue:text}`plain_miss:.1f` cm from it. With
the tuning it stops at {glue:text}`tuned_miss:.1f` cm, and the arm is never closer than
{glue:text}`tuned_low:.1f` cm to the ball.

## Trying several ways first

Here the tuning found a way around the ball by itself. But this isn't guaranteed. The optimizer
starts from the current pull point and improves it step by step, until every small change makes it
worse. This can also happen in front of the ball, with the target still far away. Whether it does
can depend on a few millimeters in the position of the ball.

So it is safer to choose the way before the arm moves. Here are eight pull points, on a circle
around the ball. Two solutions say how good each of them is:

1. A `QuasiStatic` without anything to tune predicts where the arm will be after 1.5 s with this
   pull point.
2. The tuning problem is solved from there, as the `Retuner` will do later. Its cost says how well
   the task can then be completed.

```{code-cell} python
ahead = opt.Problem(system, solver="ipopt-exact")
ahead.add(opt.QuasiStatic(np.zeros(9), HORIZON, 10, rest=None))
ahead.parameter(GOAL)

way = (target - rest) / np.linalg.norm(target - rest)
side = np.cross(way, [0.0, 1.0, 0.0])
side /= np.linalg.norm(side)
up = np.cross(way, side)  # `side` and `up` are perpendicular to the way
guesses, costs, ends = [], [], []
for angle in np.arange(0, 360, 45):
    a = np.radians(angle)
    guess = ball + 0.14 * (np.cos(a) * side + np.sin(a) * up)  # [m]
    there = ahead.solve({GOAL: guess})
    then = problem.solve({"quasistatic.q0": there.q[-1], GOAL: guess,
                          "tank.level": LEVEL})
    solved = there.converged and then.converged
    guesses.append(guess)
    costs.append(then.cost if solved else np.inf)
    ends.append(miss(then.q[-1]))
    print(f"{angle:>4} deg  cost {costs[-1]:6.3f}  "
          f"stops at {ends[-1]:4.1f} cm")
best = guesses[np.argmin(costs)]
```

```{code-cell} python
:tags: [remove-cell]
assert min(ends) < 1.4 and max(ends) > 3.0, ends
glue("worst_end", float(max(ends)), display=False)
glue("best_end", float(ends[int(np.argmin(costs))]), display=False)
```

The problem is always the same, and only the starting point is different. From the best guess the
tip should stop {glue:text}`best_end:.1f` cm from the target, and from the worst one
{glue:text}`worst_end:.0f` cm from it. If one of the two solutions doesn't converge, the guess is
left out.

The best guess then starts the motion, and after 1.5 s the tuning continues from where the arm is:

```{code-cell} python
runs["best guess, then tuned"] = run(first=best, until=HORIZON)
left = compare({name: runs[name]
                for name in ("tuned", "best guess, then tuned")})
left.plot(*np.array(guesses)[:, :2].T, "o", color="0.6");
```

```{code-cell} python
:tags: [remove-cell]
guided = runs["best guess, then tuned"]
low = min(clearance(x) for x in guided[::10])
assert miss(guided[-1]) < 1.4 and low > 2.0, (miss(guided[-1]), low)
glue("guided_miss", float(miss(guided[-1])), display=False)
glue("guided_low", float(low), display=False)
```

The grey points are the eight guesses. The arm stops {glue:text}`guided_miss:.1f` cm from the target
and stays {glue:text}`guided_low:.1f` cm from the ball. It takes a little longer, because it first
goes to the side, but now the way around was chosen among several.

## Good to know

- **How many guesses?** With one obstacle, a few points around it are enough. With more obstacles,
  a guess can be a sequence of pull points. The last `q` of one prediction is then the
  `quasistatic.q0` of the next, if `ahead.parameter` names it too.
- **How long to follow the guess?** Long enough to be past the obstacle, and not longer. The
  prediction has no inertia and no corrections, while the tuning starts again from the measurements
  every time.
- **When to search again?** When the target or the obstacles change a lot. For small changes the
  tuning is enough.
- **It is not a guarantee.** Only the springs keep the arm away from the ball, also when the
  optimizer fails. Simulate the whole motion before trying it on a robot.
