---
file_format: mystnb
kernelspec:
  name: python3
keywords: gains, MPC, model predictive control, retune
---

# Quasi-static tuning

The best values for the springs of a controller depend on where the robot is and on what it has to
do. If the target moves, or an obstacle appears, they have to be found again. Quasi-static tuning
does this while the robot moves, about ten times per second.

It is the right method for robots that move slowly and have a lot of damping, like a soft arm. To be
fast enough, it ignores their inertia. If the inertia matters, plan the motion in advance instead,
as in [Planning with the full dynamics](optimize.md), which also has a table that compares the two.

This page shows how to use it, on a familiar problem. A spring pulls the tip of a soft arm to a
target, but the stiffness of the arm keeps it from arriving. The tuning finds where the spring
should pull, so that the tip stops exactly on the target. [The theory](../concepts/quasistatic.md)
explains why it works, and when to trust it.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The steps

Every use of quasi-static tuning has the same five steps, and the sections below go through them:

1. **Build the controller**, and give `scope="stage"` to the Params to tune, so that they can change
   while it runs.
2. **Predict the motion** with `opt.QuasiStatic`. Its `steps` are the names of these Params.
3. **Describe the task.** A `Cost` says where the robot should stop, and `Change` keeps the Params
   close to their current values. For an obstacle, add a soft `Bound` on the distance, and springs
   that [can keep it](../concepts/quasistatic.md#springs-that-can-keep-the-clearance).
4. **Limit the energy.** Put the controller inside a `Tank`, and tell the optimizer with
   `TankBudget`.
5. **Repeat it** with an `opt.Retuner`, which solves the problem from the measured configuration and
   writes the result into the controller.

## The arm and its spring

The robot is the soft arm of the [soft-arm example](../examples/soft-arm.md), which lies on its
side. The spring pulls the tip towards a *pull point*, with at most 10 N. The pull point is a
`Param` with `scope="stage"`, so it can move while the controller runs:

```{code-cell} python
import time
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt, viz
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
kin = vmc.Kinematics(arm)
tip = arm.point(s=1.0)
rest = kin.position(np.zeros(9), 1.0)  # the tip at rest [m]
target = rest + np.array([-0.10, 0.0, -0.02])  # [m]

pull = vmc.Param("goal", rest, bounds=(-1.0, 1.0), scope="stage")
ctrl = vmc.Mechanism("ctrl")
ctrl.add("pull", vmc.TanhSpring(tip - vmc.Ref("goal", 3, pull),
                                100.0, 10.0))  # [N/m], [N]
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))  # [N·s/m]
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
law = vmc.compile(system)
GOAL = "ctrl.pull.goal"
```

The first run is without any tuning. The pull point is on the target:

```{code-cell} python
DT = 1 / 330  # [s] the control period


def run(goal, seconds=6.0):
    controller = vmc.VMCController(law)
    plant = vmc.sim.ModelPlant(arm)
    controller.reset(plant.t, plant.read())
    controller.set({GOAL: goal})
    t, tips = [], []
    for _ in range(round(seconds / DT)):
        t.append(plant.t)
        tips.append(kin.position(plant.q, 1.0))
        plant.write(controller.step(plant.t, plant.read()))
        plant.advance(DT)
    return np.array(t), np.array(tips)


t, tips = run(target)
print(f"{1e3 * np.linalg.norm(tips[-1] - target):.1f} mm short")
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

plain = 1e3 * np.linalg.norm(tips[-1] - target)
assert plain > 5.0
glue("plain", float(plain), display=False)
```

The tip stops {glue:text}`plain:.1f` mm before the target. To hold the arm in place the spring has
to pull, and it can pull only if it is stretched.

## The path to rest

A better result needs a prediction of where the arm will go. `QuasiStatic` computes its path from
the current configuration to the point where it stops. It leaves out the inertia, and assumes that
at every moment all the forces balance: the stiffness and the damping of the arm, gravity, and the
controller. This makes the problem much easier.

The path has a certain number of nodes, here 16 over 1.5 s. After them there is one more node, very
far in the future, which is the place where the arm comes to rest. The plot compares the prediction
with the simulation:

```{code-cell} python
problem = opt.Problem(system, solver="ipopt-exact")
path = problem.add(opt.QuasiStatic(np.zeros(9), 1.5, 16))
problem.parameter(GOAL)  # an input of each solve
problem.solve({GOAL: target})  # builds the program and the solver
start = time.perf_counter()
plan = problem.solve({GOAL: target})
seconds = time.perf_counter() - start
predicted = np.array([kin.position(q, 1.0) for q in plan.q])

fig, ax = plt.subplots()
ax.plot(t, 1e3 * np.linalg.norm(tips - target, axis=1),
        label="simulation")
ax.plot(plan.t[:-1], 1e3 * np.linalg.norm(predicted[:-1] - target,
                                          axis=1), "o", label="path")
ax.axhline(1e3 * np.linalg.norm(predicted[-1] - target), ls="--",
           color="0.5", label="rest node")
ax.set_xlabel("time [s]")
ax.set_ylabel("tip to target [mm]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
during = np.interp(plan.t[:-1], t, np.arange(t.size)).round().astype(int)
along = 1e3 * np.linalg.norm(predicted[:-1] - tips[during], axis=1)
at_rest = 1e3 * np.linalg.norm(predicted[-1] - tips[-1])
assert plan.converged and at_rest < 0.01 and along.max() < 30.0
glue("along", float(along.max()), display=False)
glue("at_rest", float(at_rest), display=False)
glue("path_ms", 1e3 * seconds, display=False)
glue("path_iters", plan.iterations, display=False)
```

During the motion the prediction is up to {glue:text}`along:.0f` mm wrong. This is at the beginning,
when the arm moves fast and its inertia matters. But the final position doesn't depend on the
inertia, and there the difference is only {glue:text}`at_rest:.3f` mm. This is the important part.
Solving the problem takes {glue:text}`path_ms:.0f` ms ({glue:text}`path_iters` iterations).

## Where to pull

Now the optimizer can move the pull point. `steps` names it, and the other terms describe the task.
A `Cost` on the last node asks the tip to stop on the target. `Change` asks to move the pull point
as little as possible from where it is:

```{code-cell} python
problem = opt.Problem(system, solver="ipopt-exact")
path = problem.add(opt.QuasiStatic(np.zeros(9), 1.5, 16, steps=[GOAL]))
aim = vmc.Ref("target", 3, target)
problem.add(opt.Cost(tip - aim, 1e4, t_from=path.rest_time,
                     name="reach"))
problem.add(opt.Change(1e-4))
problem.parameter("reach.target")
tuned = problem.solve()
t, tips = run(tuned.steps[GOAL][0])
print(f"pull at {tuned.steps[GOAL][0].round(3)}, "
      f"{1e3 * np.linalg.norm(tips[-1] - target):.2f} mm from the target")
```

```{code-cell} python
:tags: [remove-cell]
missed = 1e3 * np.linalg.norm(tips[-1] - target)
assert tuned.converged and missed < 0.5
glue("missed", float(missed), display=False)
glue("beyond", 1e3 * float(np.linalg.norm(tuned.steps[GOAL][0] - target)),
     display=False)
```

The optimizer puts the pull point {glue:text}`beyond:.0f` mm beyond the target, and now the tip
stops {glue:text}`missed:.2f` mm from it.

In the choice of the two weights, note that a `Cost` is multiplied by the time between the nodes. On
the last node alone, here this is 0.05 s. Keep the weight of `Change` small. It should only decide
between solutions that are equally good.

## Tuning while it runs

A `Retuner` solves this problem again and again, each time from the measured configuration, and
writes the result into the running controller. It is called ten times per second.

Every time the pull point moves, the energy of the spring changes. The controller is inside a
[tank](energy.md#limit-changes-with-a-tank), which pays for these changes. `TankBudget` tells the
optimizer how much the tank contains, so it never asks for more. In the middle of the run, after 3
s, the target moves:

```{code-cell} python
problem.add(opt.TankBudget(1.0))
tuner = opt.Retuner(problem)
second = rest + np.array([0.10, 0.0, -0.02])


def online(level, seconds=6.0):
    tank = vmc.control.Tank(vmc.VMCController(law), level, level)
    plant = vmc.sim.ModelPlant(arm)
    tank.reset(plant.t, plant.read())
    tuner.reset()
    log = {"t": [], "q": [], "target": [], "goal": [], "solve": []}
    for i in range(round(seconds / DT)):
        aim = target if plant.t < 3.0 else second
        meas = plant.read()
        if i % 33 == 0:  # ten times a second
            start = time.perf_counter()
            tuner.step(tank, plant.q, {"reach.target": aim})
            log["solve"].append(time.perf_counter() - start)
        log["t"].append(plant.t)
        log["q"].append(plant.q.copy())
        log["target"].append(aim)
        log["goal"].append(tank.live_params()[GOAL].copy())
        plant.write(tank.step(plant.t, meas))
        plant.advance(DT)
    return tank, {k: np.array(v) for k, v in log.items()}


tank, log = online(1.0)
```

```{code-cell} python
:tags: [remove-output]
def draw(ax, row):
    viz.draw_goal(ax, row["target"])
    viz.draw_goal(ax, row["goal"], color="0.6")


viz.animate(arm, {"t": log["t"], "q": log["q"], "target": log["target"],
                  "goal": log["goal"]},
            "quasistatic.mp4", trace=1.0, draw=draw)
```

```{video} quasistatic.mp4
:caption: The tip (blue path) rests on the target (red cross); the tuned pull point (grey cross) lies beyond it. At 3 s the target moves.
```

```{code-cell} python
:tags: [remove-cell]
tips = np.array([kin.position(q, 1.0) for q in log["q"]])
at_3 = 1e3 * np.linalg.norm(tips[round(2.99 / DT)] - target)
at_6 = 1e3 * np.linalg.norm(tips[-1] - second)
assert at_3 < 3.0 and at_6 < 10.0 and tank.fraction > 0.99
glue("at_3", float(at_3), display=False)
glue("at_6", float(at_6), display=False)
glue("solve_mean", 1e3 * float(np.mean(log["solve"])), display=False)
glue("solve_max", 1e3 * float(np.max(log["solve"])), display=False)
small, small_log = online(0.3)
small_tips = np.array([kin.position(q, 1.0) for q in small_log["q"]])
lag = 1e3 * np.linalg.norm(small_tips[-1] - second)
assert lag > 2 * at_6
glue("lag", float(lag), display=False)
```

After 3 s the tip is {glue:text}`at_3:.1f` mm from the first target, and after 6 s it is
{glue:text}`at_6:.1f` mm from the second. Each solve took {glue:text}`solve_mean:.0f` ms on average,
and at most {glue:text}`solve_max:.0f` ms.

The plot also shows a smaller tank, of 0.3 J. The tank becomes empty, and the tuning has to wait
until the dampers refill it. After 6 s the tip is still {glue:text}`lag:.0f` mm from the second
target. The motion is slower, but the energy stays under control whatever the optimizer asks for.

## Good to know

- **When is the prediction good?** When the damping decides how fast the robot moves, and not the
  inertia. If the robot is fast or has little damping, the path is less accurate, but the final
  position is still correct. Since the problem is solved again at every step, the errors are
  corrected along the way.
- **Every coordinate needs damping.** Without inertia, only the damping determines the velocity.
  Every coordinate needs some, from the robot or from the controller. If it is missing, there is an
  error when the problem is built.
- **The last node.** By default it is ten times the duration of the path in the future, and `rest`
  changes this, or leaves it out with `rest=None`. If the arm can stop in several places, the result
  is the one close to the end of the path. Whether that position is stable isn't checked.
- **One value for the whole path.** Each Param in `steps` has a single value, applied at the
  beginning. It is in `Result.steps`.
- **If a solve fails**, its result isn't applied, and `tuner.applied` is false. `"ipopt-exact"` is
  the most reliable solver. `"sqp"` can be faster, but with CasADi 3.8.2 and a `TankBudget` it needs
  `options={"convexify_strategy": "regularize"}`.
- **If a solve takes longer than the control period**, run it in a thread. Use `start` and `poll`
  instead of `step`. `busy` says if a solve is running, and `reset` discards it.
- **Virtual states are not supported.**

To plan a single motion in advance, including the inertia, see [Planning with the full
dynamics](optimize.md).
