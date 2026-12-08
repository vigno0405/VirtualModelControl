---
file_format: mystnb
kernelspec:
  name: python3
keywords: online, real time, MPC, model predictive control, retune, tank, thread
---

# Tuning while the robot moves

The best place to pull changes when the target moves. A `Retuner` finds it again ten times per
second. Each time it solves the problem from the measured configuration, and writes the result into
the running controller.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The problem to repeat

The arm, its spring and the problem are those of [Tuning at the start of a
motion](quasistatic-start.md). `problem.parameter` makes the target an input, so it can be different
at every solve:

```{code-cell} python
import time
import numpy as np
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

problem = opt.Problem(system, solver="ipopt-exact")
path = problem.add(opt.QuasiStatic(np.zeros(9), 1.5, 16, steps=[GOAL]))
aim = vmc.Ref("target", 3, target)
problem.add(opt.Cost(tip - aim, 1e4, t_from=path.rest_time,
                     name="reach"))
problem.add(opt.Change(1e-4))
problem.parameter("reach.target")
```

## A target that moves

Every time the pull point moves, the energy of the spring changes. The controller is inside a
[tank](energy.md#limit-changes-with-a-tank), which pays for these changes. `TankBudget` tells the
optimizer how much the tank contains, so it never asks for more. In the middle of the run, after 3
s, the target moves:

```{code-cell} python
DT = 1 / 330  # [s] the control period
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
from myst_nb import glue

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
