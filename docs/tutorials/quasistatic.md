---
file_format: mystnb
kernelspec:
  name: python3
keywords: gains, MPC, model predictive control, retune
---

# Quasi-static tuning

In this tutorial a running controller is tuned again ten times a second. A spring with a force
cap pulls the tip of the soft arm, and the arm's own stiffness stops the tip short of the target.
We predict the path the arm takes to rest, leaving out its inertia, tune where the spring pulls
so that the tip rests on the target, and then tune it again while the arm moves, inside a tank
that pays for every change. [Quasi-static tuning](../concepts/quasistatic.md) explains the idea.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The arm and its spring

The arm is the Helyx soft arm of the [soft-arm example](../examples/soft-arm.md), on its side.
A tanh spring pulls the tip towards a pull point, with at most 10 N. The pull point is a `Param`
with `scope="stage"`, so a running controller can move it. A damper on the tip and the gravity
compensation complete the controller:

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

A run puts the pull point somewhere and lets the arm move for a while:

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

Pulling at the target leaves the tip {glue:text}`plain:.1f` mm short: at rest the spring's pull
balances the arm's stiffness, and it takes a stretched spring to do that.

## The path to rest

`QuasiStatic` predicts the path of the closed loop from a configuration, leaving the arm's
inertia out. At each node the forces balance: the arm's stiffness and damping, gravity, and the
controller's torques, the tip damper's included. The velocity at a node is the step from the
node before, divided by the time between them, so the path is the implicit Euler method,
stable for any step. After the last node one more node, a step ten times the horizon long,
lands where the arm settles. Here the path has 16 nodes over 1.5 s:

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

The path is at most {glue:text}`along:.0f` mm from the simulation, early on, when the tip moves
fastest and its inertia counts. Where the arm settles does not depend on inertia: the rest node
is {glue:text}`at_rest:.3f` mm from the simulation's end. A solve takes
{glue:text}`path_ms:.0f` ms ({glue:text}`path_iters` iterations).

## Where to pull

To tune the pull point, name it in `steps`: it becomes an unknown with one value for the whole
path, applied at its start. A `Cost` at the rest node asks the tip to rest on the target, and
`Change` asks the pull point to move little from where it is now:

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

The tuned pull point lies {glue:text}`beyond:.0f` mm past the target, and the tip rests
{glue:text}`missed:.2f` mm from it. A `Cost` counts each node of its window by the time between
nodes, the last by half, so on the rest node alone it is the squared distance times 0.05 s here:
weigh it against `Change` accordingly. `Change` only picks among answers that reach equally
well, so keep its weight small.

## Tuning while it runs

`Retuner` solves the same problem again and again, from the measured configuration, and sets
the answer on the running controller through `controller.set`. Inside a `vmc.control.Tank`, the
tank pays for each change of the controller's energy, and `TankBudget` keeps each answer within
what the tank holds, so the tank pays it whole. The program is built once; the target is a
parameter, read at every solve. Here the target moves at 3 s:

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

The tip is {glue:text}`at_3:.1f` mm from the first target at 3 s and
{glue:text}`at_6:.1f` mm from the second at 6 s. A solve takes {glue:text}`solve_mean:.0f` ms on
average and {glue:text}`solve_max:.0f` ms at most, on one core. With a tank of 0.3 J the tank
runs dry, the tuning waits for the dampers to refill it, and the tip is still
{glue:text}`lag:.0f` mm from the second target at 6 s: the tank keeps the loop passive, however
the tuning asks.

## Good to know

- **One value for the path.** Each Param in `steps` takes one value, applied at the start of the
  path, and `Result.steps` gives it as one row. `result.apply(controller)` sets it.
- **Damping.** Without inertia the velocity comes from the damping: every coordinate needs some,
  the robot's own or the controller's dampers. The build checks it at `q0` and says so.
- **The rest node.** `rest` sets its step, a multiple of the horizon (10 by default), and
  `rest=None` leaves it out. A long step from the path's end lands in the rest pose of the basin
  the path is in; with several rest poses the solver keeps the one near its start, the path's
  end. It does not check that the rest is stable.
- **When the path is right.** The path is the motion when damping, not inertia, sets the speed.
  Fast motions and light damping are further off along the way, but not at rest; tuning again
  at every step corrects what inertia adds.
- **Solvers.** Each solve starts from the last answer. `"ipopt-exact"` is robust. `"sqp"` can be
  faster; on CasADi 3.8.2 a problem with a `TankBudget` needs
  `options={"convexify_strategy": "regularize"}` with it. A solve that does not converge is not
  applied, and `tuner.applied` says so.
- **In a thread.** `start` and `poll` do what `step` does in a thread, so a control loop goes on
  while a solve runs; `busy` says whether one is running, and `reset` drops it.
- **Limits.** A controller with virtual states is not supported. The controller's time at a node
  is the node's time.

To plan one motion offline, with its inertia, see [Optimizing a virtual mechanism](optimize.md).
