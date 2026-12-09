---
file_format: mystnb
kernelspec:
  name: python3
keywords: avoid, collision, clearance, obstacle, stiffness, effort, initialization, model error, warm start
---

# Tuning around an obstacle

A ball is between the tip of the soft arm and its target. Springs push the arm away from the ball,
and the tuning chooses how hard the springs pull and push, so that the arm passes around it and
still arrives.

The tuning has two stages. Before the arm moves, the stiffness of the spring at the tip and the
strength of the pushes are chosen on the model, with the tip pulled straight to the target. While
the arm moves, a `Retuner` tunes them again from the measurements, together with the point where the
tip is pulled. The second stage is the one that corrects the errors of the model, and the end of
the page shows it on arms that differ from the model.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The springs that push away

The arm and the spring at its tip are the same as before. Four new springs push four points of the
arm away from the ball. They act on the distance from its surface, where they push with 10 to 20 N,
once or twice as much as the spring at the tip can pull. [Springs that can keep the
clearance](../concepts/quasistatic.md#springs-that-can-keep-the-clearance) explains these choices.
The stiffness of the tip spring and the strength of the pushes are Params, so that the tuning can
choose them, and the four springs share one strength:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt, viz
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
kin = vmc.Kinematics(arm)
tip = arm.point(s=1.0)
target = np.array([-0.20, 0.10, 0.34])  # [m]
ball, R = np.array([-0.11, 0.065, 0.40]), 0.04  # center, radius [m]

F, WIDTH = 10.0, 0.03  # the largest pull [N], the width of a push [m]
A1 = F / (WIDTH * np.exp(-0.5))  # the strength that pushes with F
pull = vmc.Param("goal", target, bounds=(-1.0, 1.0), scale=0.02,
                 scope="stage")
stiffness = vmc.Param("stiffness", 100.0, bounds=(10.0, 300.0),
                      scale=100.0, scope="stage")  # [N/m]
strength = vmc.Param("strength", 2 * A1, bounds=(A1, 2 * A1),
                     scale=A1, scope="stage")
ctrl = vmc.Mechanism("ctrl")
ctrl.add("pull", vmc.TanhSpring(tip - vmc.Ref("goal", 3, pull),
                                stiffness, F, element_wise=False))
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))  # [N·s/m]
gaps = [vmc.SphereDistance(arm.point(s=s), ball, R)
        for s in (0.55, 0.7, 0.85, 1.0)]
for i, gap in enumerate(gaps):
    ctrl.add(f"push{i}", vmc.SurfaceGaussianSpring(gap, strength, WIDTH))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
law = vmc.compile(system)
GOAL, K = "ctrl.pull.goal", "ctrl.pull.stiffness"
A = "ctrl.push0.strength"  # the four springs' one strength
```

## The problem of both stages

Both stages solve almost the same problem. A soft `Bound` asks the four points to stay at least 2 cm
from the ball. The `Cost` acts on the end of the path, at 1.5 s, as well as on the rest node: with
an obstacle the arm may have several places to rest, and the task should be about one that the path
really reaches. `Effort` asks for small motor torques: without it, the stiffness and the strength
go to their upper bounds.

Before the arm moves, that is all. There are no current values to stay close to, and the chosen
values are set on the controller before its tank, so they cost nothing. While the arm moves, the
problem also tunes the pull point, within 10 cm of the target, and `Change` and `TankBudget` keep
each change small and paid for. The box matters because a pull point far away with a soft spring
pulls like a near one with a stiff spring:

```{code-cell} python
HORIZON, LEVEL, BOX = 1.5, 2.0, 0.10  # [s], [J] in the tank, [m]
aim = vmc.Ref("target", 3, target)


def tuning(steps, online):
    problem = opt.Problem(system, solver="ipopt-exact")
    problem.add(opt.QuasiStatic(np.zeros(9), HORIZON, 10, steps=steps))
    problem.add(opt.Cost(tip - aim, 1e3, t_from=HORIZON, name="reach"))
    problem.add(opt.Bound(vmc.Stack(*gaps), lower=0.02, soft=1e3,
                          name="clear"))
    problem.add(opt.Effort(10.0))
    if online:
        near = vmc.Ref("goal", 3, pull) - aim
        problem.add(opt.Bound(near, lower=-BOX, upper=BOX, name="box"))
        problem.add(opt.Change(1e-3))
        problem.add(opt.TankBudget(LEVEL, name="tank"))
    return problem
```

## Before the arm moves

The first stage tunes the stiffness and the strength, with the pull point on the target. The solver
only improves the values it starts from, so it starts from twelve pairs, and the cheapest solution
is kept. In `solve`, the `references` of a tuned Param are where the solver starts:

```{code-cell} python
first = tuning([K, A], online=False)
first.parameter(GOAL, K, A)
starts = [first.solve({GOAL: target, K: k, A: a})
          for k in (10.0, 30.0, 100.0, 300.0)
          for a in (A1, 1.5 * A1, 2 * A1)]
chosen = min((r for r in starts if r.converged), key=lambda r: r.cost)
gains = {GOAL: target, K: chosen.steps[K][0], A: chosen.steps[A][0]}
print(f"stiffness {gains[K].item():.0f} N/m, "
      f"strength {gains[A].item() / A1:.2f} x A1")
```

## While the arm moves

The second stage is a `Retuner` on the online problem. The controller starts with the chosen values,
set before the tank, and the first solve starts from the path that the first stage predicted,
`tuner.reset(warm=chosen)`. The run compares it with the first stage alone, where the values stay as
they were chosen:

```{code-cell} python
online = opt.Retuner(tuning([GOAL, K, A], online=True))
DT = 1 / 330  # [s] the control period


def run(tuned, robot=arm, seconds=6.0):
    controller = vmc.VMCController(law)
    controller.set(gains)  # before the tank: they cost nothing
    tank = vmc.control.Tank(controller, LEVEL, LEVEL)
    plant = vmc.sim.ModelPlant(robot)
    tank.reset(plant.t, plant.read())
    online.reset(warm=chosen)
    q = []
    for i in range(round(seconds / DT)):
        meas = plant.read()
        if tuned and i % 33 == 0:  # ten times a second
            online.step(tank, plant.q)
        q.append(plant.q.copy())
        plant.write(tank.step(plant.t, meas))
        plant.advance(DT)
    return np.array(q)


def miss(q):  # [cm] from the tip to the target
    return 100 * np.linalg.norm(kin.position(q, 1.0) - target)


def clearance(q):  # [cm] from the arm to the surface of the ball
    body = [kin.position(q, s) for s in np.linspace(0.0, 1.0, 61)]
    return 100 * (min(np.linalg.norm(p - ball) for p in body) - R)


runs = {"first stage only": run(tuned=False),
        "both stages": run(tuned=True)}
```

```{code-cell} python
colors = {"first stage only": "0.5", "both stages": viz.PALETTE[0]}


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


compare(runs);
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

alone, both = runs["first stage only"], runs["both stages"]
low = min(clearance(x) for x in both[::10])
assert miss(both[-1]) < miss(alone[-1]) < 3.0 and low > 2.0
glue("k_first", float(gains[K].item()), display=False)
glue("alone_miss", float(miss(alone[-1])), display=False)
glue("both_miss", float(miss(both[-1])), display=False)
glue("both_low", float(low), display=False)
```

On the left are the paths of the tip, seen along the arm, with the ball in grey and the target as a
cross. Both go around the ball. With the values of the first stage alone, the tip stops
{glue:text}`alone_miss:.1f` cm from the target. The second stage brings it to
{glue:text}`both_miss:.1f` cm, and the arm is never closer than {glue:text}`both_low:.1f` cm to the
ball. Online the stiffness rises above the {glue:text}`k_first:.0f` N/m of the first stage: near the
target the path is short, and the task weighs more than the effort.

## When the model is wrong

The first stage relies on the model. On a real robot the stiffness, the damping and the masses are
never exactly those of the model, and with the values of the first stage alone the arm stops
somewhere else. The second stage starts every solve from the measured configuration, so it can
correct this.

This was measured on ten arms that differ from the model, while the tuning still used the model:
the stiffness between 0.5 and 2 times, the damping between 0.7 and 1.4 times and the masses between
0.5 and 1.6 times those of the model, drawn at random. These runs take several minutes, so this page
doesn't repeat them:

| On the ten arms | First stage alone | Both stages |
| --- | --- | --- |
| Tip to target, median | 2.0 cm | 1.6 cm |
| Tip to target, worst | 2.9 cm | 2.5 cm |
| More than 2 cm away | 5 arms | 4 arms |
| Closest to the ball | 3.7 cm | 3.7 cm |

The second stage is not a guarantee, though. On an arm that is only 30 % stiffer than the model, it
stopped 19 cm away, in front of the ball, where the first stage alone ended 2.4 cm away.

## Good to know

- **Springs only for real obstacles.** Build the pushing springs and the `Bound` from the list of
  the obstacles that exist. A spring parked far away for an obstacle that may come later still adds
  unknowns to every solve.
- **A ball right on the way can trap the arm.** The pull points at the target and the push points
  straight away from the ball, so where the arm meets the ball head-on they cancel, and no stiffness
  or strength gets it around. The way around then needs a pull point to the side first.
- **The force has a limit.** The tip spring never pulls with more than `F`. A target so far that the
  arm needs more to bend there is not reached, whatever the tuning.
- **Seeding.** `tuner.reset(warm=chosen)` starts the first solve from the predicted path. Here it
  changes nothing, because the `Retuner` already starts from a path that balances the forces. It
  matters when the two paths lead to different sides of an obstacle.
- **It is not a guarantee.** Only the springs keep the arm away from the ball, also when the
  optimizer fails. Simulate the whole motion before trying it on a robot.
