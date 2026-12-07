---
file_format: mystnb
kernelspec:
  name: python3
keywords: optimization, trajectory, plan, gains, solver
---

# Optimizing a virtual mechanism

In the previous tutorials the stiffness of the springs was chosen by hand. In this one an
optimization chooses it. The optimizer takes a description of the task, and plans the motion of a
soft arm together with the spring that produces it. Then the result runs on the simulated arm, to
see if the plan was right.

The tutorial plans a [swap](swaps.md), so it helps to know what that is.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The task

A soft arm hangs from its base, and a soft spring holds it. The controller has to change to another
spring that pulls the tip to a target, with at most 2 N. How stiff should the new spring be? It must
be stiff enough to arrive, but without wasting effort.

There are two controllers, the one in place (`hold`) and the new one (`new`):

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt, viz
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-290-290"))  # hangs from its base
tip = arm.point(s=1.0)
target = [0.05, 0.02, 0.71]  # [m]

hold = vmc.Mechanism("hold")  # the controller in place
hold.add("drag", vmc.LinearSpring(tip - [0.01, 0.0, 0.70], 10.0))
hold.add("damp", vmc.LinearDamper(tip, 2.0))
hold.add("gravity", vmc.GravityCompensation(arm))
held = vmc.VirtualMechanismSystem(arm, hold)

stiffness = vmc.Param("stiffness", 20.0, bounds=(1.0, 300.0), scope="stage")
reference = vmc.Ref("reference", 3, target)  # where the spring pulls to
new = vmc.Mechanism("new")  # the controller to plan
spring = vmc.TanhSpring(tip - reference, stiffness, 2.0)  # [N/m], [N]
new.add("pull", spring)
new.add("damp", vmc.LinearDamper(tip, 2.0))
new.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, new)
```

The stiffness is a `Param` with bounds, and the optimizer stays within them. With `scope="stage"` it
can change on a running controller.

The plan has to start from where the arm really is. So the old controller is first simulated until
the arm is at rest:

```{code-cell} python
plant = vmc.sim.ModelPlant(arm)
settle = vmc.VMCController(vmc.compile(held))
vmc.sim.run(plant, settle, vmc.sim.SimClock(1 / 330), T=12.0)
q0 = plant.q.copy()  # the arm at rest under the spring in place
```

## The problem

A `Problem` contains the system, and the description of the task is added to it one block at a time:

```{code-cell} python
HORIZON, SWAP, NODES = 5.0, 2.0, 21  # [s], [s]


def build(free=(), parameters=(), terms=()):
    problem = opt.Problem(system)
    problem.add(opt.Collocation(q0, HORIZON, NODES, initial=held,
                                transition=SWAP))
    problem.free(*free)
    problem.parameter(*parameters)
    problem.add(opt.Effort(0.2))
    problem.add(opt.Cost(tip - target, t_from=SWAP, name="reach"))
    for term in terms:
        problem.add(term)
    return problem


problem = build(free=["new.pull.stiffness"])
plan = problem.solve()
print(plan.status, plan.iterations, plan.params, plan.costs)
```

These are the blocks.

**`Collocation`** plans the motion, from `q0`, over 5 seconds. The motion is described at 21
moments, called nodes, 0.25 s apart. At every node the configuration, the velocity and the
acceleration have to satisfy the dynamics of the arm. All the nodes are solved together, so the
errors don't grow along the motion.

`initial` says which controller is in place, and `transition` how long the swap takes. The plan uses
the same blend as a real [swap](swaps.md), so it describes exactly what will happen.

**`free`** says which Params the optimizer can choose. The names are those of `problem.params`, and
patterns such as `new.*.stiffness` work too. All the other Params keep their values.

**`Effort` and `Cost`** describe the task. `Effort(0.2)` is the integral of the squared motor
torques, multiplied by 0.2. `Cost(tip - target, t_from=SWAP)` is the integral of the squared
distance between the tip and the target, after the swap has ended. So the arm should arrive, stay
there, and not use too much torque. In place of `tip - target` there can be any
[coordinate](coordinates.md).

The call to `solve` then finds the solution.

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

k_found = plan.params["new.pull.stiffness"].item()
glue("status", plan.status, display=False)
glue("iterations", plan.iterations, display=False)
glue("k", k_found, display=False)
glue("effort", plan.costs["effort"], display=False)
glue("reach", plan.costs["reach"], display=False)
glue("violation", plan.violation, display=False)
```

The solver ended with {glue:text}`status` after {glue:text}`iterations` iterations, and chose a
stiffness of {glue:text}`k:.0f` N/m. The cost is {glue:text}`effort:.2e` for the effort plus
{glue:text}`reach:.2e` for the distance. The equations are satisfied within
{glue:text}`violation:.0e`.

`plan` also contains the motion at the nodes (`t`, `q`, `v` and `a`), the torques `u`, and the
weight of the new controller during the swap, `blend`.

## Is it a minimum?

Is this really the best stiffness? To check it, the problem can be solved for many fixed values.
With `parameter`, the stiffness is no longer chosen by the optimizer, but given at every `solve`.
The problem is built only once, so each solve is quick:

```{code-cell} python
sweep = build(parameters=["new.pull.stiffness"])
ks = np.geomspace(5.0, 300.0, 25)
costs = np.array([sweep.solve({"new.pull.stiffness": k}).cost
                  for k in ks])

fig, ax = plt.subplots()
ax.semilogx(ks, 1e3 * costs, ".-", label="fixed stiffness")
ax.plot([k_found], [1e3 * plan.cost], "o", ms=10, label="optimized")
ax.set_xlabel("stiffness [N/m]")
ax.set_ylabel(r"cost [$10^{-3}$]")
ax.legend(loc="upper right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
best = ks[np.argmin(costs)]
assert abs(np.log(best / k_found)) < 0.3, (best, k_found)
assert plan.cost <= costs.min() * (1 + 1e-3)
assert costs[0] > 2 * costs.min() and costs[-1] > costs.min()  # soft, stiff
glue("best", float(best), display=False)
glue("flat", float(100 * (costs[ks > 40].max() / plan.cost - 1)),
     display=False)
```

The value found by the optimizer is at the bottom of the curve. The best of the fixed values is
{glue:text}`best:.0f` N/m. With a spring that is too soft, the tip arrives late. A stiffer one uses
a little more effort, but not much. From 40 N/m up, the cost is at most {glue:text}`flat:.0f` %
above the minimum. So for this task the exact value isn't critical, and this is also good to know.

## Checking the plan in simulation

A plan is only a prediction. The next step does the swap on the simulated arm and compares. `apply`
writes the optimized values into a controller, and a `SwapController` blends it in:

```{code-cell} python
controller = vmc.VMCController(vmc.compile(system))
plan.apply(controller)  # the exact energy jump [J], 0 before its first step
swap = vmc.control.SwapController(
    vmc.VMCController(vmc.compile(held)))
swap.swap(controller, SWAP)

sim = vmc.sim.ModelPlant(arm, q0=q0)
log = vmc.sim.run(sim, swap, vmc.sim.SimClock(1 / 330), T=HORIZON)
```

```{code-cell} python
kin = vmc.Kinematics(arm)
rows = log.arrays()
t = rows["t"].ravel()


def distance(q):  # [mm] from the tip to the target
    return 1e3 * np.linalg.norm(kin.position(q, 1.0) - target)


simulated = np.array([distance(q) for q in rows["q"]])
planned = np.array([distance(q) for q in plan.q])
at_nodes = np.interp(plan.t, t, simulated)

fig, ax = plt.subplots()
ax.plot(t, simulated, label="simulated swap")
ax.plot(plan.t, planned, "o", label="plan")
ax.axvline(SWAP, color="gray", linestyle=":")
ax.set_xlabel("time [s]")
ax.set_ylabel("tip to target [mm]")
ax.legend(loc="upper right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
gap = np.abs(at_nodes - planned).max()
assert gap < 2.0, gap
glue("gap", float(gap), display=False)
glue("start", float(planned[0]), display=False)
glue("end", float(planned[-1]), display=False)
```

The circles are the plan, the line is the simulation, and the dotted line is the end of the swap.
They agree within {glue:text}`gap:.1f` mm. The tip starts {glue:text}`start:.0f` mm from the target
and arrives within {glue:text}`end:.0f` mm. It can't come closer, because the arm resists and the
spring can't pull with more than 2 N.

```{code-cell} python
:tags: [remove-output]
viz.animate(arm, log, "optimize.mp4", springs=[(1.0, target)], trace=1.0,
            invert=True)
```

```{video} optimize.mp4
:caption: The swap to the planned spring: the tip moves towards the target (cross) and stays.
```

## Where the spring pulls to

So far the spring pulled towards the target. But maybe another point is better. `search_references`
tries the points of a small grid around the target, and for each of them optimizes the stiffness. It
keeps the best plan:

```{code-cell} python
plan.apply(system)  # the system's stiffness is now the optimized one
search = build(free=["new.pull.stiffness"],
               parameters=["new.pull.reference"])
found = opt.search_references(
    search, {"new.pull.reference": target}, radius=0.06, step=0.06)

key = "new.pull.reference"
for c in found.candidates:
    offset = 1e3 * (np.array(c["references"][key]) - target)  # [mm]
    cost = np.nan if c["cost"] is None else c["cost"]  # None: not converged
    print(f"{offset.round().astype(int).tolist()} mm  "
          f"{c['status']:<26} {cost:.2e}")
```

```{code-cell} python
:tags: [remove-cell]
anchor = found.candidates[0]["cost"]
offset = 1e3 * (found.references["new.pull.reference"] - target)
assert np.count_nonzero(np.round(offset)) == 1 and abs(offset[2]) > 1, offset
glue("offset", float(np.abs(offset).max()), display=False)
glue("gain", float(100 * (1 - found.result.cost / anchor)), display=False)
sideways = [c["cost"] for c in found.candidates
            if c["cost"] is not None
            and np.abs(np.array(c["references"][key]) - target)[:2].max() > 1e-6]
assert len(sideways) >= 2 and min(sideways) > anchor  # the target is the better reference
glue("sideways_min", float(min(sideways) / anchor), display=False)
glue("sideways_max", float(max(sideways) / anchor), display=False)
glue("k_search", found.result.params["new.pull.stiffness"].item(), display=False)
```

Each line is one point. With a radius and a step of 6 cm, the search tried the target and its six
neighbors. The table also shows how each solve ended. If it didn't converge, there is no cost.

The best point is {glue:text}`offset:.0f` mm from the target, along $z$, with a stiffness of
{glue:text}`k_search:.0f` N/m. But the cost improves by only {glue:text}`gain:.1f` %, so the target
was already a good choice. If the point moves sideways, the cost becomes
{glue:text}`sideways_min:.1f` to {glue:text}`sideways_max:.0f` times higher.

The best plan is in `found.result`, its point in `found.references`, and all the points in
`found.candidates`. This kind of problem can have several solutions, and the result may depend on
the version of CasADi, so always look at the status of each point.

## Where the arm rests

Sometimes only the place where the arm stops is important, and not how it moves. Then use
`Equilibrium` instead of `Collocation`. It looks for the configuration where all the forces balance,
and it is much faster. The costs and the free Params work in the same way. The first plan keeps the
spring found above, and the second also lets the optimizer choose where it pulls:

```{code-cell} python
def miss(rest):  # [mm] from the tip at rest to the target
    return 1e3 * np.linalg.norm(kin.position(rest.q[0], 1.0) - target)


rest = opt.Problem(system)
rest.add(opt.Equilibrium(q0))  # q0 is the first guess
rest.add(opt.Cost(tip - target, name="miss"))
there = rest.solve()

rest.free("new.pull.reference")  # now ask for the best reference
nearest = rest.solve()
```

```{code-cell} python
:tags: [remove-cell]
assert abs(miss(there) - planned[-1]) < 1.0, (miss(there), planned[-1])
assert miss(nearest) < miss(there)
glue("there", float(miss(there)), display=False)
glue("ms", 1e3 * float(there.seconds), display=False)
glue("nearest", float(miss(nearest)), display=False)
```

With the same spring, the arm stops {glue:text}`there:.1f` mm from the target, as in the plan. This
took {glue:text}`ms:.0f` ms. If the optimizer can also move the point where the spring pulls, it
arrives at {glue:text}`nearest:.1f` mm. It can't do better, because of the limit of 2 N.

## Limits

Often there is something that the robot must not do. A `Bound` keeps a coordinate within limits
during the whole motion, except at the first node, which is fixed. Suppose that the tip must not go
beyond 30 mm along $x$:

```{code-cell} python
wall = opt.Bound(tip[0], upper=0.03, name="wall")
capped = build(free=["new.pull.stiffness"], terms=[wall]).solve()
x_free = 1e3 * np.array([kin.position(q, 1.0)[0] for q in plan.q])
x_capped = 1e3 * np.array([kin.position(q, 1.0)[0] for q in capped.q])

fig, ax = plt.subplots()
ax.plot(plan.t, x_free, label="free")
ax.plot(capped.t, x_capped, label="with the bound")
ax.axhline(30.0, color="gray", linestyle=":")
ax.set_xlabel("time [s]")
ax.set_ylabel("tip x [mm]")
ax.legend(loc="lower right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
assert capped.converged and x_capped[1:].max() <= 30.0 + 1e-3
glue("k_capped", capped.params["new.pull.stiffness"].item(), display=False)
glue("x_free", float(x_free.max()), display=False)
```

Without the limit the tip goes to {glue:text}`x_free:.0f` mm. With the limit it stops exactly there,
and for this the optimizer has chosen a softer spring of {glue:text}`k_capped:.1f` N/m. A `Bound`
can act on any coordinate: a joint, the distance from a sphere or a plane (see
[Contact](contact.md)), or a `vmc.Custom`.

## Solvers

This section can be skipped at first. The default solver works for most problems, and
`Problem(system, solver=...)` chooses another one:

| Name | What it is |
| --- | --- |
| `"ipopt"` | The default. It approximates the second derivatives. |
| `"ipopt-exact"` | IPOPT with exact second derivatives. It needs far fewer iterations on a `Shooting`. |
| `"sqp"` | The SQP method of CasADi, with the QP solver `qrqp` |
| `"rti"` | A single iteration of SQP, for problems solved again and again |
| `"fatrop"` | FATROP |

Not every installation of CasADi contains all of them. `opt.solver.available(name)` checks it.

The comparison uses a small problem. It is a `Shooting`, the other way to plan a motion. It divides
the time into intervals and simulates each of them, exactly as `vmc.sim.rollout` does, and then
requires that each interval starts where the previous one ended. A mass of 1 kg is pulled to 1 m by
a spring with a limit of 5 N. The plan chooses the stiffness and the goal of the spring in each of
10 intervals:

```{code-cell} python
import time
from virtualmodelcontrol.models import JointSpace

body = vmc.Mechanism("robot", model=JointSpace(1, unit="m"))
xm = body.joint(0)
body.add("mass", vmc.Inertance(xm, 1.0))
body.add("friction", vmc.LinearDamper(xm, 1.0))
k_mass = vmc.Param("stiffness", 2.0, bounds=(0.5, 50.0), scope="stage")
goal = vmc.Param("goal", [0.0], bounds=(-1.0, 2.0), scope="stage")
pull = vmc.Mechanism("ctrl")
pull.add("spring", vmc.TanhSpring(xm - vmc.Ref("goal", 1, goal),
                                  k_mass, 5.0))  # [N/m], [N]
pull.add("damper", vmc.LinearDamper(xm, 1.0))
mass_system = vmc.VirtualMechanismSystem(body, pull)
STEPS = ["ctrl.spring.stiffness", "ctrl.spring.goal"]

rows = {}
for name in opt.PRESETS:
    if not opt.solver.available(name):
        continue
    p = opt.Problem(mass_system, solver=name)
    p.add(opt.Shooting([0.0], 1.0, 11, steps=STEPS, substeps=5))
    p.add(opt.Effort(0.01))
    p.add(opt.Cost(xm - 1.0, 1.0, name="reach"))
    p.solve()  # builds the program and the solver
    start = time.perf_counter()
    result = p.solve()
    rows[name] = (result.iterations, result.cost,
                  1e3 * (time.perf_counter() - start), result.status)
for name, (iterations, cost, ms, _) in rows.items():
    print(f"{name:<12}{iterations:>4} iterations {ms:>6.1f} ms  "
          f"cost {cost:.4f}")
```

```{code-cell} python
:tags: [remove-cell]
costs = [c for name, (_, c, _, _) in rows.items() if name != "rti"]
assert max(costs) - min(costs) < 0.01 * min(costs), costs
assert rows["ipopt"][0] > 2 * rows["ipopt-exact"][0]  # the quasi-Newton Hessian needs more
assert "Acceptable" in rows["ipopt"][3]  # it ends at an acceptable level
glue("it_ipopt", int(rows["ipopt"][0]), display=False)
glue("it_exact", int(rows["ipopt-exact"][0]), display=False)
```

All of them find the same plan except `"rti"`, which does only one iteration. The default takes
{glue:text}`it_ipopt` iterations, and `"ipopt-exact"` only {glue:text}`it_exact`. On more difficult
problems, the default can reach its limit of 500 iterations without a solution. So for a `Shooting`,
use `"ipopt-exact"` and check `plan.converged`.

The SQP methods solve a QP at every iteration, and the option `qpsol` chooses how. These are the
results with the solvers of CasADi 3.7 and 3.8 on this problem:

- `qrqp` (the default), `qpoases` and `daqp` find the same plan.
- `proxqp` stops at its limit of iterations.
- `highs` reports an optimum that violates its own tolerance.
- `hpipm` needs the variables ordered by time, while the library orders them by kind.
- `ipqp` fails, because it needs a positive definite Hessian.
- `osqp` needs a newer version of its library than the one in that CasADi.

With another version of CasADi this may be different.

FATROP is made for long motions divided into stages. The `"fatrop"` of the library doesn't use the
stages, so it doesn't have that advantage. For a long motion, use `"ipopt-exact"`.

## Good to know

**When the plan looks wrong**

- Read `plan.status` and `plan.violation` before trusting a plan. `plan.converged` is true for a
  solution, and also for one that the solver considers acceptable.
- Try another starting point. The free Params start from their current values. `warm_start` starts
  from a previous result, or from a dictionary with `q`, `v`, `a` and `params`.
- Try other scales. The solver divides q, v and a by `Collocation(scales=(s_q, s_v, s_a))`, which
  should be their typical sizes. This doesn't change the problem, but the solver takes another path,
  and if there are several solutions it may find a better one.
- For more precision, `Collocation(scheme="hermite-simpson")` needs far fewer nodes to agree with a
  simulation, although each node costs more.

**Solving many times**

- At every solve, the problem reads again the values of the free Params and of the parameters, and
  the bounds of the free ones. Everything else, like the 2 N of this spring, is fixed when the
  problem is built. To change it, make it a parameter, or build a new `Problem`.
- `options={...}` changes the options of the solver. Those of IPOPT are in `opt.IPOPT`, and others
  can be added, such as `"ipopt.max_wall_time"`.
- To stop a solve, give it a function `progress(iteration, cost, params, q)`. It is called at every
  iteration, and when it returns `True` the solver stops.

**Going further**

- For a new cost or constraint, make a subclass of `opt.Term` with the methods `cost(trajectory)`,
  `constraints(trajectory)` and `coordinates()`. `trajectory.coordinate(c)` returns a coordinate and
  its rate at every node.
- If the controller sees only a part of the robot, like the two cranks of the turtle, use
  `Problem(system, plant=robot)`. The dynamics come from `robot`, and `q0` and the costs are in its
  coordinates. [Crawl with a flywheel](crawl.md) does this.
- `Collocation` works for all the robots of the library except `turtle.crawler`, because its body
  floats freely. For a floating body, use `Shooting`.

- [Plan around an obstacle](optimize-obstacles.md) adds an obstacle, and lets the optimizer choose
  which elements to keep.
- [Plan periodic motions and virtual states](optimize-periodic.md) is for motions that repeat.
- [Quasi-static tuning](quasistatic.md) optimizes a controller while the robot moves.

- [Tuning](tuning.md) is for the cases without a model, where the only way is to try.
- [Energy and passivity](energy.md) explains how to apply a result to a running controller within a
  budget of energy.
