---
file_format: mystnb
kernelspec:
  name: python3
keywords: optimization, trajectory, plan, gains, solver
---

# Optimizing a virtual mechanism

In this tutorial we choose the stiffness of a virtual spring by optimization instead of by
hand. We plan the motion of the soft arm together with the spring that drives it, using the
arm's own dynamics, and then check the plan by running the [swap](swaps.md) on the simulated arm.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The task

The hanging soft arm is held by a soft spring, the controller in place. We want to swap to a
spring that pulls the tip to a target, with a force of at most 2 N, and to choose its
stiffness: stiff enough to arrive, soft enough not to waste effort.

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

The stiffness is a `Param` with bounds, which the optimizer keeps to; `scope="stage"` makes it
live in a compiled controller, so that `controller.set` can change it later. The planned motion
starts at rest, so we first let the arm settle under the controller in place:

```{code-cell} python
plant = vmc.sim.ModelPlant(arm)
settle = vmc.VMCController(vmc.compile(held))
vmc.sim.run(plant, settle, vmc.sim.SimClock(1 / 330), T=12.0)
q0 = plant.q.copy()  # the arm at rest under the spring in place
```

## The problem

A `Problem` is a system whose Params we optimize, plus blocks. The `Collocation` block plans the
motion of the closed loop from `q0`:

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

The unknowns are the arm's configuration, velocity and acceleration at 21 nodes, 0.25 s apart.
The constraints are the arm's dynamics at every node, written without inverting its mass matrix,
and the trapezoid rule between the nodes, so the whole motion is solved at once and errors do
not pile up along the horizon. The motion starts at rest where the arm is.

`initial` is the controller in place. Its torques fade out while the new ones fade in over
`transition`, with the same blend as a [swap](swaps.md), so the plan is what the swap executes.

`free` names the Params to optimize, with the names of `problem.params`: the mechanism, the
element and the Param. It takes glob patterns, such as `new.*.stiffness`. Every Param not named
stays at its value when the program is built. Two terms make the cost:

- `Effort(0.2)`: 0.2 times the integral of the squared motor torques over the horizon;
- `Cost(tip - target, t_from=SWAP)`: the integral of the squared distance of the tip to
  the target, from the end of the transition on: arrive, and stay.

Any library coordinate can stand where `tip - target` stands, and `Bound` keeps a coordinate
within limits (see below).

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

The solver ended with {glue:text}`status` after {glue:text}`iterations` iterations. It chose a
stiffness of {glue:text}`k:.0f` N/m. The cost has two parts, {glue:text}`effort:.2e` for the
effort and {glue:text}`reach:.2e` for the distance to the target, and the largest violation of
a constraint is {glue:text}`violation:.0e`. `plan` also holds the motion at the nodes (`t`, `q`,
`v`, `a`), the motor torques `u` and the weight `blend` of the new controller.

## Is it a minimum?

To see it, we solve again with the stiffness fixed at each of several values. `parameter` makes a
Param an input of each solve instead of a variable, so the program is built once and every solve
is only the solver running again:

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

The optimized stiffness sits at the bottom of the curve, at the sweep's own minimum
({glue:text}`best:.0f` N/m on this grid). The bottom is flat: from 40 N/m up, the cost is at
most {glue:text}`flat:.0f` % above the minimum. Too soft a spring arrives late, and a stiffer
one spends effort for little.

## Checking the plan in simulation

The plan uses the same dynamics as the simulator, so running it should give the planned motion.
`apply` puts the optimized Params into a controller, and a `SwapController` blends it in over the
planned transition:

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

The tip starts {glue:text}`start:.0f` mm from the target and ends {glue:text}`end:.0f` mm from
it: the spring is limited to 2 N and the arm pushes back. The simulated distance follows the
plan within {glue:text}`gap:.1f` mm at the nodes. The dotted line marks the end of the swap.

```{code-cell} python
:tags: [remove-output]
viz.animate(arm, log, "optimize.mp4", springs=[(1.0, target)], trace=1.0,
            invert=True)
```

```{video} optimize.mp4
:caption: The swap to the planned spring: the tip moves towards the target (cross) and stays.
```

## Where the spring pulls to

The spring's reference does not have to be the target. We make it a parameter and let the
stiffness be optimized at each of the reference's candidate points. `search_references` tries
the points of a grid around the target, one reference at a time, and keeps the plan with the
lowest cost among those that converged. The program is built once and every point is only
another solve, warm-started from the best plan so far:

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

Radius and step are in meters: a radius of 6 cm and a step of 6 cm give the target and its six
neighbors. The status says how each solve ended: an acceptable level counts as converged, and a
point that did not converge has no cost. The best reference lies {glue:text}`offset:.0f` mm from
the target along z, and it lowers the cost by {glue:text}`gain:.1f` %, with a stiffness of
{glue:text}`k_search:.0f` N/m: for this task the target is already a good reference. Moving it
sideways costs {glue:text}`sideways_min:.1f` to {glue:text}`sideways_max:.0f` times more (a solve of
this non-convex plan can end at a different optimum from another point's, and the CasADi version
changes where: read the statuses). `found.result` is the plan, `found.references` the point that gave it, and
`found.candidates` every point tried.

## Where the arm rests

A plan spends its time getting there. When only the pose at rest matters, `Equilibrium` takes the
place of `Collocation`: it solves for a configuration where the controller's torques balance the
arm's own forces, with the same terms and the same free Params. The spring is the optimized one
from above, and nothing is free yet:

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

The arm rests {glue:text}`there:.1f` mm from the target, where the plan ended, and the solve took
{glue:text}`ms:.0f` ms. With the reference free, the nearest it can rest is
{glue:text}`nearest:.1f` mm: the spring saturates at 2 N, so no reference pulls harder. A
`Bound` holds at the equilibrium too. `Cost` and `Effort` weigh its single node once.

## Limits

`Bound` keeps a coordinate within limits at every node but the first, which is the fixed start.
Here the tip must stay below 30 mm in x, and the stiffness has to give way:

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

Without the bound the tip goes to {glue:text}`x_free:.0f` mm; with it the tip stops at the
limit, and the optimizer picks a softer spring, {glue:text}`k_capped:.1f` N/m. The Bound's
coordinate can be anything the library knows: a joint, a distance to a sphere or a plane (see
[Contact](contact.md)), the sum of several, or your own `vmc.Custom`.

## Solvers

`Problem(system, solver=...)` chooses a preset by name. `opt.PRESETS` lists them: `"ipopt"`
(the default, with a quasi-Newton Hessian), `"ipopt-exact"` (exact Hessians, far fewer
iterations on a shooting), `"sqp"` (CasADi's SQP with the QP solver `qrqp`, any other with the
`qpsol` option), `"rti"` (one SQP iteration) and `"fatrop"`. A preset needs its plugin in your
CasADi build, and `opt.solver.available(name)` tells.

They are compared here on a `Shooting`, the other way to plan a motion: the horizon is cut into
intervals, and in each the closed loop is simulated as `vmc.sim.rollout` does, the controller's
command held for `substeps` control steps; constraints join each interval to the next. A mass
of 1 kg is pulled to 1 m by a spring capped at 5 N, and the plan picks the spring's stiffness
and reference in each of 10 intervals (`steps`). All presets but `"rti"` find the same plan:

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

The default `"ipopt"` takes {glue:text}`it_ipopt` iterations against {glue:text}`it_exact` for
`"ipopt-exact"`, as its Hessian is approximate, and ends at an acceptable level; `"rti"` is one
step from a cold start, so its plan is not the optimum. On a harder shooting the quasi-Newton
Hessian can use all of its 500 iterations without converging (it does on another problem with
CasADi 3.8.2): take `"ipopt-exact"` for a shooting, and read `plan.converged`.

Which QP solver the SQP presets use is the `qpsol` option, and not every one of CasADi's
suits a shooting. Tried on this problem with CasADi 3.7 and 3.8: `qrqp` (the default), `qpoases`
and `daqp` find the same plan; `proxqp` stops at the iteration limit; `hpipm` needs the QP in
stage order, and the program orders its variables by kind (all the $q$, then all the $v$);
`ipqp` needs a positive definite Hessian, which a shooting QP does not have, and fails;
`highs` reports an optimum with a primal infeasibility above its own tolerance, and a looser
tolerance does not help; `osqp` needs a newer OSQP library than the one in that CasADi build.
Your build may differ: pass the name in `qpsol` and read `plan.converged`.

The library's `"fatrop"` treats the program as one general problem, without the stages it was
made for, so it does not scale with the horizon as FATROP can: for a long horizon take
`"ipopt-exact"`.

## Good to know

- **Scales.** The solver works on q, v and a divided by `Collocation(scales=(s_q, s_v, s_a))`,
  the typical sizes of the three, `(1, 1, 1)` by default. Scaling does not change the problem,
  but it changes the solver's path, and a problem with several local optima can end in a
  different one: try other scales, or other starting values, when a plan looks poor.
- **Schemes.** `Collocation(scheme="hermite-simpson")` integrates to fourth order instead of
  second. It adds the acceleration at the middle of every interval to the unknowns, so each node
  costs more, but far fewer nodes give the same agreement with a simulation.
- **Starting values.** The free Params start at their current values, and the `warm_start`
  argument of `solve` takes a previous `Result` (or a dict of `q`, `v`, `a` and `params`) to
  start from its plan.
- **What is rebuilt.** The values of the free Params and of the parameters, and the bounds of
  the free Params, are read at every solve. Everything else (a gain, a limit such as the 2 N
  here) is folded in when the program is built: to change it, make it free or a parameter, or
  build a new `Problem`.
- **Options.** `Problem(system, solver="ipopt-exact")` takes a preset (see "Solvers"
  above), and `options={...}` overrides its defaults: IPOPT's are
  listed in `opt.IPOPT`, and any other IPOPT option is accepted, such as `"ipopt.max_wall_time"`.
  Changing `problem.options` later makes the next solve create the solver again.
- **Status.** `plan.converged` is true for a solution and for an acceptable one; read
  `plan.status` and `plan.violation` before trusting a plan.
- **Your own term.** Subclass `opt.Term` and write `cost(trajectory)` and
  `constraints(trajectory)`, and `coordinates()` to list the coordinates it uses;
  `trajectory.coordinate(c)` gives a coordinate and its rate at every node.
- **Stopping.** `progress(iteration, cost, params, q)` of `solve` is called at every
  iteration; return `True` from it to stop the solve there (the status is
  `User_Requested_Stop`).
- **A larger plant.** `Problem(system, plant=robot)` takes the dynamics from `robot` while the
  controller stays written for other coordinates (the two cranks of the turtle, a robot's
  motors): it reads the plant's motors as it does in a simulation. `q0` and the terms are in
  the plant's coordinates, and a plan equals the simulation step for step
  ([Crawl with a flywheel](crawl.md) shows it on the crawler).
- **Limits.** `Collocation` needs the robot's configuration in a flat space, which every robot
  of the library has but `turtle.crawler`, whose body floats. `Shooting` also plans a floating
  body, with unit quaternions at its nodes.

More plans: [around an obstacle, and which fields to keep](optimize-obstacles.md), and
[a periodic motion and a controller with virtual states](optimize-periodic.md).

To change a running controller within an energy budget, see [Energy and
passivity](energy.md), and to tune one by trial runs instead of a plan, see
[Tuning](tuning.md). To tune a running controller again at every step from the measured
configuration, on a path without inertia and within a tank, see
[Quasi-static tuning](quasistatic.md).
