---
file_format: mystnb
kernelspec:
  name: python3
keywords: optimization, trajectory, plan, gains, solver, avoid, collision, clearance, gait, cycle, shooting
---

# Planning with the full dynamics

In the previous tutorials the stiffness of the springs was chosen by hand. In this one an
optimization chooses it. It plans the whole motion before the robot moves, together with the springs
that produce it, and takes everything into account, including the inertia of the robot.

There are two ways to optimize a controller, and each has its own page:

| | Planning with the full dynamics (this page) | [Quasi-static tuning](quasistatic.md) |
| --- | --- | --- |
| **When it runs** | Once, before the motion | Again and again, while the robot moves |
| **Inertia** | Included | Left out |
| **Time for a solution** | From a fraction of a second to minutes | Tens of milliseconds |
| **Good for** | Fast motions, motions that repeat, controllers with moving parts, a precise prediction of the path | Slow robots with a lot of damping, targets and obstacles that move |

For a robot that moves slowly, such as a soft arm, start with quasi-static tuning. This page is for
the cases in which the inertia matters, or in which the path has to be known in advance.

The page starts with the method, then plans a first motion and checks it in simulation. After that
it adds [an obstacle](#around-an-obstacle), and goes on with [motions that
repeat](#motions-that-repeat). These last two parts can be read separately.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## How collocation works

A simulation starts from the beginning and computes one step after the other. *Collocation* does it
in another way. It divides the motion into a few moments $t_0, \dots, t_N$, called *nodes*, and
treats the configuration $q_k$, the velocity $v_k$ and the acceleration $a_k$ at all the nodes as
unknowns. The Params $\theta$ of the controller are unknowns too. Then it looks for the values of
all of them that cost the least and satisfy two conditions.

1. **At every node the robot obeys its dynamics**, with the torques $u$ that the controller gives
   there:

   $$
   M(q_k)\,a_k + h(q_k, v_k) = B(q_k)\,u(q_k, v_k, \theta) ,
   $$

   where $M$ is the mass matrix and $h$ contains all the other forces of the robot.
2. **The nodes fit together.** Between two nodes, $\Delta t$ apart, the velocity has to change as
   the accelerations say, and the configuration as the velocities say:

   $$
   v_{k+1} = v_k + \tfrac{\Delta t}{2}(a_k + a_{k+1}) , \qquad
   q_{k+1} = q_k + \tfrac{\Delta t}{2}(v_k + v_{k+1}) .
   $$

   This is the trapezoid rule, the default. `scheme="hermite-simpson"` uses a more precise one.

All the nodes are solved together, so the errors don't grow along the motion, and a limit such as
"stay away from this obstacle" is simply one more condition at every node. The price is the size of
the problem. A soft arm with 9 coordinates and 21 nodes has 567 unknowns, besides the Params.

## A first plan

A soft arm hangs from its base, and a soft spring holds it. The controller has to change to another
spring that pulls the tip to a target, with at most 2 N. How stiff should the new spring be? It must
be stiff enough to arrive, but without wasting effort. This is the plan of a [swap](swaps.md), so it
helps to know what that is.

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

### The problem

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

**`Collocation`** plans the motion, from `q0`, over 5 seconds, with 21 nodes 0.25 s apart.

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

### Is it a minimum?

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

### Checking the plan in simulation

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

### Where the spring pulls to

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

### Where the arm rests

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

### Limits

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

## Around an obstacle

Now there is an obstacle near the path of the same arm. The optimizer has to pass around it, using a
virtual field that pushes the arm away. In the first part this field has a fixed place, and the
optimizer chooses how strong it should be. In the second there are five possible places, and the
optimizer decides which ones it needs.

The obstacle is a sphere with a radius of 2 cm, close to the way that the arm would take to a new
target. A `GaussianSpring` from the center of the sphere to a point of the arm, at $s = 0.6$, pushes
the arm away.

The arm should always stay at least 2 cm from the surface of the sphere. This is a `Bound` on the
`SphereDistance`. Since the whole arm could touch, and not only the tip, the bound checks 41 points
along it:

```{code-cell} python
goal = [0.20, 0.0, 0.66]  # [m]
ball, R = [0.15, 0.0, 0.50], 0.02  # the sphere's center and radius [m]

k = vmc.Param("k", 20.0, bounds=(1.0, 300.0), scope="stage")  # [N/m]
A = vmc.Param("A", 50.0, bounds=(0.0, 500.0), scope="stage")  # [N/m]
around = vmc.Mechanism("around")
around.add("pull", vmc.TanhSpring(tip - goal, k, 2.0))
around.add("push", vmc.GaussianSpring(arm.point(s=0.6) - ball, A,
                                      0.06))  # strength A, width 0.06 m
around.add("damp", vmc.LinearDamper(tip, 2.0))
around.add("gravity", vmc.GravityCompensation(arm))
detour = vmc.VirtualMechanismSystem(arm, around)

body = [arm.point(s=s) for s in np.linspace(0.0, 1.0, 41)]
clear = vmc.Stack(*[vmc.SphereDistance(p, ball, R) for p in body])


def plan_for(terms=(), scales=(1, 1, 1)):
    problem = opt.Problem(detour)
    problem.add(opt.Collocation(q0, HORIZON, NODES, initial=held,
                                transition=SWAP, scales=scales))
    problem.free("around.pull.stiffness", "around.push.strength")
    problem.add(opt.Effort(0.2))
    problem.add(opt.Cost(tip - goal, t_from=SWAP, name="reach"))
    for term in terms:
        problem.add(term)
    return problem.solve()


straight = plan_for()  # the sphere is not in the problem
safe = plan_for([opt.Bound(clear, lower=0.02, name="clear")])
```

The problem is solved twice. In the first one the sphere isn't there, so the optimizer has no reason
to push the arm away. In the second one it has to respect the distance.

Now both plans run on the simulated arm, [as before](#checking-the-plan-in-simulation),
and the plot shows how close the arm comes to the sphere:

```{code-cell} python
def swap_to(plan):
    controller = vmc.VMCController(vmc.compile(detour))
    plan.apply(controller)
    swap = vmc.control.SwapController(vmc.VMCController(vmc.compile(held)))
    swap.swap(controller, SWAP)
    sim = vmc.sim.ModelPlant(arm, q0=q0)
    return vmc.sim.run(sim, swap, vmc.sim.SimClock(1 / 330), T=HORIZON)


def gap(q):  # [cm] from the arm to the sphere's surface, at its closest
    points = [kin.position(q, s) for s in np.linspace(0.0, 1.0, 101)]
    return 100 * (min(np.linalg.norm(p - ball) for p in points) - R)


runs = {"without the bound": swap_to(straight).arrays(),
        "with the bound": swap_to(safe).arrays()}

fig, ax = plt.subplots()
for name, rows in runs.items():
    ax.plot(rows["t"][::5], [gap(q) for q in rows["q"][::5]], label=name)
ax.plot(safe.t, [gap(q) for q in safe.q], "o", label="plan")
ax.axhline(2.0, color="gray", linestyle=":")
ax.set_xlabel("time [s]")
ax.set_ylabel("distance to the sphere [cm]")
ax.legend(loc="upper right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
low = [min(gap(q) for q in rows["q"][::5]) for rows in runs.values()]
assert low[0] < 1.0 and 1.9 < low[1] < 2.0, low  # a little under the 2 cm
assert straight.params["around.push.strength"].item() < 1.0  # field off
glue("low_straight", float(low[0]), display=False)
glue("low_safe", float(low[1]), display=False)
glue("k_safe", safe.params["around.pull.stiffness"].item(), display=False)
glue("a_safe", safe.params["around.push.strength"].item(), display=False)
glue("a_straight", straight.params["around.push.strength"].item(), display=False)
```

Without the bound the arm passes {glue:text}`low_straight:.1f` cm from the sphere, and the strength
of the field is {glue:text}`a_straight:.0f`. With the bound the optimizer turned the field on, with
a strength of {glue:text}`a_safe:.0f` N/m, and chose a spring of {glue:text}`k_safe:.0f` N/m.

The simulated arm stays {glue:text}`low_safe:.2f` cm away. This can be slightly less than the
required 2 cm (the dotted line), because the bound is checked only at the nodes and at 41 points. If
the distance is critical, ask for a little more.

### Do the scales matter?

A problem like this can have several solutions, so it is a good habit to solve it again in another
way and compare. The easiest way is to change the [scales](#good-to-know), which are the
typical sizes of q, v and a:

```{code-cell} python
other = plan_for([opt.Bound(clear, lower=0.02, name="clear")],
                 scales=(0.05, 0.3, 20.0))
for result in (safe, other):
    print(result.iterations, {n: round(v.item(), 1)
                              for n, v in result.params.items()})
```

```{code-cell} python
:tags: [remove-cell]
assert abs(other.cost / safe.cost - 1) < 1e-3, (other.cost, safe.cost)
for name, value in safe.params.items():
    assert abs(other.params[name].item() / value.item() - 1) < 0.02, name
glue("iters", safe.iterations, display=False)
glue("iters_other", other.iterations, display=False)
```

The two solutions are the same, after {glue:text}`iters` and {glue:text}`iters_other` iterations.
This gives some confidence, although it isn't a proof. It is worth doing the same for every new
task.

### Which fields to keep

Why is the field at $s = 0.6$, and not somewhere else? The optimizer can make this decision as well.
There are five fields along the arm. Each is inside a `Gated` element, which multiplies its force by
a number between 0 and 1, the *gate*. The optimizer can choose the gates.

By itself it would probably use a bit of everything. To obtain a simple controller, a `Sparsity`
term makes every open gate cost something. A field that isn't really useful then closes:

```{code-cell} python
places = [0.3, 0.45, 0.6, 0.75, 0.9]  # candidate fields, along the arm [s]

fields = vmc.Mechanism("fields")
fields.add("pull", vmc.TanhSpring(tip - goal, k, 2.0))
fields.add("damp", vmc.LinearDamper(tip, 2.0))
for i, s in enumerate(places):
    push = vmc.GaussianSpring(arm.point(s=s) - ball, 200.0, 0.06)
    fields.add(f"push{i}", vmc.Gated(push, 0.5))  # open halfway
fields.add("gravity", vmc.GravityCompensation(arm))
choice = vmc.VirtualMechanismSystem(arm, fields)


def choose(weight):
    problem = opt.Problem(choice)
    problem.add(opt.Collocation(q0, HORIZON, NODES, initial=held,
                                transition=SWAP))
    problem.free("fields.pull.stiffness", "fields.push*.gate")
    problem.add(opt.Effort(0.2))
    problem.add(opt.Cost(tip - goal, t_from=SWAP, name="reach"))
    problem.add(opt.Bound(clear, lower=0.02, name="clear"))
    if weight:
        problem.add(opt.Sparsity(weight, "fields.push*.gate"))
    return problem.solve()


many, few = choose(0.0), choose(3e-3)
gates = {name: [plan.params[f"fields.push{i}.gate"].item()
                for i in range(5)]
         for name, plan in (("no sparsity", many), ("sparsity", few))}

fig, ax = plt.subplots()
x = np.arange(5)
for dx, (name, values) in zip((-0.2, 0.2), gates.items()):
    ax.bar(x + dx, values, 0.4, label=name)
ax.set_xticks(x, [f"{s:g}" for s in places])
ax.set_xlabel("place of the field along the arm [s]")
ax.set_ylabel("gate")
ax.legend(fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
open_many = int(np.sum(np.array(gates["no sparsity"]) > 1e-3))
open_few = int(np.sum(np.array(gates["sparsity"]) > 1e-3))
assert many.converged and few.converged and open_few == 1 < open_many, gates
glue("open_many", open_many, display=False)
glue("place", places[int(np.argmax(gates["sparsity"]))], display=False)
glue("gate", float(max(gates["sparsity"])), display=False)
glue("k_few", few.params["fields.pull.stiffness"].item(), display=False)
```

Without the sparsity term, {glue:text}`open_many` fields are open. With it only one is left, at s =
{glue:text}`place`, with a gate of {glue:text}`gate:.2f` and a spring of {glue:text}`k_few:.0f` N/m.

Note that a gate isn't a switch. A gate of 0.3 means that the field is weaker. The weight of the
sparsity term decides how useful a field must be to stay. Problems of this kind are sensitive, and
another weight or another starting point may give a different set of fields. So solve it a few
times, and compare.

## Motions that repeat

Walking, swimming and swinging are motions that repeat. Here the optimizer finds not only the shape
of such a motion but also how long one cycle takes. The robot is a mass on a spring. It is very
simple on purpose, because the solution is known and the result can be checked.

### A free period

If a motion repeats, it is enough to plan one cycle and to require that it ends where it started.
This is what `Collocation(periodic=True)` does. The starting configuration isn't fixed any more, and
`q0` is only a first guess. With `free_time=(lower, upper)`, the optimizer also chooses the duration
of the cycle, between these two values.

A mass on a spring, with nothing that drives it, swings with the period $2\pi\sqrt{m/k}$. The size
of the swing is fixed, and the optimizer finds the motion:

```{code-cell} python
mass, stiff = 1.0, 4.0  # [kg], [N/m]
robot = vmc.Mechanism("swing", model=vmc.models.JointSpace(1, unit="m"))
pos = robot.joint(0)
robot.add("mass", vmc.Inertance(pos, mass))
robot.add("spring", vmc.LinearSpring(pos, stiff))
free_swing = vmc.VirtualMechanismSystem(robot, vmc.Mechanism("none"))

amp, nodes = 0.3, 41  # [m]
swing = opt.Problem(free_swing)
swing.add(opt.Collocation(
    [amp], 3.0, nodes, periodic=True, free_time=(2.0, 4.5),
    scheme="hermite-simpson"))
swing.add(opt.Bound(pos, amp, amp, t_from=0.0, t_to=0.0, name="start"))
swing.add(opt.Cost(pos, name="small"));
```

`Bound` fixes the position of the first node, with `t_from=0.0, t_to=0.0`. This is possible because
in a periodic motion the start is free. The nodes are chosen according to the initial duration, and
they stay the same if the duration changes.

There is also a small `Cost` on the position. Why? Because a wider swing that passes through the
given point would repeat as well. The cost makes the optimizer choose the smallest swing, the one
that turns around exactly at that point.

It is difficult for the solver to discover a swing if it starts from a robot at rest. So it gets a
first guess, a cosine with the wrong period:

```{code-cell} python
start = 3.0  # [s]
t0 = np.linspace(0.0, start, nodes)
guess = {"q": amp * np.cos(2 * np.pi * t0 / start)[:, None],
         "horizon": start}
orbit = swing.solve(warm_start=guess)
spring_period = 2 * np.pi * np.sqrt(mass / stiff)  # [s]
print(orbit.status, orbit.iterations, orbit.horizon, spring_period)
```

```{code-cell} python
:tags: [remove-cell]
err = abs(orbit.horizon / spring_period - 1)
assert orbit.converged and err < 1e-3, (orbit.status, err)
assert orbit.t[-1] == orbit.horizon or abs(orbit.t[-1] - orbit.horizon) < 1e-9
assert abs(orbit.q[-1, 0] - orbit.q[0, 0]) < 1e-6
glue("p_status", orbit.status, display=False)
glue("p_iter", orbit.iterations, display=False)
glue("p_found", orbit.horizon, display=False)
glue("p_exact", float(spring_period), display=False)
glue("p_err", float(err), display=False)
glue("p_start", start, display=False)
glue("p_nodes", nodes, display=False)
for side in (amp, None):  # an equality at a fixed horizon, or one side
    fixed = opt.Problem(free_swing)
    fixed.add(opt.Collocation([amp], spring_period, nodes, periodic=True,
                              scheme="hermite-simpson"))
    fixed.add(opt.Bound(pos, amp, side, t_from=0.0, t_to=0.0, name="start"))
    fixed.add(opt.Cost(pos, name="small"))
    kept = fixed.solve(warm_start={**guess, "horizon": spring_period})
    assert kept.converged == (side is None), (side, kept.status)
```

After {glue:text}`p_iter` iterations the solver ended with {glue:text}`p_status`. It started from
{glue:text}`p_start:.1f` s and found a period of {glue:text}`p_found:.4f` s. The exact value is
{glue:text}`p_exact:.4f` s, so the relative error is {glue:text}`p_err:.1e`, with
{glue:text}`p_nodes` nodes. The period is in `orbit.horizon`, and the times of the nodes are in
`orbit.t`.

```{code-cell} python
tt = np.linspace(0.0, spring_period, 200)

fig, ax = plt.subplots()
ax.plot(tt, amp * np.cos(2 * np.pi * tt / spring_period), label="exact")
ax.plot(orbit.t, orbit.q[:, 0], "o", ms=5, label="periodic plan")
ax.plot(t0, guess["q"][:, 0], ":", color="gray", label="first guess")
ax.set_xlabel("time [s]")
ax.set_ylabel("position [m]")
ax.legend(loc="lower left", fontsize=18);
```

The plan lies on the exact solution. The dotted line is the first guess, which was quite far.

### A controller that keeps time

With some friction the mass would stop by itself, and a controller has to keep it moving. The
controller is a spring whose goal moves back and forth as $a\cos\omega t + b\sin\omega t$. The goal
is the motion that needs the least effort, with a swing of 0.3 m.

The optimizer can choose $a$, $b$ and the period of the goal. Of course the motion can repeat only
if the goal repeats with the same period. `opt.Period(name)` guarantees this, by keeping the
duration of the plan equal to the Param of the period. These Params have `scope="episode"`, because
they change [between runs](parameters.md#scopes) and not during one:

```{code-cell} python
import casadi as ca

period = vmc.Param("period", 3.0, unit="s", bounds=(1.5, 6.0),
                   scope="episode")
cos = vmc.Param("cos", 0.0, unit="m", scope="episode")
sin = vmc.Param("sin", 0.0, unit="m", scope="episode")


def circle(t, period, cos, sin):  # repeats every `period` seconds
    phase = 2 * np.pi * t / period
    return cos * ca.cos(phase) + sin * ca.sin(phase)


rub = 0.8  # friction [N s/m]
rubbed = vmc.Mechanism("rubbed", model=vmc.models.JointSpace(1, unit="m"))
pos2 = rubbed.joint(0)
rubbed.add("mass", vmc.Inertance(pos2, mass))
rubbed.add("spring", vmc.LinearSpring(pos2, stiff))
rubbed.add("friction", vmc.LinearDamper(pos2, rub))

moving = vmc.Custom(circle, [vmc.Time()], dim=1, unit="m", params={
    "period": period, "cos": cos, "sin": sin})
pull = vmc.Mechanism("pull")
pull.add("spring", vmc.LinearSpring(pos2 - moving, 10.0))
keeps_time = vmc.VirtualMechanismSystem(rubbed, pull)

least = opt.Problem(keeps_time)
least.add(opt.Collocation(
    [amp], 3.0, nodes, periodic=True, free_time=(1.5, 6.0),
    scheme="hermite-simpson"))
least.free("pull.spring.period", "pull.spring.cos", "pull.spring.sin")
least.add(opt.Period("pull.spring.period"))
least.add(opt.Bound(pos2, amp, amp, t_from=0.0, t_to=0.0, name="start"))
least.add(opt.Effort(1.0))
best = least.solve()
print(best.status, best.horizon, best.params["pull.spring.period"])
```

Here too the solution can be computed by hand. The controller must give the force
$m\ddot x + c\dot x + kx$. For $x = a\cos\omega t$, the effort in one period is
$\frac{T}{2}a^2\left((k - m\omega^2)^2 + c^2\omega^2\right)$, with $T = 2\pi/\omega$. Its minimum is
at the positive root $s = \omega^2$ of $3m^2s^2 + (c^2 - 2km)s - k^2 = 0$:

```{code-cell} python
m, c, k = mass, rub, stiff
s = max(np.roots([3 * m**2, c**2 - 2 * k * m, -(k**2)]).real)
period_best = 2 * np.pi / np.sqrt(s)


def effort(T):  # [N^2 s] over one period, for x = amp cos(2 pi t / T)
    w = 2 * np.pi / T
    return T / 2 * amp**2 * ((k - m * w**2) ** 2 + (c * w) ** 2)


Ts = np.linspace(1.5, 6.0, 200)
fig, ax = plt.subplots()
ax.plot(Ts, effort(Ts), label="closed form")
ax.plot([best.horizon], [best.cost], "o", ms=10, label="found")
ax.axvline(spring_period, color="gray", linestyle=":")
ax.set_xlabel("period [s]")
ax.set_ylabel(r"effort [N$^2$ s]")
ax.legend(loc="upper right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
assert best.converged, best.status
assert abs(best.horizon / period_best - 1) < 1e-3, (best.horizon, period_best)
assert abs(best.cost / effort(period_best) - 1) < 1e-3
tied_period = best.params["pull.spring.period"].item()
assert abs(tied_period / best.horizon - 1) < 1e-9
glue("b_found", best.horizon, display=False)
glue("b_exact", float(period_best), display=False)
glue("b_cost", best.cost, display=False)
glue("b_spring", float(spring_period), display=False)
glue("b_iter", best.iterations, display=False)
```

The optimizer found a period of {glue:text}`b_found:.3f` s, with an effort of
{glue:text}`b_cost:.4f` N$^2$ s, in {glue:text}`b_iter` iterations. The formula says
{glue:text}`b_exact:.3f` s. Without friction, the natural period of the spring would be
{glue:text}`b_spring:.3f` s (the dotted line). So with friction it is better to move at a slightly
different rhythm.

The values of $a$, $b$ and the period are in `best.params`, and `apply` writes them to a controller
as usual.

Here is some advice for problems of this kind:

- **Give a good first guess.** Pass the `q` of the motion (and `v` and `a`, if available) and its
  `horizon` as `warm_start`. From a robot at rest, the solver may not find any swing.
- **Don't fix too much.** If both the duration and the starting position are fixed, there may be
  more equations than unknowns, and the solver complains. Use a limit on one side only,
  `Bound(pos, amp, None, ...)`, or let the duration be free.
- **No swaps.** `initial` and `transition`, which plan a [swap](swaps.md), can't be used together
  with `periodic` or `free_time`.
- **New terms.** If the duration is free, `trajectory.dt`, `trajectory.times` and
  `trajectory.horizon` are expressions and not numbers. To make the time itself a cost, use
  `weight * trajectory.horizon`.

## A controller with virtual states

A controller can have [moving parts of its own](coordinates.md#virtual-states), for example a
virtual mass that pulls the robot. Their motion can be planned too, without anything special. The
optimizer recognizes the virtual states and adds them to the unknowns.

In this example a mass is tied to a virtual mass $z$ by a spring, and another spring pulls $z$ to a
goal. Where should the goal be, for the real mass to be at 1 m after 2 s?

```{code-cell} python
line = vmc.Mechanism("line", model=vmc.models.JointSpace(1, unit="m"))
pos3 = line.joint(0)
line.add("mass", vmc.Inertance(pos3, 1.0))
line.add("friction", vmc.LinearDamper(pos3, 1.0))

goal = vmc.Param("goal", 1.0, bounds=(-5.0, 5.0), unit="m", scope="stage")
follower = vmc.Mechanism("follower")
z = follower.add_state("z", 1, unit="m")  # the virtual mass
follower.add("inertia", vmc.Inertance(z, 0.5))
follower.add("link", vmc.LinearSpring(pos3 - z, 10.0))
follower.add("anchor", vmc.LinearSpring(z - vmc.Ref("goal", 1, goal), 4.0))
follower.add("damper", vmc.LinearDamper(z, 2.0))
tied = vmc.VirtualMechanismSystem(line, follower)

reach = opt.Problem(tied)
reach.add(opt.Collocation([0.0], 3.0, 31, scheme="hermite-simpson"))
reach.add(opt.Bound(pos3, 1.0, 1.0, t_from=2.0, t_to=2.0, name="arrive"))
reach.add(opt.Effort(0.1))
reach.free("follower.anchor.goal")
tied_plan = reach.solve()
print(tied_plan.status, tied_plan.params, tied_plan.z.shape)
```

`plan.z` contains the virtual state at every node, first the position of $z$ and then its velocity.
It starts from the `initial=` of `add_state`, which here is 0. To start from somewhere else, use
`Collocation(z0=...)`.

As always, a simulation checks the plan:

```{code-cell} python
tied_plan.apply(tied)
check = vmc.sim.rollout(tied, [0.0], 3.001, 0.001, max_step=0.001,
                      integrator="rk4")
rows = np.round(tied_plan.t / 0.001).astype(int)
error = np.abs(tied_plan.q[:, 0] - check["q"][rows, 0]).max()

fig, ax = plt.subplots()
ax.plot(tied_plan.t, tied_plan.q[:, 0], label="mass")
ax.plot(tied_plan.t, tied_plan.z[:, 0], label="virtual mass")
ax.plot(check["t"], check["q"][:, 0], "k:", label="simulation")
found = tied_plan.params["follower.anchor.goal"]
ax.axhline(found, color="gray", linestyle="--")
ax.set_xlabel("time [s]")
ax.set_ylabel("position [m]")
ax.legend(loc="lower right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
assert tied_plan.converged, tied_plan.status
assert abs(tied_plan.q[20, 0] - 1.0) < 1e-6 and tied_plan.z.shape == (31, 2)
assert error < 2e-3, error
assert tied_plan.q[:, 0].max() > found  # it overshoots the goal
assert np.abs(tied_plan.z[:, 0]).max() > 0.5
glue("v_goal", float(tied_plan.params["follower.anchor.goal"]), display=False)
glue("v_error", float(1e3 * error), display=False)
```

The goal has to be at {glue:text}`v_goal:.3f` m. The mass passes 1 m exactly after 2 s, and goes
past the goal before it settles. The plan and the simulation agree within {glue:text}`v_error:.1f`
mm. With `Shooting` instead of `Collocation`, they would agree exactly, because it uses the same
steps as the simulator.

Some things to remember about virtual states:

- For a swap from a controller that has virtual states, pass the running controller as `initial`.
  The plan then starts from its current state.
- In a periodic motion, the virtual states have to repeat too. This isn't possible for a state that
  only grows, such as the angle of a flywheel.
- `Equilibrium` also puts the virtual states at rest. A controller that drives something
  continuously has no equilibrium.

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
  coordinates.
- `Collocation` works for all the robots of the library except `turtle.crawler`, because its body
  floats freely. For a floating body, use `Shooting`.

- If the feet or the fingers of a robot stick and slip, the cost has many small minima, and the
  optimizer stops at the one closest to its start. In such a case it is better to try on the robot,
  with `adaptation.DitherSeeking` or as in [Tuning](tuning.md).

To optimize a controller while the robot moves, continue with [Quasi-static tuning](quasistatic.md).
Without a model, the only way is to try, as in [Tuning](tuning.md). [Energy and
passivity](energy.md) explains how to apply a result to a running controller within a limit of
energy.
