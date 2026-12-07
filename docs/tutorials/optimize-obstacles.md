---
file_format: mystnb
kernelspec:
  name: python3
keywords: avoid, collision, clearance, trajectory
---

# Plan around an obstacle

In this tutorial there is an obstacle near the path of the soft arm. The optimizer has to pass
around it, using a virtual field that pushes the arm away. In the first part this field has a fixed
place, and the optimizer chooses how strong it should be. In the second there are five possible
places, and the optimizer decides which ones it needs.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The arm and the controller in place

The example continues from [Optimizing a virtual mechanism](optimize.md). The arm hangs from its
base and is held by a soft spring. The arm comes to rest first, and the duration and the number of
nodes are the same:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-290-290"))  # hangs from its base
tip = arm.point(s=1.0)
kin = vmc.Kinematics(arm)

hold = vmc.Mechanism("hold")  # the controller in place
hold.add("drag", vmc.LinearSpring(tip - [0.01, 0.0, 0.70], 10.0))
hold.add("damp", vmc.LinearDamper(tip, 2.0))
hold.add("gravity", vmc.GravityCompensation(arm))
held = vmc.VirtualMechanismSystem(arm, hold)

plant = vmc.sim.ModelPlant(arm)
settle = vmc.VMCController(vmc.compile(held))
vmc.sim.run(plant, settle, vmc.sim.SimClock(1 / 330), T=12.0)
q0 = plant.q.copy()  # the arm at rest under the spring in place
HORIZON, SWAP, NODES = 5.0, 2.0, 21  # [s], [s]
```

## Around an obstacle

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

Now both plans run on the simulated arm, [as before](optimize.md#checking-the-plan-in-simulation),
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
from myst_nb import glue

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
way and compare. The easiest way is to change the [scales](optimize.md#good-to-know), which are the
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

## Which fields to keep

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

To optimize a controller again and again while the robot moves, continue with [Quasi-static
tuning](quasistatic.md). For motions that repeat, see [Plan periodic motions and virtual
states](optimize-periodic.md).
