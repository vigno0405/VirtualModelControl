---
file_format: mystnb
kernelspec:
  name: python3
keywords: IPOPT, SQP, FATROP, convergence, scales, warm start, options, shooting
---

# Planning: advice and solvers

Sometimes a plan doesn't converge, or it converges to something strange. The first part of this page
says what to try, and how to solve the same problem many times. The second part compares the
solvers, and can be skipped at first.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## When a plan looks wrong

- Read `plan.status` and `plan.violation` before trusting a plan. `plan.converged` is true for a
  solution, and also for one that the solver considers acceptable.
- Try another starting point. The free Params start from their current values. `warm_start` starts
  from a previous result, or from a dictionary with `q`, `v`, `a` and `params`.
- Try other scales. The solver divides q, v and a by `Collocation(scales=(s_q, s_v, s_a))`, which
  should be their typical sizes. This doesn't change the problem, but the solver takes another path,
  and if there are several solutions it may find a better one.
- For more precision, `Collocation(scheme="hermite-simpson")` needs far fewer nodes to agree with a
  simulation, although each node costs more.

## Solving many times

- At every solve, the problem reads again the values of the free Params and of the parameters, and
  the bounds of the free ones. Everything else, like the largest force of a `TanhSpring`, is fixed
  when the problem is built. To change it, make it a parameter, or build a new `Problem`.
- `options={...}` changes the options of the solver. Those of IPOPT are in `opt.IPOPT`, and others
  can be added, such as `"ipopt.max_wall_time"`.
- To stop a solve, give it a function `progress(iteration, cost, params, q)`. It is called at every
  iteration, and when it returns `True` the solver stops.

## Going further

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

## Solvers

The default solver works for most problems, and `Problem(system, solver=...)` chooses another one:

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
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt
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
from myst_nb import glue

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

To optimize a controller while the robot moves, continue with [Quasi-static tuning](quasistatic.md).
Without a model, the only way is to try, as in [Tuning](tuning.md). [Energy and
passivity](energy.md) explains how to apply a result to a running controller within a limit of
energy.
