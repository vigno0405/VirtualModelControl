---
file_format: mystnb
kernelspec:
  name: python3
keywords: virtual mass, moving parts, dynamic controller, trajectory
---

# Planning a controller with virtual states

A controller can have [moving parts of its own](coordinates.md#virtual-states), for example a
virtual mass that pulls the robot. Their motion can be planned too, without anything special. The
optimizer recognizes the virtual states and adds them to the unknowns.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## A mass that follows another

In this example a mass is tied to a virtual mass $z$ by a spring, and another spring pulls $z$ to a
goal. Where should the goal be, for the real mass to be at 1 m after 2 s?

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt

line = vmc.Mechanism("line", model=vmc.models.JointSpace(1, unit="m"))
pos = line.joint(0)
line.add("mass", vmc.Inertance(pos, 1.0))
line.add("friction", vmc.LinearDamper(pos, 1.0))

goal = vmc.Param("goal", 1.0, bounds=(-5.0, 5.0), unit="m", scope="stage")
follower = vmc.Mechanism("follower")
z = follower.add_state("z", 1, unit="m")  # the virtual mass
follower.add("inertia", vmc.Inertance(z, 0.5))
follower.add("link", vmc.LinearSpring(pos - z, 10.0))
follower.add("anchor", vmc.LinearSpring(z - vmc.Ref("goal", 1, goal), 4.0))
follower.add("damper", vmc.LinearDamper(z, 2.0))
tied = vmc.VirtualMechanismSystem(line, follower)

reach = opt.Problem(tied)
reach.add(opt.Collocation([0.0], 3.0, 31, scheme="hermite-simpson"))
reach.add(opt.Bound(pos, 1.0, 1.0, t_from=2.0, t_to=2.0, name="arrive"))
reach.add(opt.Effort(0.1))
reach.free("follower.anchor.goal")
tied_plan = reach.solve()
print(tied_plan.status, tied_plan.params, tied_plan.z.shape)
```

`plan.z` contains the virtual state at every node, first the position of $z$ and then its velocity.
It starts from the `initial=` of `add_state`, which here is 0. To start from somewhere else, use
`Collocation(z0=...)`.

## The check in simulation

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
from myst_nb import glue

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

## Good to know

- For a swap from a controller that has virtual states, pass the running controller as `initial`.
  The plan then starts from its current state.
- In a periodic motion, the virtual states have to repeat too. This isn't possible for a state that
  only grows, such as the angle of a flywheel.
- `Equilibrium` also puts the virtual states at rest. A controller that drives something
  continuously has no equilibrium.
