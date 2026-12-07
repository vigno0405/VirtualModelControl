---
file_format: mystnb
kernelspec:
  name: python3
keywords: gait, cycle, trajectory
---

# Plan periodic motions and virtual states

Walking, swimming and swinging are motions that repeat. This tutorial plans such a motion, and the
optimizer finds not only its shape but also how long one cycle takes. The second part plans the
motion of a controller that has moving parts of its own.

The robot is a mass on a spring. It is very simple on purpose, because the solution is known and the
result can be checked.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt
```

## A periodic motion with a free period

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
from myst_nb import glue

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
- **No swaps.** `initial` and `transition`, which plan a [swap](optimize.md), can't be used together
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
