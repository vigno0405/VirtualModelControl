---
file_format: mystnb
kernelspec:
  name: python3
keywords: gains, optimize, search
---

# Tuning the damping of a spring

The stiffness of a spring is usually decided by the task. How much damping does it need? With too
little, the robot overshoots and oscillates. With too much it is slow, and with far too much the
whole control loop becomes unstable.

This tutorial takes a spring on a fingertip and answers the question in two ways, first with a
formula and then by trying. After that it looks for the point where too much damping makes the loop
unstable.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The mass the spring moves

How the tip moves depends on the mass that the spring has to move. This isn't simply the mass of the
last phalanx, because the whole finger moves with it. What the spring feels is the *effective mass*
in the direction of the motion, $m = 1 / (u^\top J M^{-1} J^\top u)$. Here $M$ is the mass matrix of
the finger, $J$ is the Jacobian of the tip and $u$ the direction:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import adapt

finger = adapt.add_dynamics(adapt.finger())
kin = vmc.Kinematics(finger)
q0 = np.array([0.3, 0.3])  # [rad], the motors' start
start = kin.position(q0, "tip")
goal = kin.position([0.9, 0.7], "tip")  # [m], a reachable goal

plant = vmc.sim.ModelPlant(finger, q0=q0)
M = np.array(plant.dynamics.mass(q0, plant.p))
J = kin.jacobian(q0, "tip")
u = (goal - start) / np.linalg.norm(goal - start)
m = 1.0 / (u @ J @ np.linalg.solve(M, J.T) @ u)
print(f"effective mass {1000 * m:.1f} g")
```

## Stiffness and damping

The finger now behaves like a simple mass on a spring. The stiffness $K$ decides how quickly the tip
moves, with the natural frequency $\sqrt{K/m}$. It also decides how firmly the tip stays at its
goal, since a push $F$ moves it by $F/K$.

The damping $D$ decides whether the tip overshoots. The limit between overshooting and arriving
slowly is the critical damping, $D_c = 2\sqrt{K m}$. The next plot tries a few values around it:

```{code-cell} python
K, dt = 100.0, 1 / 500  # [N/m], and the control period [s]
D_c = 2 * np.sqrt(K * m)

def simulate(D, plant=None, T=1.0):
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.LinearSpring(finger.point("tip") - goal, K))
    ctrl.add("damp", vmc.LinearDamper(finger.point("tip"), D))
    ctrl.add("gravity", vmc.GravityCompensation(finger))
    system = vmc.VirtualMechanismSystem(finger, ctrl)
    controller = vmc.VMCController(vmc.compile(system))
    plant = plant or vmc.sim.ModelPlant(finger, q0=q0)
    return vmc.sim.run(plant, controller, vmc.sim.SimClock(dt), T=T)

def distance(log):  # [mm] from the tip to the goal
    tips = np.array([kin.position(q, "tip") for q in log.arrays()["q"]])
    return 1000 * np.linalg.norm(tips - goal, axis=1)

fig, ax = plt.subplots()
for ratio in (0.25, 0.5, 1.0, 2.0):
    log = simulate(ratio * D_c)
    label = f"$D = {ratio:g}\\,D_c$"
    ax.plot(log.arrays()["t"], distance(log), label=label)
ax.set_xlabel("time [s]")
ax.set_ylabel("tip to goal [mm]")
ax.set_xlim(0, 0.5)
ax.legend(fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

glue("m", float(1000 * m), display=False)
glue("D_c", float(D_c), display=False)
glue("K", K, display=False)
past, arrival = {}, {}  # [mm] beyond the goal along the motion, [steps]
for r in (0.25, 0.5, 1.0, 2.0):
    run = simulate(r * D_c, T=0.5)
    tips = np.array([kin.position(q, "tip") for q in run.arrays()["q"]])
    past[r] = 1000 * ((tips - goal) @ u).max()
    near = distance(run)
    arrival[r] = np.argmax(near < 0.05 * near[0])  # within 5 % of the start
assert past[0.25] > past[0.5] > 1.0 and past[2.0] < 1e-3  # no overshoot
assert arrival[2.0] > arrival[1.0] > 0  # twice D_c arrives later
glue("past_c", float(past[1.0]), display=False)
```

With $K$ = {glue:text}`K:.0f` N/m and a mass of {glue:text}`m:.1f` g, the critical damping is
$D_c$ = {glue:text}`D_c:.2f` N·s/m. Below this value the tip goes past the goal and oscillates. At twice
this value it doesn't overshoot, but it arrives later.

The formula is not perfect. It uses the mass at the beginning of the motion, while the mass changes
as the finger moves. This is why even with $D_c$ the tip goes {glue:text}`past_c:.1f` mm too far.

```{code-cell} python
:tags: [remove-output]
log = simulate(0.5 * D_c, T=0.4)
viz.animate(finger, log, "tuning.mp4", plane="yz", invert=True,
            springs=[("tip", goal)], trace="tip", speed=0.1)
```

```{video} tuning.mp4
:caption: With half the critical damping, the fingertip overshoots its goal (red cross) and rings; ten times slower than real time.
```

## Search for the damping

A formula is a good start, but a more complicated controller may not have one. The alternative is a
search. A *cost* says how good a run was, and an algorithm chooses which values to try. Here the
cost is the distance between the tip and the goal, summed over the run, so a tip that arrives
quickly and stays there has a low cost.

`vmc.optimization` has five algorithms, and they all work in the same way. `ask` returns some
candidates, and after the runs, `tell` gives the algorithm their costs. The runs can be simulations,
as here, or experiments on the real robot. `opt.tune(searcher, cost, rounds)` repeats this
automatically. The example tries three of the algorithms:

- `Grid(lower, upper, points)` tries values at regular intervals. One round is enough, because it
  gives all of them at once.
- `CMAES(start, step, lower, upper, size=...)` starts from a guess and moves towards the better
  candidates. For this one the loop is written out, to show what `tune` does.
- `Bayes(lower, upper, initial=...)` builds a statistical model of the cost (a Gaussian process),
  and tries the value where it expects the largest improvement. It is the best choice when only a
  few runs are possible.

The other two are `Random(lower, upper, size=...)`, and
`ExtremumSeeking(start, amplitude, gain, ...)`, which makes small test movements around the current
value. If a run fails, return `inf` or NaN as its cost, and it will count as the worst so far.

```{code-cell} python
from virtualmodelcontrol import optimization as opt


def cost(x):  # [mm s]
    return float(distance(simulate(x[0], T=0.5)).sum() * dt)


grid = opt.tune(opt.Grid([0.1 * D_c], [3 * D_c], 25), cost, rounds=1)

search = opt.CMAES([2 * D_c], 0.5 * D_c, [0.1 * D_c], [3 * D_c], size=6)
for _ in range(5):
    candidates = search.ask()  # the dampings to try
    costs = [cost(x) for x in candidates]  # one run each
    search.tell(candidates, costs)

bayes = opt.tune(opt.Bayes([0.1 * D_c], [3 * D_c], initial=4), cost, 12)

fig, ax = plt.subplots()
x, y = (np.array(h) for h in zip(*grid.history, strict=True))
ax.plot(x[:, 0] / D_c, y, ".-", label="grid")
x, y = (np.array(h) for h in zip(*search.history, strict=True))
ax.plot(x[:, 0] / D_c, y, "o", label="CMA-ES")
x, y = (np.array(h) for h in zip(*bayes.history, strict=True))
ax.plot(x[:, 0] / D_c, y, "s", label="Bayes")
ax.set_xlabel("$D / D_c$")
ax.set_ylabel("cost [mm s]")
ax.legend(loc="upper right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
glue("grid", float(grid.best[0] / D_c), display=False)
glue("cma", float(search.best[0] / D_c), display=False)
glue("runs", len(search.history), display=False)
glue("grid_runs", len(grid.history), display=False)
glue("bayes_runs", len(bayes.history), display=False)
glue("bayes", float(bayes.best[0] / D_c), display=False)
critical = cost([D_c]) / grid.best_cost - 1  # what the formula's damping costs
assert 0 <= critical < 0.01
glue("critical", 100 * float(critical), display=False)
worst = max(search.best_cost, bayes.best_cost) / grid.best_cost - 1
assert abs(grid.best[0] - search.best[0]) < 0.3 * D_c, (grid.best, search.best)
assert worst < 0.01, (grid.best_cost, search.best_cost, bayes.best_cost)
glue("flat", 100 * float(worst), display=False)
```

The three algorithms find similar values. The grid says {glue:text}`grid:.2f` $D_c$ after
{glue:text}`grid_runs` runs, CMA-ES {glue:text}`cma:.2f` $D_c$ after {glue:text}`runs`, and `Bayes`
{glue:text}`bayes:.2f` $D_c$ after {glue:text}`bayes_runs`. They are not identical because the curve
is almost flat near its minimum. The three best costs are within {glue:text}`flat:.1f` % of each
other. And how good was the formula? With $D_c$ the cost is only {glue:text}`critical:.1f` % higher
than the best.

To search over several Params at once, `opt.bounds_of(system.params, names)` returns their lower
bounds, upper bounds and current values as vectors, and `system.params.set_vector(x, names)` writes
a candidate back.

With a good model of the whole motion, a search by trying isn't needed. [Planning with
the full dynamics](optimize.md) uses the derivatives of the model, and is much more efficient.

## The loop limits the damping

Why not simply use a lot of damping, to be safe? Because the controller is not continuous. It
measures the velocity at the beginning of each period, and the force it computes stays the same
until the next one. On a real robot it even arrives about one period late. If the damper is too
strong, it doesn't just stop the tip but pushes it back, more strongly at every step.

For a mass $m$ and a control period $\Delta t$, the limit is $D < 2m/\Delta t$. If every command
arrives one period late, it is $D < m/\Delta t$.

This can be checked in simulation. The damping increases until the finger becomes unstable, with and
without the delay. The delay comes from the same plant as in [Extend the
library](extend.md#a-new-plant):

```{code-cell} python
class Late:
    """The simulated finger, receiving each command one step late."""

    def __init__(self, plant):
        self.plant, self.u = plant, np.zeros_like(plant.u)

    @property
    def t(self):
        return self.plant.t

    def read(self):
        return self.plant.read()

    def write(self, cmd):
        self.plant.write(vmc.Signals(self.t, motor_torque=self.u))
        self.u = np.array(cmd["motor_torque"], dtype=float)

    def advance(self, dt):
        self.plant.advance(dt)

def unstable(log):  # the tip still moving fast at the end, or diverged
    v = np.diff(distance(log)[-100:]) / dt
    return not np.all(np.isfinite(v)) or np.abs(v).max() > 10.0  # [mm/s]

dampers = np.arange(1.0, 14.0, 0.5)  # [N·s/m]
first = {}
for name, late in (("sampled", False), ("one step late", True)):
    for D in dampers:
        plant = vmc.sim.ModelPlant(finger, q0=q0)
        if unstable(simulate(D, Late(plant) if late else plant)):
            first[name] = float(D)
            break
print(f"m/dt = {m / dt:.1f} N·s/m; first unstable damper: {first}")
```

```{code-cell} python
:tags: [remove-cell]
glue("limit", float(m / dt), display=False)
glue("limit2", float(2 * m / dt), display=False)
q_end = simulate(D_c).arrays()["q"][-1]  # where the tip ends
J_end = kin.jacobian(q_end, "tip")
M_end = np.array(plant.dynamics.mass(q_end, plant.p))
masses = 1 / np.linalg.eigvalsh(J_end @ np.linalg.solve(M_end, J_end.T))[-2:]
m_end = masses.min()  # the lightest direction of the tip
assert abs(first["sampled"] - 2 * m_end / dt) < 1.0
assert abs(first["one step late"] - m_end / dt) < 0.5
glue("m_end", float(1000 * m_end), display=False)
glue("limit2_end", float(2 * m_end / dt), display=False)
glue("limit_end", float(m_end / dt), display=False)
glue("late", first["one step late"], display=False)
glue("sampled", first["sampled"], display=False)
```

Without the delay the loop becomes unstable at {glue:text}`sampled:.1f` N·s/m, and the formula
predicted {glue:text}`limit2:.1f`. With the delay it happens at {glue:text}`late:.1f` N·s/m, and the
prediction was {glue:text}`limit:.1f`.

The predictions are a little too low, again because of the mass. The formula uses the mass in the
direction of the motion at the start, but the damper acts in all directions, until the end. With the
smallest mass at the final pose, which is {glue:text}`m_end:.1f` g, the limits become
{glue:text}`limit2_end:.1f` and {glue:text}`limit_end:.1f` N·s/m. These agree with the simulation,
which tried a value every 0.5 N·s/m.

:::{tip}
On a real robot, stay well below the limit. The delay of a real loop is usually longer than one
period, so the limit is lower than here. For more damping, make the loop faster or reduce the delay.
:::

## Reading the energies

There is another way to see whether a controller behaves well, which is to look at its energy. The
energy stored in the spring should go down, and the damper should be what dissipates it. The
compiled controller computes both. What `energy` and `power` return is listed in the [energy
tutorial](energy.md).

```{code-cell} python
log = simulate(D_c)
rows = log.arrays()
ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(finger.point("tip") - goal, K))
ctrl.add("damp", vmc.LinearDamper(finger.point("tip"), D_c))
compiled = vmc.compile(vmc.VirtualMechanismSystem(finger, ctrl))
p, z = compiled.live_values(), np.zeros(0)  # no virtual state
V = [float(compiled.energy(q, v, z, p, t)[0])  # the stored energy
     for q, v, t in zip(rows["q"], rows["v"], rows["t"].ravel())]
P = [float(compiled.power(q, v, z, p, t)[1])  # the dampers' power
     for q, v, t in zip(rows["q"], rows["v"], rows["t"].ravel())]
dissipated = -np.cumsum(P) * dt

fig, ax = plt.subplots()
ax.plot(rows["t"], 1000 * np.array(V), label="stored in the spring")
ax.plot(rows["t"], 1000 * dissipated, label="dissipated by the damper")
ax.set_xlabel("time [s]")
ax.set_ylabel("energy [mJ]")
ax.set_xlim(0, 0.5)
ax.legend(fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
V = np.array(V)
glue("V0", float(1000 * V[0]), display=False)
glue("gone", float(rows["t"].ravel()[np.argmax(V < 0.01 * V[0])]), display=False)
glue("dissipated", float(1000 * dissipated[-1]), display=False)
```

At the beginning the spring contains {glue:text}`V0:.0f` mJ, which is $\tfrac12 K d^2$ for the
initial distance $d$. After {glue:text}`gone:.2f` s, 99 % of it is gone. The damper has dissipated
{glue:text}`dissipated:.0f` mJ, almost the same amount. The small difference is the work of the
other forces on the finger, which are gravity and its compensation. The [energy tutorial](energy.md)
shows how to account for all of them.
