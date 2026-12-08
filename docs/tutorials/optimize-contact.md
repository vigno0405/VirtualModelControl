---
file_format: mystnb
kernelspec:
  name: python3
keywords: touch, press, impact, landing, force, table, trajectory
---

# Planning a contact

A finger moves down to a table and then presses on it with 2 N. If it moves quickly, the fingertip
hits the table, and for a moment the force is much larger. If it moves slowly, it arrives late. The
optimizer chooses a controller that arrives in time and lands gently.

A plan can include a contact, because the table is only another spring of the robot. The difficulty
is that this spring starts suddenly, at the moment of the touch. This page shows how to make the
touch smooth enough for the optimizer. The elements are explained in [Contact](contact.md).

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The finger and the table

The table is a plane 6 cm from the base of the finger, whose $z$ axis points down. It is a
`ContactSpring` that belongs to the robot.

Normally its force begins exactly at the surface, with a corner. The optimizer follows the
derivatives, and at a corner they change suddenly. With `smoothing`, the force begins gradually,
over about a millimeter. `push` is the force of this spring, for a fingertip that has gone `deep`
meters into the table:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt
from virtualmodelcontrol.robots import adapt

TABLE, K, SMOOTH = 0.06, 1000.0, 5e-4  # [m], [N/m], [m]
finger = adapt.add_dynamics(adapt.finger())
tip = finger.point("tip")
gap = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, TABLE])
finger.add("table", vmc.ContactSpring(gap, K, smoothing=SMOOTH))


def push(deep):  # [N]
    x = deep / SMOOTH
    return K * SMOOTH * np.logaddexp(0.0, x) / (1 + np.exp(-x))


d = np.linspace(-2e-3, 3e-3, 200)  # [m]
fig, ax = plt.subplots()
ax.plot(1e3 * d, K * np.maximum(d, 0.0), "--", color="0.6",
        label="with a corner")
ax.plot(1e3 * d, push(d), label="smooth")
ax.set_xlabel("depth into the table [mm]")
ax.set_ylabel("force [N]")
ax.legend();
```

In the controller, one spring holds the fingertip in its place along $y$. Another one pulls it down,
to a `depth` below the surface, and a damper slows it down. The optimizer will choose the depth and
the damping:

```{code-cell} python
depth = vmc.Param("depth", 0.08, bounds=(0.06, 0.15), scope="stage")
damping = vmc.Param("damping", 20.0, bounds=(0.1, 50.0), scope="stage")
ctrl = vmc.Mechanism("ctrl")
ctrl.add("hold", vmc.LinearSpring(tip[1] - 0.05, 100.0))  # [N/m]
ctrl.add("press", vmc.LinearSpring(tip[2] - vmc.Ref("depth", 1, depth),
                                   100.0))
ctrl.add("damp", vmc.LinearDamper(tip, damping))  # [N·s/m]
ctrl.add("gravity", vmc.GravityCompensation(finger))
system = vmc.VirtualMechanismSystem(finger, ctrl)
DEPTH, DAMPING = "ctrl.press.depth", "ctrl.damp.damping"
```

When the fingertip is on the table, a depth of 8 cm stretches the spring by 2 cm, which gives about
2 N. So the depth is easy to guess. The damping isn't, and the first two runs compare a small and a
large one:

```{code-cell} python
q0 = np.array([0.5, 0.5])  # [rad]
T = 0.6  # [s]
kin = vmc.Kinematics(finger)


def force(q):  # [N] on the table
    return push(kin.position(q, "tip")[2] - TABLE)


def run(values):
    controller = vmc.VMCController(vmc.compile(system))
    controller.set(values)
    plant = vmc.sim.ModelPlant(finger, q0=q0, max_step=1e-4)
    log = vmc.sim.run(plant, controller, vmc.sim.SimClock(1e-3), T=T)
    return np.array([force(q) for q in log.arrays()["q"]])


quick, slow = run({DAMPING: 1.0}), run({DAMPING: 20.0})
print(f"at most {quick.max():.1f} N and {slow.max():.1f} N")
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

t = 1e-3 * np.arange(quick.size)
assert quick.max() > 5.0 and slow.max() < 2.5, (quick.max(), slow.max())
glue("quick_max", float(quick.max()), display=False)
glue("quick_at", float(t[np.argmax(quick > 1.0)]), display=False)
glue("slow_at", float(t[np.argmax(slow > 1.0)]), display=False)
```

With the small damping, the force already passes 1 N after {glue:text}`quick_at:.2f` s, but the
fingertip hits the table and the force reaches {glue:text}`quick_max:.1f` N. With the large one
there is no impact, and it takes {glue:text}`slow_at:.2f` s.

## The plan

The task is described with the distance from the table, because this distance also says something
before the touch, when the force is still zero. `sink` is how deep the fingertip has to go for a
certain force:

- The `Cost` asks for the depth that gives 2 N, from 0.1 s to the end. So the fingertip should be
  there after 0.1 s.
- The `Bound` doesn't allow more than 2.5 N at any time, not even in the landing.

```{code-cell} python
def sink(newtons):  # [m]
    return np.interp(newtons, push(d), d)


problem = opt.Problem(system, solver="ipopt-exact")
problem.add(opt.Collocation(q0, T, 121, scales=(1.0, 10.0, 100.0)))
problem.free(DEPTH, DAMPING)
problem.add(opt.Cost(gap + sink(2.0), 1e6, t_from=0.1, name="press"))
problem.add(opt.Bound(gap, lower=-sink(2.5), name="gentle"))
plan = problem.solve()
print(plan.status, plan.iterations, plan.params)
```

There are 121 nodes, one every 5 ms. A landing lasts a few hundredths of a second, and the plan sees
it only if there are several nodes in that time. The weight of the cost is large because the
distances are small. One millimeter squared is only $10^{-6}$ m$^2$.

Then the optimized values run on the simulated finger:

```{code-cell} python
best = run(plan.params)
planned = np.array([force(q) for q in plan.q])

fig, ax = plt.subplots()
t = 1e-3 * np.arange(best.size)
ax.plot(t, quick, color="0.75", label="damping 1")
ax.plot(t, slow, color="0.45", label="damping 20")
ax.plot(t, best, label="optimized")
ax.plot(plan.t[::2], planned[::2], "o", ms=5, label="plan")
ax.set_xlim(0.0, 0.3)
ax.set_xlabel("time [s]")
ax.set_ylabel("force on the table [N]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
off = np.abs(np.interp(plan.t, t, best) - planned).max()
assert plan.converged and best.max() < 2.6 and off < 0.3, (best.max(), off)
assert abs(best[-1] - 2.0) < 0.15, best[-1]

hard = adapt.add_dynamics(adapt.finger())  # the same table, with its corner
hard.add("table", vmc.ContactSpring(
    vmc.PlaneDistance(hard.point("tip"), normal=[0, 0, -1],
                      origin=[0, 0, TABLE]), K))
controller = vmc.VMCController(vmc.compile(system))
controller.set(plan.params)
plant = vmc.sim.ModelPlant(hard, q0=q0, max_step=1e-4)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(1e-3), T=T)
corner = np.array([K * max(0.0, kin.position(q, "tip")[2] - TABLE)
                   for q in log.arrays()["q"]])
assert abs(corner.max() - best.max()) < 0.1, (corner.max(), best.max())
glue("corner_max", float(corner.max()), display=False)
glue("depth", 100 * plan.params[DEPTH].item(), display=False)
glue("damping", plan.params[DAMPING].item(), display=False)
glue("best_max", float(best.max()), display=False)
glue("best_end", float(best[-1]), display=False)
glue("best_at", float(t[np.argmax(best > 1.0)]), display=False)
glue("off", float(off), display=False)
```

The optimizer chose a damping of {glue:text}`damping:.0f` N·s/m and a depth of
{glue:text}`depth:.1f` cm. The force passes 1 N after {glue:text}`best_at:.2f` s, it is never more
than {glue:text}`best_max:.1f` N, and it ends at {glue:text}`best_end:.2f` N. The plan and the
simulation agree within {glue:text}`off:.2f` N.

Did the smoothing change the result? To check it, the same controller can run on a table with the
corner. The largest force is then {glue:text}`corner_max:.1f` N, so here it makes no difference.

## Good to know

- **Choose the smoothing with care.** If it is too small, the solver may not converge. If it is too
  large, the table pushes before the touch. Here it is a quarter of the 2 mm by which the table
  gives way. At the end, always check the result without it.
- **Start from a slow landing.** The result depends on the starting values. From a controller that
  bounces, or that doesn't press enough, this problem can end in a worse solution or in none. From
  one with a lot of damping it is much easier.
- **Use few free Params.** A stiff spring with a small stretch and a soft one with a large stretch
  press with the same force, so there would be many solutions that are equally good. For this reason
  the stiffness is fixed here.
- **One touch at a time.** This works when the order of the contacts is known. If feet or fingers
  stick and slip many times, the cost has many small minima, and it is better to try on the robot,
  as in [Tuning](tuning.md).
- **If the position of the table isn't known**, a plan made in advance can't hold the force. See
  [Track a contact force](force.md).
