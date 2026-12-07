---
file_format: mystnb
kernelspec:
  name: python3
keywords: tank, power, stability
---

# Energy and passivity

Why is a controller made of springs and dampers so well behaved? Because it can't create energy.
This tutorial checks it with numbers. It follows the energy through a run of the soft arm and shows
where it goes. Then it shows that changing a stiffness while the robot runs *does* create energy,
and how to limit it with a tank.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Where energy goes

```{code-cell} python
:tags: [remove-input]
from schematics import energy_flow
energy_flow.figure();
```

The figure shows the robot and the controller. Each of them stores energy in two forms, $V$ in its
springs and in gravity, and $T$ in its moving masses. Each loses energy in its dampers, and receives
some from its sources.

The two exchange energy only through the motors. The power $\tau^\top v$ that leaves the controller,
called its *port*, is what enters the robot as its *input*. The arrows show the direction in which
the energy flows when a number is positive. The dissipation is never positive, because dampers can
only take energy away.

## The balance in code

All these quantities can be computed. The compiled controller, called `law` here, gives those of the
controller. The dynamics of the simulated robot, in `plant.dynamics`, give the others:

| Function | Inputs | Outputs |
| --- | --- | --- |
| `law.energy` | `q, v, z, p, t` | `V, T` |
| `law.power` | `q, v, z, p, t` | `port, dissipation, source` |
| `plant.dynamics.energy` | `q, v, p, t` | `T, V` |
| `plant.dynamics.power` | `q, v, u, p, t` | `input, dissipation, source` |

A few details are useful here:

- The two energies come in a different order, `(V, T)` for the controller and `(T, V)` for the
  robot.
- `z` contains the virtual states of the controller (first the positions, then the velocities), `p`
  the live Params, and `u` the torques of the motors.
- The input of the robot is equal to the port of the controller only if nothing changes the torques
  in between. This means no [output stage](first-controller.md#the-loop), and a transmission with an
  efficiency of 1, which is the default. (The real tendons lose some torque. But the stiffness and
  the damping of this arm were identified from the commanded torques, so its model uses 1. See
  [Transmission efficiency](../concepts/efficiency.md).)

To have the energies of the controller in the log of a run, use `record=["energy"]`, as explained in
[Run logs](run-logs.md).

## Check the balance on a run

The controller is the one of [A first controller](first-controller.md). Most of the energy moves in
the first milliseconds, so the loop is much faster than the one of the real arm:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
goal = np.array([0.08, 0.0, 0.40])  # [m]
ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(arm.point(s=1.0) - goal, 300.0))
ctrl.add("damp", vmc.LinearDamper(arm.point(s=1.0), 5.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
law = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))
controller = vmc.VMCController(law)

plant = vmc.sim.ModelPlant(arm)
clock = vmc.sim.SimClock(dt=1 / 5000)  # [s]
log = vmc.sim.run(plant, controller, clock, T=0.2, record=["energy"])
rows = log.arrays()
```

```{code-cell} python
:tags: [remove-output]
from virtualmodelcontrol import viz

viz.animate(arm, rows, "energy.mp4", springs=[(1.0, goal)], trace=1.0,
            speed=0.1)
```

```{video} energy.mp4
:caption: The run whose energies follow, ten times slower than real time.
```

Then the four functions are computed at every step. `map(n)` lets CasADi compute all the steps in
one call.

```{code-cell} python
t = rows["t"].ravel()
q, v = rows["q"].T, rows["v"].T  # a column per step
u = rows["motor_torque"].T
z = np.zeros((0, t.size))  # this controller has no virtual states
p_c, p_r = controller.params, plant.p  # live Params of each


def along(f, *args):
    """f at every step, one array per output."""
    return [x.full().ravel() for x in f.map(t.size)(*args)]


V_c, T_c = along(law.energy, q, v, z, p_c, t)
port, diss_c, src_c = along(law.power, q, v, z, p_c, t)
T_r, V_r = along(plant.dynamics.energy, q, v, p_r, t)
inflow, diss_r, src_r = along(plant.dynamics.power, q, v, u, p_r, t)
float(np.abs(inflow - port).max())  # [W]
```

```{code-cell} python
:tags: [remove-cell]
assert np.abs(inflow - port).max() < 1e-9
```

The result is zero: at every step, the robot receives exactly the power that the controller gives.

So the total energy of the two can change only because of the dampers and the sources. What they
took and gave from the beginning is compared with the change of the energy. The difference, called
the residual, should be zero:

```{code-cell} python
def integral(power):  # from the start to every step [J]
    steps = (power[1:] + power[:-1]) / 2 * np.diff(t)
    return np.concatenate([[0.0], np.cumsum(steps)])


E_c, E_r = V_c + T_c, T_r + V_r
dampers = integral(diss_c + diss_r)
sources = integral(src_c + src_r)
residual = (E_c - E_c[0]) + (E_r - E_r[0]) - dampers - sources

ms = 1000 * t
fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 7.2), sharex=True)
top.plot(ms, E_c - E_c[0], label="controller")
top.plot(ms, E_r - E_r[0], label="robot")
top.plot(ms, dampers, label="dampers")
top.plot(ms, sources, label="sources")
top.set_ylabel("energy [J]")
top.legend(loc="center right", fontsize=18)
bottom.plot(ms, 1000 * residual)
bottom.set_xlabel("time [ms]")
bottom.set_ylabel("residual [mJ]");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

released = (E_c[0] - E_c) / (E_c[0] - E_c[-1])
glue("stored", float(E_c[0]), display=False)
glue("t90", float(ms[np.argmax(released >= 0.9)]), display=False)
glue("kinetic", float(T_r.max()), display=False)
glue("res", 1000 * float(np.abs(residual).max()), display=False)
glue("pct", 100 * float(np.abs(residual).max() / -dampers[-1]), display=False)
assert port.min() > -1e-9, "the arm pushes back: rewrite the text"
glue("work", float(integral(port)[-1]), display=False)
assert -dampers[-1] > 0.5 * (E_c[0] - E_c[-1])  # most of it goes into the dampers
assert -dampers[-1] > T_r.max()
assert abs(integral(src_c)[-1]) < 1e-6, "gravity compensation does work: rewrite"
```

The upper plot shows the energies. At the beginning, the spring of the controller contains
{glue:text}`stored:.2f` J. It releases this energy very quickly, nine tenths of it in the first
{glue:text}`t90:.0f` ms. Some of it goes into the arm, whose kinetic energy reaches
{glue:text}`kinetic:.2f` J. Most of it ends up in the dampers.

The lower plot is the residual. It stays within {glue:text}`res:.1f` mJ, which is
{glue:text}`pct:.1f` % of the energy taken by the dampers. It isn't exactly zero, because the
simulation and the integrals proceed in small steps.

In this run the power always goes from the controller to the arm. If the arm swung back against its
controller, it would go the other way, and the balance would still be correct.

## The balance from a log

This doesn't have to be written by hand every time. For a run recorded with `record=["energy"]`,
`vmc.sim.energy_balance` computes the balance of the controller. The result contains:

- `given`, the work that the controller did on the robot;
- `dissipated`, what its dampers took, here as a positive number;
- `injected`, what is left over, which should be zero;
- `margin`, the energy that the controller can still give. For a passive controller it never becomes
  negative.

```{code-cell} python
b = vmc.sim.energy_balance(log)
for name in ("given", "dissipated", "injected"):
    print(name, round(float(b[name][-1]), 3), "J")
```

```{code-cell} python
:tags: [remove-cell]
glue("given", float(b["given"][-1]), display=False)
glue("taken", float(b["dissipated"][-1]), display=False)
glue("inj", 1000 * float(np.abs(b["injected"]).max()), display=False)
assert b["margin"].min() > 0
glue("margin_min", float(b["margin"].min()), display=False)
```

The controller gave {glue:text}`given:.2f` J to the robot, and its dampers took
{glue:text}`taken:.2f` J. `injected` stays within {glue:text}`inj:.1f` mJ, so nothing came from
nowhere, and the `margin` is always above {glue:text}`margin_min:.2f` J.

The next change isn't passive. In the middle of the motion, after 0.1 s, the stiffness rises to 1500
N/m:

```{code-cell} python
from virtualmodelcontrol.control import Schedule, ScheduledController

raise_k = Schedule("ctrl.reach.stiffness", [(0.1, 1500.0)], "step")
stiffer = ScheduledController(vmc.VMCController(law), [raise_k])
log2 = vmc.sim.run(vmc.sim.ModelPlant(arm), stiffer, clock, T=0.3,
                   record=["energy"])
b2 = vmc.sim.energy_balance(log2)

fig, ax = plt.subplots()
ax.plot(1000 * b["t"], b["injected"], label="same stiffness")
ax.plot(1000 * b2["t"], b2["injected"], label="stiffer from 0.1 s")
ax.set_xlabel("time [ms]")
ax.set_ylabel("injected energy [J]")
ax.legend(loc="center right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
glue("jump", float(b2["injected"][-1]), display=False)
assert abs(b2["injected"][-1]) > 0.1 and abs(b["injected"]).max() < 0.01
```

Suddenly the controller has {glue:text}`jump:.2f` J more, which didn't come from any damper or
source. The spring was stretched when it became stiffer, and a stiffer spring contains more energy.
It is the same number that `controller.set` returns.

## Passivity

The balance leads to a guarantee. For a controller without sources, the work done on the robot is

$$
\begin{aligned}
\int_0^t \text{port}\,\mathrm{d}t
&= E(0) - E(t) \\
&\quad + \int_0^t \text{dissipation}\,\mathrm{d}t \\
&\le E(0).
\end{aligned}
$$

This is true because the dissipation is never positive, and because springs and masses never contain
a negative energy. Whatever the robot does, the controller can give back only the energy that it
contained at the beginning. A controller with this property is called *passive*. If the robot also
consists only of masses, springs, gravity and dampers, the total energy can only decrease.

In this run the controller gave {glue:text}`work:.2f` J, and its spring contained
{glue:text}`stored:.2f` J at the beginning.

What about gravity compensation? It is a source, but a harmless one. It only cancels the weight of
the robot, so the energy it gives is the one that the robot stores by being lifted. This arm lies on
its side and moves horizontally, so here it gives nothing at all.

What does break the guarantee is changing a live Param during the run, as shown above.

## Limit changes with a tank

But the parameters often have to change while the robot runs. The solution is to have a budget. A
`Tank` contains a certain amount of energy, and every change that adds energy to the controller has
to be paid from it. If the tank can't pay for the whole change, it applies only the part that it can
pay for. If a change releases energy, it is always applied, and the energy goes into the tank:

```{code-cell} python
controller = vmc.VMCController(law)
plant = vmc.sim.ModelPlant(arm)
vmc.sim.run(plant, controller, vmc.sim.SimClock(1 / 330), T=0.05)

tank = vmc.control.Tank(controller, level=0.02)  # [J]
change = {"ctrl.reach.stiffness": 1200.0}
asked = controller.jump(change)  # the whole step [J]
paid = tank.set(change)
fraction = tank.fraction
print(f"asked {asked:.3f} J, paid {paid:.3f} J: {fraction:.2f} of the step")
freed = -tank.set({"ctrl.reach.stiffness": 100.0})
print(f"released {freed:.3f} J, the tank holds {tank.level:.3f} J")
```

```{code-cell} python
:tags: [remove-cell]
assert fraction < 1.0 and abs(paid - 0.02) < 1e-9 and freed > 0.0
```

The request was to go from 300 to 1200 N/m, and only a fraction of the step was applied. Then the
spring became softer, and the tank was refilled.

A tank behaves like a controller, so it can take its place everywhere. It also accepts the [result
of an optimization](optimize.md), with `result.apply(tank)`. The new values then reach the robot
only as quickly as the budget allows. To know the jump of a change without applying it, use
`controller.jump(values)`.

Where does the energy of the tank come from? While the tank runs, it collects what the dampers of
the controller take away. This one starts empty:

```{code-cell} python
tank = vmc.control.Tank(vmc.VMCController(law))  # empty
vmc.sim.run(vmc.sim.ModelPlant(arm), tank, clock, T=0.2)
print(f"{tank.level:.3f} J")
```

```{code-cell} python
:tags: [remove-cell]
assert abs(tank.level - b["dissipated"][-1]) < 0.02 * b["dissipated"][-1]
glue("level", float(tank.level), display=False)
```

After the run it contains {glue:text}`level:.2f` J. This is exactly the energy that the dampers took
in the balance above, and it can now pay for a change.

### A stiffness that a law proposes

There is one more thing that can go wrong. If the stiffness is a matrix, and an algorithm proposes a
new one, the matrix may not be symmetric, or it may have a negative eigenvalue. A spring with such a
stiffness could contain negative energy. `project_psd` replaces it with the closest matrix that is
symmetric and positive semidefinite. Use it before passing the stiffness to `set` or to a tank:

```{code-cell} python
K = np.array([[300.0, 450.0], [0.0, 100.0]])
vmc.control.project_psd(K).round(1)
```

## Where to go next

- [Passivity](../concepts/passivity.md) contains the equations behind this page.
- [Tuning the damping of a spring](tuning.md) uses the energy to find out how much damping a real
  control loop can have.
- [Robots with fewer motors than joints](underactuated.md) shows how to keep a controller passive
  when some joints have no motor.
