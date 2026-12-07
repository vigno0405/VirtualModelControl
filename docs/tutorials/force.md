---
file_format: mystnb
kernelspec:
  name: python3
keywords: control, adapt
---

# Track a contact force

In [Contact](contact.md) a spring pressed on a table because its goal was below it. For a certain
force, the depth of the goal had to be computed. In this tutorial the command is only "press with 2
N", and the controller moves its own goal until the force is right.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The law

When the goal of the spring moves, the force on the table changes. So there is a direction in which
the goal has to move to bring the force closer to the desired one. `ForceTracking` does this at
every control step. It looks at the error $\tfrac12 \lVert f - f_\mathrm{des} \rVert^2$ and makes a
small step that reduces it (a gradient descent). The parameter that it moves can be chosen, for
example the goal of a spring or its stiffness. The only condition is that the parameter is
[live](parameters.md#what-compile-keeps-live).

The steps are small, so that the force changes gently. Each changes it by at most `max_force_step`,
which is 0.01 N by default.

Of course the law needs to know the current force. It is a vector with three components, the force
that the robot applies to the surface. On a real robot it is measured with a load cell, or
[estimated](force-estimates.md). Here it comes from the simulated table.

## Press with a chosen force

The finger and the table are those of the [contact tutorial](contact.md). The table is 6 cm from the
base of the finger. Since the $z$ axis points down, the finger pushes along $+z$.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.adaptation import ForceTracking
from virtualmodelcontrol.robots import adapt

k = 1e4  # [N/m], a hard table
finger = adapt.add_dynamics(adapt.finger())
tip = finger.point("tip")
gap = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, 0.06])
finger.add("table", vmc.ContactSpring(gap, k))
finger.add("cushion", vmc.ContactDamper(gap, 5.0))  # [N·s/m]

goal = vmc.Ref("goal", 3, value=[0.0, 0.05, 0.06])  # starts on the table
ctrl = vmc.Mechanism("ctrl")
ctrl.add("press", vmc.LinearSpring(tip - goal, 100.0))  # [N/m]
ctrl.add("damp", vmc.LinearDamper(tip, 1.0))
ctrl.add("limits", adapt.joint_limit_spring(finger))  # joints in range
ctrl.add("gravity", vmc.GravityCompensation(finger))
system = vmc.VirtualMechanismSystem(finger, ctrl)
compiled = vmc.compile(system)
```

The control loop is the usual one, with one more action. After the step of the controller, the loop
reads the force of the table and gives it to the law, which moves the goal. The desired force is 2 N
along $+z$. With `normal=[0, 0, 1]` the law looks only at the force along $z$.

The loop is a function, because the next sections use it again with another parameter (`adapted`)
and with another law (`act`):

```{code-cell} python
wanted = np.array([0.0, 0.0, 2.0])  # [N]
kin = vmc.Kinematics(finger)

def press(controller, adapted="ctrl.press.goal", act=None, steps=3000):
    if act is None:
        law = ForceTracking(controller, "tip", adapted, normal=[0, 0, 1])
        act = law.step
    plant = vmc.sim.ModelPlant(finger, q0=[0.8, 0.8], max_step=1e-4)
    names = ["t", "force", "depth", "stiffness", "level"]
    log = {name: [] for name in names}
    for step in range(steps):  # 500 Hz
        plant.write(controller.step(plant.t, plant.read()))
        below = kin.position(plant.q, "tip")[2] - 0.06  # [m]
        table = np.array([0.0, 0.0, k * max(0.0, below)])  # a load cell
        if step > 100:  # let the finger settle on the table first
            act(controller, table, wanted)
        live = controller.live_params()
        level = getattr(controller, "level", 0.0)  # a tank's budget [J]
        depth = live["ctrl.press.goal"][2] - 0.06  # [m]
        stiffness = float(live["ctrl.press.stiffness"])  # [N/m]
        row = (plant.t, table[2], depth, stiffness, level)
        for name, value in zip(names, row):
            log[name].append(value)
        plant.advance(1 / 500)
    return {name: np.array(values) for name, values in log.items()}

free = press(vmc.VMCController(compiled))
```

```{code-cell} python
:tags: [remove-input]
fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
top.plot(free["t"], free["force"], label="contact force")
top.axhline(wanted[2], color="0.5", linestyle="--", label="wanted")
top.set_ylabel("force [N]")
top.legend(loc="lower right")
bottom.plot(free["t"], 1e3 * free["depth"])
bottom.set_ylabel("goal depth [mm]")
bottom.set_xlabel("time [s]");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

late = free["force"][-500:]
outside = np.nonzero(abs(free["force"] - wanted[2]) > 0.1)[0]
settled = free["t"][outside[-1] + 1]  # [s] from here on, within 0.1 N
assert abs(late.mean() - wanted[2]) < 0.02 and np.ptp(late) < 0.1
glue("settled", float(settled), display=False)
glue("late_mean", float(late.mean()), display=False)
glue("late_ptp", float(np.ptp(late)), display=False)
glue("depth_end", float(1e3 * free["depth"][-1]), display=False)
fine = vmc.VMCController(compiled)
fine_law = ForceTracking(fine, "tip", "ctrl.press.goal", normal=[0, 0, 1],
                         max_force_step=0.002)
slow = press(fine, act=fine_law.step)
slow_outside = np.nonzero(abs(slow["force"] - wanted[2]) > 0.1)[0]
assert np.ptp(slow["force"][-500:]) < 0.5 * np.ptp(late)  # a smaller ripple
assert slow["t"][slow_outside[-1] + 1] > settled  # and a slower approach
```

The peak at the beginning is the finger that lands on the table. After {glue:text}`settled:.1f` s
the force stays within 0.1 N of the desired one. The goal has gone {glue:text}`depth_end:.1f` mm
below the table, and this number never had to be computed.

On a closer look, the force keeps oscillating by {glue:text}`late_ptp:.3f` N around its average of
{glue:text}`late_mean:.2f` N. This happens because each step changes the force by about
`max_force_step`, so near the target the law goes a little too far, and then back. With a smaller
value, such as 0.002 N, it oscillates less but arrives later.

The argument `max_step` of the law also limits how far the parameter moves in one step. It is in the
unit of the parameter, which for a goal is meters. (The `max_step` of `ModelPlant` is something
else, the time step of the simulation.)

## Through a tank

When the goal goes deeper, the spring stores more energy, and this energy comes from nowhere. To
make sure that the law can't add too much, use a [tank](energy.md#limit-changes-with-a-tank). A tank
is a budget of energy, and the goal can move only as long as the tank can pay. It takes the place of
the controller, both in the loop and in the law.

The tank is refilled by the energy that the dampers take away. This happens only while the finger
moves, so the interesting case is a tank that is empty at the beginning:

```{code-cell} python
def with_tank(level):  # [J]
    return vmc.control.Tank(vmc.VMCController(compiled), level=level)

stalled = press(with_tank(0.0))
funded = press(with_tank(0.05))
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
ax.plot(free["t"], free["force"], label="no tank")
ax.plot(funded["t"], funded["force"], "--", label="tank with 0.05 J")
ax.plot(stalled["t"], stalled["force"], label="empty tank")
ax.axhline(wanted[2], color="0.5", linestyle=":", label="wanted")
ax.set_xlabel("time [s]")
ax.set_ylabel("force [N]")
ax.legend(loc="lower right");
```

```{code-cell} python
:tags: [remove-cell]
assert abs(funded["force"][-500:].mean() - wanted[2]) < 0.05
assert stalled["force"][-1] < 0.8 * wanted[2]
assert funded["level"].min() >= -1e-9 and stalled["level"].min() >= -1e-9
glue("stalled", float(stalled["force"][-1]), display=False)
glue("left", float(funded["level"][-1]), display=False)
glue("empty_level", float(stalled["level"][-1]), display=False)
```

With 0.05 J in the tank the force arrives at its target, and {glue:text}`left:.3f` J are left at the
end. With the empty tank it stops at {glue:text}`stalled:.2f` N. The finger has come to rest, its
dampers don't do anything any more, and the tank stays at {glue:text}`empty_level:.3f` J.

This is exactly what a tank is for. Whatever the desired force, the law can't put more energy into
the controller than the tank contains.

## By stiffness

Instead of moving the goal, the law can change the stiffness. It is enough to give the law another
name. The goal is 20 mm below the table, and the spring is too soft at the start:

```{code-cell} python
soft = vmc.VMCController(compiled)
soft.set({"ctrl.press.stiffness": 40.0,  # [N/m]
          "ctrl.press.goal": [0.0, 0.05, 0.08]})  # [m]
stiff = press(soft, "ctrl.press.stiffness")
```

```{code-cell} python
:tags: [remove-input]
fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
top.plot(stiff["t"], stiff["force"], label="contact force")
top.axhline(wanted[2], color="0.5", linestyle="--", label="wanted")
top.set_ylim(-0.2, 3.0)  # leaves out the finger's landing on the table
top.set_ylabel("force [N]")
top.legend(loc="lower right")
bottom.plot(stiff["t"], stiff["stiffness"])
bottom.set_ylabel("stiffness [N/m]")
bottom.set_xlabel("time [s]");
```

```{code-cell} python
:tags: [remove-cell]
depth = 0.02  # [m] the goal is below the table
series = wanted[2] * k / (k * depth - wanted[2])  # [N/m]
final = float(stiff["stiffness"][-500:].mean())
assert abs(final - series) < 2.0
assert abs(stiff["force"][-500:].mean() - wanted[2]) < 0.05
glue("k_end", final, display=False)
glue("k_series", float(series), display=False)
```

The stiffness settles at {glue:text}`k_end:.0f` N/m. Is this right? The spring and the table are in
series, so for a goal at depth $d$ the force is $K k d / (K + k)$. For 2 N at 20 mm it has to reach
{glue:text}`k_series:.0f` N/m.

The law respects the bounds of the parameter, so a stiffness never becomes negative. If the
stiffness is a matrix, it stays symmetric and positive semidefinite, which means that the spring
can't store negative energy.

## Laws without a model

`ForceTracking` uses the model of the robot to find the right direction. There are two simpler laws
that need only the measured force.

`ForceRatio` makes the spring stiffer when the force is too small and softer when it is too large.
At every step it changes the stiffness by the relative error multiplied by `max_change`, so it is
quick far from the target and gentle near it.

`Stiffening` doesn't have a target. It makes the spring soft until the finger touches something, and
then stiffer the more it presses:

$$K(F) = K_\mathrm{low} + (K_\mathrm{high} - K_\mathrm{low})(1 - e^{-\alpha F}),$$

In the code $K_\mathrm{low}$, $K_\mathrm{high}$ and $\alpha$ are called `low`, `high` and `alpha`.
Again the goal is 20 mm below the table, and the spring starts soft:

```{code-cell} python
from virtualmodelcontrol.adaptation import ForceRatio, Stiffening

def fresh():
    controller = vmc.VMCController(compiled)
    controller.set({"ctrl.press.stiffness": 40.0,  # [N/m]
                    "ctrl.press.goal": [0.0, 0.05, 0.08]})  # [m]
    return controller

ratio_run = fresh()
ratio_law = ForceRatio(ratio_run, "ctrl.press.stiffness", max_change=0.05)
scaled = press(ratio_run, act=ratio_law.step)

stiff_run = fresh()
stiffen = Stiffening(stiff_run, "ctrl.press.stiffness",
                     low=40.0, high=200.0, alpha=0.2)  # [N/m], [N/m], [1/N]
stiffened = press(stiff_run,
                  act=lambda c, force, wanted: stiffen.step(c, force[2]))
```

```{code-cell} python
:tags: [remove-input]
fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
top.plot(scaled["t"], scaled["force"], label="ratio law")
top.plot(stiffened["t"], stiffened["force"], "--", label="stiffening")
top.axhline(wanted[2], color="0.5", linestyle=":", label="wanted")
top.set_ylim(-0.2, 3.0)  # leaves out the finger's landing on the table
top.set_ylabel("force [N]")
top.legend(loc="lower right")
bottom.plot(scaled["t"], scaled["stiffness"])
bottom.plot(stiffened["t"], stiffened["stiffness"], "--")
bottom.set_ylabel("stiffness [N/m]")
bottom.set_xlabel("time [s]");
```

```{code-cell} python
:tags: [remove-cell]
assert abs(scaled["force"][-500:].mean() - wanted[2]) < 0.03
assert abs(scaled["stiffness"][-500:].mean() - series) < 2.0  # as the gradient law
glue("ratio_force", float(scaled["force"][-500:].mean()), display=False)
glue("ratio_k", float(scaled["stiffness"][-500:].mean()), display=False)
glue("stiffened_force", float(stiffened["force"][-500:].mean()), display=False)
glue("stiffened_k", float(stiffened["stiffness"][-500:].mean()), display=False)
```

The ratio law arrives at {glue:text}`ratio_force:.2f` N with a stiffness of {glue:text}`ratio_k:.0f`
N/m, like the first law. The stiffening stops at {glue:text}`stiffened_force:.2f` N and
{glue:text}`stiffened_k:.0f` N/m, where the force and the stiffness agree with each other. This is
not the desired force, because this law doesn't know it.

A stiffness that depends on how far the spring is stretched, and not on the force, doesn't need a
law. Use a `vmc.SigmoidSpring` or a `vmc.PolynomialSpring`.

## What the calls need

**`ForceTracking(controller, site, params, normal=None, *, max_force_step=0.01, max_step=None, rate=None)`**

- `site` is the point of contact. It can be a name such as `"tip"`, a position `s` along a soft arm,
  or `(part, s)` for a part of an assembly, as in [Two arms](../examples/two-arms.md).
- `params` are the names of the live Params to move. Patterns work too. For a Param that is normally
  not live, compile with `runtime=[...]`.
- `normal` is the direction in which the robot pushes, opposite to the one that comes out of the
  surface. Without it, the law follows all three components of the force.
- The size of a step is limited by `max_force_step` and `max_step`, or is fixed with a `rate`.

`step(controller, f_meas, f_des)` makes one step, and returns by how much the energy of the
controller has jumped [J]. With a tank, this is the part that was paid for. Afterwards `law.alpha`
contains the size of the step. `direction(...)` shows in which direction the law would move each
Param, without moving it.

**`ForceRatio(controller, params, max_change=0.05)` and
`Stiffening(controller, params, low, high, alpha)`**

The first is called with the measured and the wanted force, and the second with the measured force
along the normal, which is a single number. Both return the jump of the energy. What they asked for
is in `law.ratio` and `law.k`.

## Take it to the robot

On the robot, the same two calls go in the loop that talks to the motors. First the controller
computes the torques, and then the law looks at the force and changes the controller. This is one
period of such a loop, with a made-up reading. The tank starts empty (`level`) and can contain at
most 10 mJ (`capacity`):

```{code-cell} python
from virtualmodelcontrol.control import Tank

budget = Tank(vmc.VMCController(compiled), level=0.0, capacity=0.01)  # [J]
law = ForceTracking(budget, "tip", "ctrl.press.goal", normal=[0, 0, 1])
wanted = np.array([0.0, 0.0, 2.0])  # [N]

def control_step(t, reading, force):
    """One period of the loop: the torques, then the law."""
    command = budget.step(t, reading)
    law.step(budget, force, wanted)
    return command["motor_torque"]

reading = vmc.Signals(0.0, motor_position=[0.8, 0.8],
                      motor_velocity=[0.0, 0.0])
budget.reset(0.0, reading)
control_step(0.0, reading, force=np.array([0.0, 0.0, 0.5]))  # [N·m]
```
