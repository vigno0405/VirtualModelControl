---
file_format: mystnb
kernelspec:
  name: python3
keywords: compliance, impedance
---

# Shape the stiffness of the tip

How much does the tip of a robot resist a push? The answer depends on the virtual springs, but also
on the robot itself, and on the direction of the push. This tutorial measures the stiffness at the
tip of a soft arm. Then it starts from a desired stiffness, and lets the controller find the springs
that give it.

The second half uses similar methods for another problem. The arm never quite reaches its goal,
because its own stiffness holds it back. It is corrected first with a sensor, and then without.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The stiffness at the tip

The controller is the one of [A first controller](first-controller.md), where a spring pulls the tip
to a goal. The only difference is that the stiffness of the spring is now a matrix, so that it can
be different along each axis. It runs until the arm is at rest:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
tip = arm.point(s=1.0)
goal = np.array([0.08, 0.0, 0.40])  # [m]

ctrl = vmc.Mechanism("ctrl")
reach = vmc.LinearSpring(tip - vmc.Ref("goal", 3, value=goal),
                         300.0 * np.eye(3))  # [N/m]
ctrl.add("reach", reach)
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
compiled = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl))
controller = vmc.VMCController(compiled)
plant = vmc.sim.ModelPlant(arm)

def settle(seconds):
    dt = 1 / helyx.CONTROL_RATE
    for _ in range(int(seconds / dt)):
        plant.write(controller.step(plant.t, plant.read()))
        plant.advance(dt)
    plant.write(controller.step(plant.t, plant.read()))

settle(2.0)
```

The stiffness at the tip is also a matrix, $K$. When the tip moves by $\delta$ along $x$, it resists
with a force $K_{xx}\delta$ along $x$. If $K_{xz}$ is not zero, there is also a force $K_{xz}\delta$
along $z$.

`TaskStiffness` computes this matrix. It includes everything that holds the tip: the virtual
springs, the stiffness of the arm, and the effect of the geometry that changes when the arm moves.

```{code-cell} python
from virtualmodelcontrol.estimation import TaskStiffness

stiffness = TaskStiffness(controller, site=1.0)  # the tip
K = stiffness(controller)  # [N/m]
K.round(0).astype(int)
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

assert K[2, 2] > 3 * K[1, 1] and abs(K - K.T).max() < 1e-6
glue("kxx", float(K[0, 0]), display=False)
glue("kyy", float(K[1, 1]), display=False)
glue("kzz", float(K[2, 2]), display=False)
glue("kxz", float(K[0, 2]), display=False)
```

The spring has 300 N/m in every direction, but the tip has {glue:text}`kxx:.0f` N/m along $x$,
{glue:text}`kyy:.0f` N/m along $y$, and {glue:text}`kzz:.0f` N/m along $z$. The last one is so high
because the arm is hard to stretch or to shorten. Since the arm is slightly bent, the directions
also mix, with {glue:text}`kxz:.0f` N/m between $x$ and $z$.

## Ask for a stiffness

Suppose that the tip should be stiffer, by 200 N/m along $x$ and $y$ and by 600 N/m along $z$. The
arm can't change, but the springs can. `StiffnessTracking` finds the values that give the desired
matrix. It has to solve only a linear system, because the stiffness at the tip depends linearly on
that of the springs. If there are several solutions, it takes the smallest one.

```{code-cell} python
from virtualmodelcontrol.adaptation import StiffnessTracking

wanted = K + np.diag([200.0, 200.0, 600.0])  # [N/m]
law = StiffnessTracking(controller, site=1.0, params="ctrl.reach.stiffness")
history = [np.diag(K)]
for _ in range(3):
    law.step(controller, wanted)
    settle(2.0)  # the arm moves a little, and the matrix changes with it
    history.append(np.diag(stiffness(controller)))
history = np.array(history)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
for i, axis in enumerate("xyz"):
    line, = ax.plot(history[:, i], "o-", label=f"$K_{{{axis}{axis}}}$")
    ax.axhline(wanted[i, i], color=line.get_color(), linestyle=":")
ax.set_xticks(range(4))
ax.set_xlabel("steps")
ax.set_ylabel("stiffness at the tip [N/m]")
ax.legend(loc="center right", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
assert np.allclose(history[-1], np.diag(wanted), rtol=0.01)
spring = controller.live_params()["ctrl.reach.stiffness"]
glue("k_after", float(np.abs(history[-1] / np.diag(wanted) - 1).max()), display=False)
glue("spring_z", float(spring[2, 2]), display=False)
```

After each step the arm moves a little, and this changes the matrix again. So the step is repeated a
few times. After three, the diagonal is within {glue:text}`k_after:.1%` of the desired one, and the
spring along $z$ has reached {glue:text}`spring_z:.0f` N/m.

Not every stiffness is possible. The arm has a stiffness of its own, and the tip can't become softer
than that, because a virtual spring can't have a negative stiffness. The law always keeps the
matrices of the springs symmetric and positive semidefinite.

Two options are useful on a real robot. With `fraction`, each step goes only a part of the way. And
with a [tank](energy.md) instead of the controller, the energy that the change adds is limited too.

## Put the tip on the target

Now the second problem. With the spring of 300 N/m again, the tip stops here:

```{code-cell} python
controller.set({"ctrl.reach.stiffness": 300.0 * np.eye(3),
                "ctrl.reach.goal": goal})
settle(2.0)
```

How far is it from the goal?

```{code-cell} python
kin = vmc.Kinematics(arm)
miss = np.linalg.norm(goal - kin.position(plant.q, 1.0))  # [m]
1e3 * miss  # [mm]
```

The goal of a spring is only the place where the spring would be at rest. So if the tip stops too
early, the goal can move farther away until the tip is on the target. `PositionRegulation` does this
automatically. At every step it adds a small part of the error to the goal, here 2 % (`gain`). This
is an integral action. The dictionary says which goal to move, and which point of the arm it belongs
to:

```{code-cell} python
from virtualmodelcontrol.adaptation import PositionRegulation

regulate = PositionRegulation(controller, {"ctrl.reach.goal": 1.0},
                              gain=0.02)  # the goal, and its point
errors = []
for _ in range(int(4.0 * helyx.CONTROL_RATE)):
    plant.write(controller.step(plant.t, plant.read()))
    regulate.step(controller, {"ctrl.reach.goal": goal})
    errors.append(np.linalg.norm(goal - kin.position(plant.q, 1.0)))
    plant.advance(1 / helyx.CONTROL_RATE)
```

```{code-cell} python
:tags: [remove-cell]
assert errors[-1] < 1e-3 < miss
glue("miss", float(1e3 * miss), display=False)
glue("end", float(1e3 * errors[-1]), display=False)
glue("moved", float(1e3 * np.linalg.norm(controller.live_params()["ctrl.reach.goal"] - goal)),
     display=False)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
ax.plot(np.arange(len(errors)) / helyx.CONTROL_RATE, 1e3 * np.array(errors))
ax.set_xlabel("time [s]")
ax.set_ylabel("distance to the target [mm]");
```

The tip starts {glue:text}`miss:.0f` mm from its target and ends {glue:text}`end:.2f` mm from it. To
obtain this, the goal had to move {glue:text}`moved:.0f` mm away from the target, much more than the
initial error. The spring has to stretch that far to overcome the stiffness of the arm.

This didn't use any model of the stiffness or of the weight of the arm. It only needs a measurement
of the position of the tip.

## Hold a pose without a sensor

And if the tip can't be measured? Then the model can replace the measurement. `HoldingGoals`
computes how far each goal has to be from its point, so that the springs carry the weight and the
stiffness of the arm. It does this with one step of Newton's method on the equilibrium of the arm,
starting from its current pose.

One spring isn't enough for this, because nine motors have to be balanced. The example has three
springs along the arm, each with three components. For comparison, each goal is first exactly at its
point, as if the arm had no stiffness of its own, and then comes from `HoldingGoals`:

```{code-cell} python
from virtualmodelcontrol.adaptation import HoldingGoals

ctrl3 = vmc.Mechanism("ctrl")
sites = {}  # the live goal of each spring, and the point it pulls
for i, s in enumerate((0.5, 0.75, 1.0), 1):
    anchor = vmc.Ref(f"g{i}", 3)
    ctrl3.add(f"s{i}", vmc.LinearSpring(arm.point(s=s) - anchor, 200.0))
    sites[f"ctrl.s{i}.g{i}"] = s
ctrl3.add("damp", vmc.LinearDamper(tip, 5.0))
ctrl3.add("gravity", vmc.GravityCompensation(arm))
compiled3 = vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl3))

# the arm's start
bent = 0.01 * np.array([1.0, 0.6, -0.4, 0.8, -0.6, 0.0, 0.4, 0.2, -0.4])
kin = vmc.Kinematics(arm)

def ready():
    """A controller and a plant, at rest in the bent pose."""
    plant = vmc.sim.ModelPlant(arm, q0=bent)
    controller = vmc.VMCController(compiled3)
    controller.reset(0.0, plant.read())
    controller.step(0.0, plant.read())
    return controller, plant

def hold(offset, seconds=3.0):
    """How far [m] the tip goes from where it started."""
    controller, plant = ready()
    if offset:
        HoldingGoals(controller, sites).step(controller)
    else:
        controller.set(
            {n: kin.position(bent, s) for n, s in sites.items()})
    start, dt, away = kin.position(bent, 1.0), 1 / helyx.CONTROL_RATE, []
    for _ in range(int(seconds / dt)):
        plant.write(controller.step(plant.t, plant.read()))
        plant.advance(dt)
        away.append(np.linalg.norm(kin.position(plant.q, 1.0) - start))
    return np.array(away)

sags, held = hold(offset=False), hold(offset=True)
```

```{code-cell} python
:tags: [remove-cell]
assert sags[-1] > 0.01 > 1e-6 > held.max()
glue("sag", float(1e3 * sags[-1]), display=False)
```

```{code-cell} python
:tags: [remove-input]
t = np.arange(len(sags)) / helyx.CONTROL_RATE
fig, ax = plt.subplots()
ax.plot(t, 1e3 * sags, label="goals at the points")
ax.plot(t, 1e3 * held, label="holding goals")
ax.set_xlabel("time [s]")
ax.set_ylabel("tip away from its start [mm]")
ax.legend(fontsize=18);
```

Without the correction the tip moves by {glue:text}`sag:.0f` mm, pulled by the stiffness of the arm.
With `HoldingGoals` it stays where it is, within less than a micrometer.

It can also bring the arm to another pose, with the positions of the points as `targets`. In this
case one step only brings the arm close, because the calculation is done at the pose where the arm
is now. Repeating it while the arm moves improves the result:

```{code-cell} python
aim = {n: kin.position(1.3 * bent + 0.005, s) for n, s in sites.items()}

def worst(q):
    """The largest distance of a point to its target."""
    return max(np.linalg.norm(aim[n] - kin.position(q, s))
               for n, s in sites.items())

def reach_aim(repeat):
    controller, plant = ready()
    law = HoldingGoals(controller, sites)
    law.step(controller, aim)
    dt = 1 / helyx.CONTROL_RATE
    for k in range(int(3.0 / dt)):
        plant.write(controller.step(plant.t, plant.read()))
        if repeat and k % int(0.1 / dt) == 0:
            law.step(controller, aim)
        plant.advance(dt)
    return worst(plant.q)

before, once, again = worst(bent), reach_aim(False), reach_aim(True)
```

```{code-cell} python
:tags: [remove-cell]
assert before > 3 * once and once > 5 * again
glue("before", float(1e3 * before), display=False)
glue("once", float(1e3 * once), display=False)
glue("again", float(1e3 * again), display=False)
```

At the beginning, the worst of the three points is {glue:text}`before:.0f` mm from its target. After
one step it arrives within {glue:text}`once:.0f` mm, and with a step every 0.1 s, within
{glue:text}`again:.0f` mm.

:::{note}
`TaskStiffness` and the laws on this page read the motors of the controller. For this reason they
don't work with a `StateController`, which some [robots with fewer motors than
joints](underactuated.md) use.
:::

The same idea, changing a stiffness or a goal while the robot runs, can also be used to obtain a
certain force. It is explained in [Track a contact force](force.md). [Energy and
passivity](energy.md) explains the tank.
