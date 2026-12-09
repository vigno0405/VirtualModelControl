---
file_format: mystnb
kernelspec:
  name: python3
---

# Transmission efficiency

When a motor pulls a tendon, or turns a pulley or a gear, part of its torque is lost on the way. The
*efficiency* of a robot says how much arrives. It may seem that the controller has to correct for
it, but in this library it doesn't, and the efficiency is 1 by default. This page explains why, when
the real value matters, and how to measure it.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Why the default is 1

Suppose that a robot is identified by sending torques $u$ and watching how it moves. The result is
the inertia, the damping and the stiffness that satisfy

$$
M \ddot q + D \dot q + K q = B u .
$$

But the robot really received only $\eta B u$. So the physical values are $\eta M$, $\eta D$ and
$\eta K$, and the identified ones are already divided by $\eta$. Multiplying the whole equation by
$\eta$ changes nothing, and the motion is the same.

This is how the stiffness and the damping of the robots in the library were identified. The losses
are already inside them, and counting them again would be a mistake. So the efficiency is 1, both in
simulation and on the real robot, and the controllers never divide their torques by it.

## When it matters: forces on the surroundings

It is different when the robot touches something. A contact force $f$ is a real, physical force, and
the transmission doesn't change it. In the equation above it has to be divided by the efficiency:

$$
M \ddot q + D \dot q + K q = B u + J^\top f / \eta .
$$

So $\eta$ is needed to estimate a contact force, or to press with a certain force. If a virtual
spring with stiffness $K_v$ presses on an object, the object feels $\eta K_v$ times the stretch,
minus what is needed to keep the robot bent.

The measured values are in the modules of the robots, for example `helyx.EFFICIENCY` and
`adapt.MOTOR_EFFICIENCY`. They are used only on request.

## Pressing with a given force

A spring that should press on an object with a force $f$ asks the motors for $J^\top f$, and they
deliver less. The controller still sends the torques it computes. What changes is the spring: it is
made stronger by the efficiency that the motors have along its coordinate $y$,

$$
\eta_y = \frac{a^\top E a}{a^\top a} ,
$$

where $a$ are the motor torques that push $y$ with a unit force and $E$ is the efficiency of the
motors at small torques. Each motor counts with the square of its share of the push, so $\eta_y$
lies between the smallest and the largest efficiency. It is exact when one motor moves $y$, or
when the motors that move it have the same efficiency.

`vmc.ProjectedEfficiency(robot, y)` is this number, as a coordinate that changes with the
configuration. `vmc.Scaled(element, g)` multiplies a spring or a damper by a scalar coordinate $g$.
The scaled spring stores $g V(y)$, and its force is the whole gradient of this energy, including the
part due to $g$, so it stays passive. A scaled damper only dissipates. Here a spring pulls a
fingertip onto a table 6 cm above the base of the finger:

```{code-cell} python
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import adapt

finger = adapt.finger(efficiency=adapt.MOTOR_EFFICIENCY)
tip = finger.point("tip")
gap = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, 0.06])
eta = vmc.ProjectedEfficiency(finger, gap)
gain = vmc.Custom(lambda e: 1.0 / e, [eta], dim=1)
ctrl = vmc.Mechanism("ctrl")
ctrl.add("press", vmc.Scaled(vmc.LinearSpring(gap, 200.0), gain))
```

The grasp templates do this by themselves when the robot of the hand has an efficiency
(`vmc.grasp.compile`), and `vmc.grasp.fit` returns the forces that the object felt.

## A polynomial of the commanded torque

The simplest model is a constant $\eta$. If it isn't accurate enough, `vmc.Efficiency(c1, c2, ...)`
describes the delivered torque as a polynomial of the commanded one,

$$
\tau = c_1 u + c_2 u^2 + \dots + c_n u^n ,
$$

where each coefficient can be the same for all the motors or different for each. A number passed as
`efficiency=` is the first coefficient, $c_1$. The default is `vmc.Efficiency(1.0)`. The friction of
the motors isn't included here, and has [its own page](../tutorials/friction.md).

The coefficients are Params like all the others, so they can be changed, tuned or identified:

```{code-cell} python
import numpy as np
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

cubic = vmc.Efficiency(0.10, 0.0, 0.40)  # made-up numbers, for all motors
arm = helyx.arm(efficiency=cubic)
arm.params["efficiency.c3"]
```

:::{warning}
With an efficiency different from 1, the stiffness, the damping and the masses of the robot have to
be the physical ones. As explained above, these are the identified values times $\eta$.
`fit_stiffness_damping` gives them directly when the robot it is given has its efficiency, because
it fits against the torques that the motors deliver.
:::

In a simulation, the coefficients can also change while it runs, with
`vmc.sim.ModelPlant(robot, runtime=["*efficiency*"])`.

## Identify it from static measurements

To measure the efficiency, send a constant torque, wait until the robot stops moving, and measure
what arrives, for example with a load cell. Then repeat with other torques. `plateaus` finds the
parts of the log where everything has settled, and `fit_efficiency` finds the coefficients with
least squares. Without a command there is no torque, so the curve always passes through zero.

The example uses made-up data. The motor loses more and more as the torque grows, and the log
contains ten steps of 20 s each:

```{code-cell} python
from virtualmodelcontrol.identification import fit_efficiency, plateaus

truth = vmc.Efficiency(0.15, 0.0, -0.04)  # what the motor delivers
t = np.arange(0.0, 200.0, 0.01)  # [s], 100 Hz
command = np.repeat(np.linspace(0.1, 1.0, 10), t.size // 10)  # [N·m]
delivered, level = np.empty_like(t), 0.0
for i, goal in enumerate(truth(command)):  # time constant 1.5 s
    level += (goal - level) * 0.01 / 1.5
    delivered[i] = level
noise = np.random.default_rng(0).normal(0.0, 0.002, t.size)
measured = delivered + noise  # [N·m]

holds = plateaus(t, command, tolerance=1e-6)  # settled half of each hold
u = np.array([command[h].mean() for h in holds])
y = np.array([measured[h].mean() for h in holds])
linear = fit_efficiency(u, y)
cubic_fit = fit_efficiency(u, y, degree=3)
```

```{code-cell} python
:tags: [remove-input]
import matplotlib.pyplot as plt
from virtualmodelcontrol import viz

grid = np.linspace(0.0, 1.05, 100)
fig, ax = plt.subplots()
ax.plot(u, y, "o", color=viz.PALETTE[0], label="plateaus")
ax.plot(grid, linear(grid), "--", color=viz.PALETTE[1], label="linear fit")
ax.plot(grid, cubic_fit(grid), color=viz.PALETTE[2], label="cubic fit")
ax.set_xlabel(r"commanded torque [N$\cdot$m]")
ax.set_ylabel(r"delivered torque [N$\cdot$m]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue


def r2(fit):
    return 1.0 - np.sum((y - fit(u)) ** 2) / np.sum((y - y.mean()) ** 2)


glue("eta_linear", float(linear.params["c1"].value[0]), display=False)
glue("r2_linear", float(r2(linear)), display=False)
glue("r2_cubic", float(r2(cubic_fit)), display=False)
glue("c3", float(cubic_fit.params["c3"].value[0]), display=False)
```

The linear fit finds a constant efficiency of {glue:text}`eta_linear:.3f`. It isn't bad ($R^2$ =
{glue:text}`r2_linear:.3f`), but it can't follow the curve. The cubic fit does ($R^2$ =
{glue:text}`r2_cubic:.4f`), and it finds $c_3$ = {glue:text}`c3:.3f`, where the true value is
$-0.04$.

Sometimes the motors can't be measured separately. On a finger, for example, the measurement is one
force at the fingertip, and all the motors contribute to it. In this case use
`fit_efficiency(commanded, force, weights=w)`, where the weights say how much the torque of each
motor contributes. They can be computed from the Jacobian of the robot. `adapt.MOTOR_EFFICIENCY` was
obtained in this way. With `shared=True`, all the motors have the same polynomial.
