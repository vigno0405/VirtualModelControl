---
file_format: mystnb
kernelspec:
  name: python3
keywords: stability, energy, safe, theory
---

# Passivity

Why is it a good idea to build a controller from springs and dampers? Because they can't create
energy. A spring gives back at most what it has stored, and a damper only takes energy away. This
property is called *passivity*, and it says a lot about how the robot will behave, even when what it
will touch is unknown.

This page writes it as an equation, explains why it makes the robot stable, and then lists what can
break it in practice. [Energy and passivity](../tutorials/energy.md) checks the same equation with
numbers.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
:tags: [remove-input]
from schematics import energy_flow
energy_flow.figure();
```

## The controller's energy balance

The energy stored in the controller is $E_c = V + T$. $V$ is the energy of the springs, measured
from its lowest value so that $E_c \ge 0$, and $T$ is the energy of the virtual masses. Three things
can change it:

- the power $P = \tau^\top v$ that the torques give to the robot,
- the power of the dampers, $P_D = \sum f \cdot \dot y \le 0$,
- the power of the sources, $P_S = \sum f \cdot \dot y$.

The [equations of VMC](vmc.md) then give

$$
\dot E_c = -P + P_D + P_S .
$$

The compiled controller computes each of these terms (`compiled.energy` and `compiled.power`), so
the equation can be checked on any run.

## Passive controllers

Suppose that there are no sources. Integrating the equation over time gives

$$
\int_0^t P\,\mathrm{d}t = E_c(0) - E_c(t) + \int_0^t P_D\,\mathrm{d}t \;\le\; E_c(0),
$$

because $E_c(t) \ge 0$ and $P_D \le 0$. In words, the controller can never give the robot more
energy than it had stored at the beginning, whatever the robot does. This is the meaning of passive.

## The robot and its controller together

A robot made of masses, springs and dampers is passive as well. Its energy $E_r$ changes only
because of the power it receives and of its own losses. If the [efficiency](efficiency.md) is 1, as
it is by default, and there is no output stage, the power that the robot receives is exactly the $P$
that the controller gives. In the sum of the two equations, $P$ disappears:

$$
\dot E_r + \dot E_c = P_{D,r} + P_D + P_S .
$$

Without sources, the total energy can only decrease. If it has a minimum, which is the equilibrium
of the springs, then it is a Lyapunov function. The robot goes there, or at least stays nearby.

And gravity compensation? It is a source, but a special one. Its forces are exactly opposite to the
weight of the robot, and so is its power. In the equation, it cancels the potential energy of
gravity, and the robot behaves as if it had no weight.

## Dampers and the Rayleigh function

The force $f(y, \dot y)$ of a damper always satisfies $f \cdot \dot y \le 0$. All the dampers of the
library have a stronger property. Their force is the gradient of a function $R(\dot y)$, called the
*Rayleigh dissipation function*:

$$
f = -\frac{\partial R}{\partial \dot y}, \qquad \dot y \cdot \frac{\partial R}{\partial \dot y} \ge 0 .
$$

For a linear damper, $R = \tfrac12\,\dot y^\top D\,\dot y$ and $f = -D\dot y$. For the tanh damper,
$R = (F^2/d)\ln\cosh(d\dot y/F)$. The diode, contact and friction dampers are of the same kind.

What does this mean for the whole robot? It receives the torque $\tau = J^\top f$, and since
$\dot y = J v$, this is the same as $\tau = -\partial R/\partial v$. So the functions of all the
dampers simply add up, and the damping matrix $C = J^\top D J$ is symmetric and positive
semidefinite. The power of the dampers is $f\cdot\dot y = -\dot y^\top \partial R/\partial \dot y$.
For a linear damper it is $-2R$, and it is never positive for any of them. This is the $P_D \le 0$
used above.

The library doesn't compute $R$. It computes the force and the power directly, and the result is the
same. One of the tests checks this for every damper, by looking at the Jacobian
$\partial f/\partial \dot y$. It has to be symmetric, which means that the force is a gradient. It
is also negative semidefinite, except for the smooth diode, where $R$ is slightly bent at the point
where the diode opens. The diode still takes energy away.

A new damper is a Rayleigh damper when this Jacobian is symmetric. Passivity needs only
$f \cdot \dot y \le 0$.

Robots with fewer motors than joints need the same function. There
$R = \tfrac12\,\dot d^\top C\,\dot d$ is computed with the frozen velocity, and gives a torque on
the motors that always takes energy away. This is explained in [Fewer motors than
joints](underactuated.md).

## What weakens it

On a real robot, some things are not as in the equations. These are the ones to know:

- **Sampling and delay.** A digital controller keeps each torque constant until the next step, so it
  always reacts a little late. With stiff springs and strong dampers this adds energy, and beyond a
  certain point the robot becomes unstable, even if every element is passive.
  [Tuning](../tutorials/tuning.md) shows where the limit is for the damping.
- **Changing parameters while running.** Increasing the stiffness of a stretched spring adds energy
  at that moment. `controller.set` returns how much ([Parameters](../tutorials/parameters.md)), and
  a `Tank` can limit it ([Energy and passivity](../tutorials/energy.md)). When some elements are
  replaced with others, `vmc.control.SwapController` keeps the torques continuous.
- **Sources.** A source can add any amount of energy. Only gravity compensation is harmless.
- **Efficiency.** If all the motors have the same constant efficiency $\eta$, the robot receives
  $\eta P$, and everything above is still true with $\eta E_c$. But if one element uses motors with
  different efficiencies, its force is no longer conservative. The [finger
  example](../examples/finger.md) says more about this.
- **Joints without a motor.** If the robot has fewer motors than joints, the motors can deliver only
  $B^+\tau$. Computed at the measured state, these torques are not the gradient of an energy, so the
  controller may not be passive. The frozen controller in [Fewer motors than
  joints](underactuated.md) is passive by construction, and [this
  tutorial](../tutorials/underactuated.md) shows how to use it.
- **The safety filter.** It keeps the robot within limits by changing some Params of the controller,
  such as the strength of a repulsor, so it can add energy as any other change of parameters does.
  This energy is known, and a barrier can [bound it](barriers.md#the-energy).
- **Output stages.** Friction compensation, pretension, slip pulses and torque limits change the
  torques after the controller has computed them. So the robot receives a power that is different
  from $P$.
