---
file_format: mystnb
kernelspec:
  name: python3
keywords: theory, idea
---

# Virtual Model Control

In Virtual Model Control (VMC), a controller is made of virtual springs, dampers and masses attached
to the robot. This page explains the mathematics behind it. It starts from the coordinates on which
the elements act, computes their forces, and finds the motor torques that produce them.

[How it works](../tutorials/introduction.md) explains the idea without equations, and is the best
introduction.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
:tags: [remove-input]
from schematics import mechanism
mechanism.figure();
```

## Coordinates

Each virtual element acts on a *coordinate*. This is any quantity that depends on the configuration
$q$ of the robot, and possibly on the virtual states $z$ of the controller and on time:

$$
y = h(q, z, t),
$$

for example the vector from a goal to a point of the robot, its component in one direction, or the
distance from a surface. The controller also needs to know how fast it changes. From the chain rule,

$$
\dot y = J_q\,v + J_z\,\dot z + \frac{\partial h}{\partial t},
\qquad J_q = \frac{\partial h}{\partial q}\,G(q),\quad J_z = \frac{\partial h}{\partial z},
$$

where $v$ is the velocity of the robot, and $G$ transforms velocities into the derivative of the
configuration. For most robots $G$ is the identity. These Jacobians never have to be computed by
hand, because the library differentiates every coordinate exactly.

## Elements and their forces

An element looks at its coordinate and answers with a force $f$. There are four kinds:

- **Springs** store energy. Their force is $f = -\partial V/\partial y$, where the energy $V$ has a
  lower bound. A linear spring with stiffness $K$ on $y = x - x_\text{ref}$ pulls $x$ towards
  $x_\text{ref}$ with $f = -K y$.
- **Dampers** take energy away, so $f \cdot \dot y \le 0$. The simplest is $f = -D \dot y$. In
  general the force comes from a [Rayleigh
  function](passivity.md#dampers-and-the-rayleigh-function), as $f = -\partial R/\partial \dot y$.
- **Inertances** are masses. They belong to a virtual state of the controller or to a coordinate of
  the robot.
- **Sources** add a force that doesn't come from any of these. The most common is gravity
  compensation, which applies $f = -m g$ to every mass $m$ of the robot, where $g$ is the gravity
  vector.

## From forces to motor torques

The robot doesn't have a motor at its tip that could apply the force $f$. The torques of the joints
have to produce it. Which torque has the same effect? The one that gives the same power,
$f \cdot \dot y = \tau^\top v$, for every velocity $v$. This gives

$$
\tau = \sum_k J_{q,k}^\top f_k ,
$$

where the sum contains the contributions of all the elements of the controller. Then the motors have
to deliver this torque. Their torques $u$ are the solution of

$$
B(q)\,u = \tau ,
$$

where $B$ describes how the motors act on the robot. If there is one motor for each joint, $B$ is
the identity. For an arm with tendons it is $B = (\partial\theta/\partial q)^\top$, where $\theta$
are the angles of the motors. The controller never divides $u$ by an [efficiency](efficiency.md).

If the robot has fewer motors than joints, there isn't always a solution. The motors then do the
best they can, which is the least-squares solution $u = B^+\tau$. The part of $\tau$ that they can't
produce is called the *torque defect*, and [Fewer motors than joints](underactuated.md) explains
what to do about it.

## Virtual states

A controller can also have its own degrees of freedom $z$, with virtual masses $M_z$. They are moved
by the same forces,

$$
M_z\,\ddot z = \sum_k J_{z,k}^\top f_k - c(z, \dot z),
$$

where $c$ contains the terms of $M_z$ that depend on the velocity. The controller integrates this
equation while it runs. In the [turtle example](../examples/turtle.md), $z$ is the angle of a
virtual flywheel that the two cranks follow.

## The compiled controller

`vmc.compile` puts all of this into one CasADi function. Its inputs are the angles and the
velocities of the motors, the virtual states, and the parameters that can change. It returns the
torques of the motors and the derivatives of the virtual states. The configuration of the robot is
computed from the angles of the motors, with the exact inverse of the transmission.

The same function also gives the energy and the power of the controller, which are used in
[Passivity](passivity.md).

## References

- J. Pratt, C.-M. Chew, A. Torres, P. Dilworth and G. Pratt, *Virtual Model Control: an intuitive
  approach for bipedal locomotion*, The International Journal of Robotics Research, 2001. The method
  and its name come from the work of this group on walking robots.
- D. Larby and F. Forni, [Optimal Virtual Model Control for robotics: design and tuning of
  passivity-based controllers](https://arxiv.org/abs/2411.06627), 2024. It simulates the robot with
  its virtual mechanism, and tunes the parameters by optimization.
- [VMRobotControl.jl](https://github.com/Cambridge-Control-Lab/VMRobotControl.jl), from the
  University of Cambridge, is a library for Virtual Model Control in Julia.
