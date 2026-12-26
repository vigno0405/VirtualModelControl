---
file_format: mystnb
kernelspec:
  name: python3
keywords: CBF, safety filter, quadratic program, QP, Gauss, constraint, invariance, theory
---

# Control barrier functions

"Don't go below the table" is a condition on the position of the robot. But a controller doesn't
choose the position. It chooses torques, and these change only the acceleration. How can a condition
on the position become a condition on the torques, one that can be checked at every step?

This page answers with control barrier functions, and explains what `vmc.safety` computes. To use
it, start from [Keep the robot within limits](../tutorials/safety.md).

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## A margin that never becomes negative

Every limit is written as a margin $h(q, t)$, which is positive when the limit holds. For the height
$z$ of a point above a table at $z_0$ it is $h = z - z_0$. For an obstacle it is the distance from
its surface.

The simplest rule would be to stop when $h = 0$, but then it is too late, because the robot has a
speed. A better rule is to approach the limit more and more slowly:

$$
\dot h \ge -\lambda\,h .
$$

If this is always true, $h(t) \ge h(0)\,e^{-\lambda t}$, so a margin that starts positive stays
positive. The number $\lambda$ is the `decay`. Far from the limit the robot can go fast, and at the
limit it can't approach at all.

The torques don't change $\dot h$ immediately. They change $\ddot h$. So the same rule is applied a
second time, to the quantity $\dot h + \lambda h$, which also has to stay positive:

$$
\frac{\mathrm d}{\mathrm dt}\big(\dot h + \lambda h\big) \ge -\lambda\,\big(\dot h + \lambda h\big)
\quad\Longleftrightarrow\quad
\ddot h + 2\lambda\,\dot h + \lambda^2 h \ge 0 .
$$

This is the condition that the filter uses. For a limit on a speed, $h$ already contains the
velocity, and the first rule is enough.

## One joint

The case of a single joint shows how it works. The joint has an inertia of 0.05 kg·m² and is pushed
towards its limit, at 1 rad, with constant torques of three sizes:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety

robot = vmc.Mechanism("joint", model=vmc.models.JointSpace(1))
robot.add("rotor", vmc.Inertance(robot.joint(0), 0.05))  # [kg·m²]
decay = 5.0  # [1/s]
limit = safety.Barrier(robot.joint(0), maximum=1.0, decay=decay)
keep = safety.SafetyFilter(robot, {"limit": limit})


def push(torque, T=2.0, dt=0.001):
    keep.reset()
    plant, path = vmc.sim.ModelPlant(robot), []
    for _ in range(round(T / dt)):
        u = keep(np.array([torque]), plant.read())
        plant.write(vmc.Signals(plant.t, motor_torque=u))
        plant.advance(dt)
        path.append([1.0 - plant.q[0], -plant.v[0]])  # h and its rate
    return np.array(path)


paths = {torque: push(torque) for torque in (0.05, 0.2, 1.0)}  # [N·m]
fig, ax = plt.subplots()
for torque, path in paths.items():
    ax.plot(*path.T, label=rf"{torque:g} N$\cdot$m")
h = np.array([0.0, 0.5])
ax.plot(h, -decay * h, "k--", lw=2, label=r"$\dot h = -\lambda h$")
ax.set_xlabel("margin $h$ [rad]")
ax.set_ylabel(r"rate $\dot h$ [rad/s]")
ax.set_ylim(-3.6, 0.1)
ax.legend(loc="lower right");
```

```{code-cell} python
:tags: [remove-cell]
assert all(path[:, 0].min() > -1e-6 for path in paths.values())
assert all((path[:, 1] + decay * path[:, 0]).min() > -1e-2 for path in paths.values())
```

Each curve starts on the right, at rest and 1 rad from the limit. At first the joint accelerates
freely. Then the filter begins to act, and the curve bends towards the origin, where the margin and
the speed are both zero. A larger torque only brings it closer to the dashed line. None of the
curves crosses the line, so none reaches a negative margin.

What if the robot starts on the wrong side, for example inside an obstacle? The condition is still
useful. When it holds as an equality, it is the equation of a mass with a spring and critical
damping, so the margin comes back to zero without oscillating.

## From the condition to the torques

The acceleration $a$ of the robot follows from its dynamics, $M(q)\,a + r(q, v) = B(q)\,u$. The
condition is linear in $a$, and therefore also in the torques $u$. All the limits together become

$$
A(q, v)\,u \ge b(q, v),
$$

with one row for each margin. The library derives the rows from the coordinate of the barrier and
from the dynamics of the robot by automatic differentiation. `SafetyFilter.rows(q, v)` returns them.

Many torques satisfy these conditions. The filter takes the ones that disturb the controller the
least. With $a_0$ the acceleration that the controller would give, it solves

$$
\min_u \; (a - a_0)^\top M(q)\,(a - a_0)
\quad\text{with}\quad A\,u \ge b, \quad |u| \le u_{\max}.
$$

This is a small quadratic program, and it is solved exactly at every step.

## Why the inertia

It would be simpler to minimize $\|u - u_0\|^2$. But this compares the torque of a shoulder with
that of a wrist as if they were the same thing, and the result depends on the units and on the
transmissions. The mass matrix is the natural measure. This is *Gauss's principle of least
constraint*: when an ideal constraint, such as a rigid table without friction, acts on a robot, the
real acceleration is the one closest to the free acceleration, measured with $M$.

So the filter does what an ideal contact would do. The correction has the form

$$
u - u_0 = \sum_i J_i^\top f_i, \qquad f_i \ge 0,
$$

where $J_i$ is the Jacobian of the $i$-th margin. Each barrier pushes along its own coordinate, only
towards the safe side, and only when it is needed. In the language of [VMC](vmc.md), a barrier is
one more virtual element, whose force is computed instead of being given by a stiffness. This can be
seen on the FR3, whose flange goes down at 0.5 m/s, 2 cm above its limit:

```{code-cell} python
from virtualmodelcontrol.robots import franka

arm = franka.arm()
q, kin = np.array(franka.HOME), vmc.Kinematics(arm)
J = kin.jacobian(q, "flange")[2]  # of the height
v = -0.5 * J / (J @ J)  # [rad/s], 0.5 m/s downwards
z = kin.position(q, "flange")[2]  # [m]
floor = safety.Barrier(arm.point("flange")[2], minimum=z - 0.02)
keep = safety.SafetyFilter(arm, {"floor": floor}, torque_limit=np.inf)
free = np.zeros(7)
correction = keep(free, vmc.Signals(0.0, q=q, v=v, motor_position=q,
                                    motor_velocity=v)) - free
force = keep.status.force["floor"]  # [N]
print("correction", correction.round(2))
print("J times f ", (J * force).round(2))
```

```{code-cell} python
:tags: [remove-cell]
assert force > 10 and np.allclose(correction, J * force, atol=1e-6 * force)
glue("force", force, display=False)
```

The correction is exactly the effect of a vertical force of {glue:text}`force:.0f` N on the flange.

## When not everything is possible

The torque limits always hold. If they, or two barriers that contradict each other, leave no
solution, the filter allows each condition to be missed by a *slack* $s_i \ge 0$:

$$
\ddot h_i + 2\lambda\,\dot h_i + \lambda^2 h_i \ge -s_i .
$$

The slack costs so much ($\tfrac12\,\rho\,\|s\|^2$, where $\rho$ is `penalty`, $10^6$ by default)
that it is used only when there is no other way. So the program always has a solution, and
`status.slack` says when a limit was missed.

The usual reason is a robot that is too fast for its motors. The condition with a constant $\lambda$
doesn't know how strong they are. If the motors can brake with an acceleration $a_{\max}$, a robot
at the distance $h$ can still stop when $|\dot h| \le \sqrt{2\,a_{\max} h}$. The filter lets it go
at $|\dot h| = \lambda h$, which is below this value up to $h = 2\,a_{\max}/\lambda^2$. A smaller
`decay` makes this distance longer.

## The energy

The power that the correction adds is $(u - u_0)^\top v$. For limits that don't move it is
$\sum_i f_i\,\dot h_i$. While the robot approaches a limit, $\dot h_i < 0$ and the barrier takes
energy away, like a damper. While the robot moves away, a barrier that is still pushing adds energy.
This happens, for example, when the robot starts beyond the limit, or when the obstacle moves
towards it.

So a filter is not a [passive](passivity.md) element, and a passive controller with a filter is not
passive in every situation. `status.power` measures it. When passivity matters more than an exact
limit, a virtual spring is the better choice:

| | Repulsive spring (`ContactSpring`) | Barrier (`SafetyFilter`) |
|---|---|---|
| Where the robot stops | Depends on the stiffness and on the push | At the limit |
| Far from the limit | No effect | No effect |
| Needs the masses of the robot | No | Yes |
| Passive | Yes | Not in general |
| Knows the torque limits | No | Yes |

## What the guarantee assumes

The proof that $h$ stays positive needs a few things, and a real robot has them only
approximately:

- the model is exact, with no unknown load or push,
- the torques are corrected continuously, and not once per period,
- at the beginning, $h \ge 0$ and $\dot h + \lambda h \ge 0$,
- the slack is zero.

This is why a margin of a few millimeters or centimeters is part of every barrier on a real robot.

## References

- A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath and P. Tabuada, [Control barrier
  functions: theory and applications](https://arxiv.org/abs/1903.11199), European Control
  Conference, 2019. It is the best introduction to the subject.
- Q. Nguyen and K. Sreenath, *Exponential control barrier functions for enforcing high
  relative-degree safety-critical constraints*, American Control Conference, 2016. This is the
  condition used here, with the two poles both at $-\lambda$.
- F. E. Udwadia and R. E. Kalaba, *A new perspective on constrained motion*, Proceedings of the
  Royal Society A, 1992. It writes Gauss's principle for robots and other systems of bodies.
