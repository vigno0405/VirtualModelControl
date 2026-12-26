---
file_format: mystnb
kernelspec:
  name: python3
keywords: CBF, safety filter, quadratic program, QP, energy, constraint, invariance, theory
---

# Control barrier functions

"Don't go below the table" is a condition on the position of the robot. But a virtual mechanism
doesn't choose the position. Its springs give forces, and these change only the acceleration. How
can a condition on the position become a condition on the springs, one that can be checked at every
step?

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

The springs don't change $\dot h$ immediately. They change $\ddot h$. So the same rule is applied a
second time, to the quantity $\dot h + \lambda h$, which also has to stay positive:

$$
\frac{\mathrm d}{\mathrm dt}\big(\dot h + \lambda h\big) \ge -\lambda\,\big(\dot h + \lambda h\big)
\quad\Longleftrightarrow\quad
\ddot h + 2\lambda\,\dot h + \lambda^2 h \ge 0 .
$$

This is the condition that the filter uses for a distance. How many times the rule is applied
depends on the quantity, and the filter finds it by itself:

| The margin depends on | Example | Condition |
|---|---|---|
| the position | a distance, the angle of a joint | $\ddot h + 2\lambda\,\dot h + \lambda^2 h \ge 0$ |
| the velocity | a speed, the kinetic energy | $\dot h + \lambda\,h \ge 0$ |
| what the filter chooses | a torque, the power of the filter | $h \ge 0$ |

## One joint

The case of a single joint shows how it works. The joint has an inertia of 0.05 kg·m² and is pushed
towards its limit, at 1 rad, with constant torques of three sizes. A repulsor on the distance from
the limit is there to stop it, and the filter chooses its strength:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety

robot = vmc.Mechanism("joint", model=vmc.models.JointSpace(1))
robot.add("rotor", vmc.Inertance(robot.joint(0), 0.05))  # [kg·m²]
room = 1.0 - robot.joint(0)  # [rad], the margin h

ctrl = vmc.Mechanism("ctrl")
ctrl.add("motor", vmc.ForceSource(robot.joint(0), [0.0]))  # [N·m]
ctrl.add("stop", vmc.SurfaceGaussianSpring(room, 0.0, 0.5))
law = vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))
decay = 5.0  # [1/s]
limit = safety.Barrier(room, minimum=0.0, decay=decay)
keep = safety.SafetyFilter(vmc.VMCController(law), {"limit": limit},
                           tune=["ctrl.stop.strength"])


def push(torque, T=2.0, dt=0.001):
    keep.set({"ctrl.motor.force": [torque]})
    log = vmc.sim.run(vmc.sim.ModelPlant(robot), keep,
                      vmc.sim.SimClock(dt), T).arrays()
    return np.hstack([1.0 - log["q"], -log["v"]])  # h and its rate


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
freely. Then the repulsor begins to act, and the curve bends towards the origin, where the margin
and the speed are both zero. A larger torque only brings it closer to the dashed line. None of the
curves crosses the line, so none reaches a negative margin.

What if the robot starts on the wrong side, for example inside an obstacle? The condition is still
useful. When it holds as an equality, it is the equation of a mass with a spring and critical
damping, so the margin comes back to zero without oscillating.

## From the condition to the virtual mechanism

The acceleration $a$ of the robot follows from its dynamics, $M(q)\,a + r(q, v) = B(q)\,u$. The
torques $u$ are those of the [virtual mechanism](vmc.md), and they depend on its Params. Call
$\theta$ the ones that the filter may change. The condition is linear in $a$, so all the limits
together become

$$
A(q, v)\,u(q, v, \theta) \ge b(q, v),
$$

with one row for each margin. The library derives the rows from the quantity of the barrier and from
the dynamics of the robot by automatic differentiation.

Many values of $\theta$ satisfy these conditions. The filter takes the ones nearest to the nominal
values $\theta_0$, those that the controller would have without a filter:

$$
\min_\theta \; \sum_j \Big(\frac{\theta_j - \theta_{0,j}}{\sigma_j}\Big)^2
\quad\text{with}\quad A\,u(q, v, \theta) \ge b, \quad
\theta_{\min} \le \theta \le \theta_{\max}.
$$

Here $\sigma_j$ is the typical size of each Param, given in `tune`, which makes newtons and meters
comparable. A torque is linear in the strength of a repulsor, in the stiffness of a linear spring or
in a gate. Then this is a small quadratic program, and it is solved exactly at every step. In the
other cases, such as the goal of a spring that saturates, the filter repeats it a few times, and
continues at the next step from where it was.

## Why not the torques

The usual filter leaves out the mechanism. It takes the torques of the controller and looks for the
nearest ones that satisfy $A\,u \ge b$. It is simpler, and it needs nothing to act on. But something
is lost. In [VMC](vmc.md) the robot behaves as if the springs and the dampers were really there.
Their energy bounds what the robot can do, and each force has a cause that can be looked at. When
another stage changes the torques, all this is still written in the controller, but it is not what
the robot feels.

The library has this filter too, as `TorqueFilter`, to compare. Here are the two on the same joint.
The last column is the largest difference between the torque that the motor receives and the sum of
the elements:

```{code-cell} python
baseline = vmc.VMCController(law, output=[safety.TorqueFilter(
    robot, {"limit": limit}, step=0.001)])
baseline.set({"ctrl.motor.force": [1.0]})
both = {"SafetyFilter": keep, "TorqueFilter": baseline}
gaps = {}
for name, controller in both.items():
    log = vmc.sim.run(vmc.sim.ModelPlant(robot), controller,
                      vmc.sim.SimClock(0.001), 2.0,
                      record="elements").arrays()
    elements = sum(log[f"element/{n}/torque"] for n in law.component_names)
    gaps[name] = np.abs(log["motor_torque"] - elements).max()
    print(f"{name}: margin {1 - log['q'].max():.4f} rad, "
          f"difference {gaps[name]:.2f} N m")
```

```{code-cell} python
:tags: [remove-cell]
assert gaps["SafetyFilter"] < 1e-9 and gaps["TorqueFilter"] > 1.0
```

Both stop the joint. With the `SafetyFilter` the difference is always zero, by construction.

## Two ways to keep a distance

The condition on $\ddot h$ needs the acceleration of the robot, and it looks only at the direction
of the limit. A robot that slides along the table at full speed is fine. The other way, chosen with
`brake`, looks at the energy. If a force $F$ can always push against the limit, then over the
distance $h$ it can take away the energy $F h$. So the kinetic energy $T$ has to stay below it:

$$
h_E = F\,h - T(q, v) \ge 0 .
$$

This margin contains the velocity, so the first rule is enough, $\dot h_E + \lambda h_E \ge 0$. When
$h_E$ is positive, $h$ is positive too, because $T$ is never negative.

| | Default | With `brake` |
|---|---|---|
| Looks at | the acceleration towards the limit | all the kinetic energy |
| A fast motion along the limit | allowed | slowed down |
| Limits that move | yes | no |
| Main number | `decay`, how early it acts | `brake`, the force that is available |

The rate of $T$ is the power of the forces on the robot, $v^\top (B u + \dots)$, and at rest this is
zero whatever the forces are. A filter that looked only at this instant would do nothing for a robot
at rest on the limit, then push too much as soon as it moves, and so on. This is why the filter
also counts what the energy becomes during a step, $T$ plus $\tfrac12\,a^\top M\,a\,\Delta t^2$.

## When not everything is possible

The bounds of the Params always hold. If they, or two barriers that contradict each other, leave no
solution, the filter allows each condition to be missed by a *slack* $s_i \ge 0$, which costs

$$
\frac{w_i}{\varepsilon} \Big(\frac{s_i}{\lVert g_i \rVert}\Big)^2 .
$$

Here $w_i$ is the `weight` of the barrier and $g_i$ says how much the condition changes when each
Param changes by its typical size. So the slack is measured by the change of the Params that would
repair it, and barriers with different units can be compared. The number $\varepsilon$ is very
small, so a slack appears only when there is no other way.

With one Param and two barriers that contradict each other, the result is simple. Each barrier alone
would need a value, $\theta_1$ and $\theta_2$, and the filter takes the mean of the two, weighted
with $w_1$ and $w_2$. `status.missed` gives the slack of each barrier.

The usual reason for a miss is a mechanism that is too weak or too short. If the largest force can
brake the robot with an acceleration $a_{\max}$, a robot at the distance $h$ can still stop when
$|\dot h| \le \sqrt{2\,a_{\max} h}$. The filter lets it go at $|\dot h| = \lambda h$, which is below
this value up to $h = 2\,a_{\max}/\lambda^2$. A smaller `decay` makes this distance longer, but then
the repulsor has to reach that far.

(the-energy)=
## The energy

At any instant the mechanism is made of springs and dampers, so what it can give to the robot is the
energy $E$ stored in its springs. Changing a Param changes this energy at once. If the filter goes
from $\theta$ to $\theta^+$ at the state $x$, it adds

$$
\Delta E = E(x, \theta^+) - E(x, \theta) .
$$

This is the only way in which the filter can add energy. With $P = \Delta E / \Delta t$, the balance
of the [port-Hamiltonian](port-hamiltonian.md) controller becomes

$$
\dot E = -\,u^\top \dot\theta_m - (\text{what the dampers take}) + P ,
$$

where $\dot\theta_m$ are the speeds of the motors. Without the last term the controller is
[passive](passivity.md). With it, the energy that the robot can receive is at most the initial one
plus the integral of $P$. This is what `status.power` and `s.power` are, so the distance from
passivity is measured at each step, and a barrier can bound it. Pushing the robot away from an
obstacle that comes closer needs energy, so a bound that is too small and a safe distance can be
in conflict, and their weights decide.

## What the guarantee assumes

The proof that $h$ stays positive needs a few things, and a real robot has them only
approximately:

- the model is exact, with no unknown load or push,
- the Params are changed continuously, and not once per period,
- at the beginning, $h \ge 0$ and $\dot h + \lambda h \ge 0$,
- the slack is zero.

This is why a margin of a few millimeters or centimeters is part of every barrier on a real robot.

## References

- A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath and P. Tabuada, [Control barrier
  functions: theory and applications](https://arxiv.org/abs/1903.11199), European Control
  Conference, 2019. It is the best introduction to the subject.
- Q. Nguyen and K. Sreenath, *Exponential control barrier functions for enforcing high
  relative-degree safety-critical constraints*, American Control Conference, 2016. This is the
  condition used here for a distance, with the two poles both at $-\lambda$.
- A. Singletary, S. Kolathaya and A. D. Ames, [Safety-critical kinematic control of robotic
  systems](https://arxiv.org/abs/2009.09100), IEEE Control Systems Letters, 2022. It keeps a
  distance through the kinetic energy.
- F. E. Udwadia and R. E. Kalaba, *A new perspective on constrained motion*, Proceedings of the
  Royal Society A, 1992. It is the principle behind the metric of `TorqueFilter`.
