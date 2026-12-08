---
file_format: mystnb
kernelspec:
  name: python3
---

# Fewer motors than joints: the theory

Some robots have joints without a motor. The last joint of a finger may be moved only by a spring,
and a soft arm bends in ways that its tendons can't control. The motors then can't produce every
torque that the virtual springs ask for.

This page explains what the motors can do, and two controllers that follow from it. Then it shows
why one of them can never add energy to the robot. The tutorial [Robots with fewer motors than
joints](../tutorials/underactuated.md) tries everything in simulation.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## What the motors give

The motors produce the torque $\tau = B u$, where $u$ are their own torques and the matrix $B$ says
how they act on the joints. If there are fewer motors than joints, not every $\tau$ is possible. The
best approximation is the least-squares solution

$$
u = B^+ \tau , \qquad B^+ = (B^\top B)^{-1} B^\top ,
$$

for which $B u$ is as close as possible to $\tau$. The part that is missing is $E\tau$, with
$E = I - B B^+$. It is called the *torque defect*. The matrix $E$ projects on the *passive
directions*, those that no motor can reach.

## Two controllers

Both controllers start from the same virtual springs, dampers and sources, which give a torque
$\tau$ for a certain configuration of the robot. The difference is which configuration they use.

- **The naive controller** uses the measured state $(q, v)$, including the passive joints, and sends
  $u = B^+\tau(q, v)$. This is the simplest choice, and the closest to the desired torque. But the
  passive joints have to be measured. And there is a more subtle problem. When a passive joint
  moves, the torques of the motors change, and nobody pays for it, because this torque isn't the
  gradient of an energy. So there is no proof that the controller is passive. The [passive and tank
  corrections](../tutorials/underactuated.md) solve this.
- **The frozen controller** doesn't look at the passive joints. It knows only the angles of the
  motors $\theta$, and assumes that the passive joints are in a certain position $\bar q$, called
  the *rest*. It computes $\tau$ for this frozen configuration $\pi(\theta)$. This controller is
  passive, as shown below.

For the frozen controller there are two ways to choose the rest:

| Rest | Where the passive joints are assumed to be | What it needs |
|---|---|---|
| Constant | At a fixed $\bar q$. It is the Param `q_rest`, or the equilibrium for the motor angles `at`. | Nothing else |
| Moving | At their equilibrium for the current motor angles | The model of the robot |

## Why the frozen controller is passive

Here $\pi(\theta)$ is the frozen configuration, and $P = \partial\pi/\partial\theta$ is how it
changes when the motors turn. If the motors turn at $\dot\theta$, the frozen configuration moves at
$P\dot\theta$. The controller computes the torque there and transforms it into torques of the
motors:

$$
u = P^\top \tau\big(\pi(\theta),\, P\dot\theta\big) .
$$

This is the principle of virtual work. If the motors turn by $\mathrm{d}\theta$, the frozen
configuration moves by $P\,\mathrm{d}\theta$. The work is then $\tau^\top P\,\mathrm{d}\theta$, so
the torque of the motors has to be $P^\top\tau$. This has two consequences.

1. **The springs only store energy.** Their torque is $-\nabla V(\pi)$, where $V$ is the virtual
   potential. So the torque of the motors is

   $$
   u = -P^\top\nabla V(\pi) = -\nabla_\theta\, V(\pi(\theta)) ,
   $$

   which is the gradient of a function that depends only on the angles of the motors. The springs
   store the energy $V(\pi(\theta))$ and give it back. If the motors go around a loop and return to
   where they were, no energy is gained.
2. **The dampers only take energy away.** A damper has a [Rayleigh
   function](passivity.md#dampers-and-the-rayleigh-function) $R$. Here it is
   $R = \tfrac12\,\dot d^\top C\,\dot d$, where $C$ is the damping and $\dot d = J_\pi P\dot\theta$
   the velocity of the frozen configuration in the task. The torque of the motors is

   $$
   u_d = -\frac{\partial R}{\partial\dot\theta} = -P^\top J_\pi^\top C J_\pi P\dot\theta ,
   $$

   and its power is $\dot\theta^\top u_d = -\dot d^\top C\,\dot d \le 0$.

So the controller stores energy and takes it away, but never creates it. If the robot is passive
too, the total energy can't increase.

This argument never uses what $\pi$ is. It only has to be a smooth function of $\theta$. So the
result is true for a constant rest and for a moving one, and even when the model used to find the
rest is wrong.

## The constant rest

If $\bar q$ is constant, the frozen configuration is the part that the motors decide plus a fixed
offset. In this case $P = (B^+)^\top$, and the torque is $P^\top\tau = B^+\tau$. This is the same
formula as for the naive controller, only computed at $\pi(\theta)$. It is the simplest passive
controller, and it doesn't need a model.

What is the price? The controller believes that the passive joints are at $\bar q$, while in reality
a weight or a spring has moved them. The difference is $E(q - \bar q)$. Because of it the robot
stops in a slightly different place than with the naive controller, and the error is proportional to
this difference. Where the passive joints really are at $\bar q$, the two controllers agree. So
$\bar q$ should be chosen well for the region where the robot works. There are two ways:

- **Compute the equilibrium.** When the passive joints are at rest, $E\nabla V_r = 0$, where $V_r$
  is the energy of the robot's own springs and of gravity. `at=` takes the motor angles of a typical
  pose. The library solves this equation once, and keeps the solution as the rest.
- **Optimize it.** `q_rest` is a Param. In the plan of a motion it can be left free, and the plan
  finds the rest for which the robot stops at the goal.

## The moving rest

The rest can also follow the motors. The virtual springs then act on the shape that the robot takes
when it stops. This isn't a substitute for a sensor. Even if the passive joints are measured, a
controller that depends only on $\theta$ is passive, and one that reads $q$ isn't. [The
tutorial](../tutorials/underactuated.md#the-moving-rest) shows the difference in simulation, and
here are the equations.

For each $\theta$, the library computes where the passive joints are in equilibrium,
$E\nabla V_r(\pi(\theta)) = 0$. Then there is no pose to choose, and the frozen configuration is the
one that the real robot has when it stops. Now the rest depends on $\theta$, so $P$ has one more term,
which comes from the implicit function theorem:

$$
P = (B^+)^\top - e\,(e^\top H e)^{-1} e^\top H\,(B^+)^\top ,
$$

where $e$ is a basis of the passive directions, and $H = \nabla^2 V_r$ is the stiffness of the
robot.

**How it is solved.** The library uses Newton's method, written in CasADi, so that it can be
differentiated and used in a plan. It does eight steps from the constant rest, each of at most 0.5
rad. For the passive joints of the robots in the library this is more than enough. For other values,
`ua.Moving(actuation, dynamics, iterations=, step=)` creates an object for
`StateController(compiled, read=...)`. Plans and rollouts always use the default values.

**What it costs.** A plan becomes heavier. With shooting, the plan of the arm with three links takes
about twice as much time and memory to build. With five links, three of them passive, it is about
three times as much.

**What the model has to contain.** The controller is passive with any number of steps, and even if
$V_r$ is wrong. A good model only makes the robot arrive more precisely. $V_r$ includes everything
that acts on the robot at rest, which means its springs, its weight, and any constant load such as a
payload or a pretension. It doesn't include a load that isn't in the model, or one that changes with
time. The second is like a parameter that changes while the robot runs, and needs a
[tank](../tutorials/energy.md).

## Gravity

Gravity compensation is a source that pushes each mass with $-mg$. Its torque is $\nabla V_g$, the
gradient of the potential energy of gravity. What happens to it in the frozen controller depends on
the rest.

- With a **constant rest**, the torque is

  $$
  B^+\nabla V_g(\pi(\theta)) = \nabla_\theta\,V_g(\pi(\theta)) :
  $$

  the gradient of the energy of gravity, computed on the frozen configuration. So it is passive,
  like a spring. It cancels the weight on the motors exactly when the passive joints are at
  $\bar q$.
- With a **moving rest**, the compensation is computed at the equilibrium and uses $B^+$ directly,
  without $P$. There

  $$
  B^+\nabla V_g(\pi) = B^+\nabla V_r(\pi) = \nabla_\theta V_r(\pi(\theta))
  $$

  is the gradient of the robot's own energy along its equilibria. So it cancels the whole load on
  the motors in every pose, including the springs of the passive joints. If it used $P$ too, the
  pull of these springs would remain, and the tip would stop a few millimeters before the goal. The
  proof of passivity doesn't cover sources, as for any other controller. But this one is harmless,
  because it only cancels what the robot carries.

## Which to take

| Controller | What it reads | Are the passive joints measured? | Is it passive? | Is there a pose to choose? |
|---|---|---|---|---|
| Naive | $q$ and $v$ | Yes | No, it needs a correction | No |
| Frozen, constant rest | The motors | No | Yes | Yes, the rest $\bar q$ (or a plan finds it) |
| Frozen, moving rest | The motors, and the model of the robot | No | Yes | No |

If there is a model of the robot, use the **moving rest**. It reaches the goal wherever the robot
can, and it is passive. It costs a few Newton steps. Without a model, use the **constant rest**,
which is passive too but can stop away from the goal.

Use the **naive** controller, with a correction, if the passive joints are measured or estimated and
something that isn't in the model pushes on them.

All three can be used in a plan, and combined with everything else in the library. Write
`Problem(system, reads="state")` for the naive controller, `Problem(system)` for the constant rest,
and `Problem(system, rest="moving")` for the moving one.
