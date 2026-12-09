---
file_format: mystnb
kernelspec:
  name: python3
---

# Quasi-static tuning: the theory

Tuning a controller made of springs means choosing where each spring pulls and how stiff it is. But
what if the target moves, or an obstacle appears? Then the best values change, and they have to be
found again while the robot moves, about ten times per second.

This page explains a way to do it. The idea is to predict where the robot will go *as if it had no
inertia*. This makes the prediction so simple that it can be optimized very quickly. The
[tutorials](../tutorials/quasistatic.md) do it on the soft arm.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Tuning a controller that runs

The usual method for this kind of problem is model predictive control (MPC). It simulates the robot
and its controller for a certain time, the *horizon*, and looks for the parameters that give the
best motion.

For a controller made of springs this is slow, for four reasons:

- The controller runs at a high rate. To predict one second at 700 Hz, it has to be evaluated 700
  times, with all the derivatives.
- With stiff virtual dampers, an explicit simulation becomes unstable unless its steps are very
  short.
- To converge in a few iterations, the solver needs exact second derivatives of this whole
  simulation.
- If the horizon is shortened to save time, it ends before the robot has stopped. But when the robot
  has to reach something, where it stops is exactly the important question.

For example, on a soft arm with nine tendons and a horizon of one second, a single iteration took
132 ms on one core.

## Leave the inertia out

The robots of the library have a lot of damping, partly their own and partly from the controller.
When they move slowly, the inertial forces $M\ddot q$ are small compared with all the others. So
they are left out, and the other forces have to be in equilibrium at every moment:

$$
f(q, v) + B(q)\, u(q, v, \theta) = 0 .
$$

Here $f$ contains the forces of the robot itself (its springs, its damping, gravity and the
contacts). $u$ are the torques of the motors, which depend on the Params $\theta$ of the controller,
and $B$ says how they act on the robot. `Dynamics.forces` computes the left side.

What is the advantage? The state of the robot is now only $q$. Given $q$, the velocity follows from
this equation, because the damping forces depend on it. The damping sets the pace. With twice as
much damping, the robot follows the same path in twice the time. And the place where it stops
depends neither on the damping nor on the inertia, because there $v = 0$.

If the springs have the potential energy $U$ and the damping matrix is $D$, the equation becomes

$$
D\,\dot q = -\nabla U(q) :
$$

the robot slides down its potential, like a ball in thick honey.

## The path to rest

The path is computed only at a few instants $t_0 < t_1 < \dots < t_N$, called *nodes*. The velocity
at a node is the distance from the previous one divided by the time,

$$
v_k = \frac{q_k - q_{k-1}}{t_k - t_{k-1}} ,
$$

and at each node the forces have to be in equilibrium. This is the implicit Euler method. It is
stable with steps of any length, even if the dampers are stiff, so a few nodes are enough for
several seconds of motion. And the controller is evaluated only once for each node.

The place where the robot stops is important too. For this there is one more node after a very long
step, ten times the horizon by default. After such a long time the robot has practically arrived.

Why not an infinite step? Because the robot may have more than one place where it can rest, for
example on the two sides of an obstacle. A long step that starts from the end of the path goes to
the place where the path is heading. An infinite step would forget where it started, and the result
could be a place that the robot never reaches.

```{code-cell} python
:tags: [remove-input]
from schematics import quasistatic
quasistatic.figure();
```

This figure compares the two. The real robot, with its mass (gray), goes too far and comes back.
Without inertia (blue) it slides down around the hill. The long step (red) then brings it to the
same place.

## Tuning on the path

The path can now be optimized. Each Param in $\theta$ has one value for the whole path, starting
from now. The path and $\theta$ are found at the same time, with exact derivatives:

$$
\begin{aligned} \min_{\theta,\; q_k} \quad & \text{Cost at the last node and at rest} + \text{soft
Bound at every node} + \text{Change} \\ \text{subject to} \quad & \text{the balance at every node},
\quad \text{TankBudget}. \end{aligned}
$$

There are four ingredients:

- **`Cost`** is the task. With `t_from=rest_time` it acts on the node at rest, where the robot
  stops. If there are several places where the robot can rest, which is common with obstacles, use
  `t_from=horizon`: it acts on the last node of the path too. Otherwise the long step may arrive in
  a place that the path never approaches, and the optimization would be satisfied with something
  that doesn't happen.
- **`Bound`** keeps the robot away from an obstacle at all the nodes, including the one at rest.
  Make it `soft`. If the robot is already too close at the beginning, the solution then leads it
  away, instead of failing with an error.
- **`Change`** says how much the Params differ from their current values. Very different Params can
  give almost the same motion, for example a stiff spring with a small stretch and a soft one with a
  large stretch. This term chooses the solution closest to the current one. The result is unique,
  doesn't jump from one solution to another, and needs little energy. With more weight, the Params
  move only part of the way each time. The robot then moves more slowly, and the prediction without
  inertia is more accurate (see [When to trust it](#when-to-trust-it)).
- **`TankBudget`** limits the energy that the change adds to the controller. It may seem
  unnecessary, because a `Tank` checks every change anyway. But the tank only applies the part it
  can pay for. An optimizer that doesn't know this asks for things that are too expensive, such as
  moving a goal very far away from a spring that is already at its maximum force. This costs a lot
  of energy and doesn't add any force.

If $\theta$ doesn't change at all, every constraint is satisfied. So there is always a solution, and
the solver always starts close to one.

## Springs that can keep the clearance

The optimization only chooses the numbers. It is the springs that keep the robot away from an
obstacle, at every step of the controller. If they are too weak, no choice of numbers can help. The
optimization then has only one way to respect the distance, which is to stop the robot. So it is
worth choosing these springs well:

- **Use the distance from the surface.** `SurfaceGaussianSpring(d, A, σ)` acts on the distance $d$
  from the surface of the obstacle (`SphereDistance`, `BoxDistance` and so on). It pushes hardest at
  the surface, with $A \sigma e^{-1/2}$, whatever the size of the obstacle. A `GaussianSpring` on
  the distance from the center pushes hardest at $\sigma$ from the center. If the obstacle is larger
  than that, this point is inside it, and at the surface the spring is weak.
- **Choose the maximum strength.** At the surface, the spring has to win against everything else
  that pulls. With $A_{\max} \sigma e^{-1/2} = 2F$, a point that is pulled with the force $F$ stops
  at about $0.9\,\sigma$ from the surface.
- **Choose a minimum strength too**, for example $A_{\min} \sigma e^{-1/2} = F$. Otherwise the
  optimization switches off the springs that the predicted path doesn't need. But the real robot has
  inertia and may come closer than predicted, and then nothing would push it away.
- **Put a spring on every point that the `Bound` checks.** If a point has no spring, the only way to
  keep it away is not to move.
- **Put these points close together**, closer than the width of the smallest obstacle. The part of
  the robot between two points isn't checked. On the soft arm, with points 18 cm apart, the body
  went 4 cm into an obstacle of 5 cm. On the other hand, every point adds a spring and a `Bound` for
  each obstacle, and the optimization becomes slower.
- **Tune the strengths together with the other Params.** The springs push perpendicularly to the
  surface, so the robot can slide around the obstacle. The strength decides how close it passes.
- **Limit the force of the spring at the tip** with `TanhSpring(..., element_wise=False)`. It then
  pulls with at most $F$ in every direction. If the limit is applied to each axis separately, the
  spring can pull with $\sqrt{3}\,F$ along the diagonal.

## Tuning again and again

`Retuner` puts everything together. At each call, it starts from the measured configuration and from
the Params of its last solution, solves the problem, and changes the Params with `controller.set`.
If the controller is inside a `Tank`, every change has to be paid for (see [Energy and
passivity](../tutorials/energy.md)). So the robot stays passive, whatever the optimization asks for.

The solver also needs a first guess of the path. The `Retuner` rolls it out: from the measured
configuration, node after node, it finds where the forces balance with the Params of the last
solution. So the guess starts where the robot is, even when the robot did not follow the last
prediction, and the balance holds from the first iteration. A guess that doesn't balance the forces,
such as every node at the measured configuration, leaves the solver free to find a balanced path
first, and it may find one in another basin, on the wrong side of an obstacle.

The first call has no last solution. It rolls out the Params that the controller has, or it starts
from `tuner.reset(warm=result)`: the path and the Params of a solution found before the robot moves,
used as they are.

In the meantime the controller keeps running at its own rate, with the real robot and its real
inertia. The optimization only decides where the springs pull and how strong they are. If the
prediction was wrong, the next one starts from the new measurement and corrects it.

It is fast enough for this. For the soft arm, with nine coordinates and 17 nodes, there are a few
hundred unknowns, and it takes tens of milliseconds on one core.

## When to trust it

The inertia is left out, so there are cases in which the prediction is wrong. Before using it on a
robot, go through this list:

- **The robot has to move slowly.** With fast motions or little damping, the real path is different
  from the prediction, although the robot still stops in the same place. Compare the two in a
  simulation, as in [Tuning at the start of a
  motion](../tutorials/quasistatic-start.md#the-path-to-rest). A large change of the Params causes a
  fast motion. To avoid it, give more weight to `Change`, and a minimum strength to the springs that
  push away from the obstacles.
- **Every coordinate needs some damping.** Otherwise its velocity can't be computed. The library
  checks this when the problem is built.
- **There may be several places to rest.** The node at rest is only one long step from the end of
  the path, and the stability of the equilibrium isn't checked. On the slope of a repulsive field it
  could be a saddle point. A cost on the last node of the path makes sure that the task is about
  something the robot really reaches. The optimization is also local. It doesn't see a solution on
  the other side of an obstacle if the robot could get there only by jumping, or if an obstacle sits
  right on the way ([Tuning around an obstacle](../tutorials/quasistatic-obstacles.md#good-to-know)).
- **The robot may snap.** If an equilibrium disappears when the Params change, as with a beam that
  buckles, the robot jumps. A model without inertia can't describe this.
- **Friction** is included only as damping.
- **Contacts** are included if they are in the model of the robot, with their springs, dampers and
  friction. A contact with something that isn't in the model shows up in an estimate of the contact
  force (`estimation.ContactForce`).
