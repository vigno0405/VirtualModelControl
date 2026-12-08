---
file_format: mystnb
kernelspec:
  name: python3
keywords: optimization, trajectory, direct transcription, nodes, trapezoid, shooting
---

# How collocation works

A plan is a whole motion found at once, together with the Params of the controller that produces it.
This page explains how. It has no code, and [A first motion](optimize-motion.md) then uses the
method on a soft arm.

## All the nodes together

A simulation starts from the beginning and computes one step after the other. *Collocation* does it
in another way. It divides the motion into a few moments $t_0, \dots, t_N$, called *nodes*, and
treats the configuration $q_k$, the velocity $v_k$ and the acceleration $a_k$ at all the nodes as
unknowns. The Params $\theta$ of the controller are unknowns too. Then it looks for the values of
all of them that cost the least and satisfy two conditions.

1. **At every node the robot obeys its dynamics**, with the torques $u$ that the controller gives
   there:

   $$
   M(q_k)\,a_k + h(q_k, v_k) = B(q_k)\,u(q_k, v_k, \theta) ,
   $$

   where $M$ is the mass matrix and $h$ contains all the other forces of the robot.
2. **The nodes fit together.** Between two nodes, $\Delta t$ apart, the velocity has to change as
   the accelerations say, and the configuration as the velocities say:

   $$
   v_{k+1} = v_k + \tfrac{\Delta t}{2}(a_k + a_{k+1}) , \qquad
   q_{k+1} = q_k + \tfrac{\Delta t}{2}(v_k + v_{k+1}) .
   $$

   This is the trapezoid rule, the default. `scheme="hermite-simpson"` uses a more precise one.

## What this gives, and what it costs

All the nodes are solved together, so the errors don't grow along the motion, and a limit such as
"stay away from this obstacle" is simply one more condition at every node. The price is the size of
the problem. A soft arm with 9 coordinates and 21 nodes has 567 unknowns, besides the Params.

The springs of the controller are inside the first condition, through $u$. This is the difference
from the usual planning of a trajectory, which finds the torques and then needs another controller
to follow them. Here the plan is the controller itself, so nothing has to follow anything.

## Three ways to describe a motion

| Block | What it looks for | When to use it |
| --- | --- | --- |
| `Collocation` | All the nodes of the motion, as explained above | The usual choice |
| `Shooting` | Only the start of a few intervals, and simulates each of them as `vmc.sim.rollout` does | The plan has to agree exactly with the simulator, Params that change during the motion, floating bodies |
| `Equilibrium` | Only the configuration where the robot rests | The way there isn't important |

All three work with the same costs, limits and free Params. `Equilibrium` is used in [A first
motion](optimize-motion.md#where-the-arm-rests), and `Shooting` in [Advice and
solvers](optimize-solvers.md#solvers).
