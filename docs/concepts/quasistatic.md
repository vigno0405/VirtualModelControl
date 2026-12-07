---
file_format: mystnb
kernelspec:
  name: python3
---

# Quasi-static tuning: the theory

A virtual model controller is a set of springs and dampers, and tuning it means choosing their
Params: where a spring pulls, how stiff it is, how hard a field pushes. This page explains how to
choose them again and again while the robot moves, fast enough to do it ten times a second:
predict the robot's path to rest without its inertia, and tune on that path.
[Quasi-static tuning](../tutorials/quasistatic.md) runs it on the soft arm.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Tuning a controller that runs

The Params of a controller decide where the robot goes. When the target or an obstacle moves,
the best Params move too, and they have to be found again while the robot runs.

A model predictive controller would plan them over a horizon by simulating the closed loop: the
robot with its inertia, and the controller step by step at its own rate. On a virtual model
controller that is heavy, for four reasons:

- the prediction runs the controller at its control rate: one second at 700 Hz is 700
  evaluations of the law, each with its derivatives;
- stiff virtual dampers make explicit steps unstable, so the steps must stay short;
- a solver that converges in a few iterations wants exact second derivatives, through that whole
  unrolled loop;
- a horizon short enough to solve in time ends before the robot comes to rest, and where it
  comes to rest is what a reaching task asks about.

On a soft arm with nine tendons, one iteration of such a plan over one second took 132 ms on
one core.

## Leave the inertia out

A robot under virtual model control is damped: by its own damping and by the controller's
dampers. When it moves slowly against them, its inertial forces $M\ddot q$ are small next to
the others, and the forces balance at every moment:

$$
f(q, v) + B(q)\, u(q, v, \theta) = 0 .
$$

Here $f$ holds the robot's own forces (its springs, damping, gravity, contacts), $u$ the motor
torques the controller sends with its Params $\theta$, and $B$ maps them to the robot's
coordinates. `Dynamics.forces` gives the left side.

The state is now $q$ alone. Given $q$, the balance fixes the velocity $v$, because the damping
makes the forces depend on it. The damping sets the clock: with twice the damping the robot
takes the same path, twice as slowly. Where it ends does not depend on damping or inertia at
all: the rest pose balances with $v = 0$. For springs with a potential $U$ and a damping matrix
$D$, the balance reads

$$
D\,\dot q = -\nabla U(q) :
$$

the robot slides down its potential, as through thick honey.

## The path to rest

The path is predicted at a few nodes $t_0 < t_1 < \dots < t_N$. The velocity at a node is the
step from the node before,

$$
v_k = \frac{q_k - q_{k-1}}{t_k - t_{k-1}} ,
$$

and the forces balance at every node. This is the implicit Euler method, which is stable for
any step: a few nodes cover seconds of motion, and stiff dampers do not force short steps. Each
node evaluates the controller's law once.

One more node takes one long step, ten times the horizon by default. A step that long lands
where the robot settles. It starts from the last node of the path, so when the robot has
several rest poses, on either side of an obstacle say, it lands in the one the path is heading
to. An infinite step would forget where it started, and the plan could pick a rest pose the
robot never reaches.

```{code-cell} python
:tags: [remove-input]
from schematics import quasistatic
quasistatic.figure();
```

The same robot with its mass (grey) overshoots and swings back; without inertia (blue) it
slides down, around the hill, and the long step (red) takes it to the same rest.

## Tuning on the path

The Params to tune, $\theta$, are unknowns with one value each for the whole path, applied at
its start. The path and $\theta$ are found together, in one solve with exact derivatives:

$$
\begin{aligned}
\min_{\theta,\; q_k} \quad & \text{Cost at the last node and at rest} + \text{soft Bound at every node}
  + \text{Change} \\
\text{subject to} \quad & \text{the balance at every node}, \quad \text{TankBudget}.
\end{aligned}
$$

- a `Cost` from the path's last node on, `t_from=horizon`, says where the robot should be at the
  end of the path and where it should come to rest: the task. Not on the rest node alone: where
  the springs make several rest poses (obstacle springs do), the one long step to rest may land
  in a basin that the path never enters, and the tuning is then content with a rest the robot
  never reaches;
- a `Bound` on every node, the rest node too, keeps a clearance from an obstacle all along the
  predicted path. Make it `soft`: a robot that starts inside the clearance then gets an answer
  that leads it out, instead of a failed solve;
- `Change` is how far the Params move from their values now. Many Params often give the same
  motion: a stiffer spring pulled less far, two springs that share the pull. This term picks the
  one closest to now, so the answer is unique, steady from one solve to the next, and cheap in
  energy. Weighted more, it moves the Params only part of the way at each solve: the robot then
  moves slowly enough for a path without inertia (see [When to trust it](#when-to-trust-it));
- `TankBudget` keeps the energy that the change gives the controller, at the measured
  configuration, within the tank's level. Keep it in the problem, although a `Tank` pays for
  every change anyway: the tank applies only the part of an answer it can pay, and a tuner that
  does not know the tank proposes answers it cannot pay, such as a pull point far beyond where
  its spring saturates, which costs much energy and adds no force.

Keeping $\theta$ as it is now satisfies every constraint, with the robot's own path: every solve
has an answer, and starts next to one.

## Springs that can keep the clearance

The tuning chooses the springs' numbers; the springs do the work, at the control rate. A
clearance that no value of the springs can hold, the tuning can keep only by stopping the robot:
every way forward passes close to the obstacle, and with a soft `Bound`, standing still is the
cheapest answer. So give each obstacle springs that can hold it:

- `SurfaceGaussianSpring(d, A, σ)`, on the signed distance $d$ to the obstacle's surface
  (`SphereDistance`, `BoxDistance`, ...), pushes hardest, $A \sigma e^{-1/2}$, at the surface,
  whatever the obstacle's size. A `GaussianSpring` on the offset from the obstacle's center
  pushes hardest $\sigma$ from the center: inside an obstacle larger than $\sigma$, and little at
  its surface.
- Its largest strength makes the push at the surface beat the largest pull of the other springs.
  With $A_{\max} \sigma e^{-1/2} = 2F$, a point pulled with $F$ stops about $0.9\,\sigma$ from
  the surface.
- Give the strength a floor too, $A_{\min} \sigma e^{-1/2} = F$: the push at the surface then
  always matches the largest pull. The path has no inertia, so a robot that moves faster than
  predicted passes closer than predicted; a tuning without a floor turns off the springs that the
  path does not need, and the robot meets the obstacle with nothing pushing it away.
- Put one on every point the `Bound` checks: a point without a spring can be kept clear only by
  not moving.
- Space the points closer than the smallest obstacle is wide. The springs and the `Bound` act only at
  their points, so the body between two of them can enter an obstacle while both stay outside: on
  the soft arm, with points 18 cm apart, the backbone entered a 5 cm obstacle by 4 cm. Each point
  adds a spring and a `Bound` per obstacle, and the solve grows with them.
- Tune the strengths with the rest. The push is along the surface's normal: the robot slides
  around the obstacle without working against it, and the strength sets how close it passes.
- A tip spring that saturates along its stretch, `TanhSpring(..., element_wise=False)`, pulls
  with at most $F$ in every direction; one that saturates per axis pulls up to $\sqrt{3}\,F$
  diagonally.

## Tuning again and again

`Retuner` solves from the measured configuration at every call, starting from its last answer,
and sets the Params through `controller.set`. Inside a `Tank` (see
[Energy and passivity](../tutorials/energy.md)), the tank pays each jump of the controller's
energy, so the loop stays passive whatever the tuning asks.

The controller runs at its own rate and does not change: it makes the motion, with all of its
inertia. The tuning only chooses where its springs pull and how hard they push. What the
prediction leaves out, the next solve sees in the measured configuration and corrects. A path of
the soft arm, nine coordinates at 17 nodes, is a few hundred unknowns, and solves in tens of
milliseconds on one core.

## When to trust it

- **Slow enough.** The path is the motion when damping sets the speed. Fast motions and light
  damping are further off along the way, though not at rest. Compare the path with a
  simulation, as the tutorial does. A large jump of the Params makes a fast motion: weight
  `Change` so that they move only part of the way at each solve, and give the springs that keep
  a clearance a floor.
- **Damping on every coordinate.** A coordinate without damping has no velocity in the balance.
  The build checks it.
- **Several rest poses.** The rest node is one long step from the end of the path, and is not
  checked to be stable: on the slope of a field, a balance can be a saddle. Where the springs
  make several rest poses, that step may land in another basin than the path's; a cost on the
  path's last node keeps the task to what the robot reaches. The solve is local: a rest pose on
  the other side of an obstacle, which the robot reaches only through a jump, it does not see.
- **Snap-through.** When a rest pose vanishes as the Params change (a buckling beam), the robot
  jumps, and no path of balanced forces describes the jump.
- **Friction.** It enters as damping only.
- **Contact.** Contact springs, dampers and friction in the robot's model are forces like any
  other, so the path includes them. An estimate of the contact forces
  (`estimation.ContactForce`) flags an obstacle that the model does not know.
