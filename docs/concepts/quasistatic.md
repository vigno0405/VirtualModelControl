---
file_format: mystnb
kernelspec:
  name: python3
---

# Quasi-static tuning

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

The Params to tune are unknowns with one value each for the whole path, applied at its start.
The path and the Params are found together, in one solve with exact derivatives. The terms are
the ones of any plan:

- a `Cost` on the rest node says where the robot should come to rest;
- a `Bound` on every node keeps, say, a clearance from an obstacle all along the way. Online,
  make it `soft`: a robot that starts inside the clearance then gets an answer that leads it
  out, instead of a failed solve;
- `Change` is how far the Params move from their values now. Many Params often give the same
  motion: a stiffer spring pulled less far, two springs that share the pull. This term picks the
  one closest to now, so the answer is unique, steady from one solve to the next, and cheap in
  energy;
- `TankBudget` keeps the energy that the change gives the controller, at the measured
  configuration, within a tank.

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
  simulation, as the tutorial does.
- **Damping on every coordinate.** A coordinate without damping has no velocity in the balance.
  The build checks it.
- **Several rest poses.** The rest node lands near the end of the path. It is not checked to be
  stable: on the slope of a field, a balance can be a saddle.
- **Snap-through.** When a rest pose vanishes as the Params change (a buckling beam), the robot
  jumps, and no path of balanced forces describes the jump.
- **Friction.** It enters as damping only.
- **Contact.** Contact springs, dampers and friction in the robot's model are forces like any
  other, so the path includes them. An estimate of the contact forces
  (`estimation.ContactForce`) flags an obstacle that the model does not know.
