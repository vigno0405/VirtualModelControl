---
keywords: units, signs, terms, notation, symbols
---

# Conventions and glossary

Every library has its own conventions, and most of the surprises with a robot come from a sign or a
unit. This page lists those of this one. Read this page once, and come back when a number doesn't
look right. At the end there is a glossary.

## Units and signs

- **SI units everywhere**: m, rad, s, N, N·m, kg. Degrees appear only at the interface with the
  hardware, in the robot's hardware profile. The raw units of a driver, such as encoder ticks and
  motor currents, never enter the library.
- **A positive motor angle pulls its tendon.** The encoders of a real robot may count in the other
  direction, so each model contains the sign. It is `helyx.ENCODER_SIGN` for the soft arms (one sign
  for each geometry), `bimanual.ENCODER_SIGN` for the two arms, and `turtle.MOTOR_SIGNS` for the
  turtle (one sign for each motor). The hardware profile applies it automatically. Without the
  profile, multiply both the readings and the commands by this sign.
- **Torques are never divided by an efficiency.** The controller sends them as it computed them. The
  efficiency of a robot says how much of the commanded torque arrives. It is 1 by default, because
  the stiffness and the damping were identified from the commanded torques (see [Transmission
  efficiency](efficiency.md)).

## Coordinates and forces

- The configuration is `q` and the velocity is `v`. They don't always have the same number of
  elements. For a body that moves freely in space, for example, `q` has more than `v`.
- `τ` is a generalized force, and `u` are the commands of the motors.
- Other symbols may change from page to page, and each page says what they mean. Be careful with
  `θ`. In the signals of a robot it is the angle of a motor (`motor_position`). On the pages about
  the finger and the hand it is the angle of a joint, because there the motors are `q`. On the page
  about the soft arm it is the bending angle of a segment.
- A spring acts on `y = x − x_ref`, so it pulls `x` towards `x_ref`. The force of a spring is
  `f = −∂V/∂y`, and that of a damper is `f = −D ẏ`. Every force acts on the robot as `τ = Jᵀ f`.
- Inputs can be lists, tuples or arrays, and outputs are always numpy arrays. Only the models
  exported with `backend="torch"` return torch tensors.

## Continuum robots

- A point along a soft arm is chosen with `s`, which goes from 0 at the base to 1 at the tip. It is
  proportional to the length of the arm at rest.
- The configuration of a segment is `Δ = (Dx, Dy, Dl)`, in meters. When the arm is straight, it
  points along the `z` axis of its base frame. [Soft-arm kinematics](pcc.md) explains the details.

## Parameters

Every number that can vary continuously is a `Param`. This includes stiffnesses, goals, attachment
points, all the dimensions, the masses and the transmissions. The numbers that decide the structure,
like how many segments or joints there are, are arguments of the constructor instead.

Each Param has a *scope*, which says when it may change:

| Scope | It may change |
|---|---|
| `fixed` | Never |
| `design` | When the hardware changes |
| `episode` | Between one run and the next |
| `stage` | At any step of the controller |

When `compile` builds the controller, only the `stage` Params stay free, and the values of the
others are built in. [Parameters](../tutorials/parameters.md) shows how to use them.

## Glossary

```{glossary}
mechanism
  A set of coordinates and the components acting on them. The robot is one mechanism, its
  controller another.

coordinate
  A smooth function of the configuration, the virtual states, the Params and time: a point, a
  joint angle, a distance, a projection.

component
  An element acting on a coordinate: storage (springs, gravity), dissipation (dampers),
  inertance (masses) or source (force sources, gravity compensation).

virtual state
  A degree of freedom of the controller itself, such as the turtle's flywheel; it needs an
  inertance.

inertance
  A mass or an inertia on a coordinate, and the component that gives it. A virtual state needs
  one; a robot has its own.

live Param
  A Param that may change while the controller runs (scope `stage`), for example with
  `controller.set`; the others are folded in when the controller is compiled
  ([parameters](../tutorials/parameters.md)).

law
  A rule that changes a controller's live Params at every step, such as `ForceTracking`.

guard
  The check of a run that sends zero torque when a reading is missing, not a number, or too old.

site
  A named point of a kinematic model, such as `"tip"`; continuum models also accept an arc
  parameter `s`.

plant
  What the controller drives: a simulator such as `ModelPlant`, or the real robot. In a plan,
  `Problem(system, plant=robot)` plans the motion of a larger `robot` than the controller's own
  (see [Planning](../tutorials/optimize-solvers.md#going-further)).

tank
  An energy budget for changing a running controller: a change is applied as far as the tank
  pays for the energy it gives the controller, and what the controller's dampers take refills it.

output stage
  An optional correction of the motor commands for real hardware: friction compensation,
  pretension, a tension floor, an offset, slip pulses or a torque limit.

template
  A function that builds a ready-made robot, such as `helyx.arm`, with every geometric number
  as an argument and a Param.

grasp template
  A controller for one kind of grasp, compiled from a family, a hand map and an object: contact
  springs, posture springs and dampers, gated along a phase ([grasp templates](grasping.md)).

family
  Grasps of the GRASP taxonomy that one recipe holds, such as `precision_pad`. The recipe is a
  YAML file of elements, gains and phases.

hand map
  What the grasp code knows of a hand: its sites, skin, postures, couplings, joint ranges and
  force limit. A new hand needs its robot mechanism and a hand map.

virtual finger
  One of the two sides of a grasp: VF1 (the thumb, or the palm) pushes against VF2 (one to four
  fingers).

phase
  The variable $z$, from 0 to 1, along which a grasp template shapes the hand, closes it and
  holds the object.

gate
  A factor from 0 to 1 on the force of a group of elements (`Gated`), so that a grasp template
  turns them on and off smoothly along its phase.

primitive
  The coarse shape a grasp template knows of the object: a sphere, a cylinder, a box or a
  superquadric, with its size and pose.

ProMP
  A probabilistic movement primitive: a distribution over trajectories learned from a few
  demonstrations ([learn templates](../tutorials/learn-templates.md)).
```
