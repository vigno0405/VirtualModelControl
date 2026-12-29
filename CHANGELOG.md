# Changelog

All notable changes to this project are documented here. The format follows [Keep a
Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic
Versioning](https://semver.org/) (0.x: the API may change between minor versions).

## [Unreleased]

### Documentation
- The library has a DOI on Zenodo, in the README and in `CITATION.cff`.

## [3.6.1] - 2026-12-29

The repository moves to the organization of the CREATE Lab on GitHub.

### Changed
- The repository is now at
  [CREATE-Lab-EPFL/VirtualModelControl](https://github.com/CREATE-Lab-EPFL/VirtualModelControl), and
  the documentation at
  [create-lab-epfl.github.io/VirtualModelControl](https://create-lab-epfl.github.io/VirtualModelControl/).
  GitHub redirects the old address of the repository, but not that of the documentation. In an
  existing clone, `git remote set-url origin` sets the new one.

### Fixed
- `control.underactuated.DirectionalForce` works on a robot with a motor on every joint, such as the
  UR5. It gave a `ValueError` at the first step.

### Documentation
- [Virtual Model Control](https://create-lab-epfl.github.io/VirtualModelControl/concepts/vmc.html)
  has references: the original work of Pratt et al., the optimal tuning of Larby and Forni, and
  VMRobotControl.jl, the library in Julia.
- The website has a description, a title that names the method, and a sitemap, so that search engines
  can find it.

## [3.6.0] - 2026-12-27

The safety filter and the learning act on the virtual mechanism. The torques are always those of
its springs, dampers and sources.

### Changed
- `safety.SafetyFilter` no longer corrects the torques. It runs in the place of a `VMCController`
  or a `StateController`, and changes the Params of the virtual mechanism named in `tune`, as little
  as possible and within their `bounds`, so that the barriers hold:
  `SafetyFilter(controller, barriers, tune, *, step, runtime, robot, read)`. Any live Param of the
  virtual mechanism can be named, and none of the robot. The filter of 3.5.0 is now
  `safety.TorqueFilter`, with the same arguments, as a baseline for comparisons.
- `FilterStatus` has `holding`, `missed`, `power` and `solved`. The one of 3.5.0 is
  `TorqueFilterStatus`.
- `learning.fit_controller` trains only the virtual mechanism. A pattern such as `"*.stiffness"`
  also trained the Params of the robot. Now it leaves them out, unless it starts with the name of
  the robot.
- `learning.fit_dynamics` and `fit_controller` train each Param in units of its `scale`. Nothing
  changes for a Param with the default `scale` of 1.

### Added
- `safety.Barrier` bounds any quantity: a coordinate, or a function of the `safety.State`, which
  has the positions, the speeds, the time, the kinetic and the stored energy, the torques, and the
  power that the filter adds. `weight` says which barrier matters more when they can't all hold, and
  `brake` [N] selects the condition based on the kinetic energy for a barrier on a distance.
- `safety.torque_limits`, and the options of `Barrier` in `joint_limits` and `speed_limits`.
- `SurfaceGaussianSpring` takes several distances, with one strength for each, so that one element
  keeps a whole arm away from an obstacle.
- `VMCController.look` takes a reading without a control step, so that `inputs` and `energy` are at
  the state that the next step will see.

### Documentation
- The pages on the safety filter, on control barrier functions, on the Franka and an obstacle, on
  learning a controller and on the real Franka (tried only in simulation) are written again for
  this. They show a repulsor whose strength is chosen by the barriers, and a spring made of a
  network that is trained together with a repulsor.

### From 3.5.0
- `SafetyFilter(robot, barriers, ...)` in `output=[...]` becomes `TorqueFilter(robot, barriers,
  ...)`, or a `SafetyFilter` around the controller, with a virtual element that can keep the
  barrier, for example a repulsor with a strength of zero.
- A subclass of `Barrier` can't have a Param of its own called `brake` or `weight` any more.

## [3.5.0] - 2026-12-26

There is no version 3.4.0.

### Added
- Robots from a URDF. `robots.urdf.load` reads the whole tree of a file, branches included: joints
  (revolute, continuous, prismatic, floating, fixed, `mimic`), masses, inertias, damping, and the
  limits as Params; `lock` holds joints still, `sites` names points. `robots.franka.arm` is the
  Franka FR3, with or without its hand, from Franka's own description (Apache License 2.0, in the
  package). `models.RigidTree` is a chain with branches, and `Mechanism.joint` takes a joint's name.
- `sim.MujocoPlant` (`pip install virtualmodelcontrol[mujoco]`): a robot simulated by MuJoCo in the
  place of a `ModelPlant`, from a URDF, an MJCF file or an `MjModel`, with a scene around it.
- `vmc.safety`, control barrier functions. `SafetyFilter` is an output stage that corrects the
  torques as little as possible, in the metric of the robot's inertia, so that its barriers hold,
  within the torque limits. `Barrier` bounds any coordinate and `SpeedBarrier` its rate;
  `joint_limits`, `speed_limits` and `clearance` (spheres on the links against a surface) make the
  usual ones.
- Port-Hamiltonian networks. `NeuralSpring`, `NeuralPotential`, `NeuralDamper` and `NeuralInertance`
  learn energies, dampings and inertias, so that a robot or a controller with them is passive for
  any weights. `learning.hamiltonian_robot` adds them to a robot, `learning.fit_dynamics` trains
  them on logged runs and `learning.fit_controller` through the simulated closed loop.
  `learning.TorchFunction` makes any CasADi function differentiable in PyTorch. The trainings need
  PyTorch (`[torch]`).
- `sim.rollout` takes CasADi symbols for `q0` and `v0`.
- Documentation: loading a URDF, MuJoCo, the safety filter and its theory, port-Hamiltonian
  networks, learning the dynamics and a controller, the Franka past an obstacle, and the real Franka
  through ROS 2 (tried only with simulated hardware).

### Changed
- `compile_dynamics` differentiates the kinetic energy along the motion instead of building the
  whole matrix. The accelerations are the same up to rounding, with about half of the operations.
- The license of the package is `MIT AND Apache-2.0`, because of the description of the FR3. The
  library itself stays MIT.

## [3.3.0] - 2026-12-17

### Added
- `backend="scaly"` in `Compiled.export`, `Dynamics.export`, `Kinematics.functions` and
  `core.backends.translate`: a model rebuilt in [scaly](https://github.com/PREDICT-EPFL/scaly)
  0.1, operation by operation, which scaly compiles to C, differentiates and can write as C with
  CasADi's calling convention (`casadi.external`). The values and the derivatives are CasADi's;
  an `if_else` whose branch not taken is singular gives `nan` in scaly's reverse mode. Optional:
  `pip install virtualmodelcontrol[scaly]`, Python 3.12 or newer and a C compiler. CasADi stays
  the library's language, and nothing changes without scaly.

## [3.2.0] - 2026-12-15

### Added
- A family's contact spring takes `d_ref` [m], as does `compile(..., contact={"d_ref": 0.01})`: the
  penetration every pressing site starts at, whatever the object's mass. Without it, each site
  starts at f_site/k as before.

## [3.1.0] - 2026-12-13

### Added
- The 3D grasp viewer (`viz.grasp_scene`, the grasp explorer and the taxonomy pages) draws on a
  plain 2D canvas where the browser has no WebGL: the same triangles, sorted back to front and lit
  as in WebGL, with the same controls; slower on large meshes. Before, it only said that WebGL
  was missing.

## [3.0.1] - 2026-12-13

### Fixed
- The contact spring's formula in the docs, the changelog and `grasp.compile`'s contact coordinate
  is written with the depth d inside the surface, f = F tanh(k (d_ref − d) / F), as everywhere
  else; it used the signed distance, d_ref + d, the same number with the other sign of d. No
  change in behavior.

## [3.0.0] - 2026-12-13

A grasp template's contact is a spring whose force comes from a penetration, with its own stiffness:
each pressing site has a live stiffness k and penetration d_ref, the skin is no longer in the
spring, and its power can be limited.

### Added

- `TanhSpring(..., max_power=P)`: the spring's force is scaled by P / (P + max(0, f·ẏ)), so it
  gives at most P [W] and absorbs without limit; it stays passive.
- A family's contact spring takes `max_power` [W], as does `compile(..., contact={"max_power": P})`:
  the live Param `<group>.max_power`.

### Changed

- `grasp.compile`: each contact spring is f = F tanh(k (squeeze d_ref − d) / F) on the site's
  depth d inside the surface (negative outside), along the surface's inward normal, with live Params
  per site, `<group>.stiffness.<site>` [N/m] and `<group>.d_ref.<site>` [m], the penetration of its
  rest inside the surface. d_ref starts at f_site/k, from the allocation; `squeeze` stays a live
  factor on every penetration. With the site on the surface the spring presses with
  F tanh(k squeeze d_ref / F) ≈ k squeeze d_ref (`Template.forces`). The skin is not in the
  spring: a pad stops a skin's width before its site reaches the surface, where its spring presses
  k times the skin more.
- `Template.rests` gives each spring's rest as a depth inside the surface, squeeze d_ref (positive;
  it was negative inside).
- A grasp is never refused for its force: F only caps a spring. A negative squeeze is refused.
- The families' contact springs start at F = 8 N, and the ADAPT hand's `force_limit` is 8 N, a
  guard against a runaway rather than a working limit.

### Removed

- The live Params `lambda` and `split` (λ and its split stay in `Template.allocation`, and only start
  the penetrations) and the group's single `<group>.stiffness` of a contact spring.
- `grasp.rest_offset`, the atanh rest of the old spring.

## [2.7.0] - 2026-12-09

The grasp templates press with their forces also through motors that lose part of their torque, and
the pads of the ADAPT hand face the way their phalanges do.

### Added

- `ProjectedEfficiency(robot, y)`, the efficiency of the robot's motors seen along a scalar
  coordinate y: η_y = aᵀ E a / aᵀ a, with a the motor torques that push y with a unit force and
  E the motors' efficiency at small torques. It is 1 when the robot has no efficiency.
  `projected_efficiency(robot, q, tau)` and `efficiency_matrix` give it as numbers.
- `Scaled(component, gain)`, a spring or a damper multiplied by a scalar coordinate g. The spring
  stores g V and its force is the whole gradient of that energy, so it stays passive.
- `ContactForce(..., frame="site")`: the normal is in the frame of the site, and turns with it.
- `adapt.hand_pad_normals()`, where each pad of the ADAPT hand faces.

### Changed

- `grasp.compile`: when the robot of the hand has an efficiency, each contact spring and damper is
  `Scaled` by 1/η of its site, so the object feels the allocated force. The controller still sends
  the torques it computes, which are never divided by the efficiency. Without an efficiency the
  template is the same as before. In a simulated precision grasp with `adapt.HAND_MOTOR_EFFICIENCY`,
  the pads pressed with 59 to 76 % of the allocated forces, and now with 97 to 101 %.
- `grasp.fit` returns the forces that the object felt, also on a hand with an efficiency.
- `fit_stiffness_damping` fits against the torques that the motors deliver, so a robot given with
  its efficiency gets the physical stiffness and damping. With efficiency 1 nothing changes.
- `adapt.hand_map` computes the normals of the pads from the geometry of the hand, and
  `adapt_hand.yaml` no longer lists them: each one is at right angles to its phalanx and to the
  axis of the joint before it, on the side of the palm. The fingers' normals move by less than
  0.15°, the thumb's by 12°, so a template's thumb may hold the object in another pose. Some of the
  sizes that `grasp.feasibility` finds move by one step of 10 mm: with four fingers,
  `power_palm_abducted` now holds cylinders up to 110 mm instead of 100 mm.
- `Template.grasped` keeps the sites of a pressing digit that do not press off the object (farther
  than the touching tolerance). With the new thumb pad, a `precision_pad` on a box had put the
  middle phalanx of the thumb 2.4 mm from the box, so the pose read as `power_pad`.

## [2.6.0] - 2026-12-09

A quasi-static tuning now starts from a path that already balances the forces, and a `Retuner` can
start from a path found before the robot moves.

### Added

- `Retuner.reset(warm=...)` starts the next solve from a given path and Params: a `Result`, for
  example of an initialization, or a dict with `q`, `v` and `steps`. A tuned Param that it does not
  give starts at the controller's value, and a path with another number of nodes is an error.
- `QuasiStatic(..., guess="rollout")`, the default: a solve without a warm start begins from the
  path rolled out node by node from `q0` with the Params as they are, so the forces balance at the
  first iterate. `guess="rest"` is the old start, with every node at `q0`. On the soft arm a first
  solve became 2 to 4 times faster.
- `Retuner(problem, warm="rollout")`, the default: every solve starts from the path that the last
  answer's Params give from the measured configuration. `warm="last"` starts from the last answer's
  path as it is, as before.

### Fixed

- `Problem.solve` ignored `references` for the Params in a `QuasiStatic`'s `steps`: they always
  started at their value when the problem was built, so several starts from different values gave
  the same solution. A tuned Param declared as a parameter now starts at its value in `references`,
  unless the warm start gives it.

### Changed

- "Tuning around an obstacle" tunes the stiffness of the tip spring and the strength of the pushes
  in two stages: before the arm moves on the model, with the pull point on the target, and while it
  moves with the `Retuner`, together with the pull point, and gives the numbers measured on ten arms
  that differ from the model. The section that tried several pull points around the ball is gone.
- The docstring of `Dynamics` says that equations of motion given as `models.Equations` keep their
  own velocity terms in `forces`. The tutorials and the theory page say where the task's `Cost`
  goes: at rest (`t_from=rest_time`), and also on the end of the path (`t_from=horizon`) when the
  robot can rest in several places.

## [2.5.3] - 2026-12-08

Only the documentation changes. All the numbers are the ones of 2.5.2.

### Changed

- The tab "Plan" is now two, "Quasi-static tuning" and "Planning". Each one starts with when to use
  the method and with its steps, and then has a short page for each topic. The theory of the
  quasi-static tuning moves there from "Concepts", at the same address.
- "Robots with fewer motors than joints" starts with which controller to use. The moving rest has
  its own section, with the idea, the code, and a comparison with a controller that measures every
  joint.
- "Grasp templates" explains the difference between `precision_pad` and `power_pad`, with the same
  ball held in both ways.

### Added

- "Tuning around an obstacle" tries several ways around an obstacle before the robot moves, and
  starts the tuning from the best one.
- "Planning a contact" plans the landing of a fingertip on a table.

### Removed

- The tutorial "Crawl with a flywheel". The example of the turtle is still there, and so is
  `robots.turtle.crawler`.

## [2.5.2] - 2026-12-07

Only words change: the documentation, a few docstrings and one error message. All the numbers are
the ones of 2.5.1.

### Changed

- The README and all the pages of the documentation are written again, to be easier to read. Each
  page starts with the question it answers, explains the idea before the details, and says what the
  figures show. The style is impersonal. The examples are the same.
- Three tutorials have a new title: "A first controller", "A first grasp" and "Build a robot". Their
  addresses are the same.
- When `vmc.grasp.compile` finds no place for an object, the message says to pass `pose=` to set its
  pose.
- The list of the packages that pip installs moved from the README to
  [Installation](https://create-lab-epfl.github.io/VirtualModelControl/installation.html).

### Fixed

- Four equations of "Fewer motors than joints: the theory" were shown inside the text, between
  dollar signs.

## [2.5.1] - 2026-12-07

### Fixed

- The ADAPT hand's fingertips are at the end of their last phalanges. `adapt.HAND_TIP_OFFSETS` had
  (0, 0, 0.0175) m in the last joint frame for every digit, along the hand's z axis and not along
  the bone. The thumb's is now (-0.025, 0, 0), 30.5 mm away; each finger's is 17.5 mm along its own
  bone, 6 (index, middle), 8 (ring) and 10 mm (pinky) away. **This changes numbers** for every
  element, Jacobian and force estimate at a `<digit>/tip` site of `adapt.hand` and `ur5.with_hand`.
  To keep the old points, pass `tip_offsets=dict.fromkeys(adapt.HAND_DIGITS, (0.0, 0.0, 0.0175))`.
- The pads of the ADAPT hand map's fingers face at right angles to their bones. They faced along the
  hand's y axis, 19 to 21 degrees off. A hand map gives a site's direction as `normal`
  (`grasp.Site.normal`); without it, it is the y axis of the site's frame, as before.
- **Grasp templates on ADAPT change** with the two fixes above, in where `grasp.compile` places an
  object and in the sizes it accepts. Three or four fingers need a larger object: a sphere of 60 mm
  in a four-finger `precision_pad` (40 before) and of 120 mm in a four-finger `power_pad` (100
  before). A disk no longer finds a place between the thumb and three fingers. The adducted palm
  family holds cylinders up to 120 mm (110 before).
- `adapt.hand_map(robot)` takes its tips from the robot's own sites. Before, it moved the thumb's by
  a fixed offset, which put it 30.5 mm off on a robot whose `tip_offsets` were already right.

## [2.5.0] - 2026-12-07

A minor release, the last large one before a freeze: grasp templates from the GRASP taxonomy (Feix
et al., IEEE THMS 2016), and what they need. Grasps are data (a family, a hand map, an object, an
environment) compiled into an ordinary `Mechanism` of gated springs and dampers, run by the existing
controller tools. After it, the grasp API is frozen and only 2.5.x fixes follow. Nothing changes for
existing controllers. 2.3.0 was not released on its own: its rounded boxes are here.

### Added

- `vmc.grasp.taxonomy`: the 33 grasp types with their frequency and duration, the 17 cells and four
  families, `power_palm_abducted`, `power_palm_adducted`, `power_pad` and `precision_pad`, which
  cover 74.5 % of the grasps of the study. `type_of(family, vf2, primitive)` names the type a
  template stands for; `classify(contacts, palm, thumb)` gives the family and VF2 of a grasp from
  what touches the object, or None and the reason (a side grasp, for one).
- `vmc.grasp.compile(family, hand, obj, environment)`: a `Template`, the mechanism, the gates of its
  element groups over the phase z, and the object's pose. Per pressing site, a gated `TanhSpring` on
  the distance to the object less the skin, whose rest inside the object gives the allocated force
  at contact; a damper on the same distance; posture springs on the idle digits and to shape the
  hand; gravity compensation; one-sided springs on the environment's planes. Every number is a live
  Param. Families, hand maps and objects are YAML files or dictionaries; four families ship with the
  package.
- `compile` places the object in the hand, unless `pose=` does: on the palm, or between the thumb
  and the fingers, its thinnest side along the push. A disk (a cylinder no longer than its diameter)
  faces the palm where the taxonomy draws it so, on the palm (10, 30) or around its rim between the
  thumb and four fingertips (12). For a disk, a box or a can between the pads it checks that every
  pressing site touches the object itself, off the palm, and refuses an object that finds no place.
- `vmc.grasp.allocate`: λ = margin m g / μ (μ = 0.5 by default), one push per virtual finger, shared
  by the digits of VF2 equally or by a `split`. A template refuses a force at or above its contact
  springs' saturation F (2 N by default), and F above the hand's force limit.
- `vmc.grasp.PhaseController`: z follows time (a quintic over a duration) or a live Param an
  operator sets; the gates and Params scheduled over z go through an energy `Tank`, and the step's
  signals hold `phase`, `gate/<group>` and `force/<site>`, so a run logs them.
- `vmc.grasp.feasibility(hand)`: the thumb's reach, the sphere diameters each pad family holds per
  VF2, and the cylinder diameters of the palm families, from samples of each digit through the
  hand's couplings. Self-collisions are not checked, so the largest sizes are optimistic.
- `vmc.grasp.fit` (forces and posture corrections from recordings, by a linear program within the
  motors' friction band) and `vmc.grasp.fit_primitive` (a sphere, cylinder or box from points on its
  surface, also when they show only one side of it).
- `vmc.learning.ProMP`: probabilistic movement primitives over the phase, conditioned on via-points
  and on a context such as the object's size.
- `control.output.Slip` (`"slip"` in files): 1.5 breakaway torques added during the first 20 ms of
  every 0.2 s and subtracted during the first 20 ms of its second half, zero on average, ramped in
  over 3 s. The motors of a closed hand do not move, so a friction compensation that follows the
  command biases the grip instead of freeing them.
- `BoxDistance(..., width=)`, a box with rounded edges and corners (without `width` the box is
  sharp, as before); `TorusDistance`; `SuperquadricDistance`, the radial distance, exact for a
  sphere and an ellipsoid and too large near the edges of box-like shapes. All three in files.
- `adapt.hand_map()`: the ADAPT hand for grasp templates, from `robots/adapt_hand.yaml`. Its skin (8
  mm), its breakaway torques (0.045 N·m on all 13 motors) and its force limit (3 N) are assumptions
  until measured.
- `viz.grasp_scene(template, q, t=, gates=)`: a template or a run in 3D, in a notebook or a page,
  turned with the mouse: the hand as capsules of its skin around the bones, the object, the contact
  springs, the posture rings, and a run as an animation. A small WebGL viewer of the package's own,
  with no dependency. `viz.draw_taxonomy` draws the 17 cells.
- Experiment files: a `grasp` section in place of `controller` (the family, the hand map, the
  object, `compile`'s options and the phase's duration), and the plant's `object`, which puts the
  template's object on the simulated hand.
- Docs: a Grasp section (the concepts, a first grasp, phases, slip, learning templates, the families
  on ADAPT), the grasp taxonomy, a picture of the template that stands for each grasp type, and the
  grasp explorer, every family, object, size and mass on ADAPT, both in 3D and computed by the
  library when the documentation is built. The glossary has the grasp terms, and every page links
  the previous and the next one.
- Docs, the search: a bar in the header of every page and on the landing page (`/` or Ctrl+K opens
  it) finds tasks, words, classes and functions. The reference now documents every public class,
  method and function, with its signature, under the name scripts use (`vmc.grasp.compile`). The
  landing page starts from what one wants to do.

### Changed

- The `docs` extra installs `sphinx-design`.
- `TODO.md` is gone, since all of it is done. The roadmap lists what is left to check on the robots.

## [2.2.0] - 2026-12-03

A minor release: springs for tuning around obstacles.

### Added

- `SurfaceGaussianSpring(d, A, σ)`: a repulsive Gaussian on a signed distance to a surface,
  `SphereDistance`, `BoxDistance` and the others: V = A σ² exp(−(d + σ)²/2σ²). It pushes hardest at
  the surface whatever the obstacle's size, and only along the surface's normal, so a robot slides
  around the obstacle. `GaussianSpring` on the offset from a center is the case of a sphere of
  radius σ; on a larger obstacle it pushes hardest inside it. On a soft arm's tuner among obstacles
  of radius 8 to 20 cm, the Gaussians from the centers pushed 0 to 3 N where the clearance should
  hold, against a 10 N pull, and the tuner kept the clearance only by stopping the arm.
- `TanhSpring(..., element_wise=False)`: saturates along its stretch, f = −F tanh(k‖y‖/F) y/‖y‖, so
  it pulls with at most F in every direction.
- "Quasi-static tuning" writes the problem out, says why `TankBudget` stays in it (an answer the
  tank cannot pay is applied only in part) and how to choose springs that can keep a clearance: a
  floor on their strength, points closer together than the obstacles are wide, and a weight on
  `Change` that moves the Params only part of the way at each solve, since the path has no inertia.
  On the soft arm, without them, the tuner turned off the springs its path did not need and the arm,
  faster than predicted, entered obstacles in 6 of 43 logged requests; with them, in none of
  those 6. It also says to put the task's cost on the path's last node and not only at rest: with obstacle
  springs, the one long step to rest landed in a basin the path never entered, and the tuner held
  the arm 24 cm from a target it predicted to reach.

## [2.1.0] - 2026-12-03

A minor release: quasi-static tuning replaces model predictive control. A running controller's
Params are tuned again and again on a path of balanced forces, without the robot's inertia, from the
measured configuration to rest. **This removes `MPC`** (see "Removed"), by choice without the
deprecation that the support policy promises.

### Removed

- **Breaking.** `optimization.MPC`, and the `rti` swap of the problem's solver it made. On a soft
  arm it predicted the inertia and the controller at its control rate: one SQP iteration took 132
  ms, a converged plan 2.2 s. `Retuner` takes its place.

### Added

- `optimization.QuasiStatic(q0, horizon, nodes, steps=, rest=, scales=)`: the closed loop's path
  without inertia, an implicit Euler step between nodes, stable for any step, and one long step to
  rest that lands in the basin the path is in. The Params in `steps` take one value for the whole
  path. The build checks that every coordinate is damped.
- `optimization.Retuner(problem)`: tunes a running controller from the measured configuration at
  every call (`step`, or `start` and `poll` in a thread), applies a converged answer through
  `controller.set`, so that a `Tank` pays for it, and starts each solve from the last answer that
  converged.
- `optimization.Change(weight, *patterns)`: the squared change of the Params that step, from their
  values now; of the Params that give the same motion, it picks the closest.
- `Dynamics.forces(q, v, u, p, t)`: every force but inertia, which a quasi-static path balances.
- `Bound(..., soft=weight, width=)`: the bound as a cost, `weight` × the square of how far it is
  passed, its corner rounded over `width`, so that a problem stays feasible when it cannot hold (a
  robot that starts inside an obstacle's clearance, say). A tuner that must answer at every call
  needs it.
- `LimitSpring(..., width=)`: the corner at each limit rounded over `width`, so that the force is
  smooth. A plan whose solution sits at a limit converges with it: on a soft arm's tuner, 14 solves
  of 100 stalled at the corner of a sharp one, none with a rounded one.
- The concept page and the tutorial "Quasi-static tuning".

### Changed

- `TankBudget` also takes a `QuasiStatic`.
- `Result.t` holds the nodes' own times when the horizon is fixed.
- A solve whose solver leaves no status (CasADi's `sqpmethod` after some failed QPs) is a failed
  solve, `Solver_Error`, instead of an error.
- The solver presets are documented in "Optimizing a virtual mechanism", and the MPC page points to
  "Quasi-static tuning".

## [2.0.0] - 2026-11-17

A major release: the static friction deprecated in 1.6.0 is removed, and the finger compensates less
friction. **This breaks the public API** (see "Removed" and "Changed"). The library has no model of
the motors' friction: identified damping and stiffness take it in, and `FrictionCompensation`
compensates it on the robot.

### Removed

- **Breaking.** `StaticFriction` (`vmc.StaticFriction`, `models.StaticFriction`, the `friction` kind
  of the registry), `Efficiency(friction=)` (an `Efficiency` is the polynomial alone, as up to
  1.0.0), `fit_efficiency(..., friction=, width=)`, `control.StaticFrictionCompensation`
  (`static_friction_compensation` in configuration files), `adapt.finger_friction()`,
  `adapt.hand_friction()`, `adapt.FRICTION` and `adapt.HAND_FRICTION` (now `adapt.COMPENSATION` and
  `adapt.HAND_COMPENSATION`), and the Coulomb column of `fit_stiffness_damping(..., friction=)`,
  which returns K and D only. All warned in 1.6.0.

### Changed

- **Breaking.** `adapt.COMPENSATION`, and so `adapt.output_stage()`, adds 0.04 N·m at rest in place
  of the 0.20 N·m the lab ran: under the finger's motors' breakaway torque, since more than it makes
  a motor jitter around its goal. `FrictionCompensation(0.20, 0.03)` is the old stage.

## [1.6.0] - 2026-11-17

A minor release: the library has no model of the motors' friction, and compensates it on the robot
only. Identified damping and stiffness take the friction in, since a fit cannot tell friction from
damping without runs over many speeds; a simulation and a plan have no friction, and no
compensation. The old static friction, a function of the command alone, is deprecated and goes in
2.0.0.

### Added

- `control.FrictionCompensation(max_torque, velocity, width=0)`: with a `width` w the sign of the
  command becomes the smooth sign u / √(u² + w²), which adds only part of the torque to small
  commands, so the motors flip less around a goal. Without a width it is the formula it was. It has
  no form for a plan: `Problem(output=)` refuses it.
- `adapt.COMPENSATION` and `adapt.HAND_COMPENSATION`: the compensation the lab runs on the finger
  and the hand, the new names of `adapt.FRICTION` and `adapt.HAND_FRICTION`.
- The tutorial "Friction compensation" replaces "Static friction of the motors": the stage, why
  there is no friction model, and how to choose its numbers (the torque about 0.6 times each motor's
  breakaway torque, measured on the robot; the speed from the speed reading; the width from the
  error accepted).

### Deprecated

- `StaticFriction`, `Efficiency(friction=)`, `fit_efficiency(..., friction=True)`,
  `control.StaticFrictionCompensation`, `adapt.finger_friction()`, `adapt.hand_friction()`,
  `adapt.FRICTION`, `adapt.HAND_FRICTION` and `fit_stiffness_damping(..., friction=True)` warn with
  a `DeprecationWarning`, and 2.0.0 removes them. They work as before. To move over, drop the
  friction model, fit the damping without it, and compensate on the robot with
  `FrictionCompensation`, with a `width` in place of `StaticFrictionCompensation`.

### Changed

- `adapt.HAND_JOINT_LIMITS["thumb_CMC2"]` is -70° to 30° (it was ±0.5 rad, about ±29°), so the
  hand's joint-limit springs let the thumb's CMC2 joint further down.
  `hand_joint_limit_spring(limits=)` still takes another range.
- `adapt.HAND_JOINT_LIMITS["thumb_IP"]` is 0° to 90° (it was 1.2 rad, about 69°), so the hand's
  joint-limit springs let the thumb's IP joint bend further.

## [1.5.0] - 2026-11-01

A minor release: the frozen controller of a robot with fewer motors than coordinates has two rests,
a constant one and a moving one, both passive and both usable in a plan, and the theory behind them
has a page of its own.

### Added

- `ua.controller(compiled, "frozen", rest="moving")` (`control.underactuated.Moving`): the passive
  joints sit at their static balance for the current motor angles, solved with a few Newton steps
  written in CasADi, so there is no pose to choose and the reach is exact wherever the arm can go.
  The springs and dampers are pulled back through P = dπ/dθ, the derivative of the frozen
  configuration, so their torque is the gradient of the virtual potential and the Rayleigh gradient
  of the frozen velocity: passive for any rest, also when the model that places it is wrong. The
  sources (the weight compensation) are rendered at the balance with B⁺, which cancels the load on
  the motors exactly.
- `Problem(rest="moving")`, `vmc.sim.rollout(reads=, rest=)` and `vmc.sim.ode(reads=, rest=)`: naive
  (`reads="state"`), frozen with a constant rest and frozen with a moving rest are planned and
  rolled out with every other option (the passive correction, a separate plant, `Collocation`,
  `MPC`, Params set at the solve), and a plan is the closed loop of the controller that runs. The
  balance makes each step of a plan heavier: about twice the memory and build time on the three-link
  arm, three times on the five-link.
- `StateController` accepts a read with `pullback`, `law` and `torque` (the pull-back of the moving
  rest), and `Compiled.component_kinds`.
- Documentation: a concepts page, "Robots with fewer motors than joints" (the two controllers, why
  the frozen one is passive, the two rests, gravity and any known load), a section on the Rayleigh
  function in "Passivity", and a tutorial that compares naive, frozen and moving and lets a plan
  find the rest (`problem.free("arm.q_rest")`).
- Tests of the theory (`tests/control/test_frozen_theory.py`, `tests/mechanisms/test_rayleigh.py`):
  the frozen torque is the naive law at the frozen configuration, has no curl and does no work on a
  loop of motor angles, is the gradient of the virtual potential, its damping is the Rayleigh
  gradient with power -|ḋ|², the energy of the closed loop never rises, and every shipped damper is
  the gradient of a dissipation function.

### Changed

- `ua.controller(..., at=pose)` and `ua.Frozen(actuation, dynamics, at=pose)` balance the passive
  joints once at the motor angles of a pose (this was `gravity=<motor angles>`). `Frozen` always has
  a constant rest now; `Frozen(actuation, dynamics)` without `at` raises.

### Removed

- `gravity=` of `ua.controller` (a `TypeError` says what replaced it). `gravity=True` followed the
  balance at every reading but pulled the torque back with the constant B⁺, so it was not the
  gradient of anything: a curl of 1.8 % in the tutorial arm, 0.067 J of work on a loop of motor
  angles, and it could not be planned (a numeric solve at every reading). `rest="moving"` is its
  passive version.

## [1.4.0] - 2026-10-30

A minor release: a plan or a rollout can include the passive correction of a robot with fewer motors
than coordinates, and a rollout of such a robot reads the motors as the controller does.

### Added

- The passive correction (`control.underactuated.Passivation`) can be planned:
  `Problem(output=[stage])` and `vmc.sim.rollout(output=[stage])` apply it from the plant's own
  state, so that a plan is the closed loop of the corrected controller (a plan without the stage was
  another controller: a violation of 13 in the tutorial's test). The tank correction cannot, since
  the level of the tank is a state that a plan does not carry, and says so. An output stage opts in
  to the plant with `needs_plant = True` and `symbolic(u, plant)` (`control.output.PlantState`: the
  motor rates and the power the robot's dampers take); a stage with `symbolic(u)` works as before.

### Changed

- `vmc.sim.rollout` and `vmc.sim.ode` of a robot with fewer motors than coordinates read the motors,
  as `VMCController` and the plans of 1.3.0 do. They used to read the whole state, so that a rollout
  of the frozen controller was the naive one (a gap of 0.01 rad or more against `run`).

## [1.3.0] - 2026-10-30

A minor release. A plan of a robot with fewer motors than coordinates now reads the motors, as the
controller that runs does (see Changed), and the result of a review of the whole library: the fixes
below, most of them for cases that gave a wrong or a silent answer, and the tension floor for
tendons that only pull. Nothing else changes for a robot with a motor on every coordinate.

### Added

- `control.TensionFloor`: an output stage for tendons that only pull. It lifts the torques of each
  group of tendons (a segment's three) together until the lowest is at a floor, so no tendon is told
  to push. Equal torques on evenly spaced tendons only squeeze the segment, so the bend that the
  command makes is the same. Its corner is rounded, and `symbolic` is the same map for a plan
  (`Problem(output=)`).
- `Mechanism.motor` and the `MotorAngle` coordinate: entries of the robot's motor angles, as its
  actuation gives them. A `LimitSpring` on it is a limit on how far a motor may turn.
- `helyx.tension_stage`, `helyx.unwind_limit` and their numbers `TENSION_FLOOR`, `UNWIND_LIMIT` and
  `UNWIND_STIFFNESS`: the tension floor, and a limit on how far a motor may unwind (pulling is
  free). Both are optional, and `helyx.output_stage` is unchanged.
- `control.underactuated.Frozen(at=)` and `controller(gravity=<motor angles>)`: the rest of the
  passive joints balanced once at a pose. The frozen torque stays the gradient of a potential, which
  `gravity=True` (the balance found again at every reading, as before) does not: its torque has a
  curl of a few percent in the test. `Frozen.rest` can be set as the `q_rest` of the actuation.
- A `Param` can be shared by several sections or joints (`PCC([0.2, 0.2], radius)`, one axis for two
  joints): it keeps one value, `ParamSet.by_name()` lists every name it has, and `select` finds it
  by any of them (under its own name).
- `MovingHorizon.encoder` of a robot with fewer motors than coordinates measures the motors, as the
  Kalman filter's does (it pinned the passive joint at its rest angle: an error of 0.37 rad in the
  test, 0.001 now). `MovingHorizon.P` is defined from `reset` on.
- A term of a plan can use a site of a `plant` that is another robot.

### Changed

- A plan of a robot with fewer motors than coordinates now reads the motors, as `VMCController` does
  (the frozen controller of `control.underactuated`). It used to read the whole state, so that
  `Problem(system)` and the simulation of `VMCController(compile(system))` were different
  controllers (a gap of 0.36 rad in the test). `Problem(reads="state")` plans the whole-state
  controller (`StateController`, `"naive"`), and `reads="motors"` asks for the default outright. For
  a robot with a motor on every coordinate nothing changes.
- `MPC` applies a plan only if its solve converged (a real-time iteration is applied as it is): a
  failed solve used to jump the controller's Params. `MPC.applied` says whether the last plan was,
  and the next solve after a failed one starts from the measured state. `rti=True` is undone by a
  later `MPC` of the same problem without it, `reset` drops a plan that is being made, and `start`
  waits until the last plan was polled.
- `Result.params` and `Result.steps` are held inside the Params' bounds (the solver relaxes a bound
  by about 1e-8).
- `fit_params` and `fit_stiffness_damping` refuse an even `smoothing` (it shifted the derivative by
  half a sample: a damping of 1.5 came out as 1.88), and a run whose `train` mask is off everywhere.
  `fit_stiffness_damping` returns NaN, with a warning that names it, for a stiffness or damping that
  the runs do not determine (it returned 0). `fit_params` takes one name as a string, and a run with
  nothing to train is skipped when another has samples (an error when none has).
- `VMCController.set` refuses a value whose size is not the Param's (a scalar was broadcast into a
  matrix), and `live_params()` returns copies. `balance()` and `elements()` use the Params as `set`
  left them.
- `register` replaces a class defined again (a script or a notebook cell run twice) and still
  refuses another object under a taken name. A plugin that fails to import no longer keeps the
  others from loading: its error is raised by `get` of a name that is missing (and said in the
  `KeyError`), and is a warning in `names`.
- `robot.joint` counts from the end (`slice(0, -1)`) and takes numpy integers; an index out of range
  is a `ValueError` that says how many coordinates there are.
- `TensionFloor` needs a positive `width` (zero gave NaN).
- In `ask` and `tell`, a cost that is not finite (an episode that failed) counts as the worst cost
  so far (`inf` until one is known) and is never the best; `Bayes` used to fail for good after one.
- `planar.arm(rest=)` takes one angle per passive joint as well as one per joint.
- The messages that named `Collocation` and `Equilibrium` name `Shooting` too.

### Fixed

- `Tank`, `SwapController` and `ScheduledController` can be copied and pickled.
- `Gated` forwards what the wrapped component reads.
- The docstring of `rollout` says that its `z` rows are the state the law used, one step behind
  `run`'s.

## [1.2.2] - 2026-10-11

A patch: a fit says when its data do not determine a Param, and gives the same values on every
machine; two error messages say what to do instead. Nothing else changes.

### Fixed

- `fit_params`: a Param that the data do not determine (a run that never excites it, or an entry of
  a matrix that only appears in a sum with another, such as the two off-diagonal entries of a
  spring's stiffness) has `std` `inf`. It was `0.0`, which read as certainty. Along such a direction
  the fit used to end wherever the rounding of the machine left it (the difference of those two
  entries came out as 4.06, 3.67 or -2.31 on different CPUs); it now stays at the start, inside the
  bounds and only if the fit stays as good. The values and the standard errors of the Params that
  the data do determine are the same as before.

### Changed

- An unknown geometry in `helyx.arm`, `helyx.model` or `helyx.hardware` raises a `KeyError` that
  names it and lists the known geometries (it was the bare name).
- The `ValueError` that a law or an estimator raises for a `StateController` now says what to use
  instead: `underactuated.controller(compiled, "frozen")` without `gravity=True` (that one reads the
  motors), or `DirectionalForce` for a force. It used to say "the plain frozen controller", which a
  `gravity=True` controller is not.

## [1.2.1] - 2026-10-10

A patch: a Ctrl-C can no longer lose the log of a real-time run. Nothing else changes.

### Fixed

- A Ctrl-C (or `_thread.interrupt_main()`) that arrived in the middle of a real-time step could land
  inside a call into CasADi or numpy, come out as a `SystemError` and lose the log. On the main
  thread, with Python's own handler on SIGINT, `sim.run` now only raises a flag, reads it between
  two steps and returns the log; a second Ctrl-C raises at once, for a run that is stuck. Any other
  handler, and any other thread, are left alone.

## [1.2.0] - 2026-10-09

A robot that runs for hours: the log of a real-time run can keep only its last seconds. Nothing that
worked before changes.

### Added

- `sim.run(..., window=)`: on real time, a run that goes on for hours keeps only the last `window`
  seconds of its log (up to a quarter more, until the next trim) instead of every step in memory;
  `info["steps"]` still counts them all, and a Ctrl-C keeps only whole steps.
- `RunLog.crop(t_min, t_max)`: the steps of a time window as a new log, with the same `info` and
  `meta`; an end left out is open.

## [1.1.0] - 2026-10-09

Static friction of the motors: a model of it, a compensation for it, its identification and a
tutorial, all off unless asked for. Nothing that worked before changes.

### Added

- Static friction of the motors, off by default. `StaticFriction(breakaway, kinetic, width)` [N·m]
  is the torque that friction takes from a motor as a smooth function of the torque applied to it:
  all of it below the breakaway torque F (the motor is stuck), the kinetic torque Fc with the sign
  of the command past it (Fc = 0: static friction gone once it moves; Fc = F: it stays), smooth
  (C^∞) over `width`, so solvers differentiate it. It depends on the torque only, not on the speed.
  `Efficiency(c1, ..., friction=StaticFriction(...))` takes it before the polynomial, so every
  transmission carries it (`Direct`, `Underactuated`, `TendonTransmission`, stacked ones, and
  configuration files), and the simulator, `compile_dynamics`, `Collocation`, `Shooting`, `MPC`, the
  Kalman filter and the force law all have it. Its Params are `friction.breakaway`,
  `friction.kinetic` and `friction.width`; with F = Fc = 0, the default, nothing changes. Not
  passive by construction: when a command brakes the motion it can create up to F |θ̇| of power,
  which the tutorial states and measures.
- `control.StaticFrictionCompensation(kinetic, width, fraction)` (and `.of(friction, fraction)`), an
  output stage that adds the kinetic friction torque in the direction of the command, smooth in the
  command. Against a `StaticFriction(F, Fc)` it delivers the command once the motor moves and
  narrows the dead band from F to F − Fc. It has to be turned on explicitly: no template or
  controller has it by default. It has a `symbolic` form, so `Problem(system, output=[...])` and
  `sim.rollout(..., output=[...])` apply it in a plan as `VMCController(output=)` does in a run
  (`Problem` now raises for an output stage that has no `symbolic` form).
- Identification of the friction: its Params are the robot's, so `identification.fit_params` fits
  them, with the stiffness and damping, to a run in which the command rises slowly from rest;
  `fit_efficiency(commanded, delivered, friction=True, width=)` fits the efficiency and the friction
  to static torques (per motor or `shared`), by a grid and a refinement over the breakaway and the
  kinetic torque.
- `robots.adapt.finger_friction()` and `hand_friction()`: the lab's friction values of the finger
  (0.20 N·m) and the hand (0.10 N·m) as a `StaticFriction`, to ask for.
- Docs: the tutorial "Static friction of the motors".

## [1.0.0] - 2026-10-07

The first stable release. It also carries the work meant for 0.6.0 (planning with virtual states,
unmeasured coordinates, custom dynamics, the planner on a larger plant, MPC and underactuation) and
for 0.7.0 (models as numpy and PyTorch code), which were never released on their own, and it adds
the checking: the whole suite on the oldest and the newest supported Python and numpy, on Linux,
macOS and Windows, every page of the documentation run from a clean checkout, and a review of the
public API (what `__all__` lists in each module is the API) and of every page of the docs at desktop
and phone width. The rules for what changes between versions are on the page "Support policy".

### Added

- `optimization.Shooting(q0, horizon, nodes, v0=, steps=, initial=, transition=, scales=, integrator=, substeps=)`:
  multiple shooting, a second transcription next to `Collocation` with the same terms. The unknowns
  are q and v at the nodes; over each interval the closed loop is simulated as `vmc.sim.rollout`
  does (the command held over each of `substeps` control steps, the robot advanced by the linearly
  implicit step or by `"rk4"`), and constraints join the end of an interval to the next node. A plan
  is the closed loop of a simulation at that control step (a test reproduces `rollout` to rounding
  error), and agrees with `Collocation` as the control step shrinks (first order). The start is the
  pair of Params `shooting.q0` and `shooting.v0`, which a problem can declare as parameters. `steps`
  names live Params that take one value in every interval, between their bounds: trajectories of
  stiffness and references, returned in `Result.steps` (`apply(target, interval=k)` sets the values
  of interval k). The model does not carry the force that balances the robot at q0 under `initial`,
  as `Collocation` does.
- `optimization.TankBudget(level, refill=True)`: the planned changes of the Params that step stay
  within the energy of a `vmc.control.Tank`. The plan keeps the tank's level from the exact jump of
  the controller's energy at each change, and from the energy the controller's dampers take back,
  and keeps it at least zero; a test runs the plan through a real `Tank` and finds its level to
  rounding error. The tank's capacity is not planned.
- `optimization.MPC(problem, shift=1, rti=False)`: the plan as a receding-horizon controller. The
  program is built once, with the measured state, the controller's Params now, the tank's level and
  the references as parameters of each solve. `step(controller, q, v, references, latency=)` solves
  from the measured state, starting from the previous plan moved up by `shift` intervals, and
  applies the plan's Params through `controller.set` (so a `Tank` bounds them), returning the energy
  jump as the adaptation laws do. A plan that took `latency` seconds (the measured solve time by
  default) is applied as of that time. With `rti`, one SQP iteration per step. `start` and `poll`
  plan in a thread and apply the plan once it is ready, as of the time since the start (CasADi lets
  other threads run during a solve; the solver is created with the `MPC`, as it is not safe to
  create one in a second thread). `Problem.warm_up()` builds the program and the solver now, and
  `Problem.solve` attaches the iteration callback only when it is given a `progress`.
- Planning with virtual states: `Collocation`, `Shooting` and `Equilibrium` accept controllers with
  virtual states (a flywheel, a mass the robot is tied to). The states are unknowns of the plan at
  every node, with the controller's own dynamics: collocated with the same scheme as the robot
  (`Collocation`), or advanced as `VMCController.step` and `vmc.sim.rollout` advance them
  (`Shooting`, which then reproduces `rollout` to rounding error, the states included). They start
  from the state the controller is compiled with, or from `z0` (positions, then velocities); a
  periodic motion repeats them; `Equilibrium` rests them. `Result.z` holds them, `warm_start` takes
  them, `TankBudget` reads the energy at them, and the controller in place (`initial`) may have
  states too, as a system (it starts with the plan) or as a running controller (its state is where
  it is now). `MPC` plans a running controller from `controller.z` when the `Shooting` has a `z0`,
  which is then a parameter of the program (`shooting.z0`). The docstring of `Shooting` now says
  what the code does: the controller is called at every one of an interval's `substeps` control
  steps.
- Sensors of combinations of the coordinates: `Measurement(..., matrix=)` takes an (m, n) matrix and
  reads `matrix @ q` and `matrix @ v` (instead of `observed`, a selection of coordinates).
  `KalmanFilter.encoder` of a robot with fewer motors than coordinates (`Underactuated`) no longer
  reads the motors as if they gave `q`, with the passive coordinates frozen: it returns the
  measurement of the motors themselves, with the Jacobian of the motor angles at the estimate as the
  matrix, so the passive coordinates are left to the model (`Rq` and `Rv` are then the covariances
  of the motors' readings). A robot with a motor on every coordinate keeps its encoder as it was.
  The underactuated tutorial runs the naive controller on such an estimate, and shows what it takes:
  a process noise that admits the model's error (with the default one the gate throws out every
  reading after the first swing and the filter breaks) and a controller that does not outrun the
  filter.
- Equations of motion from a function: `models.Equations(residual, energy=None)`, given to
  `FunctionModel(..., equations=)`, for a black-box, learned or external model whose dynamics are
  not built from parts. The residual `r(q, v, a, tau, f, p) = M(q) a + h(q, v) - tau - f` is written
  with CasADi operations and affine in `a`; `tau` is the generalized force of the motors and `f`
  that of the robot's own components, which still add springs, dampers and contact (the masses and
  the weight are in the equations, so there is no `Inertance` or `Gravity`). Everything that runs on
  a robot runs on it: the simulator, `rollout`, the planners, the Kalman filter, the momentum
  observer. With an `energy(q, v, p)` returning (T, V) it has the robot's energy and power; without
  one `Dynamics.energy` and `power` are `None` and what needs them (`ModelPlant.energy`, the
  `Passivation` stage) raises a `ValueError` that says so (`dynamics.needs_energy`).
  `testing.check_model` checks such a robot's mass matrix (symmetric, positive) and, with an energy,
  that a simulation never gains any. A test builds the same two-link arm from parts and from
  textbook equations and finds the same dynamics, energy, simulation, Kalman prediction and plan.
- Plan a controller on some coordinates of a larger robot: `Problem(system, plant=robot)` takes the
  dynamics from `plant` (every term and `q0` in its coordinates) while the controller stays written
  for its own robot, and reads the plant's motors as `VMCController` does in a simulation, through
  its transmission. The law, the energy of a `TankBudget` and the dampers' power of a shooting all
  go through it. A shooting of the turtle's flywheel controller on `turtle.crawler()` equals the
  simulation step for step, the flywheel's states included (a test), and the tutorial "Crawl with a
  flywheel" plans a stride with it. `Shooting(running=)` says whether a controller started from `z0`
  is already running (`z0` alone still means so) or starts with the plan, as one reset there does.
  `Space.on_manifold(q)` gives the equations that a configuration obeys (the unit norm of a
  quaternion; none for a flat space), and `Shooting` and `Equilibrium` constrain their nodes with
  them: before, a plan of a floating body could drift off unit quaternions and plan another body's
  motion.
- The models as numpy and PyTorch code: `core.backends.source`, `translate` and `export` write a
  CasADi function as straight-line Python, one statement per operation of its expression graph, for
  numpy (the text imports numpy only, so it runs without CasADi) or PyTorch (differentiable, on any
  dtype and device). Arguments and results have CasADi's shapes, with any leading batch dimensions.
  `Kinematics.functions(at, backend="numpy")`, `Dynamics.export` and `Compiled.export` give a
  model's functions that way, each with its `source`. numpy gives CasADi's numbers to rounding error
  and PyTorch to 1e-12 on the kinematics with their Jacobians and Hessians, including the
  derivatives by autograd; a model with a poorly conditioned mass matrix (the soft arm's dynamics)
  differs by a few parts in 1e11, as PyTorch's `sin` and `cos` differ in the last place. The extra
  `virtualmodelcontrol[torch]` and the tutorial "Use a model outside CasADi".
- `ForceTracking`, `StiffnessTracking`, `PositionRegulation`, `HoldingGoals`, `ContactForce` and
  `TaskStiffness` refuse a `StateController` (also inside a `Tank`) with a `ValueError` that says
  so, instead of failing on the shapes of its inputs: they read a controller in the layout of the
  motors. A robot with fewer motors than coordinates uses the plain frozen controller (it reads the
  motors), or `control.underactuated.DirectionalForce` for a force.
- Solver presets: `Problem(system, solver=...)` takes `"ipopt"` (the default), `"ipopt-exact"`
  (exact Hessians: 40 iterations instead of 165 on the tutorial's shooting), `"sqp"` (CasADi's
  `sqpmethod` with `qrqp`, the Hessian's negative eigenvalues clipped; other QP solvers by the
  `qpsol` option), `"rti"` and `"fatrop"` (as a general problem, without stages).
  `optimization.PRESETS` lists them and `optimization.solver.available(name)` tells whether the
  CasADi build has the plugin. `Result.status` words FATROP's endings as IPOPT's.
- Docs: tutorial "Model predictive control".
- Docs: the page "Support policy": which versions of Python and numpy are supported, what semantic
  versioning means here (a deprecation lasts at least one minor version), what the public API is,
  the schema of the run logs, where to report an issue, and the safety checks before the first run
  on a robot (also in "Real time and the robot").

### Changed

- `__all__` in `math`, `testing`, `compiler`, `dynamics` and `system`: what they list is the public
  API, as in every other module; `from virtualmodelcontrol.x import *` gives only that.
- The configuration and hardware profile files are read and written as UTF-8 on every platform, so
  that a file written on Linux reads on Windows.
- The docs use American spelling, the figure legends are 18 pt (readable on a phone), and wide
  tables wrap their code on a narrow screen.

## [0.5.0] - 2026-10-06

This release also carries the work meant for 0.4.0 (optimization of virtual mechanisms, the energy
tank, tuning and the calibrations), which was never released on its own.

### Added

- Underactuated Virtual Model Control, for robots with fewer motors than coordinates.
  `models.Underactuated(B)` is the actuation with an input matrix B (`Underactuated.joints` for
  motors on some joints): motor angles Bᵀq, torques B u, the allocation B⁺ τ, the projector E and
  the `defect` E τ it cannot realize. Its motors give the frozen configuration (the motors' part of
  q, the rest at `q_rest`), so a `VMCController` on it is the frozen controller.
  `control.StateController` reads (q, v) from the measurement (`meas["q"]`, `meas["v"]`, or its
  `read`) instead of the motors, which is the naive controller and also how a controller acts
  through an estimate of unmeasured coordinates. `control.underactuated` has
  `controller(compiled, base="naive"|"frozen", correction=None|"passive"|"tank", gravity=)`, the
  `Passivation` output stage (the passive and the tank correction: the motors never inject more
  power than the robot's own dampers take, or more than the tank holds), `Frozen` (the frozen
  configuration, also balancing the robot's gravity), `DirectionalForce` (a force along a direction
  by one scalar of the stiffness, closed form, positive definite), `projector`, `defect` and
  `feasible` (the wrenches the motors realize in full). An output stage with a `reset` is reset with
  its controller. They agree with the lab's own code on its three robots (every flag, the frozen
  point, the force law, and the closed loops).
- `robots.planar`: `arm("three-link")` with one passive joint, `arm("five-link")` with three, and
  `continuum()`, a three-section continuum arm driven by two tendons; `add_dynamics` and
  `add_continuum_dynamics` give them gravity and their springs and dampers.
- Docs: tutorial "Robots with fewer motors than joints".
- `vmc.optimization`: plan the motion of a controller on a robot and optimize its Params.
  `Problem(system)` is built once and solved many times. `free` chooses the Params to optimize and
  `parameter` the ones set at every solve (references, say), by name or glob; bounds and scale come
  from the Param. `Collocation(q0, horizon, nodes, initial=, transition=, scales=)` is trapezoidal
  collocation of the closed loop on the robot's full dynamics, without inverting the mass matrix.
  With an `initial` controller, its torques fade out as the new ones fade in with the blend of
  `SwapController`, so the plan is what the swap executes, and the model starts at rest where the
  robot is whatever it gets wrong there. `Effort`, `Cost` (a library coordinate brought to zero from
  a time on) and `Bound` (a coordinate kept within limits) are the terms, `Term` the base for new
  ones. `Result` holds the motion, the Params found, the cost by term and the solver's status, and
  `apply` puts the values into a running controller (returning the exact energy jump) or into a
  system. `search_references` searches a reference on a grid, one at a time, keeping the best
  converged plan. `Problem.build` returns the `NLP` for any other solver.
  `Collocation(scheme="hermite-simpson")` integrates to fourth order instead of second: it adds the
  acceleration at the middle of every interval to the unknowns, and needs far fewer nodes for the
  same agreement with a simulation. The program agrees with the lab's own optimization code to
  rounding error, and its solved plans to solver tolerance. Controllers with virtual states and
  non-flat configuration spaces are not supported yet.
- `optimization.Equilibrium(q0)`: the closed loop at rest, as a static problem. It takes the place
  of `Collocation`: the unknown is a configuration where the controller's torques balance the
  robot's own forces, found with the free Params, and the terms see it as their one node. `Cost` and
  `Effort` count it once, and a `Bound` holds there. The tutorial finds where the soft arm rests, in
  milliseconds.
- `Collocation(periodic=True)` plans an orbit that repeats: the last node equals the first (q and
  v), the first node is free (`q0` and `v0` are only the solver's starting guess), and `Bound`
  reaches it. `Collocation(free_time=(lower, upper))` makes the horizon an unknown within these
  bounds, starting at `horizon`: the node spacing, the controller's time and the coordinates of
  `vmc.Time()` are expressions of it, and `Effort` and `Cost` integrate with the horizon found. The
  windows of the terms still read the nodes' times at the starting horizon. `Result.horizon` is the
  horizon found (the given one for a fixed horizon, 0 for an `Equilibrium`) and `Result.t` uses it;
  `warm_start` takes a `horizon`. `Trajectory.dt` is a number or an expression of the free horizon,
  and `Trajectory.times` and `Trajectory.horizon` are the same, for new terms.
  `optimization.Period(param)` holds the horizon equal to a Param, so that a controller whose
  reference is a function of `vmc.Time()` and that Param (a period, free or a parameter) repeats
  with the orbit. Neither option goes with an `initial` controller. Both schemes work.
- Docs: tutorial "Optimizing a virtual mechanism".
- Docs: the optimization tutorial finds the period of a mass on a spring, and the least-effort
  period of a pulled one with a controller that keeps time, against their closed forms.
- Docs: the optimization tutorial plans the soft arm around a sphere (`Bound` on `SphereDistance`),
  checks the clearance in simulation, and shows that two sets of scales give the same plan.
- `vmc.sim.rollout(system, q0, T, dt)`: the closed loop simulated in one compiled call (`mapaccum`),
  differentiable with respect to the controller's live Params, with the robot integrated by
  `"implicit"` (the default, as `ModelPlant`), `"rk4"` or `"cvodes"`; it reproduces `vmc.sim.run` to
  rounding error. `vmc.sim.ode(system)` is the closed loop in continuous time, f(t, x) for SciPy's
  `solve_ivp`.
- `vmc.control.Tank(controller, level, capacity)`: an energy budget for changing a running
  controller. `tank.set(values)` applies a change of live Params as far as the tank can pay for the
  exact jump it gives the controller's energy (the largest fraction of the step that fits); a step
  that releases energy is applied whole, even with an empty tank, and refills it.
  `result.apply(tank)` passes an optimizer's result through it. `VMCController.jump(values)` gives
  the jump `set` would give, without applying it. Run in place of the controller
  (`vmc.sim.run(plant, tank, ...)`), the tank also refills itself with what the controller's own
  dampers take at every step.
- `identification.fit_stiffness_damping` takes a run log (`RunLog`) as it is, or a mapping whose
  motor torques are `motor_torque` or `u`.
- `identification.Steps(baseline, pulls, held_out, hold, rest)`: the step experiment as a controller
  that runs on any plant. Every motor gets the baseline torque, and each pull adds a torque to some
  motors for `hold` seconds, with `rest` seconds at the baseline between them. Its log marks the
  training steps (`train`), which the fit uses as they are; the held-out ones are for validation.
- `fit_stiffness_damping(..., friction=True)` adds a static friction torque per motor, F sign(θ̇),
  to the fit and returns it after K and D (`K, D, F`). Friction that is not in the fit passes for
  damping. A motor that stands still has none in the model, so a run that stops at the end of every
  step hardly shows it: use one that keeps the motors moving.
- `identification.validate(model, run)`: simulates a robot with its stiffness and damping under the
  logged torques of the held-out steps of a run, from the state the run is in at the first of them,
  and returns the root-mean-square error and the variance accounted for of each coordinate.
  `vmc.sim.rollout` takes `u`, motor torques with a row per step, to simulate open loop.
- Docs: the hanging arm's page identifies its stiffness and damping with `Steps`, checks them on
  held-out steps and shows the friction option.
- `identification.fit_transmission(motor, joint)`: the joint angle per motor angle of a cable drive,
  from a sweep of the joint, by least squares through the origin. It reproduces the finger's and the
  hand's transmission constants from their recorded sweeps. The finger's page shows it.
- `vmc.adaptation`: laws that change a running controller's live Params, a step at a time. Every
  `step` returns the jump of the controller's energy [J] that was applied, and a `Tank` passed in
  place of the controller applies only the part it pays for. A new value stays within the Param's
  bounds (a stiffness stops at zero), and a square matrix stays symmetric and positive semidefinite
  (`control.project_psd`).
  - `ForceTracking(controller, site, params, normal=None, max_force_step=0.01, max_step=None, rate=None)`
    descends the error of a contact force: `params` are glob patterns of live Params (a spring's
    goal or its stiffness), `normal` keeps the force along it. The gradient is exact, by automatic
    differentiation of the delivered torque, and agrees with the lab's hand-derived one to 1e-8 for
    the goal and the stiffness, at the tip and mid-arm, along a normal and in 3D, also where the
    point's Jacobian has rank below 3 (the two-motor finger). A step is the largest that changes the
    force by `max_force_step` [N] (the lab finds it by a finite-difference probe and agrees to
    1e-5), or `rate`, a fixed learning rate as in the finger's experiments, where it agrees with the
    lab's joint-space stiffness and reference descent at the lab's rates. `direction` gives the
    descent direction without applying it.
  - `ForceRatio(controller, params, max_change=0.05)` and
    `Stiffening(controller, params, low, high, alpha)`: the laws of the lab's hand and finger that
    need no model. The first scales stiffnesses by 1 plus or minus `max_change` times the relative
    error of the force (the hand's multiplicative law); the second sets k(F) = low + (high -
    low)(1 - exp(-alpha F)) from the measured force (the finger's law). Both equal the lab's. K(d) is the
    `SigmoidSpring` and the `PolynomialSpring`.
  - `StiffnessTracking(controller, site, params, normal=None, robot=None, fraction=1.0)`: direct
    stiffness tracking. The stiffness at the site is affine in the springs' stiffness, so `target`
    solves a linear system for the Params that give a wanted matrix, the solution of smallest norm
    as in the lab's inversion, and `step` goes `fraction` of the way. Where no spring pulls it
    agrees with the lab's inversion to 1e-6; where they do, it counts the geometric terms that the
    lab's leaves out.
  - `PositionRegulation(controller, sites, gain=0.05)`: integral pose regulation. A step adds `gain`
    times the error of a point of the robot to the goal of the spring that pulls it.
  - `HoldingGoals(controller, sites, robot=None)`: the open-loop counterpart, the lab's position
    feedforward. It puts the goals at wanted positions (default: where the points are) plus the
    smallest offset that lets the springs carry the robot's own stiffness and weight at the pose
    now, one Newton step on the static balance. It agrees with the lab's to 1e-9; with as many
    springs as motors the arm then stays where it is.
- `vmc.estimation`: quantities of a running robot that no sensor measures. Both take the controller,
  a site (a name, an arc parameter or `(part, s)`) and a `normal`, and a `robot`: the model that
  holds the arm at rest, without the surroundings the plant may have. They use the controller's law
  before the output stages, the system's transmission and efficiency, and leave velocities out.
  - `ContactForce(controller, site, normal=None, robot=None)`: the force a robot exerts at a site at
    rest. What the delivered motor torques and the robot's own stiffness and weight do not balance
    goes through the site's Jacobian by the pseudo-inverse. It agrees with the lab's contact force
    from the virtual springs and the structural stiffness (the efficiency on the springs' term only)
    to 1e-9, with its torque-based variant, and with the finger's. A fingertip at rest on a
    simulated table reads the table's force to 2 %.
  - `TaskStiffness(controller, site, normal=None, robot=None)`: the stiffness [N/m] at the site, a 3
    by 3 matrix. It is the stiffness of the static balance, by automatic differentiation, with the
    geometric terms (the Hessians of the site and of the springs) counted, and agrees with the lab's
    exact apparent stiffness to 1e-8. The lab's first-order version leaves the geometric terms out
    and is not provided.
  - `KalmanFilter(system, dt, Q=None, P0=None, gate=40.0, robot=None)` and
    `Measurement(q, v, Rq, Rv, observed, name)`: a Kalman filter of the robot's state (q, v). Its
    process model is the robot's own dynamics, linearized at the estimate at rest and held over the
    step (the lab's frozen mass matrix, in general form), with the command going through the
    system's transmission. It fuses encoders (`kf.encoder`) and any sensor that sees part of the
    state, gates each measurement on its innovation, and reports the sensors it rejected
    (`rejected`, `rejected_total`) and the expected ones that offered nothing (`missing`). Over a
    run with dropouts and an outlier of each sensor it agrees with the lab's filter in its state to
    1e-9, its covariance, its innovation distances and the sensors it rejects.
  - `Inversion(robot, at, damping, tol, max_iter)`: the configuration that puts the robot's points
    `at` where a position sensor saw them (motion-capture markers), by damped Gauss-Newton from the
    last result, for any robot. It agrees with the lab's closed form for the three-section arm to
    1e-8, and finds the soft arm from its neutral configuration up to 0.6 rad of bend in each
    section (give `q0` beyond). `VelocityFilter(dt, alpha=0.3)`: the low-passed difference of
    consecutive samples, the lab's velocity of the markers, with `dt` the sensor's own period.
  - `ImuFilter(arm, mounts, kp, acc_tol, gravity)`: the curvature (Dx, Dy) of each section of a soft
    arm and its rate from an IMU on its base and on each section end, by a complementary filter of
    each section's relative rotation (the gyros turn it, the gravity both accelerometers see
    corrects it, and it is kept on the rotations the arm can make). `calibrate` takes the gyro bias
    and the starting pose from the arm held still. Its `observed` coordinates go to `Measurement`.
    It agrees with the lab's filter to 1e-10 over a run with accelerometers that cannot be trusted.
- `VMCController.inputs()`: the vector the law reads, with the live Params as they are now. A Param
  that acts only through a virtual state does not change the force at once, and the laws leave it.
- Docs: the tutorials "Track a contact force" (the laws, the estimate without a sensor, the tank)
  and "Shape the stiffness of the tip"; the finger's page presses between two force levels; the two
  arms' page holds an object with a chosen force, with estimates alone, with a sensor on the object,
  and through a tank (the object feels the wanted force to 0.2 % from the estimates).
- `vmc.Gated(component, gate)`: an element whose force and energy are multiplied by a live Param
  `gate` between 0 and 1. `optimization.Sparsity(weight, *patterns)` adds the sum of the free Params
  that match (each at least 0) to the cost. With the gates free, the optimizer keeps the elements
  that earn their place: structure optimization, tested on a mass with three springs and on the soft
  arm with five repulsive fields, and shown in the optimization tutorial ("Which fields to keep").
- `vmc.models.FunctionModel(frame, space, params, sites, q_unit)`: a kinematic model from a function
  `frame(q, at, p)` that returns the rotation and the position of a site, as CasADi values or as
  lists and arrays. It works in `Kinematics`, mechanisms and `check_model`; a function cannot be
  written to a file, so it has no `to_dict`.
- `vmc.testing.check_model(model)`: the model contract in one call, for a kinematic model or a
  robot's mechanism: everything finite (also with each Param a tenth of its default and ten times
  it), orthonormal rotations, Jacobians, angular Jacobians and Hessians against finite differences,
  no jump along the arc parameter `s`, `to_dict` and `from_dict` giving the model back, and, for a
  robot with masses and no dampers, an energy drift that falls with the step. It raises an
  `AssertionError` that lists the failed checks and returns the worst error of each. The tutorials
  "Build a robot" and "Extend the library" use it.
- `vmc.BoxDistance`, `CapsuleDistance` and `CylinderDistance`: signed distances from a point to a
  box with its sides along the axes, a capsule and a cylinder, for contacts and obstacles, with the
  same Params as `SphereDistance` (and the kinds `box_distance`, `capsule_distance` and
  `cylinder_distance` in configuration files). The contact tutorial uses the cylinder.
- `vmc.ContactFriction(distance, stiffness, friction)`: Coulomb friction at a contact, smoothed. It
  pushes a point against its sliding speed along the surface, with the size of the friction
  coefficient times the contact spring's force (give it the spring's stiffness `Param`), and falls
  linearly below the small speed `speed`, so a point at rest creeps. It works on every signed
  distance, which now share the base class `SurfaceDistance` with a `unit_normal`; the type is
  `contact_friction` in configuration files. The contact tutorial drags a fingertip along a table.
- `vmc.sim.run(..., record="robot")` logs what a simulated robot feels, component by component:
  `robot/<name>/y`, `ydot`, `force` and `torque` of each spring, damper and contact, from
  `ModelPlant.elements()` (and `Dynamics.elements`). A real robot reports no forces, so recording it
  raises an error.
- `vmc.estimation.Encoders`, `Markers`, `Imus` and `LoadCell`: simulated sensors, the true state in
  and a noisy reading out, as the estimators take it. The encoders read the motors through the
  transmission, with noise and a constant slack per motor; the markers, the positions of points of
  the arm; the IMUs, the angular velocity and gravity in each frame's own axes, with a constant gyro
  bias; the load cell, a force with a bias and noise. Every one has a seed. The estimation tutorial
  uses them in place of the lines it wrote by hand.
- `vmc.adaptation.DitherSeeking(controller, params, amplitude, frequency, gain, window)`: extremum
  seeking from the cost alone, the two-tone law of the turtle paper. Each scalar live Param is held
  at an estimate plus a sinusoidal dither at its own frequency (2π n / `window`, a whole n each, so
  that the tones are orthogonal); the cost's correlation with a tone over the window is the slope
  with respect to that Param, and the estimate moves downhill at `gain` times it, at most
  `max_rate`, within the Param's bounds. On a `Tank`, the changes are paid from its energy, which is
  the paper's passivity cap. The crawl tutorial lets the crawler find its best `peak` this way.
- `turtle.controller(robot, depth=, peak=, steer=, limit=)`: with any of them the cranks' springs
  are `PhaseSpring`s (the paper's phase-modulated, saturating potential); without, they are the
  plain ones of the lab's controller, as before.
- `vmc.optimization.MovingHorizon(system, dt, window=10, Q=, P=)`: moving-horizon estimation of a
  robot's state (q, v). Every step finds the states of the last `window` steps that best agree with
  the sensors' readings (the same `Measurement`s as the Kalman filter's), with the robot's own
  dynamics up to the process noise `Q`, and with the state before the window, which goes one step of
  an extended Kalman filter whenever the window slides. It is solved by Gauss-Newton with a trust
  region. With a linear robot it is the Kalman filter, to rounding error, however short the window;
  it also gives `cost` and the covariance `P`. The estimation tutorial runs it on the soft arm.
- `vmc.identification.fit_params(robot, names, runs)`: any Params of a robot, by name or glob,
  fitted to logged runs by least squares on the residual of its own dynamics, within the Params'
  bounds. A residual linear in the Params (masses, stiffnesses, dampings, efficiencies) is solved in
  a step, and any other, such as the saturating damper's, by Gauss-Newton. It returns the values in
  each Param's shape, their standard errors and the residual's root mean square. A run with an `a`
  uses it, and otherwise the acceleration is the smoothed velocity's difference against the torques
  averaged over the step they were held. It agrees with ordinary least squares, values and
  covariance, on a mass, spring and damper. The tutorial "Fit Params to a run" uses it.
- `KalmanFilter(..., unscented=True, substeps=10)`: the prediction sends sigma points of the
  estimate (the scaled unscented transform, a root of three standard deviations out) through the
  robot's own integrator, in `substeps` steps, instead of linearizing at the estimate; the sensors
  stay linear, so the update is the same. On a double pendulum it follows the mean of a Monte Carlo
  to 0.003 where the linearized prediction is off by 2; on a linear robot the two agree.
- `vmc.estimation.MomentumObserver(system, dt, gain, robot=None)`: the external force on a robot
  from its motion, without accelerations. From the momentum and what the model says would change it,
  it gives the generalized force the model does not explain, as a low-pass filter of bandwidth
  `gain` of the true one, and `force(site, normal)` carries it to a site, as `ContactForce` does. It
  works while the robot moves, where `ContactForce` assumes rest. The force tutorial shows a finger
  landing on a table. Its velocity must be the rate of its configuration (no floating bodies yet).
- `vmc.estimation.object_compliance(position, force, baseline_position, baseline_force)`: the
  compliance in m/N of an object a tip presses, the distance over the force that stiffer settings of
  the controller add to a gentle one, from the median of each setting's samples. It is the lab's
  probe of the hand, and it agrees with the lab's code to rounding error. The force tutorial shows
  it on three objects, with the force from `ContactForce`.
- Docs: the contact tutorial also shows two points of a robot touching (a self-contact, the two
  arms), friction between two points and a soft object between two tips, from the pieces above.
- `vmc.control.project_psd(K)`: the symmetric positive semidefinite matrix nearest to a stiffness,
  for an update that an adaptation law proposes, before it goes through `set` or a tank.
- `vmc.sim.energy_balance(log)`: the controller's energy over a run recorded with
  `record=["energy"]`: its energy, the work given through its port, what its dampers took and its
  sources gave, `injected` (what changes of live Params put in, plus the error of the steps) and the
  `margin` it can still give, which stays above 0 while the controller is passive.
- `vmc.optimization.Grid`, `Random`, `CMAES`, `ExtremumSeeking` and `Bayes`: gradient-free tuning by
  ask and tell (`ask()` gives candidates, `tell(candidates, costs)` takes their costs), `tune` to
  run it, and `bounds_of` for the bounds and values of named Params. `Bayes` fits a Gaussian process
  to the costs seen so far and asks for the candidate with the highest expected improvement: it
  suits slow episodes, tens of them. The episodes run outside the library, in simulation or on a
  robot in its own loop.
- `compile_dynamics(robot, runtime, actuation)` takes the actuation of a robot that has none, so a
  system's efficiency Params (`robot.efficiency.c1`) are the ones the dynamics read.
- `vmc.math`: rotations and rigid transforms that run on numpy arrays and CasADi symbols alike
  (`rot_x`, `rot_y`, `rot_z`, `rot`, `skew`, `vee`, `exp_so3`, `log_so3`, `transform`, `invert`,
  `exp_se3`, `log_se3`, `adjoint`), for writing the `frame` of a `FunctionModel`. Every function is
  smooth at the identity, also in its second derivatives (the exact forms lose them there). They
  replace the three rotation helpers of `core.symbolic`.
- `SerialChain` joints: `"helical"` (a turn that slides by a pitch, given as `("helical", pitch)`),
  `"spherical"` (three coordinates, a rotation vector about the joint's point) and `"free"` (six: a
  translation and a rotation vector, a floating base). A chain on a free base, a brick of point
  masses thrown with a spin and its momenta and energy are tested; a branch of a tree is a part
  mounted on a site of another part by `Assembly`.
- `SerialChain` joint `("rail", waypoints)`: a slide along the natural cubic spline through the
  waypoints, which are a `design` Param (an array of rows of three) in the frame of the joint before
  it. Its coordinate is the spline parameter, 0 at the first waypoint and 1 at the last. It agrees
  with SciPy's natural spline, and a bead on a circular wire swings as a pendulum.
- `SerialChain` joint `"floating"`: a floating base whose rotation is a unit quaternion, with seven
  coordinates and six velocities (the translation's and the body's angular velocity in its own
  axes). `vmc.Quaternion` is its space, and `Space.coadjoint` gives the term that velocities that do
  not commute add to the dynamics (the Euler-Poincare term), which `compile_dynamics` now includes.
  A body tumbles about its intermediate axis through several full turns by Euler's equations, and a
  base with an arm keeps its momenta and energy.
- `vmc.FramePoint(model, site, q=coordinate)`: a point of a virtual model, at the configuration that
  `coordinate` gives: a virtual state (a cart on a rail with a mass of its own), a reference, or a
  function of time. `vmc.Time()` is the time of the run, to build functions of time with `Custom`; a
  damper on the difference to such a goal feels its velocity.
- More coordinates: `vmc.Sum` (and the plus sign: `tip + [0, 0, 0.05]`), `vmc.FrameRotation` (a
  frame's rotation matrix, row by row), `vmc.OrientationError(model, site, goal=)` (the rotation
  vector from a goal orientation to a frame's, in the goal's axes, with `goal` a live Param; a
  spring on it is a rotational spring whose torque is exact at any error, where the one from the
  angular Jacobian is 8 % off at 0.4 rad), `vmc.InFrame` and `vmc.FromFrame` (a vector along the
  axes of a frame, and back: a stiffness along the tool's axes turns with the tool). They take a
  site or an arc parameter, and a virtual model through `q=`. Configuration files build them as
  `sum`, `rotation`, `orientation_error`, `in_frame` and `from_frame`.
- More components: `vmc.RotationalInertia(rotation, inertia)`, the inertia of a rigid body about its
  frame (a matrix, or three principal moments) on the frame's rotation matrix, next to a `PointMass`
  for its mass: it follows Euler's equations, moves like the same body made of point masses to
  rounding error, and a rotational spring on it oscillates at the square root of K over I.
  `vmc.DiodeDamper(y, D, sign, smoothing)` damps one direction of motion only.
  `ForceSource(y, f, max_force=, max_power=)` bounds the force smoothly, and the power it delivers.
  `Mechanism.add_mass_along(name, mass, s0, s1, n)` spreads a mass along a model as point masses at
  the nodes of Gauss-Legendre quadrature. An `Inertance` on a difference is an inerter, tested.
- Docs: "A spring on the tool's orientation" and "A spring along the tool's axes" in "Kinematics on
  the UR5"; "A damper that works one way" in "Coordinates and components"; a rigid body and the mass
  along an arm in "Build a robot".
- Docs: the tutorial "Estimate the state of a soft arm" (encoders with slack, markers and IMUs fused
  by the filter, an outlier and lost frames); "A rail along a path" and the floating joint in "Build
  a robot"; "A cart on a rail" in "Coordinates and components".
- `vmc.PhaseSpring(coord, stiffness, depth, peak, steer, side, limit)`: a spring on a deflection e
  whose stiffness follows a phase, on the coordinate `Stack(e, phase)`: K (1 + side steer) (1 +
  depth cos(phase - peak)). Its force is minus the gradient of its energy, so the phase feels the
  reaction that keeps a flywheel loop passive. With `limit` the potential saturates, and the torque
  never goes above K (1 + |steer|) times the limit. With no depth, no steer and no limit it is a
  `LinearSpring`. The type is `phase_spring` in configuration files.
- `vmc.models.Passive(nv)`: an actuation with no motors, for a part that nothing drives, such as a
  floating body. Stacked with the other parts' motors (`Assembly.stacked_actuation`), the motor
  vector holds only theirs, so a simulated robot can have more coordinates than motors. The motors
  do not give a passive part's configuration, so a controller is compiled against a robot without
  it, and the simulator runs the one with it.
- `robots.turtle.crawler(**CRAWLER)`: a simple crawler for the simulator, with placeholder
  constants, not the lab's turtle: a floating body on the ground with gravity, two cranks about its
  lateral axis with a foot each, and a contact spring, damper and friction at each foot and at the
  four corners of the underside. Its motors are the two cranks, in the gait convention of
  `turtle.robot()`, which is what the controller is compiled against. Under the flywheel controller
  it crawls forward, further the faster the flywheel is driven, and does not advance without
  friction; a positive steer of `PhaseSpring` turns it left. Docs: the tutorial "Crawl with a
  flywheel".

### Removed

- `vmc.ros` (`RosPlant`, `control`, `serve`, `LiveParams`, `JointIO`, `TOPICS`) and the direct
  Dynamixel path (`hardware.DynamixelPlant`, `home`, `present_ticks`, `scan`, `latency_timer`,
  `Bus`, `SdkBus`, `FakeBus`), deprecated in 0.3.0. The library is communication-agnostic: it turns
  measurements into torques, and how they reach the robot stays outside it. The Dynamixel SDK and
  pyserial are no longer dependencies, and CI no longer runs the ROS tests. Hardware profiles
  (`HardwareProfile`, `Motor`, `KT`, `MODES` and each robot's `hardware` template) stay. A project
  that still uses a removed name keeps `virtualmodelcontrol==0.3.0`.
- `vmc.interactive` (the window, the keyboard, the joystick, the session, the mailbox, the wrapper
  and the recorder), the `joystick` extra and `SimClock`'s `speed`, `now` and `sleep`: the library
  is for control, not for interfaces. A running controller still changes through `controller.set`,
  schedules and swaps. A project that uses them keeps `virtualmodelcontrol==0.3.0`.
- From the hardware profiles, the raw Dynamixel units (encoder ticks, velocity units, goal currents,
  motor constants `kt` and the `KT` table, baud rate, serial port, velocity filter, home ticks,
  per-motor torque limits and operating modes). A `Motor` is now `Motor(id, sign, hold)` and a
  `HardwareProfile` `(motors, rate, bus_order)`, with the conversions between a driver's degrees,
  bus order and signs and the library's SI units.

## [0.3.0] - 2026-10-05

### Added

- `vmc.config`: experiments in YAML files. `vmc.config.load` reads the robot (a template and its
  arguments), named coordinates, the controller's elements (a registered component `type`, the
  `coordinate` it acts on, its gains), controllers to swap to, and how to run them: a simulation
  (with the robot's dynamics and simulated elements such as contacts), the rate, the duration,
  output stages, schedules and the initial virtual state. `Experiment.run` runs it, `save` writes it
  back with the Params' current values. Robot templates, output stages and coordinate kinds are
  registry entries, so a project adds its own. An experiment from a file gives the same run as the
  same experiment written in Python.
- `vmc.control.Schedule` and `ScheduledController`: live Params that follow values over time (in
  straight lines or steps) and swaps at given times; a new run starts afresh. The lab's linear ramps
  are two-point schedules.
- `vmc.sim.run(..., z0=...)` also takes a function of the first reading, such as
  `turtle.initial_state`.
- Docs: tutorial "Experiments in files".
- Run logs. `vmc.sim.RunLog` saves a run whole or not at all (`save`: a compressed `.npz` with a
  schema version and what the run was, in `meta`: the library's version, the start time, the Params
  at the start, the plant's hardware profile and, from a configuration, the configuration; written
  through a temporary file, and a name already taken is refused unless `overwrite=True`), loads it
  back (`load`) and exports CSV (`to_csv`, one column per entry). `step` adds one step and keeps
  every signal at one row per step, with NaN for what a step did not compute.
- `vmc.sim.replay` sends a log's motor torques again to a simulated robot, each held for as long as
  it was in the run, from the log's `q` and `v` or, for a real robot's log, from its first motor
  reading (`ModelPlant.state_from_motors`); `vmc.sim.compare` gives the largest and the
  root-mean-square difference of each signal of two runs. A replay on the true model gives the run
  back.
- A run's log holds `law_torque`, the controller's torque before the output stages.
  `vmc.sim.run(..., record=...)` adds the live Params (`"params"`), each element's coordinate, rate,
  force and share of the motor torques (`"elements"`), and the controller's energies and powers
  (`"energy"`), from `VMCController.elements()` and `balance()`.
- Configurations: `experiment.run` settings (`name`, `folder`, `overwrite`, `record`) save each run
  beside the file and refuse a name already taken before the run starts.
- Docs: tutorial "Run logs".
- `vmc.interactive`: change a running controller by hand. `Controls` is a thread-safe mailbox for
  new values of live Params and for swaps. `Interactive` wraps any controller and applies what the
  mailbox holds just before each step, in a simulation or inside a robot's own node; the changes act
  exactly as `controller.set` before the step, and it counts the energy they give the running
  controller (`injected`). `Recorder` turns what was applied into `schedule` entries with `step`
  interpolation and saves them into a configuration, which repeats the session exactly. `Window`
  (matplotlib, no new dependency) draws the robot live, with goals to drag, sliders, buttons to swap
  controllers, record and pause; `Keyboard` and `Joystick` (pygame, the extra
  `virtualmodelcontrol[joystick]`) move a goal; `Session` runs a simulation in real time in a worker
  thread with its window.
- `vmc.sim.SimClock(dt, speed=...)` paces a simulation to the computer's clock: with `speed`,
  `run(T=None)` runs until stopped and Ctrl-C ends it with the log so far. Other simulations are
  unchanged. `VMCController.live_params()` and `Experiment.z0()`.
- Docs: tutorial "Interactive control".
- Docs: tutorials "Real-time runs" (the loop on the computer's clock: measured steps, late steps
  never caught up in a burst, old and missing readings, Ctrl-C, and a checklist for the first run on
  a robot) and "Swaps and schedules" (the quintic blend and its continuity, a swap on the soft arm,
  the schedules' interpolation).
- `vmc.ros.control`: the controller node. It runs a controller at the profile's rate on the robot
  behind the driver's topics, with its live Params as ROS parameters, for a duration or until
  Ctrl-C, and ends with zero torque.
- On real time (`WallClock`), `vmc.sim.run(..., T=None)` runs until Ctrl-C, and Ctrl-C ends a
  real-time run with the log so far.
- CI runs the ROS tests in ROS 2 Humble and Jazzy containers, on a private domain.
- `vmc.control.SwapController` and `blend_weight`: one set of virtual elements replaces another with
  a quintic blend of the two controllers' torques (continuous torque and first two derivatives), the
  blend the lab's controller uses; a swap asked for during a blend waits for it.
  `vmc.ros.control(..., swaps={name: controller})` swaps on a `String` message.
- `vmc.Efficiency`: the motor torque a transmission delivers, as a polynomial of the commanded one,
  τ = c₁u + c₂u² + … + cₙuⁿ, each coefficient one value for every motor or one per motor. The
  coefficients are `design` Params, to change, tune, keep live in a simulator or identify. `Direct`
  and `TendonTransmission` take one, or a number for its linear coefficient.
- `vmc.identification`: `plateaus`, the settled end of every hold of a command in a log, and
  `fit_efficiency`, a least-squares fit through the origin, motor by motor or shared, from delivered
  torques or from one measured quantity with a weight per motor (a fingertip force, say). Both agree
  with the lab's calibration code, and the fit gives the finger's `adapt.MOTOR_EFFICIENCY` back from
  its recorded data.
- Docs: concepts pages "Transmission efficiency", "Virtual Model Control" (coordinates, forces, the
  torques that realize them, virtual states), "Passivity" (the energy balances, stability, what
  weakens it) and "Finger and hand kinematics" (motors to joints, joints to the fingertip, the
  hand's couplings).
- The constrained elements as components of their own: `ConstrainedLinearSpring`,
  `ConstrainedTanhSpring`, `ConstrainedGaussianSpring`, `ConstrainedLinearDamper` and
  `ConstrainedTanhDamper` act along one direction (`normal`) only, leaving the plane normal to it
  free. They give the forces of the lab's constrained elements, checked against them; the tanh ones
  saturate along the normal rather than axis by axis.
- `vmc.identification.fit_stiffness_damping`: a robot's diagonal stiffness and damping from logged
  runs under known motor torques, by least squares with K, D ≥ 0 in motor torques, relative to a
  resting baseline, with the robot's masses and gravity known; each run can carry its own gravity.
  It recovers the stiffness and damping of a simulated arm within a few percent.
- Docs: two single-arm examples, each about its own arm and its own experiments. The soft arm on its
  side (`145-145-145`) reaches past an obstacle with two repulsive fields, over a sweep of their
  strength, and a tanh spring limits the force on a string tied to the tip. The hanging arm
  (`145-290-290`) is identified from simulated step responses with `fit_stiffness_damping` and
  reaches around an obstacle with a tanh spring and two fields. Both use the same stiffness and
  damping. The tutorials, the home page and the README use the arm on its side; the Helyx geometries
  and the parametric template are on the soft-arm kinematics page.

### Changed

- Every robot's efficiency is 1 by default: models identified from the commanded torques already
  include their transmission. The soft arm and the two arms take each torque as the controller sends
  it again, with `helyx.SIM_STIFFNESS`, `helyx.SIM_DAMPING`, `bimanual.STIFFNESS` and
  `bimanual.DAMPING` referred to the commanded torque (the identified values divided by the 0.12
  they were fitted with), as in 0.1.0. 0.2.0 applied 0.12 to every torque with physical stiffness
  and damping: the same equilibria without gravity, but natural frequencies about 2.9 times lower
  and a gravity compensation that cancelled only 12 % of the weight. `helyx.EFFICIENCY`,
  `bimanual.EFFICIENCY`, `adapt.MOTOR_EFFICIENCY` and `adapt.HAND_MOTOR_EFFICIENCY` stay as
  calibrations, never as defaults.
- A transmission's efficiency Param is now `efficiency.c1` (and `c2`, … for a polynomial);
  transmissions saved by 0.2.0 still load.
- `import virtualmodelcontrol` no longer loads SciPy, which took about three quarters of its import
  time; `identification.fit_stiffness_damping` loads it when called.
- Docs: the opening page has no left index (the pages of the five sections keep theirs) and leads to
  the concepts and the reference. Installation: the conda recipe takes Python from conda-forge,
  because conda's default channels stop a new installation until Anaconda's terms of service are
  accepted, and shows how to keep ROS's `PYTHONPATH` out of a conda environment, where pip otherwise
  ends with an error about ROS's packages and skips the ones ROS also ships.

### Deprecated

- `vmc.ros` (`RosPlant`, `control`, `serve`, `LiveParams`, `JointIO`, `TOPICS`) and the direct
  Dynamixel path (`hardware.DynamixelPlant`, `home`, `present_ticks`, `scan`, `latency_timer`,
  `Bus`, `SdkBus`, `FakeBus`) warn when used, and leave in 0.4.0 together with the Dynamixel SDK and
  pyserial dependencies and the ROS CI job. The library is communication-agnostic: it turns
  measurements into torques, and how they reach the robot stays outside it. Hardware profiles
  (`HardwareProfile`, `Motor`, `KT`, `MODES` and each robot's `hardware` template) stay. Python
  shows a `DeprecationWarning` only for code run as a script or in a notebook; run a node with
  `python -W default` to see them there.

### Fixed

- `vmc.sim.run` needs only the plant's documented methods: when its guard trips, it sends zero
  torque without reading the plant's last command `u`, which a plant of one's own may not have. The
  zero command has one torque per motor rate, also on real time.
- `vmc.ros` is available after `import virtualmodelcontrol as vmc`, like `vmc.viz` and
  `vmc.hardware`; it imports ROS only when a ROS class is first used.
- The hand example grasps the ball with the pads of the thumb, index and middle fingers: the ball
  sits where the thumb opposes the fingers, and the grasp takes the thumb's tip at the end of its
  last phalanx. Before, the thumb pressed on the ball with its side. The template's kinematics are
  unchanged.
- Figure labels written as math where the figure font has no glyph (N·m on the efficiency page); a
  test keeps figure text to characters the font draws.

## [0.2.0] - 2026-10-04

### Added

- Every dependency installs with the package: numpy, SciPy, CasADi, matplotlib, PyYAML, the
  Dynamixel SDK and pyserial. CI runs on Ubuntu 22.04 and 24.04, with a clean-install job.
- Robot templates: `robots.bimanual` (two Helyx arms on one frame, with their identified stiffness
  and damping and the transmission efficiency 0.12), `robots.adapt.hand` (five digits, 13 motors,
  spread coupling, masses and joint limits), `robots.turtle` (two cranks and the virtual-flywheel
  controller), `robots.ur5` (from DH parameters) and `ur5.with_hand()`.
- Every template is parametric in its geometry, with today's values as defaults:
  `helyx.arm(lengths=..., section_radius=..., spool_radius=..., tendon_angles=..., masses=...)` for
  any number of segments;
  `bimanual.arms(lengths=..., tendon_angles=..., base_positions=..., efficiency=...)`, each one for
  both arms or by arm;
  `adapt.finger(link_lengths=..., link_masses=..., link_cogs=..., joint_axes=..., motor_radius=..., pulley_radius=..., pip_transmission=...)`
  and `adapt.finger_coupling`; `adapt.hand(...)` and `ur5.with_hand(...)`, which replace any entry
  of the hand's geometry tables by key (`tip_offsets={"thumb": ...}`), with the hand's mounting
  position on the flange; `ur5.arm(d=..., a=..., alpha=...)`; joint-limit springs with custom
  ranges; output stages and `add_dynamics` sized to the arm.
- `vmc.Kinematics`: positions, rotations, Jacobians, angular Jacobians and Hessians of any site,
  from configuration or from motor angles.
- `models.JointSpace` for robots described by their joints only; `SerialChain.from_dh` and site
  rotations; `Assembly` parts mounted on another part's frame.
- `TendonTransmission(efficiency=...)` and `Direct(efficiency=...)` (one value or one per motor):
  the robot receives the commanded torque times the efficiency. `adapt.finger`, `adapt.hand` and
  `ur5.with_hand` take `efficiency=...` and stay lossless by default: the measured
  `adapt.MOTOR_EFFICIENCY` and `adapt.HAND_MOTOR_EFFICIENCY` are static calibrations for force
  estimates, and unequal efficiencies on coupled motors make virtual elements non-conservative in
  simulation.
- `SpeedRegulator`: drives a virtual state at a commanded speed, with a ramp.
- `control.output`, opt-in output stages for real hardware: `FrictionCompensation`, `Pretension`,
  `TorqueOffset`, `TorqueLimit`; each template's own stage (`helyx.output_stage()`,
  `bimanual.output_stage()`, `adapt.output_stage()`, `adapt.hand_output_stage()`).
- `vmc.viz`: the lab figure style (`use_style`, `save` as PDF and SVG) and drawing helpers
  (`draw_robot`, `draw_spring`, `draw_damper`, `draw_frame`, `draw_force`, `draw_goal`,
  `label_axes`). `vmc.viz` is available after `import virtualmodelcontrol as vmc` and loads
  matplotlib only when first used.
- `vmc.viz.animate`: an animation of a run (the robot, springs to fixed points, the path of a site,
  anything else through a callback), saved as MP4, GIF or animated WebP. `imageio-ffmpeg` is now a
  dependency, so MP4 works on every system.
- `vmc.sim.run(..., z0=...)` starts the controller from a given virtual state, and the run log
  records the virtual state `z` when the controller has one.
- Contact as stiff one-sided springs: signed distances `PlaneDistance` and `SphereDistance`,
  `ContactSpring` (optional smoothing for optimization) and `ContactDamper` (damps only in contact);
  `adapt.add_dynamics` gives the finger and the hand their gravity for simulation.
- Documentation rebuilt for students: the Material layout (sections as tabs, the pages of each
  section in the left sidebar), large type, the library's logo and navy colours; installation and
  troubleshooting; tutorials (how it works, a first controller, coordinates and components,
  parameters, energy, kinematics, tuning, contact, building a robot, extending the library); an
  example per robot (soft arm, two arms, finger, hand and the UR5, turtle), each opening with its
  robot's schematic and parameters; concepts (the library's structure, soft-arm kinematics,
  conventions and glossary). Every figure, schematic, table value and animation is computed when the
  documentation builds.
- `vmc.hardware.HardwareProfile`: the motors of a robot (bus ID, Dynamixel model, sign, mode, motor
  constant, optional torque limit) in the library's motor order, with the bus settings; conversions
  both ways between encoder ticks, raw velocities, goal currents and the published degrees of a ROS
  driver and SI units, with commands clamped before the integer conversion so they saturate instead
  of overflowing; saved and loaded as YAML. Each template has its profile: `helyx.hardware()`,
  `bimanual.hardware()`, `adapt.finger_hardware()`, `adapt.hand_hardware()`, `turtle.hardware()`.
- `vmc.hardware.DynamixelPlant`: a robot's Dynamixel motors as a plant through the Dynamixel SDK,
  without ROS. It sets a safe goal before each motor's torque goes on, takes the start positions as
  zero, reads angles and smoothed rates, writes torques as clamped goal currents, sends zero torque
  when commands stop (a watchdog), and on leaving (exceptions and Ctrl-C included) sends zero torque
  and switches the torque motors off; held motors keep their position. `hardware.home` drives the
  motors slowly to recorded home positions and refuses a motor that lost a turn; `hardware.scan`
  finds the motors and their baud rate; `hardware.FakeBus` stands in for the bus in tests and dry
  runs.
- `vmc.sim.WallClock`: `vmc.sim.run` on real time, the loop of simulation unchanged. Each step runs
  on the computer's clock with its measured time; a reading older than `stale` sends zero torque; a
  late step starts the next one from now instead of catching up; the log records each step's `dt`,
  and `log.info` the rate, the slowest step, the overruns and the stale readings, with a warning
  when steps overran.
- `virtualmodelcontrol.ros` (ROS 2, any distribution; rclpy and std_msgs, loaded only when used):
  `RosPlant`, the robot behind the lab driver's topics (degrees, the bus order, raw signs, torques
  kept within the range of the driver's goal current); `serve`, a digital twin that publishes a
  simulated robot on the same topics, with a lockstep mode in which a run over ROS repeats the
  simulator's; `LiveParams`, a controller's live Params as ROS parameters, applied between steps.

### Changed

- The soft arm models the efficiency of its tendons: it receives η = 0.12 times the commanded torque
  (`helyx.EFFICIENCY`), and `helyx.SIM_STIFFNESS` and `helyx.SIM_DAMPING` are the identified,
  physical values. 0.1.0 divided them by 0.12 and delivered the full torque: the same equilibria
  without gravity, but natural frequencies about 2.9 times too high and a sag under gravity about 8
  times too small. Controllers are unchanged and never divide their torques by η, so the simulated
  arm receives η of every command, gravity compensation included.
- The figure style without LaTeX uses matplotlib's own Computer Modern font (`cmr10`) instead of
  DejaVu Serif, with tick labels set as math. Figures made with LaTeX are unchanged.

### Fixed

- `RunLog` copies each row, so a signal updated in place (a controller's virtual state) is recorded
  correctly at every step.
- `bimanual.add_dynamics` takes the stiffness and damping of one arm (a dict by arm, arrays
  included) and keeps the other arm's identified values.
- `viz.draw_robot`: no joint markers along continuum arms mounted in an assembly; robots without
  geometry (joint-space models) draw nothing instead of failing; serial chains end at their `tool`
  site (the UR5 flange) as well as at a `tip`.

## [0.1.0] - 2026-10-04

First public release.

### Added

- Package scaffold: `pyproject.toml` (hatchling + hatch-vcs), tests, docs, CI workflows.
- `core`: `Param` and `ParamSet` with scopes (fixed, design, episode, stage) and a `Binding` that
  keeps live Params symbolic and folds the rest in; spaces `Euclidean`, `SO2`, `Product`; symbolic
  helpers; `Signals`; a registry with plugin entry points; unit strings.
- `mechanisms`: coordinates (`FramePoint`, `Joint`, `State`, `Ref`, `Difference`, `Slice`, `Stack`,
  `Projection`, `Norm`, `Custom`), components (linear, tanh, Gaussian, sigmoid, polynomial and limit
  springs; linear and tanh dampers; `PointMass`, `Inertance`; `ForceSource`, `GravityCompensation`)
  and `Mechanism`. A tanh spring on a projection saturates at its maximum force in every direction.
- `models`: parametric `PCC` with n segments, `TendonTransmission` (θ > 0 pulls), `Direct` drive,
  and `SerialChain` (product of exponentials).
- `robots.helyx`: the three Helyx arm geometries with their default parameters.
- `VirtualMechanismSystem`, `compile()` and `VMCController`: about 20 µs per control step for three
  springs and three dampers on a three-segment arm (`benchmarks/tick.py`).
- `compile_dynamics()`: robot dynamics assembled from the robot's components (canonical residual,
  mass matrix, energy, power, linearly implicit Euler step); `Gravity` component.
- `sim`: `Plant` and `SimPlant` protocols, `ModelPlant`, `run()` with a `Guard` (zero torque on
  missing or non-finite readings) and a `RunLog`.
- `models.Actuation` protocol; `helyx.add_dynamics` with the simulated arm's stiffness and damping.
- Docs: closed-loop simulation tutorial and an "Extend the library" how-to.
- `models.LinearCoupling` (one motor driving several joints), `models.Assembly` (several models
  mounted on one base) with `StackedActuation`; `FramePoint` accepts a part and an arc parameter.
- `robots.adapt`: the ADAPT finger (two motors, coupled distal joints), joint-angle coordinate and
  joint-limit spring.

[Unreleased]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v3.6.1...HEAD
[3.6.1]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v3.6.0...v3.6.1
[3.6.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v3.5.0...v3.6.0
[3.5.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v3.3.0...v3.5.0
[3.3.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v3.2.0...v3.3.0
[3.2.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v3.0.1...v3.1.0
[3.0.1]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v3.0.0...v3.0.1
[3.0.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.7.0...v3.0.0
[2.7.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.6.0...v2.7.0
[2.6.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.5.3...v2.6.0
[2.5.3]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.5.2...v2.5.3
[2.5.2]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.5.1...v2.5.2
[2.5.1]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.5.0...v2.5.1
[2.5.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.2.0...v2.5.0
[2.2.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.6.0...v2.0.0
[1.6.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.2.2...v1.3.0
[1.2.2]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v0.5.0...v1.0.0
[0.5.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v0.3.0...v0.5.0
[0.3.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/releases/tag/v0.1.0
