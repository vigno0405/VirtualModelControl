---
file_format: mystnb
kernelspec:
  name: python3
hide-navigation: true
---

# virtualmodelcontrol

`virtualmodelcontrol` is a Python library for Virtual Model Control. You build a controller by
attaching virtual springs, dampers and masses to your robot, and the library turns them into
motor torques at the control rate, in simulation and on the real robot.

```{video} index-hero.mp4
:caption: A soft arm pulled to a point by one virtual spring, simulated with the code below.
```

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

The robot and its controller are two separate mechanisms. The robot mechanism describes the
hardware: its kinematics, its motors, its masses and, for simulation, its own stiffness and
damping. The controller, a virtual mechanism, holds only the virtual elements we place on the
robot. Here they are a spring from
the tip to a goal and a damper on the tip; `compile` turns them into one fast function:

```{code-cell} python
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))  # the robot
goal = [0.15, 0.0, 0.35]  # [m]

ctrl = vmc.Mechanism("ctrl")  # the controller
ctrl.add("reach", vmc.LinearSpring(arm.point(s=1.0) - goal, 600.0))  # [N/m]
ctrl.add("damp", vmc.LinearDamper(arm.point(s=1.0), 5.0))  # [N·s/m]
ctrl.add("gravity", vmc.GravityCompensation(arm))

system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))
```

The same `controller` runs on the hardware. Here it runs on a simulation built from the robot's
mechanism alone:

```{code-cell} python
:tags: [remove-output]
plant = vmc.sim.ModelPlant(arm)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=1 / 330), T=3.0)
vmc.viz.animate(arm, log, "index-hero.mp4", springs=[(1.0, goal)],
                trace=1.0)
```

## Install

```bash
pip install virtualmodelcontrol
```

[Installation](installation.md) covers virtual environments, conda, ROS 2 and updates, and
[where to type the code](installation.md#run-the-examples) of the pages.

## Where to start

[How it works](tutorials/introduction.md) explains the idea, and
[your first controller](tutorials/first-controller.md) puts it to work on the soft arm. Each
section of the site is a tab of the top bar:

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Build
:link: tutorials/coordinates
:link-type: doc

Coordinates, springs and dampers, parameters, and robots of your own.
:::

:::{grid-item-card} Run
:link: tutorials/run-logs
:link-type: doc

Run, log, tune and estimate, in simulation and on the hardware.
:::

:::{grid-item-card} Force and energy
:link: tutorials/contact
:link-type: doc

Contact, force control and estimates, within an energy budget.
:::

:::{grid-item-card} Plan
:link: tutorials/optimize
:link-type: doc

Motions optimized around obstacles, periodic gaits, quasi-static tuning.
:::

:::{grid-item-card} Grasp
:link: concepts/grasping
:link-type: doc

Grasp templates from the GRASP taxonomy, for any hand with a hand map.
:::

:::{grid-item-card} Grasp explorer
:link: grasp-explorer
:link-type: doc

Every family, object and size on the ADAPT hand, in 3D.
:::

:::{grid-item-card} Examples
:link: examples/soft-arm
:link-type: doc

Complete tasks: soft arms, a finger, a hand on a UR5, a turtle.
:::

:::{grid-item-card} Concepts
:link: concepts/library
:link-type: doc

How the library is organized, passivity, and the robots' kinematics.
:::

:::{grid-item-card} Reference
:link: api/index
:link-type: doc

Every function, the changelog and the roadmap.
:::
::::

## Authors

`virtualmodelcontrol` is developed by Lorenzo Vignoli at the [CREATE Lab](https://www.epfl.ch/labs/create/) of EPFL (Prof.
Josie Hughes), in a collaboration with the University of Cambridge (Prof. Fulvio Forni). To cite it, use the
`CITATION.cff` file of the [repository](https://github.com/vigno0405/VirtualModelControl).

```{toctree}
:hidden:
:caption: Getting started

installation
tutorials/introduction
tutorials/first-controller
troubleshooting
```

```{toctree}
:hidden:
:caption: Build

tutorials/coordinates
tutorials/components
tutorials/parameters
tutorials/configurations
tutorials/kinematics
tutorials/build-a-robot
tutorials/joints
tutorials/soft-and-assemblies
tutorials/friction
tutorials/extend
tutorials/outside
```

```{toctree}
:hidden:
:caption: Run

tutorials/run-logs
tutorials/real-time
tutorials/swaps
tutorials/tuning
tutorials/estimation
tutorials/fit
```

```{toctree}
:hidden:
:caption: Force and energy

tutorials/contact
tutorials/force
tutorials/force-estimates
tutorials/stiffness
tutorials/energy
tutorials/underactuated
```

```{toctree}
:hidden:
:caption: Plan

tutorials/optimize
tutorials/optimize-obstacles
tutorials/optimize-periodic
tutorials/quasistatic
tutorials/crawl
```

```{toctree}
:hidden:
:caption: Grasp

concepts/grasping
grasp-taxonomy
tutorials/first-grasp
tutorials/phase
tutorials/slip
tutorials/learn-templates
examples/grasp-families
grasp-explorer
```

```{toctree}
:hidden:
:caption: Examples

examples/soft-arm
examples/hanging-arm
examples/two-arms
examples/finger
examples/hand
examples/turtle
```

```{toctree}
:hidden:
:caption: Concepts

concepts/library
concepts/vmc
concepts/passivity
concepts/quasistatic
concepts/underactuated
concepts/pcc
concepts/finger
concepts/efficiency
concepts/conventions
```

```{toctree}
:hidden:
:caption: Reference

api/index
development/changelog
Roadmap <development/roadmap>
development/support
development/contributing
```
