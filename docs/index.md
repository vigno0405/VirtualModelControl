---
file_format: mystnb
kernelspec:
  name: python3
hide-navigation: true
---

# virtualmodelcontrol

:::::{grid} 1 1 2 2
:gutter: 3
:class-container: hero

::::{grid-item}
`virtualmodelcontrol` is a Python library for Virtual Model Control. You build a controller by
attaching virtual springs, dampers and masses to your robot, and the library turns them into
motor torques at the control rate, in simulation and on the real robot.

```{raw} html
<button type="button" class="hero-search">
<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9.5 3A6.5 6.5 0 0 1 16 9.5c0 1.61-.59 3.09-1.56 4.23l.27.27h.79l5 5-1.5 1.5-5-5v-.79l-.27-.27A6.52 6.52 0 0 1 9.5 16a6.5 6.5 0 0 1 0-13m0 2C7 5 5 7 5 9.5S7 14 9.5 14 14 12 14 9.5 12 5 9.5 5"/></svg>
<span>Search a task, a class, a word</span><kbd>/</kbd>
</button>
```

```bash
pip install virtualmodelcontrol
```

New here? Read [how it works](tutorials/introduction.md), then write
[your first controller](tutorials/first-controller.md).
::::

::::{grid-item}
```{video} index-hero.mp4
:caption: A soft arm pulled to a point by one virtual spring, simulated with the code below.
```
::::
:::::

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## What do you want to do?

::::{grid} 1 2 3 3
:gutter: 2
:class-container: tasks

:::{grid-item-card} Start
- [Install the library](installation.md)
- [Understand the idea](tutorials/introduction.md)
- [Control a first robot](tutorials/first-controller.md)
:::

:::{grid-item-card} Build a controller
- [Choose what it acts on](tutorials/coordinates.md)
- [Choose springs and dampers](tutorials/components.md)
- [Change its values as it runs](tutorials/parameters.md)
:::

:::{grid-item-card} Use your own robot
- [Describe it](tutorials/build-a-robot.md)
- [Fit the model to a run](tutorials/fit.md)
- [Run on the hardware](tutorials/real-time.md)
:::

:::{grid-item-card} Touch things
- [Press on a surface](tutorials/contact.md)
- [Hold a chosen force](tutorials/force.md)
- [Estimate a contact force](tutorials/force-estimates.md)
:::

:::{grid-item-card} Plan and tune
- [Tune a spring's damping](tutorials/tuning.md)
- [Plan around an obstacle](tutorials/optimize-obstacles.md)
- [Tune while the robot moves](tutorials/quasistatic.md)
:::

:::{grid-item-card} Grasp with a hand
- [See every grasp in 3D](grasp-explorer.md)
- [Run a first grasp](tutorials/first-grasp.md)
- [Find a grasp type](grasp-taxonomy.md)
:::

:::{grid-item-card} See complete tasks
- [A soft arm past an obstacle](examples/soft-arm.md)
- [Two arms that squeeze an object](examples/two-arms.md)
- [A hand on a UR5](examples/hand.md)
:::

:::{grid-item-card} Keep it safe
- [Limit the energy](tutorials/energy.md)
- [Change it without a jump](tutorials/swaps.md)
- [Why it stays stable](concepts/passivity.md)
:::

:::{grid-item-card} Look something up
- [A class or a function](api/index.md)
- [A word or a unit](concepts/conventions.md)
- [An error message](troubleshooting.md)
:::
::::

## A controller in a few lines

The robot and its controller are two separate mechanisms. The robot mechanism describes the
hardware: its kinematics, its motors, its masses and, for simulation, its own stiffness and
damping. The controller, a virtual mechanism, holds only the virtual elements we place on the
robot. Here they are a spring from the tip to a goal and a damper on the tip; `compile` turns
them into one fast function:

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

[Your first controller](tutorials/first-controller.md) explains it line by line, and
[where to type the code](installation.md#run-the-examples) says how to run the pages yourself.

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
