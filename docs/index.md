---
file_format: mystnb
kernelspec:
  name: python3
hide-navigation: true
myst:
  html_meta:
    description: >-
      A Python library for Virtual Model Control: robots, from soft arms to hands, controlled with
      virtual springs and dampers, in simulation and on the hardware.
---

# virtualmodelcontrol

:::::{grid} 1 1 2 2
:gutter: 3
:class-container: hero

::::{grid-item}
`virtualmodelcontrol` is a Python library for Virtual Model Control, which moves robots with virtual
springs and dampers. The controller is designed by choosing where to attach them and how stiff they
are, and the library turns them into motor torques, in simulation and on the real robot.

```{raw} html
<button type="button" class="hero-search">
<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9.5 3A6.5 6.5 0 0 1 16 9.5c0 1.61-.59 3.09-1.56 4.23l.27.27h.79l5 5-1.5 1.5-5-5v-.79l-.27-.27A6.52 6.52 0 0 1 9.5 16a6.5 6.5 0 0 1 0-13m0 2C7 5 5 7 5 9.5S7 14 9.5 14 14 12 14 9.5 12 5 9.5 5"/></svg>
<span>Search a task, a class, a word</span><kbd>/</kbd>
</button>
```

```bash
pip install virtualmodelcontrol
```

To start, read [how it works](tutorials/introduction.md) and then write [a first
controller](tutorials/first-controller.md).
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

## Topics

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

:::{grid-item-card} Add a new robot
- [Load its URDF](tutorials/urdf.md)
- [Describe it by hand](tutorials/build-a-robot.md)
- [Run on the hardware](tutorials/real-time.md)
:::

:::{grid-item-card} Use a Franka arm
- [Past an obstacle](examples/franka.md)
- [Simulate it in MuJoCo](tutorials/mujoco.md)
- [Run on the real arm](tutorials/franka-real.md)
:::

:::{grid-item-card} Touch things
- [Press on a surface](tutorials/contact.md)
- [Hold a chosen force](tutorials/force.md)
- [Estimate a contact force](tutorials/force-estimates.md)
:::

:::{grid-item-card} Plan and tune
- [Tune while the robot moves](tutorials/quasistatic.md)
- [Plan a whole motion](tutorials/optimize.md)
- [Go around an obstacle](tutorials/quasistatic-obstacles.md)
:::

:::{grid-item-card} Grasp with a hand
- [See every grasp in 3D](grasp-explorer.md)
- [Run a first grasp](tutorials/first-grasp.md)
- [Find a grasp type](grasp-taxonomy.md)
:::

:::{grid-item-card} Learn from data
- [Learn the dynamics](tutorials/learn-dynamics.md)
- [Learn a controller](tutorials/learn-controller.md)
- [Fit a few numbers](tutorials/fit.md)
:::

:::{grid-item-card} See complete tasks
- [A soft arm past an obstacle](examples/soft-arm.md)
- [Two arms that squeeze an object](examples/two-arms.md)
- [A hand on a UR5](examples/hand.md)
:::

:::{grid-item-card} Keep it safe
- [Keep it within limits](tutorials/safety.md)
- [Limit the energy](tutorials/energy.md)
- [Change it without a jump](tutorials/swaps.md)
:::

:::{grid-item-card} Make it yours
- [Add a new part](tutorials/extend.md)
- [Keep experiments in files](tutorials/configurations.md)
- [Use a model outside CasADi](tutorials/outside.md)
:::

:::{grid-item-card} Look something up
- [A class or a function](api/index.md)
- [A word or a unit](concepts/conventions.md)
- [An error message](troubleshooting.md)
:::
::::

## A controller in a few lines

There are always two mechanisms. The first one is the robot, with its joints, its motors and its
masses. The second one is the controller, and it contains only the virtual elements attached to the
robot. Here these are a spring from the tip to a goal, a damper on the tip, and the compensation of
gravity:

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

The same `controller` would run on the real arm. Here the arm is simulated instead, which gives the
video at the top of this page:

```{code-cell} python
:tags: [remove-output]
plant = vmc.sim.ModelPlant(arm)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=1 / 330), T=3.0)
vmc.viz.animate(arm, log, "index-hero.mp4", springs=[(1.0, goal)],
                trace=1.0)
```

[A first controller](tutorials/first-controller.md) explains a similar example line by line. Every
page of this documentation is made of code that can be run, as explained in [Run the
examples](installation.md#run-the-examples).

## Authors

This library is developed by Lorenzo Vignoli at the [CREATE Lab](https://www.epfl.ch/labs/create/)
of EPFL, with Prof. Josie Hughes, in collaboration with Prof. Fulvio Forni at the University of
Cambridge. To cite it, use the information in the `CITATION.cff` file of the
[repository](https://github.com/CREATE-Lab-EPFL/VirtualModelControl). If something doesn't work or
isn't clear, please [open an
issue](https://github.com/CREATE-Lab-EPFL/VirtualModelControl/issues).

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
tutorials/urdf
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
tutorials/mujoco
tutorials/real-time
tutorials/franka-real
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
tutorials/safety
tutorials/underactuated
```

```{toctree}
:hidden:
:caption: Quasi-static tuning

Overview <tutorials/quasistatic>
At the start <tutorials/quasistatic-start>
While the robot moves <tutorials/quasistatic-online>
Around an obstacle <tutorials/quasistatic-obstacles>
The theory <concepts/quasistatic>
```

```{toctree}
:hidden:
:caption: Planning

Overview <tutorials/optimize>
How it works <tutorials/optimize-collocation>
A first motion <tutorials/optimize-motion>
Around an obstacle <tutorials/optimize-obstacles>
With a contact <tutorials/optimize-contact>
Motions that repeat <tutorials/optimize-periodic>
Virtual states <tutorials/optimize-states>
Advice and solvers <tutorials/optimize-solvers>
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
:caption: Learning

tutorials/learn-dynamics
tutorials/learn-controller
concepts/port-hamiltonian
```

```{toctree}
:hidden:
:caption: Examples

examples/soft-arm
examples/hanging-arm
examples/two-arms
examples/finger
examples/hand
examples/franka
examples/turtle
```

```{toctree}
:hidden:
:caption: Concepts

concepts/library
concepts/vmc
concepts/passivity
concepts/barriers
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
