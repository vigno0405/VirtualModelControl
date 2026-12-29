<a href="https://www.epfl.ch/labs/create/"><img align="right" height="72" src="https://raw.githubusercontent.com/CREATE-Lab-EPFL/VirtualModelControl/main/docs/_static/create-lab.png" alt="CREATE Lab, EPFL"></a>

# VirtualModelControl

`virtualmodelcontrol` is a Python library for Virtual Model Control, which moves robots with virtual
springs and dampers. The controller is designed by choosing where to attach them and how stiff they
are, like building a small mechanism around the robot. The library turns this mechanism into motor
torques, fast enough for the real robot.

<p align="center">
  <a href="https://create-lab-epfl.github.io/VirtualModelControl/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CREATE-Lab-EPFL/VirtualModelControl/main/docs/_static/logo-light.svg"><img src="https://raw.githubusercontent.com/CREATE-Lab-EPFL/VirtualModelControl/main/docs/_static/logo.svg" height="64" align="middle" alt="virtualmodelcontrol logo"></picture></a>
  &nbsp;
  <a href="https://create-lab-epfl.github.io/VirtualModelControl/"><img src="https://img.shields.io/badge/Documentation-tutorials%20%C2%B7%20examples%20%C2%B7%20API-3c5488?style=for-the-badge&labelColor=13294b" align="middle" alt="Documentation: tutorials, examples, API"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/CREATE-Lab-EPFL/VirtualModelControl/main/docs/_static/readme-hero.svg" width="820" alt="A soft arm whose tip a virtual spring pulls towards a goal, and the distance from the tip to the goal over time">
</p>

*A virtual spring pulls the tip of a soft arm to a goal. The code for this figure is below.*

## Why virtual springs?

Robots are usually told where to go. This works well until they touch something, because then a
small error in position can become a large force. Virtual Model Control (VMC) describes how the
robot should *behave* instead: pull the fingertip towards this point, but never with more than 2 N.
If something is in the way, the spring stretches and the force stays gentle.

It is also an intuitive way to design a controller. Every parameter is a stiffness or a damping with
a physical unit, so reasonable values are easy to guess. And since springs and dampers cannot create
energy, a controller made of them stays calm when the robot touches its surroundings.
[Passivity][passivity] explains why, and where the real hardware sets limits to it.

The library can:

- describe a robot, load it from a URDF, or take one of those included: soft arms, tendon-driven
  fingers and hands, a Franka FR3, a UR5, a legged robot;
- attach springs, dampers, masses and force limits to any point or joint of it;
- simulate the result, also in MuJoCo, look at it, and run the same controller on the hardware;
- keep the robot within its limits and away from obstacles, with control barrier functions that act
  on the virtual springs;
- identify the stiffness and damping of a robot from data;
- let an optimization choose the parameters, offline or while the robot moves;
- learn the dynamics of a robot, or the virtual springs and dampers of its controller, with
  port-Hamiltonian neural networks;
- grasp objects, with templates for the most common human grasps.

## Installation

```bash
pip install virtualmodelcontrol
```

The library needs Python 3.10 or newer. There is nothing to compile, and ROS is not required. For
conda, or for ROS 2 in the same terminal, see the [installation page][install], which also explains
how to get the newest version from GitHub.

## A first example

In this example a virtual spring pulls the tip of a soft arm to a goal. The first lines load the
robot and choose the point to control. The controller is a mechanism of its own, with three
elements: a spring from the tip to the goal, a damper that slows the tip down, and the compensation
of gravity.

```python
import numpy as np
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.arm("145-145-145")  # a soft arm with nine tendon motors
tip = arm.point(s=1.0)

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(tip - [0.15, 0.0, 0.35], 600.0))  # [N/m]
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))  # [N·s/m]
ctrl.add("gravity", vmc.GravityCompensation(arm))
controller = vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl)))

meas = vmc.Signals(0.0, motor_position=np.zeros(9), motor_velocity=np.zeros(9))
torques = controller.step(0.0, meas)["motor_torque"]  # [N·m], one per motor
```

On the real arm, `controller.step` is called at every control cycle. Here the arm is simulated
instead, for three seconds. The simulation needs to know the stiffness and the damping of the arm
itself, so they are added first:

```python
arm = helyx.add_dynamics(arm)
plant = vmc.sim.ModelPlant(arm)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=1 / 330), T=3.0)
```

The result is the figure at the top, drawn by [readme_figure.py][figure]. The tutorial [A first
controller][first] goes through a similar example line by line.

## Examples

Each example takes one robot and one task from the beginning to the end, with the code, the plots
and a video:

- [A soft arm][soft-arm] reaches past an obstacle, and pushes with a limited force.
- [A hanging soft arm][hanging-arm] is identified from data, then reaches around an obstacle.
- [Two arms][two-arms] hold an object between their tips.
- [A finger][finger] keeps its fingertip stiff and its joints within their limits.
- [A hand][hand] grasps a ball, alone and on a UR5.
- [A Franka arm][franka] goes around an obstacle in MuJoCo, thanks to a safety filter.
- [A turtle][turtle] walks by following a virtual flywheel.

The [grasp explorer][explorer] shows them in 3D in the browser. It shows a robot hand holding balls,
cans, disks and boxes of many sizes, each with a controller built from the shape and the mass of the
object. [A first grasp][first-grasp] explains how.

## Documentation

The [documentation][docs] has tutorials for every part of the library, the theory behind it, and a
reference of all the classes and functions. The best place to start is [How it works][intro].

If something doesn't work or isn't clear, please [open an issue][issues]. To contribute, read
[Contributing][contributing]. The [changelog][changelog] lists what is new in each version, and the
[roadmap][roadmap] what is still to be done.

## Authors

This library is developed by Lorenzo Vignoli at the [CREATE Lab][lab] of EPFL, with Prof. Josie
Hughes, in collaboration with Prof. Fulvio Forni at the University of Cambridge. The code is
released under the [MIT license][license]. The description of the Franka arm comes from Franka
Robotics, under the [Apache License 2.0][apache].

To cite the library, use the information in [CITATION.cff][cite]. Its DOI is
[10.5281/zenodo.25750720][doi], which leads to the newest version. Every version also has a DOI of
its own, listed on the same page, for the experiments that used it.

[lab]: https://www.epfl.ch/labs/create/
[install]: https://create-lab-epfl.github.io/VirtualModelControl/installation.html
[first]: https://create-lab-epfl.github.io/VirtualModelControl/tutorials/first-controller.html
[intro]: https://create-lab-epfl.github.io/VirtualModelControl/tutorials/introduction.html
[passivity]: https://create-lab-epfl.github.io/VirtualModelControl/concepts/passivity.html
[issues]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/issues
[figure]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/blob/main/docs/scripts/readme_figure.py
[soft-arm]: https://create-lab-epfl.github.io/VirtualModelControl/examples/soft-arm.html
[hanging-arm]: https://create-lab-epfl.github.io/VirtualModelControl/examples/hanging-arm.html
[two-arms]: https://create-lab-epfl.github.io/VirtualModelControl/examples/two-arms.html
[finger]: https://create-lab-epfl.github.io/VirtualModelControl/examples/finger.html
[hand]: https://create-lab-epfl.github.io/VirtualModelControl/examples/hand.html
[franka]: https://create-lab-epfl.github.io/VirtualModelControl/examples/franka.html
[turtle]: https://create-lab-epfl.github.io/VirtualModelControl/examples/turtle.html
[explorer]: https://create-lab-epfl.github.io/VirtualModelControl/grasp-explorer.html
[first-grasp]: https://create-lab-epfl.github.io/VirtualModelControl/tutorials/first-grasp.html
[docs]: https://create-lab-epfl.github.io/VirtualModelControl/
[changelog]: https://create-lab-epfl.github.io/VirtualModelControl/development/changelog.html
[roadmap]: https://create-lab-epfl.github.io/VirtualModelControl/development/roadmap.html
[contributing]: https://create-lab-epfl.github.io/VirtualModelControl/development/contributing.html
[cite]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/blob/main/CITATION.cff
[doi]: https://doi.org/10.5281/zenodo.25750720
[license]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/blob/main/LICENSE
[apache]: https://github.com/CREATE-Lab-EPFL/VirtualModelControl/blob/main/src/virtualmodelcontrol/robots/franka_description/LICENSE
