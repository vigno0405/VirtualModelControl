---
file_format: mystnb
kernelspec:
  name: python3
keywords: idea, overview, beginner, start, virtual model control
---

# How it works

Before writing any code, it helps to have a picture of the method. This page explains the idea of
Virtual Model Control, why there are always two mechanisms, and the four steps that lead from a
robot to its motor torques.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The idea

Suppose that a robot finger has to stay at a certain point. One way would be to attach a real spring
between the fingertip and that point. If the finger then moved too abruptly, a damper would calm it
down. Virtual Model Control does exactly this, except that the spring and the damper exist only in
the computer. At every instant the controller computes the forces they would exert, and the motors
apply them. The finger moves as if the spring were really there.

This has two advantages. The first is that every number in the controller has a physical meaning. A
stiffness is in N/m and a damping in N·s/m, so reasonable values are easy to guess, and they are
tuned like those of a real mechanism. The second is that springs and dampers only store and
dissipate energy. A controller made of them can give back to the robot only the energy it has
stored, and this is what keeps it well behaved when the robot touches something.

## Two mechanisms

In this library the robot and its controller are two separate mechanisms. Each of them has some
coordinates, and some components that act on these coordinates. Here is a finger, drawn once as the
robot and once as its controller:

```{code-cell} python
:tags: [remove-input]
from schematics import mechanism
mechanism.figure();
```

**The robot mechanism** describes the hardware. Its kinematics give the coordinates, which here are
the joint angles $\theta_1$ to $\theta_3$ and any point on the finger, such as the tip. Its
components are physical: the masses of the phalanges, gravity and, if the robot is soft, its own
stiffness and damping. It also knows how the motors move the joints.

**The controller** is a virtual mechanism attached to the same coordinates. In this example a spring
pulls the tip to a goal and a damper slows it down. Spiral springs keep each joint within its range,
and gravity compensation cancels the weight of the phalanges. A controller can also have moving
parts of its own, for example a virtual mass, called its virtual states.

The two never mix. In a simulation, the simulator moves the robot mechanism with its physical
components. The motor torques come only from the components of the controller. On the real robot,
the hardware simply takes the place of the simulator, and the controller stays the same.

## Four steps

```{code-cell} python
:tags: [remove-input]
from schematics import four_steps
four_steps.figure();
```

1. **Describe the robot.** `virtualmodelcontrol.robots` contains ready-made ones, and new ones can
   be described.
2. **Attach the virtual elements.** Create a `vmc.Mechanism` for the controller, and add springs,
   dampers and other components to it.
3. **Compile.** `vmc.compile` turns the two mechanisms into one fast function, which takes the
   angles and the speeds of the motors and returns their torques. It uses
   [CasADi](https://web.casadi.org), a library that builds such functions and computes their exact
   derivatives.
4. **Run.** `vmc.VMCController` calls this function at every control step. What it controls is
   called the plant. The plant can be a simulator built from the robot mechanism
   (`vmc.sim.ModelPlant`), or the real robot.

## Where to go next

The best way to continue is [A first controller](first-controller.md), which goes through these four
steps with a soft arm. The other tutorials can be read in any order:

- [Coordinates](coordinates.md) shows where an element can be attached, and
  [Components](components.md) which elements there are.
- [Parameters](parameters.md) explains which numbers can change while the robot runs.
- [Build a robot](build-a-robot.md) explains how to describe a new robot.
- [Energy and passivity](energy.md) follows the energy through a run.
- [Virtual Model Control](../concepts/vmc.md) and [Passivity](../concepts/passivity.md) contain the
  equations behind this page.
- [How the library is organized](../concepts/library.md) is a map of the code, and the
  [glossary](../concepts/conventions.md) explains the terms.
