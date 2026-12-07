---
file_format: mystnb
kernelspec:
  name: python3
---

# Soft arms and assemblies

Not every robot is a chain of rigid links. This tutorial builds a soft arm that bends along its
whole length and is driven by tendons, with its mass distributed along it. Then it shows how to
mount one part on another, for example a gripper on an arm. At the end, the controller of the soft
arm is connected to the real motors.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.models import SerialChain
```

## Other kinds of robots

The model of a soft arm is `PCC`, which stands for piecewise constant curvature. It assumes that
each segment bends as an arc of a circle. The tendons are described by a `TendonTransmission`, which
needs their angles around the arm and the radius of the spools:

```{code-cell} python
from virtualmodelcontrol.models import PCC, TendonTransmission

third = 2 * np.pi / 3  # three tendons, evenly around the arm [rad]
tendon_angles = [[0, third, -third],  # the angles of each segment's tendons
                 [np.pi / 3, np.pi, -np.pi / 3]]  # the second one is turned
soft = vmc.Mechanism(
    "soft", model=PCC([0.2, 0.2], 0.03),  # lengths, section radius [m]
    actuation=TendonTransmission(tendon_angles, 0.003))  # spool radius [m]
soft.actuation.motor_sizes(soft.space)  # motor angles, motor rates
```

Here the radius of the section is a number, and each segment has its own copy of it. To share it
between the two segments, create a `Param` and give it to both. When it changes, by hand or in an
optimization, both segments change together:

```{code-cell} python
radius = vmc.Param("radius", 0.03, unit="m", scope="design")
shared = PCC([0.2, 0.2], radius)  # one radius for both sections
shared.params["seg1.d"] is shared.params["seg2.d"]
```

The arm doesn't have a mass yet. `soft.add_mass_along(name, mass, s0, s1, n)` spreads a mass evenly
between two points of the arm, and the library approximates it with $n$ point masses. It places them
at the nodes of the Gauss-Legendre quadrature, so very few masses are enough.

How many are enough? The test bends the arm by 1.2 rad in total, computes the height of its center
of mass, and looks at the error with more and more masses:

```{code-cell} python
# a bend of 0.018 m over the section radius 0.03 m is 0.6 rad per segment
q_bent = np.array([0.018, 0, 0, 0.018, 0, 0])
kin_soft = vmc.Kinematics(soft)

def moment(n):
    """The mass times the height of its center [kg·m], with n masses."""
    rod = vmc.Mechanism("rod", model=soft.model)
    names = rod.add_mass_along("rod", 1.0, 0.0, 1.0, n)
    parts = [rod.components[k] for k in names]

    def height(c):
        return kin_soft.position(q_bent, float(c.coord.s.value))[2]

    return sum(float(c.mass.value) * height(c) for c in parts)

counts = np.arange(1, 9)
fine = moment(64)
mistake = [abs(moment(n) - fine) / fine for n in counts]
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

assert mistake[0] > 1e-2 and mistake[3] < 1e-8
glue("one_mass", float(100 * mistake[0]), display=False)
glue("four_masses", float(mistake[3]), display=False)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
ax.semilogy(counts, np.maximum(mistake, 1e-16), "o-")
ax.set_xlabel("masses $n$")
ax.set_ylabel("error of the center's height");
```

With one mass the error is {glue:text}`one_mass:.0f` %, while with four it is already as small as
{glue:text}`four_masses:.0e`.

There are three more models:

- A `JointSpace` model knows only the joints of the robot and nothing of its shape. The turtle uses
  it, because its controller acts directly on the cranks with `robot.joint(i)`.
- A `LinearCoupling` lets one motor move several joints.
- An `Assembly` mounts parts on a base or on each other, like the hand on the flange of the UR5.

In an assembly, each part has a position and a rotation. They are in the base frame, or in the frame
of a named site of another part. In that case the part moves together with that site. This puts a
small gripper with one motor on the tip of an arm with two links:

```{code-cell} python
from virtualmodelcontrol.models import Assembly, LinearCoupling

gripper = LinearCoupling(SerialChain(
    ["revolute", "revolute"], axes=[[0, 0, 1]] * 2,
    points=[[0, 0, 0], [0.05, 0, 0]], sites={"tip": (2, [0.09, 0, 0])},
), [[1.0], [0.5]])  # one motor; the second joint turns half as much
two_link = SerialChain(
    ["revolute", "revolute"], axes=[[0, 0, 1]] * 2,
    points=[[0, 0, 0], [0.30, 0, 0]], sites={"tip": (2, [0.55, 0, 0])})
both = Assembly({  # name: (model, position [m], rotation [rad], parent)
    "arm": (two_link, (0, 0, 0), (0, 0, 0)),
    "gripper": (gripper, (0, 0, 0), (0, 0, 0), "arm/tip"),  # on the tip
})
vmc.Kinematics(both).position([0.0, 0.0, 0.3], "gripper/tip")  # [m]
```

The motors of an assembly are those of its parts, one after the other. If a part has no motors, like
a body that floats, tell `assembly.stacked_actuation` with `models.Passive(nv)`. It takes a
dictionary with the actuation of each part. [Crawl with a flywheel](crawl.md) builds a crawling
robot in this way.

For a robot that doesn't fit any of these models, a new one can be written, as shown in [Extend the
library](extend.md).

## Take the soft arm to the robot

The last step controls the soft arm. A spring pulls its tip to a goal, as usual. On the real robot,
read the motors at every control period and call `step`. For this arm the motors are those of the
tendons, so `step` takes their angles and speeds, and returns a torque for each tendon:

```{code-cell} python
ctrl = vmc.Mechanism("ctrl")
tip = soft.point(s=1.0)
ctrl.add("reach", vmc.LinearSpring(tip - [0.05, 0.0, 0.3], 100.0))
ctrl.add("damp", vmc.LinearDamper(tip, 2.0))
system = vmc.VirtualMechanismSystem(soft, ctrl)
controller = vmc.VMCController(vmc.compile(system))

n_angles, n_rates = soft.actuation.motor_sizes(soft.space)
reading = vmc.Signals(0.0, motor_position=np.zeros(n_angles),
                      motor_velocity=np.zeros(n_rates))
controller.reset(0.0, reading)  # start from the first reading
controller.step(0.0, reading)["motor_torque"]  # [N·m], one per tendon
```
