---
file_format: mystnb
kernelspec:
  name: python3
keywords: bimanual, Helyx, hold
---

# Two arms: squeeze an object

How can two arms hold something together? In this example one virtual spring connects the tips of
two soft arms, and they squeeze an object between them. Then the force is chosen, and each arm
adapts its own spring until it is right.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The robot

`bimanual.arms` builds two Helyx arms that stand next to each other and point up. They are like the
arm of the [soft-arm example](soft-arm.md), but their first segment is longer (29, 14.5 and 14.5
cm). For the library the two are one robot. Its configuration contains first the $\Delta$ of the
right arm and then that of the left arm, and the motors are in the same order.

```{code-cell} python
:tags: [remove-input]
from schematics import bimanual as schematic
schematic.figure();
```

The origin of the frame is in the middle between the two bases, and $z$ points up. The tendons of
each arm are placed as in the [soft-arm example](soft-arm.md). The motors of the left arm are the
last nine, from 9 to 17. These are the main parameters of the model:

```{code-cell} python
:tags: [remove-input]
import numpy as np
from myst_nb import glue
from schematics import params
from virtualmodelcontrol.robots import bimanual

for name in ("EFFICIENCY", "ENCODER_SIGN", "CONTROL_RATE", "TORQUE_OFFSET",
             "PRETENSION_WEIGHTS", "TORQUE_LIMIT"):
    glue(name, float(getattr(bimanual, name)), display=False)
glue("threshold", float(np.degrees(bimanual.PRETENSION_THRESHOLD)), display=False)
params.table(bimanual.add_dynamics(bimanual.arms()), {
    "right.seg1.L0": "rest length of segment 1 (also `seg2`, `seg3`, and the left arm's)",
    "right.mount.position": "base of the right arm in the frame (also `left.mount.position`)",
    "right.efficiency.c1": "linear coefficient of the delivered over commanded motor torque "
    "(also `left.efficiency.c1`)",
    "gravity": "gravity in the frame: the arms point up",
    "right_m1.mass": "mass of the right arm's segment 1, lumped at its middle",
    "right_stiffness.stiffness": "stiffness of the right arm in $\\Delta$, one value per axis",
    "left_stiffness.stiffness": "stiffness of the left arm in $\\Delta$",
    "right_damping.damping": "damping of the right arm in $\\Delta$, one value per axis",
    "left_damping.damping": "damping of the left arm in $\\Delta$",
})
```

The stiffness and the damping were identified on the real arms, and only the simulator uses them.
That identification used the torques that were sent to the motors, so the losses in the tendons are
already included, and the efficiency of the simulated arms is 1.

The real efficiency of the tendons, measured with a load cell, is {glue:text}`EFFICIENCY:.2f`
(`bimanual.EFFICIENCY`). It matters for the force that the real arms exert.
[Efficiency](../concepts/efficiency.md) explains when to use it.

The real arms need a few more things. The encoders follow the sign convention of the library
(`bimanual.ENCODER_SIGN` is {glue:text}`ENCODER_SIGN:+.0f`), and the controller runs at
{glue:text}`CONTROL_RATE:.0f` Hz. They also need `bimanual.output_stage()`, which is left out in the
simulation. It does three things:

- it adds {glue:text}`TORQUE_OFFSET:.2f` N·m to every command;
- it stops a motor softly, with {glue:text}`PRETENSION_WEIGHTS:.2f` N·m/rad, when it has released
  its tendon by more than {glue:text}`threshold:.0f`°;
- it limits the torques to ±{glue:text}`TORQUE_LIMIT:.1f` N·m.

The dimensions of the arms can be different. They are given as arguments, either one value for both
arms or a dictionary with one for each. As an example, here the segments are 30, 15 and 15 cm long,
and the bases are 30 cm apart instead of 25 cm. The code only prints where the tips are, and the
rest of the page uses the default arms:

```{code-cell} python
import numpy as np
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import bimanual

pair = bimanual.arms(lengths=(0.3, 0.15, 0.15),  # [m], both arms
                     base_positions={"right": (0.15, 0.0, 0.0),
                                     "left": (-0.15, 0.0, 0.0)})
kin = vmc.Kinematics(pair)
[kin.position(np.zeros(18), (arm, 1.0)) for arm in bimanual.ARMS]  # tips
```

## Squeeze an object

An object that is 10 cm wide is between the tips. In the simulation it is a
[contact](../tutorials/contact.md), which means a spring that pushes the tips apart when they are
closer than 10 cm, and otherwise does nothing. It belongs to the robot, so the controller doesn't
know about it.

```{code-cell} python
:tags: [remove-output]
arms = bimanual.add_dynamics(bimanual.arms())
right, left = arms.point("right", s=1.0), arms.point("left", s=1.0)
distance = vmc.Norm(right - left)  # between the tips [m]
width, k_object = 0.10, 200.0  # [m], [N/m]
arms.add("object", vmc.ContactSpring(distance - width, k_object))
```

The controller is very simple. A spring pulls the two tips together, a damper next to it slows them
down, and gravity compensation cancels the weight of the arms.

```{code-cell} python
K = 20.0  # [N/m]
ctrl = vmc.Mechanism("ctrl")
ctrl.add("squeeze", vmc.LinearSpring(distance, K))
ctrl.add("damp", vmc.LinearDamper(distance, 1.0))  # [N·s/m]
ctrl.add("gravity", vmc.GravityCompensation(arms))

system = vmc.VirtualMechanismSystem(arms, ctrl)
controller = vmc.VMCController(vmc.compile(system))
plant = vmc.sim.ModelPlant(arms)
clock = vmc.sim.SimClock(dt=1 / bimanual.CONTROL_RATE)
log = vmc.sim.run(plant, controller, clock, T=2.0)
```

The plots show the distance between the tips, the force of the spring, and the force on the object:

```{code-cell} python
import matplotlib.pyplot as plt
from virtualmodelcontrol import viz

kin = vmc.Kinematics(arms)
rows = log.arrays()

def tips(q):
    return kin.position(q, ("right", 1.0)), kin.position(q, ("left", 1.0))

d = np.array([np.linalg.norm(a - b) for a, b in map(tips, rows["q"])])
on_object = k_object * np.maximum(width - d, 0.0)  # [N]

fig, (top, bottom) = plt.subplots(2, 1, figsize=(4.8, 6.0), sharex=True)
top.plot(rows["t"], 100 * d)
top.axhline(100 * width, color=viz.PALETTE[1], ls="--", label="object")
top.set_ylabel("tip distance [cm]")
top.legend()
bottom.plot(rows["t"], K * d, label="spring")
bottom.plot(rows["t"], on_object, label="on the object")
bottom.set_xlabel("time [s]")
bottom.set_ylabel("force [N]")
bottom.legend();
```

```{code-cell} python
:tags: [remove-cell]
t = rows["t"].ravel()
assert (d <= width).any(), "the tips never reach the object"
glue("touch", float(t[np.argmax(d <= width)]), display=False)
glue("spring", float(K * d[-1]), display=False)
glue("squeeze", float(on_object[-1]), display=False)
```

The tips touch the object after {glue:text}`touch:.2f` s and stop there. The spring pulls with
{glue:text}`spring:.2f` N, but the object feels only {glue:text}`squeeze:.2f` N. The rest is needed
to keep the soft arms bent. A stiffer spring squeezes harder.

## Hold it with a chosen force

With one spring, the force can't be chosen directly. It depends on how much the arms resist. The
next controller is different. Each arm gets its own spring, which pulls its tip towards a goal on
the object, and a [force tracking law](../tutorials/force.md) moves this goal until the force is the
desired one.

The right arm pushes towards $-x$ and the left one towards $+x$. At the beginning the goals are on
the two faces of the object, 5 cm from the middle, at the height of the tips at rest.

```{code-cell} python
from virtualmodelcontrol.adaptation import ForceTracking
from virtualmodelcontrol.estimation import ContactForce

push = {"right": np.array([-1.0, 0.0, 0.0]),  # each arm pushes
        "left": np.array([1.0, 0.0, 0.0])}  # towards the other
height = kin.position(np.zeros(18), ("right", 1.0))[2]  # the tips at rest
grip = vmc.Mechanism("grip")
for arm, x in (("right", 0.05), ("left", -0.05)):  # on the object's faces
    tip = arms.point(arm, s=1.0)
    goal = vmc.Ref(f"goal_{arm}", 3, value=[x, 0.0, height])
    grip.add(arm, vmc.LinearSpring(tip - goal, 30.0))  # [N/m]
    grip.add(f"damp_{arm}", vmc.LinearDamper(tip, 2.0))
grip.add("gravity", vmc.GravityCompensation(arms))
grip_system = vmc.VirtualMechanismSystem(arms, grip)
compiled = vmc.compile(grip_system)
```

To do this, each arm has to know how hard it is pushing. There are two possibilities. In the first
there is a sensor on the object, and both arms read it. In the second there is no sensor, and each
arm estimates its own force from the model of the arms, without knowing about the object.

The laws start after 1.5 s, when the arms are already in contact. The function `hold` returns the
time, the force on the object, the force that the right arm thinks it is applying, and the level of
the tank, which is used later:

```{code-cell} python
wanted = 1.0  # [N]

def hold(sensor, level=None, step=0.01):
    controller = vmc.VMCController(compiled)
    if level is not None:  # run through a tank of this many joules
        controller = vmc.control.Tank(controller, level=level)
    model = bimanual.add_dynamics(bimanual.arms())  # no object
    law, estimate = {}, {}
    for arm in bimanual.ARMS:
        site = (arm, 1.0)
        law[arm] = ForceTracking(controller, site, f"grip.{arm}.goal_{arm}",
                                 push[arm], max_force_step=step)  # [N]
        estimate[arm] = ContactForce(controller, site, push[arm],
                                     robot=model)
    plant = vmc.sim.ModelPlant(arms)
    dt, log = 1 / bimanual.CONTROL_RATE, []
    for _ in range(int(5.0 / dt)):
        plant.write(controller.step(plant.t, plant.read()))
        a, b = (kin.position(plant.q, (arm, 1.0)) for arm in bimanual.ARMS)
        true = k_object * max(0.0, width - np.linalg.norm(a - b))  # [N]
        for arm in bimanual.ARMS:
            told = true * push[arm] if sensor else estimate[arm](controller)
            if plant.t > 1.5:
                law[arm].step(controller, told, wanted * push[arm])
        believed = estimate["right"](controller) @ push["right"]
        tank = getattr(controller, "level", 0.0)  # [J]
        log.append((plant.t, true, believed, tank))
        plant.advance(dt)
    return np.array(log)

with_sensor, without = hold(sensor=True), hold(sensor=False)
```

```{code-cell} python
:tags: [remove-input]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(4.8, 6.0))
for ax in (top, bottom):
    ax.plot(without[:, 0], without[:, 1], label="estimates only")
    ax.plot(with_sensor[:, 0], with_sensor[:, 1], "--", label="sensor on the object")
    ax.axhline(wanted, color="0.5", linestyle=":", label="wanted")
    ax.set_ylabel("force on the object [N]")
top.legend(loc="lower right")
bottom.set_xlim(4.0, 5.0)  # the last second
bottom.set_ylim(0.9, 1.1)
bottom.set_xlabel("time [s]");
```

```{code-cell} python
:tags: [remove-cell]
late = slice(-500, None)
blind, sensed = without[late, 1], with_sensor[late, 1]
assert abs(blind.mean() - wanted) < 0.02 and abs(sensed.mean() - wanted) < 0.02
half = hold(sensor=True, step=0.005)[late, 1]
assert 0.35 < np.ptp(half) / np.ptp(sensed) < 0.65  # the ripple follows the step
glue("grip_blind", float(blind.mean()), display=False)
glue("grip_sensed", float(sensed.mean()), display=False)
glue("grip_ripple_blind", float(np.ptp(blind)), display=False)
glue("grip_ripple_sensed", float(np.ptp(sensed)), display=False)
glue("grip_ripple_half", float(np.ptp(half)), display=False)
glue("grip_believed", float(without[late, 2].mean()), display=False)
```

The desired force is 1 N. The object feels {glue:text}`grip_blind:.2f` N when the arms use their
estimates, and {glue:text}`grip_sensed:.2f` N with the sensor. With the estimates the force is
practically constant (it varies by {glue:text}`grip_ripple_blind:.0e` N). With the sensor there is a
small ripple of {glue:text}`grip_ripple_sensed:.3f` N. It is proportional to `max_force_step`, which
is 0.01 N by default. With half of it, the ripple is {glue:text}`grip_ripple_half:.3f` N.

The estimate of the right arm, {glue:text}`grip_believed:.2f` N, is also correct. But this is
because in the simulation the model is perfect. On a real robot, a wrong mass would give a wrong
force, as shown in [Estimate a contact force](../tutorials/force-estimates.md).

When a law moves a goal into the object, it stretches the spring and so adds energy. A
[tank](../tutorials/energy.md) can limit this. The laws accept it in place of the controller. The
test uses 0.2 J, and then an empty tank:

```{code-cell} python
funded, empty = hold(False, level=0.2), hold(False, level=0.0)
```

```{code-cell} python
:tags: [remove-cell]
start = int(1.5 * bimanual.CONTROL_RATE)  # when the laws start
assert abs(funded[late, 1].mean() - wanted) < 0.02 and empty[late, 1].mean() < 0.5 * wanted
glue("tank_funded", float(funded[late, 1].mean()), display=False)
glue("tank_empty", float(empty[late, 1].mean()), display=False)
glue("tank_given", float(empty[start, 3]), display=False)
glue("tank_left", float(funded[-1, 3]), display=False)
```

With 0.2 J the object feels {glue:text}`tank_funded:.2f` N, and at the end there are still
{glue:text}`tank_left:.2f` J in the tank. The empty tank had collected only
{glue:text}`tank_given:.3f` J from the dampers while the arms were moving towards the object. This
isn't enough, and the force stops at {glue:text}`tank_empty:.2f` N.

## Animate

`viz.animate` can draw springs between the robot and fixed points, but this one is between the two
tips. So the function `draw` draws it, together with the object. At each frame it receives one row
of the log.

```{code-cell} python
:tags: [remove-output]
def draw(ax, row):
    a, b = tips(row["q"])
    center = (a + b) / 2
    ax.add_patch(plt.Circle((center[0], center[2]), width / 2,
                            color=viz.PALETTE[1], alpha=0.3))
    viz.draw_spring(ax, b, a)

viz.animate(arms, log, "two-arms.mp4", draw=draw)
```

```{video} two-arms.mp4
:caption: The spring between the tips (teal) closes the arms on the object (red) and squeezes it.
```
