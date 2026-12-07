---
file_format: mystnb
kernelspec:
  name: python3
keywords: motors, breakaway, stiction
---

# Friction compensation

A real motor doesn't move until the torque is large enough to overcome its static friction. This is
called the breakaway torque. If a virtual spring pulls with less than that, the joint stays where it
is, and the robot stops before it reaches its goal.

To correct this, an output stage can add a small torque in the direction of the command while the
motor is at rest. The library does it with an output stage called `FrictionCompensation`. This
tutorial shows what the stage does, how to choose its numbers, and why there is no model of friction
in the library. The stage has to be turned on explicitly, because it adds energy to the robot.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## The stage

`FrictionCompensation(max_torque, velocity, width=0)` takes the command $u$ of each motor and sends
instead

$$
u + \hat F \, e^{-(\dot\theta / v)^2} \, \sigma(u),
$$

Here $\hat F$ is `max_torque`, in N·m, and it is the added torque. $\dot\theta$ is the speed of the
motor, and $v$ is the `velocity`, in rad/s, above which the compensation disappears. $\sigma(u)$ is
the sign of the command. With a `width` $w$, in N·m, it becomes the smooth sign
$u / \sqrt{u^2 + w^2}$. A plot makes this clearer:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.control import FrictionCompensation

F_hat, v, w = 0.03, 0.03, 0.01  # [N·m], [rad/s], [N·m]
u = np.linspace(-0.06, 0.06, 601)  # commands of one motor [N·m]

def sent(stage, rate):
    meas = vmc.Signals(0.0, motor_position=np.zeros_like(u),
                       motor_velocity=np.full_like(u, rate))
    return stage(u, meas)

sign = FrictionCompensation(F_hat, v)
smooth = FrictionCompensation(F_hat, v, width=w)

fig, ax = plt.subplots()
ax.plot(u, sent(sign, 0.0), label="sign, at rest")
ax.plot(u, sent(smooth, 0.0), "--", label="smooth, at rest")
ax.plot(u, sent(sign, 3 * v), ":", label=r"moving at $3v$")
ax.set_xlabel(r"command $u$ [N$\cdot$m]")
ax.set_ylabel(r"sent [N$\cdot$m]")
ax.legend(loc="upper left", fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
at_rest = sent(sign, 0.0) - u
assert np.allclose(at_rest[u > 1e-9], F_hat) and np.allclose(at_rest[u < -1e-9], -F_hat)
assert (abs(sent(smooth, 0.0) - u) < F_hat).all()  # the smooth sign: never all of it
left = float(abs(sent(sign, 3 * v) - u).max())
assert np.isclose(left, F_hat * np.exp(-9))
glue("F_hat", F_hat, display=False)
glue("w", w, display=False)
glue("left", left, display=False)
```

Look first at the solid line. At rest, the stage adds the whole $\hat F$ = {glue:text}`F_hat:.2f`
N·m to any command, however small. So there is a jump at $u = 0$, and near the goal, where the
command keeps changing sign, the motor would be pushed back and forth. The smooth sign solves this.
It adds only a part of $\hat F$ to the commands smaller than $w$ = {glue:text}`w:.2f` N·m.

The dotted line is a motor that is already moving, at three times $v$. Here the stage adds less than
{glue:text}`left:.0e` N·m. It helps the motor to start, and then leaves it alone.

The stage is passed to the controller with `VMCController(output=...)`, and it is applied after the
torques of the virtual elements have been computed (see [The loop](first-controller.md#the-loop)).

## Why there is no friction model

In the recorded motion of a robot, friction and damping look almost the same, because both resist
the motion. Telling them apart takes runs at many different speeds, including very slow ones. The
runs that people record to identify a robot rarely contain them.

So the library doesn't try. In a [fit of the parameters of a robot](fit.md), the damping and the
stiffness include the effect of friction. Simulations and plans have no friction at all. For the
same reason, a plan refuses the compensation, which would push against a friction that isn't there:

```{code-cell} python
from virtualmodelcontrol import optimization as opt
from virtualmodelcontrol.models import Direct, JointSpace

robot = vmc.Mechanism("robot", model=JointSpace(1, unit="rad"),
                      actuation=Direct())
q = robot.joint(0)
robot.add("inertia", vmc.Inertance(q, 1.0))  # [kg·m²]
ctrl = vmc.Mechanism("ctrl")
ctrl.add("spring", vmc.LinearSpring(q - vmc.Ref("goal", 1, [1.0]), 1.0))
system = vmc.VirtualMechanismSystem(robot, ctrl)
try:
    opt.Problem(system, output=[smooth])
except ValueError as error:
    print(error)
```

```{code-cell} python
:tags: [remove-cell]
try:
    opt.Problem(system, output=[smooth])
    raise AssertionError("a plan took the compensation")
except ValueError as error:
    assert "FrictionCompensation has no symbolic form" in str(error)
```

This choice is safe, because friction only removes energy. If a controller is passive on the model,
it is also passive on the robot. The price is that a simulated robot reaches its goal where the real
one might stop a little before.

## Choosing the numbers

**The torque $\hat F$** should be smaller than the breakaway torque $F_b$, which has to be measured.
Put the robot in a pose where the motor carries little load. Starting from rest, raise the command
slowly and write down the torque at which the encoder first moves. Do it in both directions and keep
the smaller value. Then start with $\hat F = 0.6\,F_b$. If the robot still stops too early and
doesn't vibrate, it can go up to $0.8\,F_b$. Above $F_b$ the motor vibrates around its goal, because
the measured speed arrives a little late and the stage keeps pushing a motor that has already
started.

**The velocity $v$** depends on how well the speed is measured. Use one or two steps of the sensor,
so that a motor at rest is recognized as such. A Dynamixel measures the speed in steps of 0.229 rpm,
which is {glue:text}`step:.3f` rad/s.

**The width $w$** depends on the acceptable error. Multiply it by the stiffness of the virtual
spring at the motor. For example, 0.6 N·m/rad and 1° give {glue:text}`w_example:.3f` N·m. With a
larger width the motor vibrates less, but it stops a little farther from the goal.

```{code-cell} python
:tags: [remove-cell]
step = 0.229 * 2 * np.pi / 60  # [rad/s]
glue("step", float(step), display=False)
glue("w_example", float(0.6 * np.radians(1.0)), display=False)
rate = np.linspace(0.0, 5 * v, 10001)
power = F_hat * rate * np.exp(-((rate / v) ** 2))  # what the stage adds at each speed [W]
bound = F_hat * v / np.sqrt(2 * np.e)
assert abs(power.max() - bound) < 1e-9
glue("power_mW", float(1e3 * bound), display=False)
```

How much energy does this add? Very little. The power for each motor is at most
$\hat F v / \sqrt{2e}$, which is the maximum of $\hat F |\dot\theta| e^{-(\dot\theta/v)^2}$. With
the numbers above, this is {glue:text}`power_mW:.2f` mW.

## On the robot

For the ADAPT finger and hand the stage is ready, in `adapt.output_stage()` and
`adapt.hand_output_stage()`. Both are followed by a limit on the torque. Their numbers are in
`adapt.COMPENSATION` and `adapt.HAND_COMPENSATION`. They are passed to the controller with
`output=`:

```{code-cell} python
from virtualmodelcontrol.robots import adapt

finger = adapt.finger()
ctrl = vmc.Mechanism("ctrl")
goal = vmc.Ref("theta_ref", 3, [0.4, 0.4, 0.4])  # [rad]
angles = adapt.joint_angles(finger)
ctrl.add("hold", vmc.LinearSpring(angles - goal, 0.6 * np.eye(3)))
compiled = vmc.compile(vmc.VirtualMechanismSystem(finger, ctrl))
controller = vmc.VMCController(compiled, output=adapt.output_stage())

meas = vmc.Signals(0.0, motor_position=np.zeros(2),
                   motor_velocity=np.zeros(2))
controller.reset(0.0, meas)
command = controller.step(0.0, meas)
command["law_torque"], command["motor_torque"]
```

```{code-cell} python
:tags: [remove-cell]
law, motor = (np.asarray(command[k], dtype=float) for k in ("law_torque", "motor_torque"))
F_finger = adapt.COMPENSATION[0]
assert np.allclose(motor - law, F_finger * np.sign(law))
glue("F_finger", float(F_finger), display=False)
glue("F_hand", float(adapt.HAND_COMPENSATION[0]), display=False)
```

The first array is what the virtual elements ask for, and the second is what is sent to the motors.
Since the finger is at rest, each motor receives {glue:text}`F_finger:.2f` N·m more. The stage of
the hand adds {glue:text}`F_hand:.1f` N·m.

## While holding an object

Be careful when the robot holds something. A finger that presses on an object is at rest, so the
stage adds its torque, and the finger presses harder than requested. For grasps there is another
stage, `Slip`. It sends short pulses in both directions, strong enough to keep the motors from
sticking but with an average of zero, so the grip doesn't change on average. It is explained in
[Slip](slip.md).

## Before 2.0.0

Up to version 1.6.0 the library did have a model of static friction. It was removed in 2.0.0, for
the reasons above. Code written for an earlier version is updated like this:

- Remove `StaticFriction`, `Efficiency(friction=)`, `adapt.finger_friction()` and
  `adapt.hand_friction()`.
- Fit the efficiency and the damping without `friction=True`, in `fit_efficiency` and
  `fit_stiffness_damping`.
- Replace `StaticFrictionCompensation` with a `FrictionCompensation` that has a `width`.
- Rename `adapt.FRICTION` to `adapt.COMPENSATION`, and `adapt.HAND_FRICTION` to
  `adapt.HAND_COMPENSATION`. The finger now compensates less than before, so that it stays below the
  breakaway torque of its motors.
