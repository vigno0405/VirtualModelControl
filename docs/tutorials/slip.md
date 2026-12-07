---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, pulses, stiction, friction, breakaway
---

# Slip

In this tutorial we add the `Slip` output stage to a grasp: short torque pulses, a little above
the torque at which a motor at rest starts to turn, that keep the motors from sticking while the
hand holds an object. We look at the pulses, see why they are pulses and not a sine, bound the
energy they add, and check that they leave the grip unchanged on average.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Why the motors need it

A motor at rest does not turn until its torque exceeds its breakaway torque $F_b$, its static
friction. While the hand holds an object the motors barely move, so they stick: the force a
finger presses with is then whatever it was when the motor stopped, give or take $F_b$, and no
longer what the template asks for. The compensation of [Friction](friction.md) adds a constant
torque in the direction of the command. For a grasp that is a bias: at rest every finger presses
harder by that torque over its lever arm.

`Slip` adds pulses instead. During the first 20 ms of every 0.2 s it adds $f F_b$ to each
motor's torque, during the first 20 ms of the second half it subtracts $f F_b$, and in between it
adds nothing. Each pulse is large enough to unstick the motor, $f$ = 1.5 by default, and the two
cancel over a period, so the template's force stays the average.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.control import Slip, TorqueLimit
from virtualmodelcontrol.robots import adapt

hand = adapt.hand_map()
print(hand.breakaway.value)  # [N·m], one per motor
slip = Slip(hand.breakaway.value)
```

The ADAPT hand map assumes 0.045 N·m for all 13 motors, the spread motor included, until each
is measured. Here is one motor's pulse over its first 4 s, and over two periods once it has
ramped in:

```{code-cell} python
t = np.arange(0.0, 4.0, 1e-4)  # [s]
pulse = np.array([slip.offset(x)[0] for x in t])  # [N·m]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
ax1.plot(t, 1000 * pulse, lw=0.6)
ax1.set_xlabel("time [s]")
ax1.set_ylabel("pulse [mN m]")
late = (t >= 3.6) & (t < 4.0)
ax2.plot(t[late], 1000 * pulse[late])
ax2.set_xlabel("time [s]");
```

The pulses grow linearly over the first 3 s (`ramp`), so that a grasp does not start with a
jolt.

## Why pulses and not a sine

To unstick a motor, the torque must exceed $F_b$, so what matters is the peak. At the same peak, a
pulse train puts less into the slow motion of the finger than a sine at the same period would.
Its fundamental, the part at 5 Hz that a finger follows, and its RMS, which heats the motor, are
smaller:

```{code-cell} python
period = 0.2  # [s]
t = np.arange(0.0, period, 1e-5)
unit = Slip(1.0, factor=1.0, ramp=0.0)  # peak 1
pulses = np.array([unit.offset(x) for x in t])
sine = np.sin(2 * np.pi * t / period)  # peak 1
for name, x in (("pulses", pulses), ("sine", sine)):
    fundamental = 2 * abs(np.mean(x * np.exp(-2j * np.pi * t / period)))
    rms = np.sqrt(np.mean(x**2))
    print(f"{name:6s} fundamental {fundamental:.2f}, RMS {rms:.2f}")
```

```{code-cell} python
:tags: [remove-cell]
f_p = 2 * abs(np.mean(pulses * np.exp(-2j * np.pi * t / period)))
assert abs(f_p - 0.39) < 0.01 and abs(np.sqrt(np.mean(pulses**2)) - 0.45) < 0.01
```

So the pulses shake a finger 2.5 times less at 5 Hz than a sine with the same peak, and heat the
motor less.

## The energy they add

The pulses are a torque source outside the template's energy tank. They are bounded, so the
energy they can put in is too. A torque $\tau$ on a motor whose rotation is damped by $c$ gives it
the power $\tau \dot\theta - c\dot\theta^2 \le \tau^2/(4c)$, so over one period, two pulses of
duration $w$,

$$
E \le \frac{(f F_b)^2\, 2w}{4c} .
$$

```{code-cell} python
f, F_b, w = 1.5, 0.045, 0.02  # [-], [N·m], [s]
c = 0.01  # [N·m·s/rad], the motors' damping in these simulations
E = (f * F_b) ** 2 * 2 * w / (4 * c)
print(f"at most {1000 * E:.1f} mJ per period")
```

The damping takes it out again within the period. The pulses do not accumulate.

## A 5 Hz wobble

The pulses repeat at 5 Hz. A light finger held by a soft contact spring can follow them and
wobble at 5 Hz. More damping on the finger would steady it, but damping fights the pulses
themselves, which must make the motor move to unstick it. So keep the template's damping low: the
families have 0.3 N·s/m on the distance to the object. On another system up to about 5 N·s/m
worked; only a test on your robot tells where its limit is.

## Where it goes among the stages

Output stages apply in order. `Slip` comes after the law and after a `TensionFloor` (on robots
whose tendons only pull and use one; the ADAPT hand does not), and before `TorqueLimit`, so that
the limit still holds:

law, `TensionFloor`, `Slip`, `TorqueLimit`.

On the ADAPT hand, for a grasp, it replaces the friction compensation of
`adapt.hand_output_stage()`:

```{code-cell} python
stages = [Slip(hand.breakaway.value), TorqueLimit(adapt.HAND_TORQUE_LIMIT)]
```

## A grasp with Slip

The simulated hand has no static friction, so it cannot show the motors unsticking. It can show
that the pulses leave the grip unchanged on average: the tripod of
[your first grasp](first-grasp.md), with the stages above.

```{code-cell} python
from delay import Delayed

robot = adapt.add_dynamics(adapt.hand(), damping=0.01)
hand = adapt.hand_map(robot)
ball = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}
template = vmc.grasp.compile("precision_pad", hand, ball,
                             vf2=["index", "middle"])
center = template.params["pose.position"].value
for name, site in hand.sites.items():
    pad = robot.point(site.site, offset=site.offset)
    gap = vmc.SphereDistance(pad, center, 0.02 + site.skin)
    robot.add(f"ball.{name}", vmc.ContactSpring(gap, 3000.0))
system = vmc.VirtualMechanismSystem(robot, template.mechanism)
compiled = vmc.compile(system)
inner = vmc.VMCController(compiled, output=stages)
controller = vmc.grasp.PhaseController(inner, template, duration=1.5)
dt = 1 / 330
plant = Delayed(vmc.sim.ModelPlant(robot), hand.loop_delay.value, dt)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=dt), T=6.0)
```

```{code-cell} python
kin = vmc.Kinematics(robot)
rows = log.arrays()
time = rows["t"].ravel()
site = hand.sites["index.tip"]
tips = [kin.position(q, site.site, offset=site.offset) for q in rows["q"]]
gap = 0.02 + site.skin - np.linalg.norm(np.array(tips) - center, axis=1)
force = 3000.0 * np.maximum(gap, 0.0)  # [N]
fig, ax = plt.subplots()
ax.plot(time, force, lw=0.8, label="index pad")
ax.axhline(template.forces()["index.tip"], color="k", ls=":",
           label="template")
ax.set_xlabel("time [s]")
ax.set_ylabel("contact force [N]")
ax.legend(fontsize=12);
```

```{code-cell} python
:tags: [remove-cell]
held = time > 4.0
mean = float(force[held].mean())
assert abs(mean - template.forces()["index.tip"]) < 0.05 * template.forces()["index.tip"], mean
from myst_nb import glue
glue("slip_mean", mean, display=False)
glue("slip_ripple", float(force[held].max() - force[held].min()), display=False)
```

Once the pulses have ramped in, the force swings over {glue:text}`slip_ripple:.2f` N around a
mean of {glue:text}`slip_mean:.3f` N, the template's force. This is the worst case: the
simulated motors have no static friction, so each pulse moves the finger by its full size, and
the finger even leaves the ball for a moment in every period. On the robot, friction takes up the
breakaway torque $F_b$ of each pulse, and only the excess, $(f - 1) F_b$, moves the motor. That
small motion is what keeps the motors from sticking. If the robot's fingers wobble visibly, lower
$f$.

## Next

[Phases](phase.md) drives the grasp by hand, and [the families on ADAPT](../examples/grasp-families.md)
shows what each family can hold.
