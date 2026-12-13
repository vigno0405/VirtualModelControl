---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, pulses, stiction, friction, breakaway
---

# Slip

When a real hand holds an object, its motors hardly move, and friction makes them stick. The fingers
then don't press with the desired force. In this tutorial short pulses of torque keep the motors
free, using an output stage called `Slip`. The plots show what the pulses do, how much energy they
add, and whether they change the grip.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Why the motors need it

A motor at rest starts to turn only if its torque is larger than its breakaway torque $F_b$. During
a grasp this is a problem. If the motor stops a little too early, the finger keeps pressing with
whatever force it had at that moment, and the error can be as large as $F_b$.

[Friction compensation](friction.md) adds a constant torque in the direction of the command. This
isn't good for a grasp, because the fingers are at rest and would all press too hard.

`Slip` uses pulses instead. Every 0.2 s it gives each motor a short push in one direction and, half
a period later, one in the other direction. Each pulse lasts 20 ms and has the size $f F_b$, with
$f$ = 1.5. This is enough to free the motor. Since the two pulses cancel each other, the average
force stays the one of the template.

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

The breakaway torque of each motor of the ADAPT hand hasn't been measured yet, so the hand map uses
0.045 N·m for all 13. Here are the pulses of one motor, during the first 4 s and then in detail:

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

In the first 3 s the pulses grow gradually (`ramp` changes this), so the grasp doesn't start with a
jolt.

## Why pulses and not a sine

Why not a sine wave, which seems gentler? To free a motor, only the maximum of the torque matters.
With the same maximum, a sine shakes the finger much more. The comparison is between the part at 5
Hz, which is what the finger follows, and the RMS value, which is what heats the motor:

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

With the pulses the finger shakes 2.5 times less, and the motor stays cooler.

## The energy they add

The tank of the template doesn't pay for the pulses, so it is important to know how much energy they
can add. If a torque $\tau$ acts on a motor with the damping $c$, the power it gives is at most
$\tau \dot\theta - c\dot\theta^2 \le \tau^2/(4c)$. In each period there are two pulses of duration
$w$, so

$$
E \le \frac{(f F_b)^2\, 2w}{4c} .
$$

```{code-cell} python
f, F_b, w = 1.5, 0.045, 0.02  # [-], [N·m], [s]
c = 0.01  # [N·m·s/rad], the motors' damping in these simulations
E = (f * F_b) ** 2 * 2 * w / (4 * c)
print(f"at most {1000 * E:.1f} mJ per period")
```

This is very little, and the damping removes it within the same period. It doesn't accumulate.

## A 5 Hz wobble

A light finger on a soft spring may follow the pulses and tremble at 5 Hz. More damping would seem
to help, but damping also works against the pulses, which have to move the motor to be useful. So
keep the damping of the template low. The families of the library use 0.3 N·s/m on the distance from
the object. On another system up to about 5 N·s/m worked, but this has to be tried on each robot.

## Where it goes among the stages

The order of the output stages is important. `Slip` comes after the virtual elements and before the
`TorqueLimit`, so that the limit is always respected. On robots with tendons that can only pull,
there may also be a `TensionFloor`, and it goes before `Slip`. The ADAPT hand doesn't need it. The
order is then:

virtual elements, `TensionFloor`, `Slip`, `TorqueLimit`.

For a grasp with the ADAPT hand, use these two stages in place of `adapt.hand_output_stage()`, which
contains the friction compensation:

```{code-cell} python
stages = [Slip(hand.breakaway.value), TorqueLimit(adapt.HAND_TORQUE_LIMIT)]
```

## A grasp with Slip

The test uses the grasp of [A first grasp](first-grasp.md). The simulated motors don't have static
friction, so the simulation can't show how they stick and become free. But it can show that the
pulses don't change the average grip:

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
site = hand.sites["index.tip"]  # the ball stops the pad a skin out
expected = vmc.grasp.contact_force(template.rests()["index.tip"] + site.skin, 60.0, 8.0)
assert abs(mean - expected) < 0.05 * expected, mean
from myst_nb import glue
glue("slip_mean", mean, display=False)
glue("slip_ripple", float(force[held].max() - force[held].min()), display=False)
```

Once the pulses have reached their full size, the average force is {glue:text}`slip_mean:.3f` N, the
one of the template's spring where the pad stops, a skin's width out. But the force goes up and down by {glue:text}`slip_ripple:.2f` N, and for a
moment in each period the finger even leaves the ball.

On the real hand it is much less. In the simulation there is no friction, so the whole pulse moves
the finger. In reality friction takes away $F_b$, and only the rest, $(f - 1) F_b$, moves the motor
a little. This small movement is what keeps it from sticking. If the fingers tremble, make $f$
smaller.

:::{note}
On the ADAPT hand `Slip` has been used only in simulation so far.
:::

## Next

- [Phases](phase.md) shows how to control the progress of a grasp.
- [Grasp families on ADAPT](../examples/grasp-families.md) shows what the hand can hold.
