---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, close, open, grasp, tank
---

# Phases

In [A first grasp](first-grasp.md) the hand closed by itself in 1.5 s. The progress of the grasp was
a number $z$ that followed the clock. In this tutorial $z$ is set from outside, as an operator would
do with a slider. Then the grip becomes firmer during the grasp, the tank limits the changes, and
the hand changes from one grasp to another while it holds the ball.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The setup

The hand, the ball and the three digits are the same as before. Everything is in a function, because
it is needed twice:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import adapt
from delay import Delayed  # the docs' delay.py, see A first grasp

ball = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}
dt = 1 / 330  # [s]


def build(vf2=("index", "middle")):
    """The robot with the ball in it, its hand map and the template."""
    robot = adapt.add_dynamics(adapt.hand(), damping=0.01)
    hand = adapt.hand_map(robot)
    template = vmc.grasp.compile("precision_pad", hand, ball, vf2=vf2)
    center = template.params["pose.position"].value
    for name, site in hand.sites.items():
        pad = robot.point(site.site, offset=site.offset)
        gap = vmc.SphereDistance(pad, center, 0.02 + site.skin)
        robot.add(f"ball.{name}", vmc.ContactSpring(gap, 3000.0))
    return robot, hand, template


robot, hand, template = build()
system = vmc.VirtualMechanismSystem(robot, template.mechanism)
compiled = vmc.compile(system)
```

## Drive z by hand

With `duration=None`, the `PhaseController` doesn't use the clock. `z_live` is set by a slider, a
pedal or a program. Here a small function plays the operator. It closes the hand halfway, waits, and
then closes it completely:

```{code-cell} python
controller = vmc.grasp.PhaseController(vmc.VMCController(compiled),
                                       template, duration=None)


def operator(t):
    """The phase an operator asks for at time t [s]."""
    return float(np.clip(t / 0.6, 0.0, 0.5) if t < 1.5 else
                 np.clip(0.5 + (t - 1.5) / 0.6, 0.5, 1.0))


plant = Delayed(vmc.sim.ModelPlant(robot), hand.loop_delay.value, dt)
times, phases, contact = [], [], []
for _ in range(round(3.0 / dt)):
    controller.z_live.value = operator(plant.t)
    out = controller.step(plant.t, plant.read())
    plant.write(out)
    times.append(plant.t)
    phases.append(float(out["phase"][0]))
    contact.append(float(out["gate/contact"][0]))
    plant.advance(dt)
```

This is the usual control loop, with one more line that sets $z$.

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(times, phases, label="phase $z$")
ax.plot(times, contact, label="contact gate")
ax.set_xlabel("time [s]")
ax.legend(fontsize=12);
```

At $z$ = 0.5 the hand stops in the middle of the movement, with the contact springs only half
switched on. It stays there as long as the operator wants.

```{code-cell} python
:tags: [remove-cell]
assert abs(contact[round(1.4 / dt)] - 0.5) < 1e-6 and abs(contact[-1] - 1.0) < 1e-9
```

## Schedule a Param over z

Any parameter of a template can change together with $z$. Suppose that the hand should hold more
firmly once it is closed. The family is taken as a dictionary, with a new schedule for the
`squeeze`, from 1 at $z$ = 0.7 to 1.5 at the end:

```{code-cell} python
family = vmc.grasp.family("precision_pad").to_dict()
family["schedules"] = [
    {"param": "squeeze", "points": [[0.7, 1.0], [1.0, 1.5]]},
]
firm = vmc.grasp.compile(family, hand, ball, vf2=["index", "middle"])
[float(firm.targets(z)["squeeze"]) for z in (0.7, 0.85, 1.0)]
```

The `PhaseController` applies these values at every step, and pays for them from the tank.

## The tank

Why is there a tank? Switching on a spring that is already stretched adds energy. The tank is a
budget for this. It starts with 1 J (`level`), can contain at most 2 J (`capacity`), and is refilled
by the dampers. If it can't pay for a change, it applies only a part of it.

To see the effect, start with an empty tank and ask for the contact springs while the hand is still
open:

```{code-cell} python
empty = vmc.grasp.PhaseController(vmc.VMCController(compiled), template,
                                  duration=None, level=0.0)
empty.step(0.0, vmc.sim.ModelPlant(robot).read())  # the hand open, z = 0
empty.set({"gate.contact": 1.0})
gate = float(empty.template_values()["gate.contact"])
print(f"contact gate: {gate:.2f}")
```

Nothing happened, because the tank couldn't pay. The next test is a whole grasp with three different
budgets. While the hand closes, the springs that shape it are switched off, and this gives some
energy back. But it isn't enough to pay for the contact springs:

```{code-cell} python
for level in (0.0, 0.1, 1.0):  # [J]
    runner = vmc.grasp.PhaseController(vmc.VMCController(compiled),
                                       template, duration=1.5, level=level)
    plant = Delayed(vmc.sim.ModelPlant(robot), hand.loop_delay.value, dt)
    clock = vmc.sim.SimClock(dt=dt)
    rows = vmc.sim.run(plant, runner, clock, T=2.5).arrays()
    gate = rows["gate/contact"][-1, 0]
    print(f"tank {level:.1f} J: contact gate {gate:.2f}, "
          f"{runner.tank.level:.2f} J left")
```

```{code-cell} python
:tags: [remove-cell]
assert rows["gate/contact"][-1, 0] == 1.0 and 0.6 < runner.tank.level < 0.8
```

With an empty tank the hand takes its shape but doesn't close. With 0.1 J it stops after about a
quarter of the way. This grasp needs about 0.3 J, so the default of 1 J is enough.

## Swap templates

Suppose that the hand holds the ball with the thumb and three fingers, and the ring finger has to be
freed. This takes a second template for the new grasp, with the ball where it already is (`pose`),
and a swap to it. The second template starts at $z$ = 1, because the hand is already closed. A
`ScheduledController` starts the [swap](swaps.md) after 2 s and blends the torques for half a
second:

```{code-cell} python
robot, hand, three = build(vf2=("index", "middle", "ring"))
pose = np.eye(4)
pose[:3, :3] = three.params["pose.rotation"].value
pose[:3, 3] = three.params["pose.position"].value
tripod = vmc.grasp.compile("precision_pad", hand, ball,
                           vf2=["index", "middle"], pose=pose)


def phase_controller(template, **kwargs):
    system = vmc.VirtualMechanismSystem(robot, template.mechanism)
    inner = vmc.VMCController(vmc.compile(system))
    return vmc.grasp.PhaseController(inner, template, **kwargs)


first = phase_controller(three, duration=1.5)
second = phase_controller(tripod, duration=None)
second.z_live.value = 1.0
swapping = vmc.control.ScheduledController(
    first, swaps=[(2.0, second, 0.5)])
plant = Delayed(vmc.sim.ModelPlant(robot), hand.loop_delay.value, dt)
log = vmc.sim.run(plant, swapping, vmc.sim.SimClock(dt=dt), T=3.5)
```

```{code-cell} python
kin = vmc.Kinematics(robot)
center = three.params["pose.position"].value


def pressing(q, name):
    site = hand.sites[name]
    p = kin.position(q, site.site, offset=site.offset)
    return 3000.0 * max(0.02 + site.skin - np.linalg.norm(p - center), 0)


q, t = log.arrays()["q"], log.arrays()["t"].ravel()
fig, ax = plt.subplots()
for name in three.sites:
    ax.plot(t, [pressing(x, name) for x in q], label=name)
ax.axvspan(2.0, 2.5, color="0.9")
ax.set_xlabel("time [s]")
ax.set_ylabel("contact force [N]")
ax.legend(fontsize=12);
```

The gray band is the swap. Before it, the template gives the thumb 0.98 N and the three fingers
share it, 0.33 N each. After it the ring finger has let go, and the other two get 0.49 N each. The
force of the thumb is the same. On the ball each presses about 0.5 N more than the template says,
because its pad stops a skin's width before its site reaches the surface.

```{code-cell} python
:tags: [remove-cell]
final = {name: pressing(q[-1], name) for name in three.sites}
def on_ball(template):  # each spring where its pad stops, a skin's width out
    return {s: vmc.grasp.contact_force(r + hand.sites[s].skin, 60.0, 8.0)
            for s, r in template.rests().items()}


expected = {**on_ball(tripod), "ring.tip": 0.0}
for name in three.sites:
    assert abs(final[name] - expected[name]) < 0.06 * expected[name] + 0.01, (name, final)
before = {name: pressing(q[round(1.9 / dt)], name) for name in three.sites}
assert all(abs(before[n] - f) < 0.06 * f for n, f in on_ball(three).items()), before
```

## What the logs hold

A run with a `PhaseController` records three more signals. `phase` is $z$, `gate/<group>` says how
much each group of springs is switched on, and `force/<site>` is the force that each contact spring
applies when its pad touches the object. They make it possible to check a run afterwards, as in this
tutorial.

## Next

- [Slip](slip.md) explains how to keep the motors of a real hand from sticking.
- [Learn templates](learn-templates.md) shows how to obtain a template from demonstrations.
