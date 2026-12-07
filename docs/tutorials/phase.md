---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, close, open, grasp, tank
---

# Phases

In this tutorial we drive a grasp template's phase $z$ by hand instead of by the clock, schedule
a Param over $z$, and swap one template for another while the hand holds the object. It
continues [your first grasp](first-grasp.md).

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The setup

The same hand, ball and tripod as in the first grasp, in a small function so that we can build
it again:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import adapt
from delay import Delayed  # the docs' delay.py, see Your first grasp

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

With `duration=None`, the phase controller does not run a clock: $z$ is the live Param
`z_live`, and whoever runs the loop sets it, from a slider, a pedal or a script. Here a script
plays an operator who closes the hand halfway, waits, then closes it fully:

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

This is the loop `vmc.sim.run` runs for you, with one line more: the operator's $z$.

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(times, phases, label="phase $z$")
ax.plot(times, contact, label="contact gate")
ax.set_xlabel("time [s]")
ax.legend(fontsize=12);
```

At $z$ = 0.5 the hand stops in the middle of the close phase: the contact springs are half on,
and the shaping springs half off. The hand waits there for as long as the operator does.

```{code-cell} python
:tags: [remove-cell]
assert abs(contact[round(1.4 / dt)] - 0.5) < 1e-6 and abs(contact[-1] - 1.0) < 1e-9
```

## Schedule a Param over z

A family can move any of the template's Params along $z$. Here the squeeze grows from 1 to 1.5
during the hold phase, so the hand grips harder once it is closed. We add a `schedules` entry to
a copy of the family:

```{code-cell} python
family = vmc.grasp.family("precision_pad").to_dict()
family["schedules"] = [
    {"param": "squeeze", "points": [[0.7, 1.0], [1.0, 1.5]]},
]
firm = vmc.grasp.compile(family, hand, ball, vf2=["index", "middle"])
[float(firm.targets(z)["squeeze"]) for z in (0.7, 0.85, 1.0)]
```

The phase controller sets scheduled Params as it sets the gates: every step, through the tank.

## The tank

Each change of a gate or a Param changes the energy stored in the template's springs. The phase
controller asks an energy tank for each change, and the tank applies only what it can pay for.
It starts with 1 J (`level`) and holds at most 2 J (`capacity`); the dampers refill it. An empty
tank cannot turn the contact springs on while the fingers are far from the ball, since they would
come on stretched:

```{code-cell} python
empty = vmc.grasp.PhaseController(vmc.VMCController(compiled), template,
                                  duration=None, level=0.0)
empty.step(0.0, vmc.sim.ModelPlant(robot).read())  # the hand open, z = 0
empty.set({"gate.contact": 1.0})
gate = float(empty.template_values()["gate.contact"])
print(f"contact gate: {gate:.2f}")
```

Nothing happened: the tank had nothing to pay with. The shaping springs turn off while the
contact springs turn on, and that releases some energy, but less than stretching the contact
springs costs. So in a run the hand closes only as far as the tank pays for:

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

With an empty tank the hand stays shaped and open, and with 0.1 J it stops a quarter of the way.
Closing this grasp costs about 0.3 J, which the default 1 J pays.

## Swap templates

To change the grasp while holding the object, for example to free the ring finger, compile a
second template with the object where it is, and swap to it. A `ScheduledController` starts the
swap at a given time, 2 s here; the new template starts at its hold phase ($z$ = 1), and the
swap blends the two controllers' torques over 0.5 s:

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

In the grey band the swap blends the two templates. Before it, three fingers share the
thumb's 0.98 N, 0.33 N each; after it, the ring finger lets go, and the index and the middle
finger press with 0.49 N each (their lines overlap).

```{code-cell} python
:tags: [remove-cell]
final = {name: pressing(q[-1], name) for name in three.sites}
expected = {**tripod.forces(), "ring.tip": 0.0}
for name in three.sites:
    assert abs(final[name] - expected[name]) < 0.06 * expected[name] + 0.01, (name, final)
before = {name: pressing(q[round(1.9 / dt)], name) for name in three.sites}
assert all(abs(before[n] - f) < 0.06 * f for n, f in three.forces().items()), before
```

## What the logs hold

Every run of a phase controller logs, at each step, `phase` ($z$), `gate/<group>` for each
group of elements and `force/<site>`, the force each contact spring presses with at contact, so
that a run can be checked afterwards as above.

## Next

[Slip](slip.md) adds the pulses that unstick the hand's motors, and
[learn templates](learn-templates.md) fits a template to demonstrations.
