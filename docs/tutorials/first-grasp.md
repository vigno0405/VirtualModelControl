---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, object, pick, hold
---

# Your first grasp

In this tutorial we close the ADAPT hand on a ball with a grasp template: a few lines build the
controller, and a simulation checks that each finger presses with the force the template
promises. [Grasp templates](../concepts/grasping.md) explains the ideas behind it.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Three pieces of data

A template needs a family, a hand and an object. The **hand map** tells the grasp code what it
needs to know about the hand: where the fingertips are, how thick the skin of the pads is, the
postures it can take, and the largest force a contact may ask for.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import adapt

robot = adapt.add_dynamics(adapt.hand(), damping=0.01)  # [N·m·s/rad]
hand = adapt.hand_map(robot)
print(len(hand.sites), "sites, such as", list(hand.sites)[0])
print("skin:", hand.sites["index.tip"].skin, "m")
print("force limit:", hand.force_limit.value, "N")
```

The **object** is a coarse description: a primitive shape with its size, and the mass. Here a
ball of radius 20 mm and 50 g:

```{code-cell} python
ball = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}
```

The **family** is the kind of grasp. `precision_pad` holds the object between the thumb's pad
and the pads of one to four fingers.

## Compile the template

We also choose the fingers that push against the thumb. Together they are the grasp's second
virtual finger, VF2 (the thumb is the first, VF1). The index and the middle finger make a tripod:

```{code-cell} python
template = vmc.grasp.compile("precision_pad", hand, ball,
                             vf2=["index", "middle"])
print(template.vf2)
grasp_type = vmc.grasp.taxonomy.type_of("precision_pad", template.vf2,
                                        "sphere")
print(grasp_type.name)
```

`compile` also placed the ball where the hand can hold it, in the hand's frame (the template's
`pose.position` and `pose.rotation`), and computed the force of each finger from the ball's
weight. `grasp_scene` draws what it built, in a notebook as on this page (drag to turn it):

```{code-cell} python
viz.grasp_scene(template)
```

The thumb (VF1) and the two fingers (VF2) each have a contact spring that pulls the pad towards
a rest point inside the ball. The idle fingers take no part, and posture springs (rings) hold
them out of the way.

## The forces

With friction $\mu = 0.5$, holding 50 g takes a squeeze $\lambda = mg/\mu$ = 0.98 N. The thumb
pushes with $\lambda$, and the two fingers share it. Each spring's rest is placed so that it
presses with exactly that force when the pad touches the ball:

```{code-cell} python
forces, rests = template.forces(), template.rests()
print(f"lambda = {template.allocation.lam:.3f} N")
for site in template.sites:
    print(f"{site:10s} {forces[site]:.3f} N, "
          f"rest {-1000 * rests[site]:4.1f} mm inside")
```

The thumb's rest is deeper because it presses harder: the contact spring saturates at $F$ =
2 N, and the closer the force gets to $F$, the further the rest must go.

## Run it

The simulator needs the ball too. We add it to the robot mechanism, as a stiff one-sided
spring on each pad. This ball stays in place, so the run checks how the pads press, not whether
friction carries the weight. The controller does not see it: it only knows the template.

```{code-cell} python
center = template.params["pose.position"].value  # [m], hand frame
k_ball = 3000.0  # [N/m]: how much the ball gives
for name, site in hand.sites.items():
    pad = robot.point(site.site, offset=site.offset)
    gap = vmc.SphereDistance(pad, center, 0.02 + site.skin)
    robot.add(f"ball.{name}", vmc.ContactSpring(gap, k_ball))
```

The controller is compiled from the robot and the template's mechanism, as any other. A
`PhaseController` runs the template's phases: it shapes the hand, closes it on the ball and
holds, over a phase $z$ that goes from 0 to 1 in 1.5 s. Every change it makes is paid for by an
energy tank.

```{code-cell} python
system = vmc.VirtualMechanismSystem(robot, template.mechanism)
compiled = vmc.compile(system)
controller = vmc.grasp.PhaseController(vmc.VMCController(compiled),
                                       template, duration=1.5)
```

The real hand's loop applies each command about 40 ms late. The simulation does the same with a
small wrapper around the plant, kept in the docs' `delay.py` (to run this page yourself, paste the
class in place of the import below it):

```{literalinclude} ../delay.py
:pyobject: Delayed
```

```{code-cell} python
from delay import Delayed

dt = 1 / 330  # [s]
plant = Delayed(vmc.sim.ModelPlant(robot), hand.loop_delay.value, dt)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=dt), T=3.0)
```

## Watch it

The same scene, now with the hand as the simulation moved it, every 30 ms. Press play or drag
the slider: the springs appear as their gates open.

```{code-cell} python
rows = log.arrays()
t = rows["t"].ravel()
gates = {k[5:]: v[::10, 0] for k, v in rows.items()
         if k.startswith("gate/")}
viz.grasp_scene(template, rows["q"][::10], t=t[::10], gates=gates)
```

## Check the forces

The log holds the phase, each gate, and the force each contact spring promises. The ball tells
us the force each pad actually presses with: its stiffness times how far the pad went in.

```{code-cell} python
kin = vmc.Kinematics(robot)


def pressing(q, name):
    site = hand.sites[name]
    p = kin.position(q, site.site, offset=site.offset)
    depth = 0.02 + site.skin - np.linalg.norm(p - center)
    return k_ball * max(depth, 0.0)  # [N]


fig, ax = plt.subplots()
for k, name in enumerate(template.sites):
    measured = [pressing(q, name) for q in rows["q"]]
    ax.plot(t, measured, color=viz.PALETTE[k], label=name)
    ax.plot(t, rows[f"force/{name}"], color=viz.PALETTE[k], ls=":")
ax.set_xlabel("time [s]")
ax.set_ylabel("contact force [N]")
ax.legend(fontsize=12);
```

The solid lines are the forces on the ball, the dotted ones what the template promises. Until
the fingers touch the ball there is no force. Then each pad settles at its promise, a little
below it: the ball gives by a fraction of a millimeter, and the spring relaxes by its stiffness
times that. (The index and the middle finger press alike, so their lines overlap.)

```{code-cell} python
:tags: [remove-cell]
final = {name: pressing(rows["q"][-1], name) for name in template.sites}
for name, f in final.items():
    assert abs(f - forces[name]) < 0.05 * forces[name], (name, f, forces[name])
assert float(rows["phase"][-1, 0]) == 1.0
```

```{code-cell} python
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(t, rows["gate/contact"], label="contact springs")
ax.plot(t, rows["gate/shape"], label="shaping springs")
ax.set_xlabel("time [s]")
ax.set_ylabel("gate")
ax.legend(fontsize=12);
```

The gates follow the phases. The contact springs come on while the shaping springs fade, between
0.59 s and 0.91 s: the close phase, $z$ from 0.3 to 0.7, on the quintic clock of 1.5 s. The
fingers reach the ball soon after, with a short peak of force as the pads hit it, and the
damper on the distance settles them within 0.1 s.

```{code-cell} python
:tags: [remove-cell]
z = rows["phase"].ravel()
assert abs(t[np.argmax(z >= 0.3)] - 0.59) < 0.01 and abs(t[np.argmax(z >= 0.7)] - 0.91) < 0.01
```

## Change the grip

Every number of the template is a live Param. `set` changes it through the tank, by the name
it has in the template:

```{code-cell} python
controller.set(squeeze=1.5)  # every force times 1.5
now = template.forces(controller.template_values())
print(f"thumb.tip: {now['thumb.tip']:.2f} N")
```

```{code-cell} python
:tags: [remove-cell]
assert abs(now["thumb.tip"] - 1.5 * forces["thumb.tip"]) < 1e-9
```

## Next

[Phases](phase.md) drives $z$ by hand and swaps one template for another while the hand holds;
[Slip](slip.md) adds the pulses that unstick the hand's motors; the
[grasp explorer](../grasp-explorer.md) shows every family, object and size.
