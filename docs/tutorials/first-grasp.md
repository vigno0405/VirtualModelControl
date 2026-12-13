---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, object, pick, hold
---

# A first grasp

In this tutorial the ADAPT hand closes on a ball and holds it with the thumb and two fingers. The
springs aren't placed one by one. They come from a *grasp template*, which builds the whole
controller from a description of the hand and of the object. Then the grasp is simulated, to check
that every finger presses with the right force.

The ideas behind it are explained in [Grasp templates](../concepts/grasping.md), which can be read
before or after this page.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Three pieces of data

A template needs to know three things: the hand, the object, and the kind of grasp.

**The hand** is described by a *hand map*. It says where the fingertips are, how thick the skin is,
which postures the hand can take, and how much force a contact may apply. For ADAPT it is ready:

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

**The object** is described in a simple way, by a basic shape, its size and its mass. This one is a
ball with a radius of 20 mm that weighs 50 g:

```{code-cell} python
ball = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}
```

**The kind of grasp** is called a *family*. The example uses `precision_pad`, in which the object is
held between the pad of the thumb and the pads of the other fingers. For larger objects there is
also `power_pad`, in which the middle phalanges press too ([the
difference](../concepts/grasping.md#precision-pad-or-power-pad)).

## Compile the template

`compile` also takes the fingers that push against the thumb. Here they are the index and the middle
finger, so three digits hold the ball, as a person would hold a small ball. In the code these
fingers are called `vf2`, the second *virtual finger*, because they act together as if they were
one. The thumb is the first.

```{code-cell} python
template = vmc.grasp.compile("precision_pad", hand, ball,
                             vf2=["index", "middle"])
print(template.vf2)
grasp_type = vmc.grasp.taxonomy.type_of("precision_pad", template.vf2,
                                        "sphere")
print(grasp_type.name)
```

`compile` has done a lot. It decided where in the hand the ball should be, and computed the force of
each finger from the weight of the ball. This figure shows the result. It can be dragged to turn it:

```{code-cell} python
viz.grasp_scene(template)
```

Each of the three digits has a spring that pulls its pad towards a point *inside* the ball. The ball
stops the pad at the surface, and since the spring is still stretched, the pad presses. The other
two fingers don't take part, and springs on their joints (the rings) keep them out of the way.

## The forces

How hard do the fingers have to press? With a friction coefficient of $\mu = 0.5$, a ball of 50 g
needs $\lambda = mg/\mu$ = 0.98 N. The thumb presses with this force, and the two fingers share it:

```{code-cell} python
forces, rests = template.forces(), template.rests()
print(f"lambda = {template.allocation.lam:.3f} N")
for site in template.sites:
    print(f"{site:10s} {forces[site]:.3f} N, "
          f"rest {1000 * rests[site]:4.1f} mm inside")
```

The last column shows how deep the end of each spring is inside the ball, $f/k$. For the thumb it
is deeper, because the thumb has to press harder. These forces are those with each site on the
surface. A pad touches a skin's width (8 mm) before its site does, so on the ball each spring presses
about $k$ × 8 mm = 0.5 N more. The springs can never pull with more than 8 N, so a finger that
misses the ball doesn't fly away.

## Run it

The simulation also needs a ball. It is added to the robot as a stiff spring for each pad, which can
only push. The controller doesn't see this ball. It knows only the template.

The ball stays fixed in space. So this simulation shows how the fingers press, but not whether
friction is enough to lift the ball.

```{code-cell} python
center = template.params["pose.position"].value  # [m], hand frame
k_ball = 3000.0  # [N/m]: how much the ball gives
for name, site in hand.sites.items():
    pad = robot.point(site.site, offset=site.offset)
    gap = vmc.SphereDistance(pad, center, 0.02 + site.skin)
    robot.add(f"ball.{name}", vmc.ContactSpring(gap, k_ball))
```

The controller is compiled as usual. Then it goes in a `PhaseController`, which takes care of the
sequence. It first gives the hand the right shape, then closes it, and finally holds. The progress
is a number $z$ that goes from 0 to 1, here in 1.5 s. Every change is paid from a [tank of
energy](energy.md#limit-changes-with-a-tank), so the hand can't become dangerous while it closes.

```{code-cell} python
system = vmc.VirtualMechanismSystem(robot, template.mechanism)
compiled = vmc.compile(system)
controller = vmc.grasp.PhaseController(vmc.VMCController(compiled),
                                       template, duration=1.5)
```

On the real hand, every command arrives about 40 ms late. The simulation does the same, with a small
class around the plant that delays the commands. To run this tutorial elsewhere, copy the class into
the code instead of importing it:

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

Here is the same scene, with the hand as it moved in the simulation. Press play, or drag the slider.
The springs appear when they are switched on:

```{code-cell} python
rows = log.arrays()
t = rows["t"].ravel()
gates = {k[5:]: v[::10, 0] for k, v in rows.items()
         if k.startswith("gate/")}
viz.grasp_scene(template, rows["q"][::10], t=t[::10], gates=gates)
```

## Check the forces

Finally, the forces. The log contains the force that each spring should apply. The force that the
ball really feels is how far each pad has entered its surface, multiplied by the stiffness of the
ball:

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

The solid lines are the real forces, and the dotted ones are those of the template, with each site
on the surface. (The index and the middle finger press in the same way, so their lines coincide.) At
the beginning there is no contact and no force. Then each finger arrives about 0.5 N above its
dotted line: its pad stops a skin's width out, where the spring is stretched 8 mm more.

```{code-cell} python
:tags: [remove-cell]
final = {name: pressing(rows["q"][-1], name) for name in template.sites}
for name, f in final.items():
    skin = hand.sites[name].skin
    expected = vmc.grasp.contact_force(rests[name] + skin, 60.0, 8.0)  # stopped a skin out
    assert abs(f - expected) < 0.05 * expected, (name, f, expected)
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

This plot shows how the springs are switched on and off. Between 0.59 s and 0.91 s the springs that
shape the hand disappear, and those of the contacts take their place. Shortly afterwards the fingers
touch the ball. There is a short peak when they hit it, and they settle within 0.1 s.

```{code-cell} python
:tags: [remove-cell]
z = rows["phase"].ravel()
assert abs(t[np.argmax(z >= 0.3)] - 0.59) < 0.01 and abs(t[np.argmax(z >= 0.7)] - 0.91) < 0.01
```

## Change the grip

While the hand holds the ball, the grip can still change. This makes every penetration 1.5 times
deeper, and so the forces about 1.5 times larger (a little less, as the springs bend toward $F$).
The change is paid from the tank, like the others:

```{code-cell} python
controller.set(squeeze=1.5)  # every penetration times 1.5
now = template.forces(controller.template_values())
print(f"thumb.tip: {now['thumb.tip']:.2f} N")
```

```{code-cell} python
:tags: [remove-cell]
assert abs(now["thumb.tip"] - vmc.grasp.contact_force(1.5 * rests["thumb.tip"], 60.0, 8.0)) < 1e-9
```

## Next

- [Phases](phase.md) shows how to close the hand step by step, and how to change from one grasp to
  another without letting go.
- [Slip](slip.md) explains what to do on a real hand, where the motors stick.
- The [grasp explorer](../grasp-explorer.md) shows all the families with many objects.
