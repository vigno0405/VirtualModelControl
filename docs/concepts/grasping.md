---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, families, object, taxonomy
---

# Grasp templates

A grasp with virtual springs requires many decisions: which fingers press, where each spring goes,
and how strong it should be. Repeating them for every object is a lot of work. A *grasp template*
makes them automatically. Its inputs are the hand, the object and the kind of grasp, and the library
builds the controller.

This page explains what a template contains, and why. To see one at work, go to [A first
grasp](../tutorials/first-grasp.md). In the [grasp explorer](../grasp-explorer.md), many of them can
be tried in the browser.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The idea in one picture

In this figure the ADAPT hand holds a ball of 40 mm between the thumb and two fingers. The figure
can be dragged to turn it.

Each fingertip that presses has a spring, which pulls it towards a point *inside* the ball. The ball
stops the fingertip at its surface, so the spring stays stretched, and the finger presses. If the
end of the spring is at the right depth, the force is exactly the desired one. The fingers that
don't take part are held in a posture by springs on their joints, drawn as rings.

About the object, the template knows only a simple shape, its size, its position and its mass.

```{code-cell} python
:tags: [remove-input]
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import adapt

hand = adapt.hand_map()
ball = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}
template = vmc.grasp.compile("precision_pad", hand, ball, vf2=["index", "middle"])
viz.grasp_scene(template)
```

The hand is drawn with its bones and a skin of 8 mm. This is also the geometry that the template
uses.

There is nothing special inside a template. It is made of the same springs and dampers as in the
other tutorials, and is compiled and run in the same way. Only the recipe that places them is new.

## Where the grasps come from

How many recipes are needed? Feix et al. (2016) studied how people grasp objects, and found 33
types. They arranged them in a table of 17 cells, according to four questions. Is the grasp for
power, for precision, or in between? Do the fingers push against the palm, against the pad of the
thumb, or against the side of a finger? Which fingers press, from the index (2) to the pinky (5)?
And is the thumb opposite the fingers (*abducted*) or beside them (*adducted*)? They also measured
how often people use each type at work.

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots(figsize=(10, 3.2))
viz.draw_taxonomy(ax, grasp_type=14)
for name, color in viz.grasp.FAMILY_COLORS.items():
    ax.fill([], [], color=color, label=name.replace("_", " "))
ax.legend(loc="upper center", bbox_to_anchor=(0.55, 0.02), ncols=4,
          fontsize=12, handlelength=1, frameon=False);
```

Many of these types differ only in the number of fingers or in the object. So four recipes are
enough, called **families**:

| Family | The fingers push against | Each finger presses with | The thumb | Types | Share of grasps |
|---|---|---|---|---|---|
| `precision_pad` | the pad of the thumb | its tip | is abducted and presses | 9, 24, 33, 8, 14, 7, 27, 6, 12, 13 | 35.4 % |
| `power_pad` | the pad of the thumb | its tip and its middle phalanx | is abducted and presses | 31, 28, 26, 18 | 7.3 % |
| `power_palm_abducted` | the palm | its tip and its middle phalanx | is abducted and goes around the object | 1, 2, 3, 10, 11 | 21.6 % |
| `power_palm_adducted` | the palm | its tip and its middle phalanx | is adducted, out of the way | 4, 5, 15, 30, 17 | 10.2 % |

Together they cover three quarters of the grasps in the study (74.5 %). What is missing are the
grasps that use the side of a finger, like holding a key, and the types 19 and 22.

`vmc.grasp.taxonomy.type_of` returns the type of a template. The one in the figure above is the
tripod (14, circled in the table). The page [Grasp taxonomy](../grasp-taxonomy.md) shows the same
table with a picture for each type.

### Precision pad or power pad?

The two pad families are almost the same recipe. In both, the fingers push the object against the
pad of the thumb, and the palm doesn't touch it. The springs have the same stiffness and the same
force limit, and the hand closes in the same phases. The only difference is which parts of the
fingers press:

- in `precision_pad`, only the fingertips;
- in `power_pad`, the fingertips and the middle phalanges, so the fingers bend around the object.

The thumb presses with its tip in both. Here the same ball of 60 mm is held in the two ways, by the
thumb, the index and the middle finger:

```{code-cell} python
big = {"primitive": {"type": "sphere", "size": [0.03]}, "mass": 0.05}
pads = {name: vmc.grasp.compile(name, hand, big, vf2=["index", "middle"])
        for name in ("precision_pad", "power_pad")}
for name, held in pads.items():
    print(name)
    for site, force in held.forces().items():
        print(f"  {site:14s} {force:.2f} N")
```

```{code-cell} python
:tags: [remove-input]
from IPython.display import HTML

cells = "".join(
    f"<figure style='margin:0'>{viz.grasp_scene(held, height=300)._repr_html_()}"
    f"<figcaption style='text-align:center;margin-top:-.6em'>{name}</figcaption></figure>"
    for name, held in pads.items())
HTML("<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));"
     f"gap:0 12px'>{cells}</div>")
```

The total force doesn't change, because it depends only on the weight of the object and on the
friction ([How hard to squeeze](#how-hard-to-squeeze)). The thumb presses with 0.98 N in both, and
each finger with 0.49 N. In `power_pad` the finger divides its 0.49 N between two points, so each
point presses half as much. The word *power* is about the way of holding, and not about a stronger
squeeze.

The size of the object often decides. The middle phalanges can press only on an object that is large
enough. With these two fingers, the ADAPT hand can hold balls from 10 mm with `precision_pad`, and
from 50 mm with `power_pad`. The other sizes are in [Grasp families on
ADAPT](../examples/grasp-families.md). When both are possible, `precision_pad` is the choice if the
fingers have to move the object afterwards, and `power_pad` if the object should stay still in the
hand while the arm moves it.

## Virtual fingers

In every grasp, the object is squeezed between two sides that push against each other. Arbib and
Iberall called them *virtual fingers*, because several real fingers can act together as one.

- The first virtual finger, **VF1**, is the thumb or the palm, depending on the family.
- The second, **VF2**, consists of the fingers that push against it, from one to four. In
  `power_palm_abducted`, the thumb goes around the object and belongs to VF2 as well.
- The remaining fingers are **idle**.

A *digit* is the thumb or a finger.

The fingers of VF2 can be chosen, or written in the description of the object. Otherwise `compile`
takes as many fingers as can hold the object on this hand.

## Where the object goes

`compile` also decides where in the hand the object goes. It puts the thinnest side between the two
virtual fingers, and then the longest side as parallel as possible to the knuckles.

- In the palm families the object lies on the palm. Among the places where every fingertip can go
  around it and push it against the palm, it takes the middle.
- In the pad families the object is between the thumb and the fingers, away from the palm. Here it
  looks for the place where every finger can touch it, and where the thumb is best opposed to the
  others.

Disks are a special case. (A disk is a cylinder that isn't longer than its diameter.) As in the
taxonomy, a disk lies flat on the palm in the palm families. Between the thumb and four fingertips
it is held around the rim. With fewer fingers, the pads pinch it by its faces:

```{code-cell} python
:tags: [remove-input]
disk = {"primitive": {"type": "cylinder", "size": [0.03, 0.015]}, "mass": 0.05}
four = ["index", "middle", "ring", "pinky"]
cases = [("power_palm_abducted", four, "on the palm"),
         ("precision_pad", four, "around the rim"),
         ("precision_pad", four[:2], "by its faces")]
cells = ""
for family, vf2, how in cases:
    held = vmc.grasp.compile(family, hand, disk, vf2=vf2)
    kind = vmc.grasp.taxonomy.type_of(family, vf2, held.object.primitive)
    cells += (f"<figure style='margin:0'>{viz.grasp_scene(held, height=250)._repr_html_()}"
              f"<figcaption style='text-align:center;margin-top:-.6em'>{how}: "
              f"{kind.name} ({kind.number})</figcaption></figure>")
HTML("<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));"
     f"gap:0 12px'>{cells}</div>")
```

If there is no good place, `compile` gives an error and doesn't guess. The position of the object
can also be given, in the base frame of the hand, as `pose=`. And when an arm has to bring the hand
to the object, the template's `approach.pose` says where the hand has to be relative to the object.

## The elements

A template contains four kinds of elements. All of them except gravity compensation have a *gate*, a
number between 0 and 1 that multiplies the force. The gates switch the elements on and off gradually
while the hand closes.

**Contact springs** make the fingers press. There is one for every fingertip that presses. In the
power grasps there is also one in the middle of the middle phalanx. The spring acts along the
inward normal of the surface, on the depth $d$ of the point inside it (negative outside):

$$
f = F \tanh\!\left(\frac{k\,(d_\mathrm{ref} - d)}{F}\right) \approx k\,(d_\mathrm{ref} - d).
$$

The end of the spring is at the *penetration* $d_\mathrm{ref}$ inside the object. With the point on
the surface ($d = 0$) the spring presses with $F\tanh(k\,d_\mathrm{ref}/F) \approx k\,d_\mathrm{ref}$:
the force comes from the penetration, and the stiffness $k$ is set on its own. Each site has its own
$k$ and $d_\mathrm{ref}$, both live; `compile` starts $d_\mathrm{ref}$ at $f_\mathrm{site}/k$, and
`squeeze` multiplies every penetration. The skin is not in the spring: a pad touches when its site
is still a skin's width outside, and there the spring presses $k$ times the skin more. A controller
that sees where a pad stops sets its $d_\mathrm{ref}$ from there.

The penetration can also be given, as `contact={"d_ref": 0.01}` (in metres) or in the family's file.
Every site then starts there, whatever the mass, and the grasp is one pose of the hand: the object
stops the pads before they reach it, and the force follows from how far it keeps them away. The
penetration must stay short of the middle of the object. Past the middle the nearest face is the
opposite one, so the push turns around, and a finger that the object doesn't stop would swing there.
`compile` refuses a given $d_\mathrm{ref}$ that deep.

Far from the object, the spring pulls with at most $F$. So if a finger misses the object, it doesn't
fly away. A grasp is never refused for its force: a spring asked for more than $F$ presses with
nearly $F$. With `max_power` the power that the spring gives is limited too: its force is scaled by
$P/(P + \max(0, f\,\dot y))$, so it stays passive.

**Dampers** on the same distance slow the pads down when they arrive at the surface.

**Posture springs** act on the joints. They keep the idle fingers out of the way, and in the
`power_palm_adducted` family they hold the thumb beside the index. Before the contact they also give
the right shape to the fingers that will press, and to the thumb, so that the pads face the object
when they arrive. These two groups are called `shape` and `thumb`.

**Gravity compensation** cancels the weight of the hand.

The palm doesn't have any element, because the arm decides where it is. If there is a table, or
another plane, every point gets a spring that keeps it out of the plane.

## How hard to squeeze

The fingers have to press hard enough to hold the weight of the object. If the friction coefficient
is $\mu$, a virtual finger that pushes with the force $\lambda$ can carry a weight of $\mu \lambda$.
The requirement is that each of the two could carry the object alone:

$$
\lambda = \text{margin}\cdot\frac{m g}{\mu} ,
$$

The margin is 1, and can be raised. The fingers of VF2 share $\lambda$ equally, or according to a
given `split`. If a finger presses with two points, its part is divided between them.

For example, with $\mu = 0.5$, a ball of 50 g needs $\lambda$ = 0.98 N. The thumb presses with 0.98
N, and each of the two fingers with 0.49 N. `vmc.grasp.allocate` does this calculation.

While the hand holds the object, $\lambda$, the split, and a factor called `squeeze` that multiplies
all the forces can change.

## A coarse force limit

Every hand has a limit. In the hand map it is the largest $F$ that a contact spring may have. For
ADAPT it is 8 N, a guard against a runaway rather than a working limit: the force a spring presses
with comes from its stiffness and its penetration. The families start with $F$ = 8 N.

## Phases and gates

The hand doesn't close all at once. The progress of the grasp is a number $z$ that goes from 0 to 1,
with three phases:

- **Preshape** ($z$ from 0 to 0.3). The posture springs give the hand its shape, and the contact
  springs are off.
- **Close** (0.3 to 0.7). The contact springs are switched on gradually, while the shaping springs
  are switched off.
- **Hold** (0.7 to 1). Only the contact springs hold the object.

```{code-cell} python
:tags: [remove-input]
import numpy as np

z = np.linspace(0, 1, 201)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
lines = [("contact", "contact\nsprings", 2, 0.85), ("shape", "shaping\nsprings", 3, 0.15)]
for group, label, color, x in lines:
    gate = [float(template.targets(s)[f"gate.{group}"]) for s in z]
    ax.plot(z, gate, lw=3, color=viz.PALETTE[color])
    ax.text(x, 0.9, label, ha="center", va="top", color=viz.PALETTE[color])
for x in (0.3, 0.7):
    ax.axvline(x, color="0.7", lw=1, ls=":")
for x, name in ((0.15, "preshape"), (0.5, "close"), (0.85, "hold")):
    ax.text(x, 1.1, name, ha="center")
ax.set_xlabel("phase $z$")
ax.set_ylabel("gate")
ax.set_ylim(-0.05, 1.25);
```

Normally $z$ follows the time, with $z = 10s^3 - 15s^4 + 6s^5$ and $s = t/T$. But it can also be
moved by an operator. [Phases](../tutorials/phase.md) shows both.

## Why it stays safe: passivity

A template is made of springs and dampers, and of gravity compensation, which only cancels the
weight of the hand. Springs and dampers can't create energy. They give back at most what they have
stored, so the template is [passive](passivity.md). This is true for any object, any number of
fingers and any stiffness.

There is one exception, when the template changes while it runs. Switching on a spring that is
already stretched adds energy. For this reason `vmc.grasp.PhaseController` makes every change
through a [tank of energy](../tutorials/energy.md#limit-changes-with-a-tank). The gates, the forces
and the position of the object change only as much as the tank can pay for. The dampers refill the
tank, and so does switching off a stretched spring. When a template is [tuned while it
runs](../tutorials/quasistatic-online.md), a `TankBudget` keeps the changes within the same budget.

Two things are outside this budget. The first is the [swap](../tutorials/phase.md#swap-templates)
from one template to another. It mixes the torques of two controllers, which keeps them continuous,
but no tank pays for it.

The second is [Slip](../tutorials/slip.md), the short pulses that keep the motors from sticking.
Their average is zero and their size is limited, so they can add only a little energy in each
period, and the damping removes it.

## Feasibility

Not every hand can hold every object. `vmc.grasp.feasibility(hand)` tries many configurations of the
fingers and returns which spheres and cylinders are possible:

- **How close the thumb comes** to each fingertip, and to the middle of each finger.
- **For the pad families, the diameters of the spheres.** The pads of the thumb and of the fingers
  have to touch the sphere and face it within 30°. The sphere must not touch the palm. And the line
  from the thumb to the fingers has to be within the friction cone, $\arctan \mu$, at both ends.
- **For the palm families, the diameters of the cylinders** that lie across the palm. Every
  fingertip that presses has to touch the cylinder, face its axis, and push it towards the palm.

`compile` starts from the same configurations. For a disk, a box or a can held between the pads, it
also checks the real surface, so it can refuse an object even if its thickness is in the range.

There are two limitations. The largest spheres are optimistic, because friction can hold them only
at its limit. And collisions between the fingers are not checked, which matters for very small
objects. The numbers for the ADAPT hand are in [Grasp families on
ADAPT](../examples/grasp-families.md).

## From contacts to a family

The opposite direction is possible too. From the parts of the hand that touch an object, known for
example from a demonstration, `vmc.grasp.taxonomy.classify` finds the family and the fingers. It
follows the criteria of the taxonomy:

1. If the palm touches, it is a palm grasp, for power.
2. Otherwise the thumb pushes against the fingers. If only the fingertips touch, it is a precision
   grasp. If the phalanges touch too, it is a power grasp.
3. If the thumb is adducted and the palm doesn't touch, the thumb presses on the side of the index.
   None of the four families covers this.

```{code-cell} python
from virtualmodelcontrol.grasp import taxonomy

found = taxonomy.classify(["thumb.tip", "index.tip", "middle.tip"])
print(found.family, found.vf2)
side = taxonomy.classify(["thumb.tip", "index.middle"], thumb="adducted")
print(side.family)
```

Each answer has a `reason`, which explains in words how it was decided. One limitation is that the
names of the points don't distinguish the pad of a finger from its side. So the few side grasps with
an abducted thumb, like holding a pen (20), are taken for pad grasps.

## The data

A template is built from four descriptions. Each can be a YAML file or a dictionary:

- **The family** (`vmc.grasp.family`) says which digits press, which elements there are, and how the
  phases work. The library contains four.
- **The hand map** (`adapt.hand_map()`) contains the points, the postures and the force limit of the
  hand. This is the only part that depends on the robot.
- **The object** (`vmc.grasp.object_entry`) is a sphere, a cylinder, a box or a superquadric, with
  its size and its mass. It can also contain the family and the fingers to use.
- **The environment** is optional, and contains planes such as a table.

Nothing in the grasp code is specific to one hand. Another hand needs a description of the robot and
a hand map, which `vmc.grasp.hand_map` reads. As an example, look at the one of ADAPT,
`robots/adapt_hand.yaml` in the package. Its pads are planes on the phalanges, so each one faces at
right angles to its phalanx and to the axis of the joint before it, on the side of the palm.
`adapt.hand_map` computes these directions from the geometry of the hand
(`adapt.hand_pad_normals`).
