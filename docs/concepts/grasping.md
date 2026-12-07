---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, families, object, taxonomy
---

# Grasp templates

A grasp template is a ready-made controller for one kind of grasp: you say which grasp, which
hand and which object, and the library builds the virtual springs and dampers that close the
hand on the object and hold it. This page explains what a template contains and why it is built
that way. [Your first grasp](../tutorials/first-grasp.md) runs one, and the
[grasp explorer](../grasp-explorer.md) lets you try every family, object and size in the
browser.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The idea in one picture

The figure shows a template of the ADAPT hand holding a ball 40 mm across between the thumb and
two fingers; drag it to turn it. The ball is the only thing the template knows about the object:
a coarse shape, its size, its pose and its mass. Each pressing fingertip has a contact spring
that pulls it towards a rest point inside the ball. The ball stops the fingertip at its surface,
so the spring stays stretched and presses with a chosen force. The fingers that take no part
(idle) keep a posture, with springs on their joints (rings).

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

The hand is drawn as capsules of the skin's thickness, 8 mm, around its bones: the geometry
the template itself assumes, so each pad touches the ball where its spring presses.

Everything in a template is an ordinary virtual element of the library: the same springs and
dampers as in the other tutorials, compiled the same way, run by the same controller. Only the
recipe that places them is new.

## Where the grasps come from

Feix et al. (2016) sorted the grasps people use into 33 types and arranged them in a table of
17 cells. A cell is set by what the grasp is for (power, precision or in between), what pushes
against the fingers (the palm, the thumb's pad, or the side of a finger), which fingers press
(the small numbers over the columns, from 2, the index, to 5, the pinky) and where the thumb is
(the rows: abducted, opposite the fingers, or adducted, beside them). They also measured how
often people use each type at work.

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots(figsize=(10, 3.2))
viz.draw_taxonomy(ax, grasp_type=14)
for name, color in viz.grasp.FAMILY_COLORS.items():
    ax.fill([], [], color=color, label=name.replace("_", " "))
ax.legend(loc="upper center", bbox_to_anchor=(0.55, 0.02), ncols=4,
          fontsize=12, handlelength=1, frameon=False);
```

The library groups the cells into four **families**, colored above. One recipe serves a whole
family, whose types differ only in the fingers that press and in the object:

| Family | What pushes against the fingers | Thumb | Types | Share of grasps |
|---|---|---|---|---|
| `precision_pad` | the thumb's pad | abducted, pressing | 9, 24, 33, 8, 14, 7, 27, 6, 12, 13 | 35.4 % |
| `power_pad` | the thumb's pad | abducted, pressing | 31, 28, 26, 18 | 7.3 % |
| `power_palm_abducted` | the palm | abducted, wrapping | 1, 2, 3, 10, 11 | 21.6 % |
| `power_palm_adducted` | the palm | adducted, out of the way | 4, 5, 15, 30, 17 | 10.2 % |

Together they cover three quarters of the grasps in the study (74.5 %). The side grasps, such
as holding a key, are left out, and so are types 19 and 22. `vmc.grasp.taxonomy.type_of` names
the type a template stands for, here the tripod (14, circled): precision, pads, thumb and two
fingers, on a sphere. The [grasp taxonomy](../grasp-taxonomy.md) page shows the same table in
pictures, with a 3D view of a template for each type that the families cover.

## Virtual fingers

A grasp squeezes the object between two sides that push against each other, the virtual fingers
of Arbib and Iberall. The first, **VF1**, is the thumb in the pad families and the palm in the
palm families. The second, **VF2**, is the fingers that push back, one to four of them; in
`power_palm_abducted` the thumb, wrapped around the object, pushes with them. Fingers in neither
are **idle**. A *digit* is the thumb or a finger.

A family lists the VF2 it allows. When neither you nor the object's data name one, `compile` takes
the one with the most fingers that can hold the object on this hand.

## Where the object goes

`compile` also decides where in the hand the object is. Its thinnest side lies along the push
that holds it, and its longest side as near the line of the knuckles as that leaves:

- in the palm families the object lies on the palm, at the middle of the places where every
  fingertip reaches around it and pushes it into the palm;
- in the pad families it sits between the thumb and the fingers, off the palm, where every pressing
  site touches it and the thumb opposes the fingers best.

A disk, a cylinder no longer than its diameter, is the case to know about. The taxonomy draws it
facing the palm in the power disk (10), the palmar (30) and the precision disk (12), and so does
`compile`: flat on the palm in the palm families, held around its rim between the thumb and four
fingertips. With fewer fingers, the pads pinch it by its faces.

```{code-cell} python
:tags: [remove-input]
from IPython.display import HTML

disk = {"primitive": {"type": "cylinder", "size": [0.035, 0.015]}, "mass": 0.05}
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

When no place works, `compile` says so instead of guessing. To decide yourself, pass
`pose=`, the object's frame in the hand's base frame. The template's `approach.pose` is the same
thing seen from the object, which tells the arm where to bring the hand.

## The elements

A template places four kinds of element. Each but the last is gated: its force is multiplied by
a gate between 0 and 1, so it can be switched on and off smoothly while the hand closes.

**Contact springs.** Each pressing site (a fingertip, and for power grasps also the middle of
the middle phalanx, the bone before the last) gets a saturating spring on its distance $d$ to
the object's surface,

$$
f = -F \tanh\!\left(\frac{k\,(d - s - d_\mathrm{ref})}{F}\right),
\qquad
d_\mathrm{ref} = -\frac{F}{k}\,\operatorname{atanh}\frac{f_\mathrm{site}}{F},
$$

with $s$ the skin, the thickness of the pad between the bone and the surface (8 mm on ADAPT).
The rest $d_\mathrm{ref}$ is negative: inside the object. When the pad touches the surface,
$d = s$, and the spring presses with exactly $f_\mathrm{site}$. Far from the object, it pulls
with at most $F$, so a finger that misses the object does not fly off. The force $f_\mathrm{site}$
must be below $F$: `compile` refuses a grasp that asks for more.

**A damper on the same distance**, which slows the pads as they reach the surface.

**Posture springs** on the joint angles of the digits that do not press: they hold the idle
fingers in a posture of the hand map, and in the adducted palm family they hold the thumb beside
the index. Before contact, a posture spring also shapes the pressing fingers (`shape`) and the
thumb (`thumb`) so that they arrive with the pads facing the object.

**Gravity compensation** of the hand's own weight. It is the only element that is neither a
spring nor a damper, and it is never gated.

The palm gets no element: the arm places it. The table and other planes of the environment get a
one-sided spring on every site, which pushes the fingers out of the plane.

## How hard to squeeze

The force each site presses with comes from the object's weight. With friction $\mu$ at the
contacts, a virtual finger that pushes with $\lambda$ holds a weight up to $\mu \lambda$. Each of
the two could hold the object alone with

$$
\lambda = \text{margin}\cdot\frac{m g}{\mu} ,
$$

with a margin of 1 unless you raise it. The digits of VF2 share $\lambda$, equally unless a
`split` says otherwise; a digit's share is divided among its pressing sites. With the
default $\mu = 0.5$, a ball of 50 g needs $\lambda$ = 0.98 N: the thumb presses with 0.98 N and
each of two fingers with 0.49 N. `vmc.grasp.allocate` computes it.

$\lambda$, the split and a `squeeze` factor that scales every force are live Params: you can
change the grip while the hand holds the object.

## A coarse force limit

A hand can only press so hard. Each hand map states a coarse limit, the largest saturation $F$
any contact spring may have: 3 N on ADAPT, an assumption until measured. With $\mu = 0.5$ a pinch
then holds at most about 0.15 kg. The families start at $F$ = 2 N.

## Phases and gates

A template closes the hand in three phases, along a phase variable $z$ from 0 to 1:

- **preshape** ($z$ from 0 to 0.3): the posture springs shape the hand; the contact springs are
  off;
- **close** (0.3 to 0.7): the contact springs ramp on while the shaping springs ramp off;
- **hold** (0.7 to 1): the contact springs alone hold the object.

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

$z$ either follows time, $z = 10s^3 - 15s^4 + 6s^5$ with $s = t/T$, or is a live Param that an
operator moves. [Phases](../tutorials/phase.md) shows both.

## Why it stays safe: passivity

Every element of a template, except gravity compensation (which only cancels the hand's own
weight), is a spring or a damper. A sum of springs and dampers is passive: it can give back no
more energy than it stored (see [passivity](passivity.md)). So a template is passive, whatever
the object, the number of fingers or the gains.

What could break this is changing the template while it runs: turning a stretched spring on adds
energy. So `vmc.grasp.PhaseController` makes every change through an energy tank (see
[energy](../tutorials/energy.md)): the gates, the squeeze, the forces and the object's pose
change only as far as the tank can pay for the jump in stored energy. The tank refills from the
dampers, and turning a stretched spring off refills it too. A plan that tunes a template's Params
keeps its changes within the same budget with a `TankBudget` term (see
[quasi-static tuning](../tutorials/quasistatic.md)).

A [swap](../tutorials/phase.md#swap-templates) from one template to another blends the torques of
two controllers. That keeps the torques continuous, but no tank pays for the blend.

The `Slip` output stage (see [slip](../tutorials/slip.md)) is outside this budget too: short
pulses that unstick the motors. They have zero mean and a bounded size, so the energy they can
inject over a period is bounded, and the damping takes it out.

## Feasibility

Not every object fits every grasp on every hand. `vmc.grasp.feasibility(hand)` samples each
digit's joints within their ranges and reports what the hand can do with balls and cans:

- how close the thumb's tip gets to each fingertip and to the middle of each finger;
- for the pad families, the diameters of the spheres it can hold with each VF2: the thumb and
  each finger touch the sphere with their pads facing it within 30°, the sphere clears the palm,
  and the line between the thumb's contact and the fingers' lies within the friction cone,
  $\arctan \mu$, at both ends;
- for the palm families, the diameters of the cylinders it can hold across the palm: each
  fingertip (and the thumb's, when it presses) touches the cylinder with its pad facing the axis
  and pushes it into the palm.

`compile` starts from the same samples, and for a can between the pads, a disk or a box it checks
the object's own surface too, so it can refuse one whose thickness is in range. The largest spheres
are optimistic, since friction holds them only at its limit. Collisions between the digits are not
checked; they matter for the smallest, where several digits meet.
[Grasp families on ADAPT](../examples/grasp-families.md) lists the numbers.

## From contacts to a family

`vmc.grasp.taxonomy.classify` goes the other way: from what touches the object to the family
and VF2. It applies the taxonomy's criteria in order. When the palm touches, the grasp is palm
opposition, a power grasp. Otherwise the thumb's pad opposes the fingers': a precision grasp
when only the fingertips touch, a power grasp when the phalanges touch too. With the thumb
adducted and the palm free, the thumb presses the side of the index, a side grasp, which no
family covers.

```{code-cell} python
from virtualmodelcontrol.grasp import taxonomy

found = taxonomy.classify(["thumb.tip", "index.tip", "middle.tip"])
print(found.family, found.vf2)
side = taxonomy.classify(["thumb.tip", "index.middle"], thumb="adducted")
print(side.family)
```

The `reason` of each answer says in words which criteria decided. Site names cannot tell a finger's pad from its side, so the few side grasps with the thumb
abducted (the writing tripod, 20, for one) come out as pad opposition.

## The data

A template is compiled from four pieces of data, each a YAML file or a dictionary:

- the **family** (`vmc.grasp.family`): which digits press, the elements and their gains, the
  phases; four ship with the library;
- the **hand map** (`adapt.hand_map()`): where the hand's sites are, its postures, its force
  limit; the only part that knows the robot;
- the **object** (`vmc.grasp.object_entry`): a primitive (sphere, cylinder, box or
  superquadric), its size, its mass, and if you like the family and the fingers to grasp it with;
- the **environment** (optional): planes such as a table.

The grasp code never names a motor or a robot, so a new hand needs only its robot mechanism and a
hand map of its own: `vmc.grasp.hand_map` reads one, and the file of ADAPT,
`robots/adapt_hand.yaml` in the package, is an example.
