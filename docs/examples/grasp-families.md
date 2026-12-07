---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, feasibility, sizes
---

# Grasp families on ADAPT

In this example we compile the four grasp families on the ADAPT hand, look at each, and measure
what the hand can hold with each, against a grid check of the hand made before the templates
existed.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The four families

Each family on an object that suits it: a ball in a tripod (`precision_pad`), a larger ball
held against the pads and the middle phalanges (`power_pad`), a can wrapped by the fingers and
the thumb (`power_palm_abducted`), and a box held against the palm with the thumb aside
(`power_palm_adducted`).

```{code-cell} python
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import adapt

hand = adapt.hand_map()


def thing(kind, size, mass=0.05):
    return {"primitive": {"type": kind, "size": size}, "mass": mass}


cases = {
    "precision_pad": (thing("sphere", [0.02]), ["index", "middle"]),
    "power_pad": (thing("sphere", [0.04]), None),
    "power_palm_abducted": (thing("cylinder", [0.03, 0.08], 0.1), None),
    "power_palm_adducted": (thing("box", [0.02, 0.06, 0.02], 0.1), None),
}
templates = {name: vmc.grasp.compile(name, hand, obj, vf2=vf2)
             for name, (obj, vf2) in cases.items()}
for name, t in templates.items():
    kind = vmc.grasp.taxonomy.type_of(name, t.vf2, t.object.primitive)
    print(f"{name}: {kind.name} ({kind.number})")
```

```{code-cell} python
:tags: [remove-input]
from IPython.display import HTML

cells = "".join(
    f"<figure style='margin:0'>{viz.grasp_scene(t, height=300)._repr_html_()}"
    f"<figcaption style='text-align:center;margin-top:-.6em'>{name}</figcaption></figure>"
    for name, t in templates.items()
)
HTML("<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));"
     f"gap:0 12px'>{cells}</div>")
```

Drag each to turn it. In the pad families the thumb is VF1; in the palm families the palm is,
tinted, and the object lies against it. Contact springs run from each pad into the object;
rings mark the joints that posture springs hold.

```{code-cell} python
for name, template in templates.items():
    forces = template.forces()
    print(f"{name}: {len(forces)} contact springs, "
          f"lambda {template.allocation.lam:.2f} N")
```

In the power families, each finger presses with its tip and the middle of its middle phalanx,
so the force of a finger is split in two. In the abducted palm family the thumb is one more
digit of VF2, and the palm, placed by the arm, takes no element.

## What the hand can hold

`vmc.grasp.feasibility` samples each digit's joints within their ranges and checks diameters in
steps of 10 mm, with the motor that spreads the fingers at zero (the first range below) and with
it free:

```{code-cell} python
report = vmc.grasp.feasibility(hand)


def mm(r):  # a range [m], in millimeters
    if r is None:
        return "none"
    return f"{1000 * r[0]:.0f} to {1000 * r[1]:.0f}"


for family in ("precision_pad", "power_pad", "power_palm_abducted",
               "power_palm_adducted"):
    table = report.spheres if family in report.spheres else report.cylinders
    for vf2 in table[family]:
        home = report.range(family, vf2, spread=False)
        free = report.range(family, vf2, spread=True)
        print(f"{family:19s}  VF2 of {len(vf2)}  {mm(home) + ' mm':12s}  "
              f"spread free {mm(free)} mm")
```

```{code-cell} python
:tags: [remove-cell]
import numpy as np
from myst_nb import glue

r = report.range
glue("pp1", mm(r("precision_pad", ["index"])), display=False)
glue("pp4", mm(r("precision_pad", ["index", "middle", "ring", "pinky"])), display=False)
glue("pw1", mm(r("power_pad", ["index"])), display=False)
glue("pw4", mm(r("power_pad", ["index", "middle", "ring", "pinky"])), display=False)
four = ["index", "middle", "ring", "pinky"]
assert mm(r("power_palm_adducted", four)) == "20 to 120"
assert mm(r("power_palm_abducted", four)) == "20 to 100"
glue("straight", 1000 * float(report.straight), display=False)
check = vmc.grasp.sphere_centers(hand, "precision_pad", ["index"], 0.200)
glue("edge", float(np.degrees(check.angles.min())), display=False)
```

The pad families are checked on spheres, and the palm families on cylinders that lie across the
palm; [Feasibility](../concepts/grasping.md#feasibility) says when a grasp holds. A box or a disk of
the same thickness may fit less well, and `compile` checks it when it places it. The largest
spheres are optimistic, since friction holds them only at its limit: on a ball of 200 mm, the line
from the thumb's contact to the index's is at best {glue:text}`edge:.1f`° off the surface's
normals, and friction ends at $\arctan\mu$ = 26.6°.

## Against the grid check

Before the templates, a grid check of the hand gave these numbers. It took each fingertip 17.5 mm
along the hand's z axis from the last joint, as the library did up to 2.5.0, which is 6 to 10 mm
from the end of the finger. The table compares them with the report above, with the spread motor
at zero.

| | grid check | `feasibility` |
|---|---|---|
| precision pad, 1 finger | 10 to 150 mm | {glue:text}`pp1` mm |
| precision pad, 4 fingers | 60 to 160 mm | {glue:text}`pp4` mm |
| power pad, 1 finger | 40 to 140 mm | {glue:text}`pw1` mm |
| power pad, 4 fingers | 80 to 120 mm | {glue:text}`pw4` mm |
| palm, thumb abducted | 20 to 100 mm | 20 to 100 mm |
| palm, thumb adducted | 20 to 110 mm | 20 to 120 mm |
| thumb to straight finger pads | at least 68 mm | {glue:text}`straight:.0f` mm |

The palm families agree within 10 mm. The pad families agree at the small end, except four fingers
in a power pad, which need a larger sphere with the fingertips at the end of the fingers. They
differ at the large end: `feasibility` asks only that friction can hold the grasp, which the large
spheres still satisfy, while the grid check stopped earlier. Neither checks collisions between the
digits, which matter for small objects held with several fingers.

The thumb's tip reaches the tips of the index, the middle and the ring finger, and comes within
about 10 mm of the pinky's (0.8 to 5.1 mm for the four in the grid check):

```{code-cell} python
for where in ("tip", "middle"):
    reach = report.reach[where].items()
    gaps = ", ".join(f"{f} {1000 * d:.1f}" for f, d in reach)
    print(f"thumb tip to the {where}s [mm]: {gaps}")
```

To the middle phalanges of all but the middle finger, the report gives larger gaps than the grid
check (index 1.4, middle 0.9, ring 3.8, pinky 19.8 mm): it measures to the middle of the phalanx,
where a contact spring attaches, and the grid check to the nearest point along it.

## Next

The [grasp explorer](../grasp-explorer.md) shows these templates for every object and size, and
[your first grasp](../tutorials/first-grasp.md) runs one in simulation.
