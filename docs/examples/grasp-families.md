---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, feasibility, sizes
---

# Grasp families on ADAPT

What can the ADAPT hand hold? This example tries the four families of grasps, shows each in 3D, and
measures the sizes of the objects that the hand can grasp. Then it compares the result with an
earlier study of the same hand.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The four families

Each family has an object that suits it:

- `precision_pad` holds a small ball with the fingertips, here with three digits;
- `power_pad` holds a larger ball, with the fingertips and the middle phalanges;
- `power_palm_abducted` holds a can against the palm, with the fingers and the thumb around it;
- `power_palm_adducted` holds a box against the palm, with the thumb on the side.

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

Each hand can be turned with the mouse. In the first two families the fingers push against the
thumb. In the other two they push against the palm, which is colored, and the object lies on it. The
springs go from the pads into the object, and the rings mark the joints that are held in a posture.

```{code-cell} python
for name, template in templates.items():
    forces = template.forces()
    print(f"{name}: {len(forces)} contact springs, "
          f"lambda {template.allocation.lam:.2f} N")
```

In the power grasps each finger presses with two points, the fingertip and the middle phalanx, and
its force is divided between them. In the `power_palm_abducted` family, the thumb pushes together
with the other fingers. The palm has no spring, because the arm decides where it is.

## What the hand can hold

`vmc.grasp.feasibility` tries many configurations of every finger, and finds out which diameters the
hand can hold, in steps of 10 mm. The ADAPT hand has a motor that spreads the fingers. The first
range is with this motor at zero, and the second with the motor free to move:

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
assert mm(r("power_palm_abducted", four)) == "20 to 110"
glue("straight", 1000 * float(report.straight), display=False)
check = vmc.grasp.sphere_centers(hand, "precision_pad", ["index"], 0.200)
glue("edge", float(np.degrees(check.angles.min())), display=False)
```

The objects are spheres for the first two families, and cylinders that lie across the palm for the
palm families. The exact conditions are in [Feasibility](../concepts/grasping.md#feasibility). A box
or a disk of the same thickness can be more difficult, and `compile` checks it when it places the
object.

Don't trust the largest spheres too much. The hand can hold them only if friction works at its very
limit. For a ball of 200 mm, the line between the thumb and the index is at best
{glue:text}`edge:.1f`° from the direction perpendicular to the surface, and with friction it can be
at most 26.6° ($\arctan\mu$).

## Against the grid check

Before the templates existed, the hand had been studied with another program that tried the
configurations on a regular grid. The two can be compared, with the motor that spreads the fingers
at zero. There is one difference to keep in mind. The old study placed the fingertips 17.5 mm along
the $z$ axis of the hand, as the library did up to version 2.5.0, and this is 6 to 10 mm away from
the real end of the finger.

| | Earlier study | `feasibility` |
|---|---|---|
| Precision pad, 1 finger | 10 to 150 mm | {glue:text}`pp1` mm |
| Precision pad, 4 fingers | 60 to 160 mm | {glue:text}`pp4` mm |
| Power pad, 1 finger | 40 to 140 mm | {glue:text}`pw1` mm |
| Power pad, 4 fingers | 80 to 120 mm | {glue:text}`pw4` mm |
| Palm, thumb abducted | 20 to 100 mm | 20 to 110 mm |
| Palm, thumb adducted | 20 to 110 mm | 20 to 120 mm |
| From the thumb to the pads of the straight fingers | at least 68 mm | {glue:text}`straight:.0f` mm |

The palm families agree within 10 mm. The others agree for the small objects, except for the power
pad with four fingers, where the corrected fingertips need a larger sphere. For the large objects
they differ, because `feasibility` accepts everything that friction can hold, while the old study
stopped earlier.

Neither of them checks if the fingers collide with each other. This matters for small objects held
with many fingers.

Another question is how close the thumb comes to the other fingers. It reaches the tips of the
index, the middle and the ring finger, and arrives within about 10 mm of the pinky. (The earlier
study found between 0.8 and 5.1 mm for the four fingers.)

```{code-cell} python
for where in ("tip", "middle"):
    reach = report.reach[where].items()
    gaps = ", ".join(f"{f} {1000 * d:.1f}" for f, d in reach)
    print(f"thumb tip to the {where}s [mm]: {gaps}")
```

For the middle phalanges the distances are larger than in the earlier study, which found 1.4, 0.9,
3.8 and 19.8 mm, except for the middle finger. The reason is that the distance is measured to the
middle of the phalanx, where the spring is attached, and not to its closest point.

## Next

- The [grasp explorer](../grasp-explorer.md) shows these grasps for many objects and sizes.
- [A first grasp](../tutorials/first-grasp.md) simulates one of them.
