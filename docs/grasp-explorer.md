---
keywords: hand, interactive, object, family
---

# Grasp explorer

The explorer shows the grasp templates on the ADAPT hand: pick a family, the fingers that press,
an object and its size, and see the template that `vmc.grasp.compile` builds, how hard each
finger presses, and where the grasp sits in the taxonomy. [Grasp templates](concepts/grasping.md)
explains the ideas behind it.

```{raw} html
<link rel="stylesheet" href="_static/grasp-explorer.css">
<div id="gx" class="gx"><p>The explorer needs JavaScript, and its 3D view needs WebGL.</p></div>
<script src="_static/grasp-explorer-data.js"></script>
<script src="_static/vmc-scene.js"></script>
<script src="_static/grasp-explorer.js"></script>
```

## How to read it

**The hand.** The bones of ADAPT inside a skin 8 mm thick, in the posture the template holds at
rest. The colors give each digit's role: VF1 (the thumb, or the palm in the palm families)
pushes against VF2, the fingers you pick; the idle fingers take no part. Drag the view to turn
it; click it, then scroll to zoom; double-click to reset it.

**The springs.** Each contact spring runs from a pad to its rest, the dot inside the object. The
deeper the rest, the harder the pad presses once the object stops it. Rings on the joints are
posture springs.

**The object.** A ball, a can, a disk 30 mm thick or a box, where `compile` places it: on the palm,
or between the thumb and the fingers, its thinnest side along the push. A disk faces the palm in
the palm families and between the thumb and four fingertips; fewer fingers pinch it by its faces.

**Size.** A family holds a range of sizes on this hand. Outside it `compile` refuses the grasp,
and the view shows the nearest size it holds, greyed.

**Mass.** The mass sets λ, the force with which each virtual finger squeezes. A contact spring
presses with less than its saturation $F$, 2 N unless you raise it, up to 3 N on ADAPT: past
that the template refuses the mass.

**Phase z.** Along $z$ the template shapes the hand (preshape), closes it on the object (close)
and holds it (hold); moving $z$ fades each group of springs in and out with its gate.

**In the taxonomy.** The 17 cells of Feix et al. (2016), with this family's cells colored and
the grasp type circled. The [grasp taxonomy](grasp-taxonomy.md) has a picture for each type.

**In Python.** The call that builds what you see, to copy into your own script.

Every number was computed by the library when this page was built, by
`docs/scripts/grasp_explorer_data.py`; the browser only draws them. The address keeps what you
picked, so a link can open a given grasp, such as
<a href="#family=power_palm_abducted&amp;fingers=index-middle-ring-pinky&amp;object=disk&amp;size=80">a disk
80 mm across held against the palm</a>.

## Next

[Your first grasp](tutorials/first-grasp.md) runs a template in simulation, and
[the families on ADAPT](examples/grasp-families.md) measures what each family can hold.
