---
keywords: hand, interactive, object, family
---

# Grasp explorer

This page shows the grasp templates on the ADAPT hand. Choose a family, the fingers that press, an
object and its size. The page shows the grasp that `vmc.grasp.compile` builds, how hard each finger
presses, and which type of human grasp it corresponds to. If something isn't clear, the explanations
are below, and [Grasp templates](concepts/grasping.md) explains the ideas.

```{raw} html
<link rel="stylesheet" href="_static/grasp-explorer.css">
<div id="gx" class="gx"><p>The explorer needs JavaScript, and its 3D view needs WebGL.</p></div>
<script src="_static/grasp-explorer-data.js"></script>
<script src="_static/vmc-scene.js"></script>
<script src="_static/grasp-explorer.js"></script>
```

## How to read it

**The hand.** The view shows the bones of the ADAPT hand inside a skin of 8 mm, in the posture of
the grasp. The colors show the role of each finger. VF1 is the thumb, or the palm in the palm
families. It pushes against VF2, which are the selected fingers. The others are idle. Drag to turn
the view, click and then scroll to zoom, and double-click to go back.

**The springs.** Each spring goes from a pad to a dot inside the object. The deeper the dot, the
harder the pad presses. The rings are springs that hold a joint in its posture.

**The object.** It can be a ball, a can, a disk that is 30 mm thick, or a box. `compile` decides
where it goes, on the palm or between the thumb and the fingers, with its thinnest side between the
two that push. A disk lies flat on the palm, or four fingertips and the thumb hold it around its
rim. With fewer fingers, it is pinched by its faces.

**The size.** With each family the hand can hold only certain sizes. `compile` refuses any other
size. The view then shows the closest size that works, in gray.

**The mass.** The mass determines λ, the force with which the two sides squeeze the object. A
contact spring can press with at most 2 N, or up to 3 N on ADAPT with a higher limit. If the object
is too heavy for this, the template refuses it.

**The phase z.** A grasp has three phases. First the hand takes its shape, then it closes on the
object, and then it holds. Move $z$ to see how the springs are switched on and off.

**In the taxonomy.** This is the table of human grasps by Feix et al. (2016). The cells of the
current family are colored, and the type of this grasp is circled. In the [grasp
taxonomy](grasp-taxonomy.md) there is a picture for each type.

**In Python.** This is the code that builds the grasp in the view. It can be copied into a program.

All the numbers were computed by the library when this page was built, with
`docs/scripts/grasp_explorer_data.py`, and the browser only draws them. The address of the page
remembers the selection, so a link can point to a certain grasp, for example <a
href="#family=power_palm_abducted&amp;fingers=index-middle-ring-pinky&amp;object=disk&amp;size=80">a
disk of 80 mm held against the palm</a>.

## Next

- [A first grasp](tutorials/first-grasp.md) simulates a grasp from the beginning to the end.
- [Grasp families on ADAPT](examples/grasp-families.md) measures what the hand can hold.
