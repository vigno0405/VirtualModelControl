---
hide-toc: true
keywords: hand, types, GRASP, pinch, pictures
---

# Grasp taxonomy

The GRASP taxonomy sorts the grasps people use into 33 types. This page shows which of them have
a template, and what that template looks like on the ADAPT hand. Click a picture to turn it in
3D.

```{raw} html
<link rel="stylesheet" href="_static/grasp-taxonomy.css">
<div id="gt" class="gt" data-explorer="grasp-explorer.html" data-start="14"><p>The pictures need JavaScript and WebGL.</p></div>
<script src="_static/grasp-taxonomy-data.js"></script>
<script src="_static/vmc-scene.js"></script>
<script src="_static/grasp-taxonomy.js"></script>
```

## How to read it

**The layout** is that of the taxonomy (Fig. 4 of the paper below). The columns say what the
grasp is for (power, precision or in between), what pushes against the fingers (the palm, the
thumb's pad, or the side of a finger) and which fingers press: VF2, from the index (2) to the
pinky (5). The rows say where the thumb is: abducted, opposite the fingers, or adducted, beside
them.

**The pictures** are templates. For each type we picked an object, and `vmc.grasp.compile` placed
it in the hand and built the springs that hold it, with the family and the fingers of that type.
The call is beside the large view.
`vmc.grasp.taxonomy.type_of` then names the type back from the template. It does so for all of
them but the fixed hook (15), whose template is that of the adducted thumb (4).

**The colors** are the four families. They cover 24 of the 33 types, and 74.5 % of the grasps
that the paper counts in people at work.

**Hatched** types have no template. Seven of the nine hold the object against the side of a
finger, as one holds a key (the lateral grasp, 16), and the templates press with the pads and the
palm only. The other two are the distal type (19) and the parallel extension (22).

We simulated each template closing on its object, as in [Your first grasp](tutorials/first-grasp.md).
Within 8 s, every contact spring of every template presses with its force. Until a finger's tip and
middle phalanx both touch, the one that does presses harder; that takes longest in the power sphere
(11).

The taxonomy is from T. Feix, J. Romero, H.-B. Schmiedmayer, A. M. Dollar and D. Kragic, [The
GRASP taxonomy of human grasp types](https://doi.org/10.1109/THMS.2015.2470657), IEEE
Transactions on Human-Machine Systems 46(1), 2016.

## Next

[Grasp templates](concepts/grasping.md) explains what a template contains, and the
[grasp explorer](grasp-explorer.md) changes the object, its size and its mass.
