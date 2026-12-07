---
hide-toc: true
keywords: hand, types, GRASP, pinch, pictures
---

# Grasp taxonomy

People use many different grasps. The GRASP taxonomy puts them in order and distinguishes 33 types.
This page shows which of them the library can build, and what they look like on the ADAPT hand.
Click on a picture to turn it in 3D.

```{raw} html
<link rel="stylesheet" href="_static/grasp-taxonomy.css">
<div id="gt" class="gt" data-explorer="grasp-explorer.html" data-start="14"><p>The pictures need JavaScript and WebGL.</p></div>
<script src="_static/grasp-taxonomy-data.js"></script>
<script src="_static/vmc-scene.js"></script>
<script src="_static/grasp-taxonomy.js"></script>
```

## How to read it

**The layout** is the same as in the paper (Fig. 4). The columns say what the grasp is for (power,
precision, or something in between), what the fingers push against (the palm, the pad of the thumb,
or the side of a finger), and which fingers press, from the index (2) to the pinky (5). The rows say
where the thumb is. *Abducted* means opposite the fingers, and *adducted* means beside them.

**The pictures** are real templates. Each type has an object, and `vmc.grasp.compile` placed it in
the hand and built the springs. The code is next to the large view. The other way around,
`vmc.grasp.taxonomy.type_of` recognizes the type of a template. It finds the right one for all the
pictures except the fixed hook (15), which has the same template as the adducted thumb (4).

**The colors** are the four families of the library. They cover 24 of the 33 types. In the study,
these are 74.5 % of the grasps that people used at work.

**The hatched types** have no template. In seven of these nine, the object is held against the side
of a finger, like a key (the lateral grasp, 16). The templates press only with the pads and the
palm. The other two are the distal type (19) and the parallel extension (22).

All the templates were simulated, as in [A first grasp](tutorials/first-grasp.md). Within 8 s, every
contact spring presses with the force it should have. In the power grasps, a finger may touch first
with only one of its two points, and until the other arrives this point presses harder. The power
sphere (11) takes the longest.

The taxonomy was published by T. Feix, J. Romero, H.-B. Schmiedmayer, A. M. Dollar and D. Kragic,
[The GRASP taxonomy of human grasp types](https://doi.org/10.1109/THMS.2015.2470657), IEEE
Transactions on Human-Machine Systems 46(1), 2016.

## Next

- [Grasp templates](concepts/grasping.md) explains what a template contains.
- In the [grasp explorer](grasp-explorer.md), the object, its size and its mass can be changed.
