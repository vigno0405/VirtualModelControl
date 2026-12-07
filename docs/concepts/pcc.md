---
file_format: mystnb
kernelspec:
  name: python3
keywords: constant curvature, continuum, Helyx
---

# Soft-arm kinematics

A soft arm doesn't have joints, so its shape needs another description. The arm is divided into
segments, and each one is assumed to bend like an arc of a circle. This is called *piecewise
constant curvature* (PCC). It is simple, and it works well for arms like the Helyx. This page gives
the equations that the `PCC` model uses.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
:tags: [remove-input]
from schematics import pcc
pcc.figure();
```

## One segment

Segment $i$ is described by three numbers in meters, $\Delta_i = (D_x, D_y, D_l)$. The first two
bend the segment in the direction $(D_x, D_y)$, and the third makes it longer. $L_0$ is the length
at rest, $d$ the radius of the section, and $s$ the position along the segment, from 0 to 1. The
amount of bending $\rho$ and the angle $\theta$ at the position $s$ are

$$
\begin{gathered}
\rho = \sqrt{D_x^2 + D_y^2 + \varepsilon}, \\
\theta(s) = s\,\rho/d .
\end{gathered}
$$

The frame at $s$ is rotated by $\theta$ around the axis $(-D_y, D_x, 0)/\rho$. Its origin is

$$
t(s) = \frac{d\,(L_0 + D_l)}{\rho^2}
\begin{bmatrix} D_x (1 - \cos\theta) \\ D_y (1 - \cos\theta) \\ \rho \sin\theta \end{bmatrix},
$$

which is the point at a distance $s\,(L_0 + D_l)$ along an arc with radius $d\,(L_0 + D_l)/\rho$.
The $z$ axis of the frame is tangent to the arc. The small number $\varepsilon$ ($10^{-12}$ m²)
avoids a division by zero when the segment is straight.

## The whole arm

The configuration of the whole arm contains the segments one after the other, from the base to the
tip, $q = (\Delta_1, \dots, \Delta_n)$. Each segment starts where the previous one ends.

The position along the whole arm is again a number $s$ from 0 to 1, proportional to the length at
rest. So segment $i$ goes from $b_{i-1}$ to $b_i$, with
$b_i = \sum_{j \le i} L_{0,j} / \sum_j L_{0,j}$. In `arm.point(s=...)`, $s$ can also be a symbol.
This means that even the point where a spring is attached can be optimized.

## Tendons

If a tendon is at the angle $\delta$ around the section, its length changes by

$$
\Delta L = D_l - D_x \cos\delta - D_y \sin\delta ,
$$

where $d$ doesn't appear because it is already included in $D_x$ and $D_y$. The motor of this tendon
has a spool with radius $r$, and turns by $\theta_m = -\Delta L / r$. The sign means that a positive
angle pulls the tendon.

With three tendons for each segment the opposite direction is possible too, and $\Delta$ can be
computed exactly from the angles of the motors. This gives the shape of the arm without other
sensors, as long as the tendons are taut.

For the torques, the motors have to satisfy $B u = \tau$, with
$B = (\partial\theta_m/\partial\Delta)^\top$. The [efficiency](efficiency.md), which is 1 by
default, then says how much of these torques arrives.

## The templates

`robots.helyx` builds the Helyx arms with these equations. There are three of them, named after the
lengths of their segments in mm. They are used in the examples of the [soft
arm](../examples/soft-arm.md) mounted on its side, the [hanging arm](../examples/hanging-arm.md) and
the [two arms](../examples/two-arms.md):

```{code-cell} python
:tags: [remove-input]
from IPython.display import Markdown
from virtualmodelcontrol.robots import helyx

used = {"145-145-145": "soft arm", "145-290-290": "hanging arm", "290-145-145": "two arms"}
rows = ["| Geometry | Used in | Segments, base to tip | Gravity in the base frame | Encoder sign |",
        "|---|---|---|---|---|"]
for name, spec in helyx.GEOMETRIES.items():
    lengths = ", ".join(f"{1000 * L:.0f}" for L in spec["L0"]) + " mm"
    gravity = "[" + ", ".join(f"{g:g}" for g in spec["gravity"]) + "] m/s²"
    rows.append(f"| `{name}` | {used[name]} | {lengths} | {gravity} "
                f"| {helyx.ENCODER_SIGN[name]:+.0f} |")
Markdown("\n".join(rows))
```

For a different arm, the dimensions can be given as arguments. The number of segments, their lengths
and radii, the angles of the tendons and the masses can all change:

```{code-cell} python
import numpy as np
from virtualmodelcontrol.robots import helyx

short = helyx.arm(
    lengths=(0.2, 0.2),  # [m], two segments
    tendon_angles=np.radians([[0, 120, -120], [60, 180, -60]]),
)
short.actuation.motor_sizes(short.space)  # 6 motor angles and 6 rates
```
