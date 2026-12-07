---
file_format: mystnb
kernelspec:
  name: python3
---

# Finger and hand kinematics

The ADAPT finger and the ADAPT hand have fewer motors than joints, because tendons and cables
connect some of the joints. Controlling them requires the answer to two questions. How do the joints
turn when the motors turn? And where is the fingertip then? This page answers both, first for the
finger and then for the hand. The equations are those of `robots.adapt`.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
:tags: [remove-cell]
import numpy as np
from myst_nb import glue
from virtualmodelcontrol.robots import adapt

a, b, c = adapt.LINK_LENGTHS
glue("a", 1000 * a, display=False)
glue("b", 1000 * b, display=False)
glue("c", 1000 * c, display=False)
glue("mcp", float(adapt.COUPLING[0, 0]), display=False)
glue("pip", float(adapt.COUPLING[1, 1]), display=False)
```

## The finger

The finger has three phalanges, called proximal, middle and distal, which are {glue:text}`a:.1f`,
{glue:text}`b:.1f` and {glue:text}`c:.1f` mm long. The three joints have the names used in anatomy:
MCP (metacarpophalangeal), PIP (proximal interphalangeal) and DIP (distal interphalangeal). They all
turn around $x$. When the finger is straight it points along $y$, and when it bends, the tip moves
towards $z$.

```{code-cell} python
:tags: [remove-input]
from schematics import finger as schematic
schematic.figure();
```

### Motors to joints

There are two motors. The first pulls a cable that goes around a pulley on the MCP joint. The second
moves the PIP joint with another cable, and the DIP joint turns together with it. If $q_0$ and $q_1$
are the angles of the motors, then

$$
\theta_\text{MCP} = \frac{r_p}{r_m}\,q_0, \qquad
\theta_\text{PIP} = \theta_\text{DIP} = \frac{r_m}{c_p}\,q_1,
$$

where $r_m$ is the radius of the motor pulley, $r_p$ that of the MCP pulley, and $c_p$ the cable
constant of the PIP joint. With the default dimensions the two ratios are {glue:text}`mcp:.3f` and
{glue:text}`pip:.3f`. This can be written as a matrix, $\theta = C\,q$, and in the library it is a
`LinearCoupling`.

### Joints to the fingertip

Each joint also turns everything that comes after it. So the angles add up, and the three phalanges
are inclined by $\phi_1 = \theta_\text{MCP}$, $\phi_2 = \phi_1 + \theta_\text{PIP}$ and
$\phi_3 = \phi_2 + \theta_\text{DIP}$. The fingertip is at

$$
p = \begin{bmatrix}
0 \\
a\cos\phi_1 + b\cos\phi_2 + c\cos\phi_3 \\
a\sin\phi_1 + b\sin\phi_2 + c\sin\phi_3
\end{bmatrix},
$$

in the base frame of the finger. The Jacobian with respect to the motors is
$J = (\partial p/\partial\theta)\,C$. It doesn't have to be derived by hand, because the library
computes it automatically.

```{code-cell} python
:tags: [remove-cell]
import virtualmodelcontrol as vmc

kin = vmc.Kinematics(adapt.finger())
for q in np.random.default_rng(0).uniform(-1.0, 1.0, (5, 2)):
    phi = np.cumsum(adapt.COUPLING @ q)
    p = [0.0, a * np.cos(phi[0]) + b * np.cos(phi[1]) + c * np.cos(phi[2]),
         a * np.sin(phi[0]) + b * np.sin(phi[1]) + c * np.sin(phi[2])]
    assert np.allclose(kin.position(q, "tip"), p, atol=1e-12)
```

## The hand

```{code-cell} python
:tags: [remove-cell]
glue("motors", len(adapt.HAND_MOTORS), display=False)
glue("joints", adapt.hand_coupling().shape[0], display=False)
C = adapt.hand_coupling()
spread = adapt.HAND_MOTORS.index("spread")
rows = {f: 4 + 4 * k for k, f in enumerate(("index", "middle", "ring", "pinky"))}
coefficients = [f"{C[rows[f], spread]:+.3f}" if C[rows[f], spread] else "0" for f in rows]
glue("spread", ", ".join(coefficients[:3]) + " and " + coefficients[3], display=False)
```

The hand works in the same way, with more joints. It has a thumb and four fingers, and each is a
chain of joints that starts at the base of the hand. The thumb has the joints CMC1, CMC2
(carpometacarpal), MCP and IP (interphalangeal). Each finger has a joint that spreads it, and then
MCP, PIP and DIP. Their positions and axes are in the tables `HAND_JOINTS` and `HAND_FINGER_BASES`
of `robots.adapt`.

There are {glue:text}`motors:.0f` motors for {glue:text}`joints:.0f` joints, again with
$\theta = C\,q$:

- Each joint of the thumb has its own motor.
- Each finger has one motor for the MCP joint, and one for the PIP and DIP joints together, like the
  single finger.
- One motor spreads the fingers. For each radian of this motor, the index, middle, ring and pinky
  turn by {glue:text}`spread` rad, so the middle finger doesn't move.

```{code-cell} python
:tags: [remove-input]
from schematics import hand as hand_schematic
hand_schematic.figure();
```

The joints can't turn freely in every direction. Their limits are in `adapt.JOINT_LIMITS` for the
finger and `adapt.HAND_JOINT_LIMITS` for the hand, and the joint-limit springs keep them there.
