---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, demonstrations, imitation, ProMP, fit, grasp
---

# Learn templates

In this tutorial we learn the parts of a grasp template from data: the object's primitive from
points of its surface, the forces and postures from a recording of the hand holding it, and the
approach motion from a few demonstrations, as a probabilistic movement primitive.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The object from points

A camera or a probe gives points on the object's surface. `fit_primitive` finds the sphere,
cylinder or box that fits them best, and its pose in the points' frame. Here 80 noisy points of
a can, 25 mm in radius and 100 mm long, lying on its side:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import adapt

rng = np.random.default_rng(0)
can = vmc.grasp.Primitive("cylinder", (0.025, 0.05))
side = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # axis along y
points = can.surface(16) @ side.T + [0.0, 0.1, 0.03]
points += rng.normal(0.0, 5e-4, points.shape)  # 0.5 mm of noise

primitive, pose = vmc.grasp.fit_primitive(points, type="cylinder")
print(np.round(primitive.size, 4), np.round(pose[:3, 3], 4))
```

The size and the center come back within a fraction of a millimeter. The pose's $z$ axis is
the can's axis. Points from one side are enough, as a camera gives them, but the primitive ends
where they end: a can that shows only its lid comes back as a thin disk. With a mass, `vmc.grasp.Object(primitive, mass=0.1)` is an object that `compile`
takes.

## Forces and postures from a recording

A recording of the hand holding an object gives its configuration, the torques its motors
applied and which sites touched the object. `vmc.grasp.fit` finds the contact forces and the
posture targets of a template that would apply the same torques. Each motor at rest can be off
by up to its breakaway torque without moving, so the fit only asks the torques to agree within
that band, and among the templates that do, it takes the one with the smallest posture
corrections and forces. It is a linear program:

$$
\min \sum_j (w_j^+ + w_j^-) + \gamma \sum_s p_s
\quad\text{such that}\quad
\left|\tau_\mathrm{meas} - \tau_\mathrm{template}(w, p)\right| \le F_b ,
$$

where $w_j^+ - w_j^-$ corrects the posture target of joint $j$, $p_s$ is the force at site $s$, at
least $\varepsilon$ = 0.01 N where the site touches and zero elsewhere, $\gamma$ weighs the forces
against the corrections, and $F_b$ are the breakaway torques. We make a recording from a template
whose forces we know, a tripod holding a ball, and add noise within the band. We try two bands:
the hand's, and one ten times narrower.

```{code-cell} python
hand = adapt.hand_map()
ball = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}
known = vmc.grasp.compile("precision_pad", hand, ball,
                          vf2=["index", "middle"])
q = known.grasped()  # the hand around the ball
center = known.params["pose.position"].value
kin = vmc.Kinematics(hand.robot)

torque, normals = np.zeros(13), {}
for name, force in known.forces().items():
    site = hand.sites[name]
    p = kin.position(q, site.site, offset=site.offset)
    normals[name] = (p - center) / np.linalg.norm(p - center)
    J = kin.jacobian(q, site.site, offset=site.offset)
    torque -= J.T @ normals[name] * force  # pressing into the ball


def fit_with_band(band):
    """Give the hand the breakaway torque ``band`` [N·m], and fit a
    recording whose torques are off by up to 2/3 of it."""
    hand.breakaway.value = np.full(13, band)  # [N·m]
    noisy = torque + rng.uniform(-2 / 3 * band, 2 / 3 * band, 13)
    return vmc.grasp.fit(hand, q, noisy, list(known.sites), normals)


for band in (0.045, 0.0045):
    result = fit_with_band(band)
    fitted = ", ".join(f"{result.forces[s]:.2f}" for s in known.sites)
    print(f"band {band} N·m: fitted {fitted} N")
true = ", ".join(f"{known.forces()[s]:.2f}" for s in known.sites)
print(f"true: {true} N")
hand.breakaway.value = np.full(13, 0.045)
```

With the hand's band, 0.045 N·m, the fit returns the smallest forces the band allows, far below
the true ones: 0.045 N·m on a lever arm of about 5 cm is about 1 N, as much as the forces
themselves. A recording can only fix the forces to within its band, which is a property of the
hand, not of the fit. With a band ten times narrower, the forces come back within about
0.1 N, still a little low. So record with the motors kept moving, for example by [Slip](slip.md),
and take the fitted forces as low estimates otherwise.

```{code-cell} python
:tags: [remove-cell]
for s in known.sites:
    assert abs(result.forces[s] - known.forces()[s]) < 0.15, (s, result.forces[s])
```

The result holds a family file in the hand-agnostic syntax (the digits, the split of the
force) and a table with the hand's own numbers (the forces, the posture targets in joint
angles):

```{code-cell} python
print("VF2:", result.family["vf2"]["default"])
print("split [N]:", np.round(result.family["allocation"]["split"], 2))
print("table:", ", ".join(result.table))
```

To use them, add the postures to the hand map, `hand.postures.update(result.table["postures"])`,
and give `result.family` to `compile` in place of a family's name. The template keeps the split of
the recording, and its $\lambda$ comes from the object's mass, as for every template.

## The approach from demonstrations

A grasp starts before the template closes the hand: the hand moves to the object. A
probabilistic movement primitive (ProMP) learns that motion from a few demonstrations, three to
five, and generalizes to new objects. Record the motion in the object's frame, so that it does
not depend on where the object stands, and over the same phase $z$ from 0 to 1.

Here are four demonstrations of the hand's approach to cans of four sizes: its distance from the
can's axis and its height, over $z$. A bigger can is approached from further away:

```{code-cell} python
from virtualmodelcontrol.learning import ProMP

z = np.linspace(0.0, 1.0, 60)
sizes = [0.03, 0.04, 0.05, 0.06]  # [m], the cans' diameters


def demonstration(size):
    """The approach to a can of this diameter: distance and height [m]."""
    distance = size / 2 + 0.008 + 0.12 * (1 - z) ** 2
    height = 0.05 * np.sin(np.pi * z) * (1 + 5 * size)
    noise = rng.normal(0, 5e-4, (60, 2))  # [m]
    return np.stack([distance, height], axis=1) + noise


demos = [(z, demonstration(s)) for s in sizes]
promp = ProMP(2).fit(demos, contexts=sizes)
```

`condition_on_context` gives the primitive for a new can, 45 mm across, and `condition` makes it
end exactly at the can's surface:

```{code-cell} python
new = promp.condition_on_context(0.045)
new = new.condition(1.0, [0.045 / 2 + 0.008, 0.0])
mean = new.mean(z)
spread = np.sqrt(new.cov(0.5)[0, 0])  # [m], at z = 0.5
print(f"standard deviation of the distance: {1000 * spread:.1f} mm")

fig, ax = plt.subplots()
for s, (_, y) in zip(sizes, demos):
    ax.plot(z, 1000 * y[:, 0], color="0.7", lw=1)
ax.plot(z, 1000 * mean[:, 0], lw=2.5)
ax.set_xlabel("phase $z$")
ax.set_ylabel("distance from the axis [mm]");
```

The grey lines are the demonstrations, the colored line the new motion. It lies between the
demonstrations for 40 and 50 mm and ends at the can's surface. The standard deviation tells how
far apart motions to a can of this size are. It is small here, since these demonstrations differ only
by the can's size and by the noise.

```{code-cell} python
:tags: [remove-cell]
assert abs(mean[-1, 0] - (0.045 / 2 + 0.008)) < 1e-4
between = (demos[1][1][:, 0] - 1e-3 <= mean[:, 0]) & (mean[:, 0] <= demos[2][1][:, 0] + 1e-3)
assert between[:50].all()
```

## Next

[Grasp families on ADAPT](../examples/grasp-families.md) shows what each family can hold, and the
[grasp explorer](../grasp-explorer.md) shows the templates for every object and size.
