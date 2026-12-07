---
file_format: mystnb
kernelspec:
  name: python3
keywords: hand, demonstrations, imitation, ProMP, fit, grasp
---

# Learn templates

A template needs some information that may be missing: the shape of the object, the forces of the
fingers, and how the hand should approach. This tutorial obtains them from data. The shape of an
object comes from points measured by a camera, the forces and the postures from a recording of the
hand, and the approach from a few demonstrations.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The object from points

A depth camera measures many points on the surface of the object. `fit_primitive` finds the sphere,
the cylinder or the box that fits them best, and where it is. The example has 80 points on a can
with a radius of 25 mm and a length of 100 mm that lies on its side, with some noise:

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

The size and the center are right within a fraction of a millimeter. The $z$ axis of the pose is the
axis of the can.

The camera doesn't have to see the whole object. Points from one side are enough. But the shape ends
where the points end, so if the camera sees only the lid of a can, the result is a thin disk.

With the mass, `vmc.grasp.Object(primitive, mass=0.1)` is an object that `compile` accepts.

## Forces and postures from a recording

Now suppose that the hand was moved to a good grasp by hand, and recorded: the configuration, the
torques of the motors, and which parts of the hand touched the object. `vmc.grasp.fit` looks for a
template that would give the same torques.

There is a difficulty. Because of friction, a motor at rest can have a torque that is wrong by up to
its breakaway torque $F_b$, and it still doesn't move. So the torques have to agree only within this
band. Among all the templates for which this is true, the fit chooses the one with the smallest
forces and the smallest corrections of the posture:

$$
\min \sum_j (w_j^+ + w_j^-) + \gamma \sum_s p_s
\quad\text{such that}\quad
\left|\tau_\mathrm{meas} - \tau_\mathrm{template}(w, p)\right| \le F_b ,
$$

In this formula $w_j^+ - w_j^-$ is the correction of the posture of joint $j$, and $p_s$ is the
force at the contact $s$. The force is at least 0.01 N where there is a contact, and zero elsewhere.
$\gamma$ says how important the forces are compared with the corrections. This is a linear program,
so it is solved quickly.

A test needs a recording for which the answer is known. This one comes from a template that holds a
ball with three digits, with its torques and some noise. The fit runs with the breakaway torque of
the hand, and then with one that is ten times smaller:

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

With the breakaway torque of the hand, the fitted forces are much too small. This isn't a mistake of
the fit. A torque of 0.045 N·m, at a distance of about 5 cm, corresponds to about 1 N, which is as
much as the forces themselves. So the recording simply doesn't contain the information. When
friction is ten times smaller, the forces are right within about 0.1 N, still a little low.

The practical advice is to keep the motors moving during the recording, for example with
[Slip](slip.md). Otherwise, the fitted forces are probably too low.

```{code-cell} python
:tags: [remove-cell]
for s in known.sites:
    assert abs(result.forces[s] - known.forces()[s]) < 0.15, (s, result.forces[s])
```

The result has two parts. The `family` contains what doesn't depend on the hand: which fingers
press, and how they share the force. The `table` contains the numbers of this hand, which are the
forces and the angles of the posture:

```{code-cell} python
print("VF2:", result.family["vf2"]["default"])
print("split [N]:", np.round(result.family["allocation"]["split"], 2))
print("table:", ", ".join(result.table))
```

To use them, add the postures to the hand map with `hand.postures.update(result.table["postures"])`,
and give `result.family` to `compile` instead of the name of a family. The fingers will share the
force as in the recording. The total force is computed from the mass of the object, as for any other
template.

## The approach from demonstrations

Before the hand closes, it has to reach the object. This motion can be learned from a few
demonstrations with a *probabilistic movement primitive* (ProMP). Three to five are enough. From
them it learns both the average motion and how much the motions differ, and it can adapt to a new
object.

In the demonstrations, record the position of the hand relative to the object, so that it doesn't
matter where the object is. And use the same phase $z$, from 0 at the beginning to 1 at the end.

The example has four demonstrations with cans of different sizes. Each contains the distance of the
hand from the axis of the can, and its height. The larger the can, the farther away the hand starts:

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

Now there is a new can, with a diameter of 45 mm, that was never demonstrated.
`condition_on_context` gives the motion for this size. `condition` also requires that it ends
exactly at the surface of the can:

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

The gray lines are the demonstrations, and the colored one is the new motion. It lies between those
for 40 and 50 mm, as expected. The standard deviation says how much the motions for this size differ
from each other. Here it is small, because the demonstrations were almost perfect.

```{code-cell} python
:tags: [remove-cell]
assert abs(mean[-1, 0] - (0.045 / 2 + 0.008)) < 1e-4
between = (demos[1][1][:, 0] - 1e-3 <= mean[:, 0]) & (mean[:, 0] <= demos[2][1][:, 0] + 1e-3)
assert between[:50].all()
```

## Next

- [Grasp families on ADAPT](../examples/grasp-families.md) shows what the hand can hold with each
  family.
- The [grasp explorer](../grasp-explorer.md) shows the templates for many objects and sizes.
