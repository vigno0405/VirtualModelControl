---
file_format: mystnb
kernelspec:
  name: python3
keywords: >-
  neural network, PyTorch, training, system identification, port-Hamiltonian, residual, model
  learning, data
---

# Learn the dynamics

The model of a robot is never complete. The masses are usually known, from the drawings or from a
[URDF](urdf.md). But the friction, the cables and the springs of the real robot are not. When the
missing part has a known formula, it is better to [fit its few numbers](fit.md). When nobody knows
the formula, a network can learn it.

This tutorial takes an arm with something unknown inside, records its motion, and trains the
networks that correct its model. They are [port-Hamiltonian](../concepts/port-hamiltonian.md), which
means that they learn an energy and a damping, and the corrected robot always stays physical. The
training needs PyTorch, installed with `pip install virtualmodelcontrol[torch]`.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## A robot and its model

The arm has two joints and two masses, and its model knows them. The real arm, which here is
simulated too, also has friction in the bearings, and an elastic cable that pulls the first joint:

```{code-cell} python
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import learning

chain = vmc.models.SerialChain(
    ["revolute", "revolute"], axes=[[0, 1, 0]] * 2,
    points=[[0, 0, 0], [0, 0, -0.40]],  # [m], hanging down at q = 0
    sites={"elbow": (1, [0, 0, -0.40]), "tip": (2, [0, 0, -0.75])})


def arm():
    """What is known: the geometry, two masses, the weight."""
    robot = vmc.Mechanism("arm", model=chain)
    robot.add_param(vmc.Param("gravity", [0, 0, -9.81], unit="m/s^2"))
    robot.add("m1", vmc.PointMass(robot.point("elbow"), 1.0))  # [kg]
    robot.add("m2", vmc.PointMass(robot.point("tip"), 0.6))
    robot.add("weight", vmc.Gravity(robot))
    return robot


model, real = arm(), arm()
bearings = [0.5, 0.3]  # [N·m·s/rad]
real.add("friction", vmc.LinearDamper(real.joint([0, 1]), bearings))
stretch = vmc.Custom(lambda q: ca.sin(q[0] - 0.4), [real.joint(0)], dim=1)
real.add("cable", vmc.LinearSpring(stretch, 6.0));
```

## Record some motion

The data are the angles, the speeds and the torques of the motors, at 100 Hz. The torques should
move the robot through the whole region where the model will be used. Here they are sums of slow
oscillations with random frequencies. There are eight runs of 4 s for the training, and two more to
test the result:

```{code-cell} python
dt = 0.01  # [s]


def record(seed, T=4.0):
    rng = np.random.default_rng(seed)
    size, pulse, phase = rng.uniform([[[-2]], [[1]], [[0]]],
                                     [[[2]], [[6]], [[6]]], (3, 3, 2))
    plant = vmc.sim.ModelPlant(real, q0=rng.uniform(-1.5, 1.5, 2))
    log = vmc.sim.RunLog()
    for t in np.arange(0.0, T, dt):
        u = (size * np.sin(pulse * t + phase)).sum(axis=0)  # [N·m]
        log.append(t=t, q=plant.q, v=plant.v, motor_torque=u)
        plant.write(vmc.Signals(t, motor_torque=u))
        plant.advance(dt)
    return log


runs = [record(seed) for seed in range(8)]
new = [record(seed) for seed in (100, 101)]
```

The logs of a real robot, from [`vmc.sim.run`](run-logs.md), can be used in the same way.

## Add networks and train

`hamiltonian_robot` returns a copy of the robot with the networks added to it. `damping` and
`energy` are the expected size of what is missing, and an order of magnitude is enough. The masses
are known here, so the network for the inertia is left out with `None`:

```{code-cell} python
learned = learning.hamiltonian_robot(
    model, inertance=None, damping=0.3, energy=5.0)
[name for name in learned.components if name.startswith("learned")]
```

`fit_dynamics` cuts the runs into pieces of 10 steps. It simulates the robot from the beginning of
each piece, with the recorded torques, and compares the result with the measurement. So the
accelerations, which are difficult to measure, are not needed. The runs in `held_out` are not used
for the training. They say when to stop:

```{code-cell} python
fit = learning.fit_dynamics(learned, runs, held_out=new, epochs=60)
learned.params.update(fit.values)

fig, ax = plt.subplots()
ax.semilogy(fit.loss, label="training runs")
ax.semilogy(fit.held_out, "--", label="new runs")
ax.set_xlabel("epoch")
ax.set_ylabel("prediction error")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
assert fit.held_out[-1] < 0.05 * fit.held_out[0]
glue("weights", sum(v.size for v in fit.values.values()), display=False)
```

An error of 1 would be as bad as saying that nothing changes, and 0 is a perfect prediction. The two
curves go down together, so the networks have learned the robot, and not the noise of the eight
runs. The training changes a copy of the {glue:text}`weights` weights, and `fit.values` contains the
best ones. The robot gets them with `params.update`.

## Does it predict a new motion?

The pieces of the training last 0.1 s. A much harder test is to simulate 2 s of a new run, with only
the first state and the torques:

```{code-cell} python
def predict(robot, run, T=2.0):
    rows = run.arrays()
    plant = vmc.sim.ModelPlant(robot, q0=rows["q"][0], v0=rows["v"][0])
    path = []
    for u in rows["motor_torque"][: round(T / dt)]:
        path.append(plant.q)
        plant.write(vmc.Signals(plant.t, motor_torque=u))
        plant.advance(dt)
    return np.array(path)


measured = new[1].arrays()["q"][:200]
paths = {"model": predict(model, new[1]),
         "learned": predict(learned, new[1])}
t = dt * np.arange(200)
fig, ax = plt.subplots()
ax.plot(t, measured[:, 1], "k", lw=5, alpha=0.3, label="measured")
for (name, path), style in zip(paths.items(), ("--", "-")):
    ax.plot(t, path[:, 1], style, label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("second joint [rad]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
worst = {name: np.abs(path - measured).max() for name, path in paths.items()}
span = np.ptp(measured, axis=0).max()
assert worst["learned"] < 0.15 and worst["model"] > 10 * worst["learned"], worst
glue("error", float(worst["learned"]), display=False)
glue("wrong", float(worst["model"]), display=False)
glue("span", float(span), display=False)
```

The second joint moves through {glue:text}`span:.0f` rad in these 2 s. The learned robot follows
with an error of at most {glue:text}`error:.2f` rad. In the model alone nothing brakes the joint, so
it makes whole turns and ends {glue:text}`wrong:.0f` rad away.

## What did it learn?

Since the networks are an energy and a damping, they can be plotted and understood. This is the
energy of the learned potential when the first joint turns, next to that of the real cable. It is
the energy of each robot less that of the model. Only the differences of an energy have a meaning,
so both curves start from zero:

```{code-cell} python
def extra(robot, angle):  # [J], what the model doesn't have
    energy = [vmc.sim.ModelPlant(r, q0=[angle, 0.0]).energy()
              for r in (robot, model)]
    return energy[0] - energy[1]


angles = np.linspace(-1.5, 1.5, 31)
fig, ax = plt.subplots()
curves = {}
for robot, label, style in ((real, "real cable", "-"),
                            (learned, "learned", "--")):
    curves[label] = np.array([extra(robot, a) for a in angles])
    curves[label] -= curves[label].min()
    ax.plot(angles, curves[label], style, label=label)
ax.set_xlabel("first joint [rad]")
ax.set_ylabel("energy [J]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
inside = np.abs(angles) <= 1.0
miss = np.abs(curves["learned"] - curves["real cable"])[inside].max()
assert miss < 0.1 * np.ptp(curves["real cable"]), miss
glue("miss", float(100 * miss / np.ptp(curves["real cable"])), display=False)
seen = np.concatenate([run.arrays()["q"][:, 0] for run in runs])
assert np.mean(seen < -1.2) < 0.02  # hardly any data there
```

The network has found the cable, although it was never told that there is one. Between −1 and 1 rad
its error is at most {glue:text}`miss:.0f` % of the largest energy. At the left end the two curves
separate, because the joint hardly ever went there in the recorded runs.

The damping can be read in the same way, from the power that each robot loses:

```{code-cell} python
def damping(robot, joint):  # [N·m·s/rad], at 1 rad/s
    plant, v = vmc.sim.ModelPlant(robot), np.eye(2)[joint]
    zero = np.zeros(2)
    _, loss, _ = plant.dynamics.power(zero, v, zero, plant.p, 0.0)
    return -float(loss)


for joint in (0, 1):
    print(f"joint {joint + 1}: real {damping(real, joint):.2f}, "
          f"learned {damping(learned, joint):.2f}")
```

```{code-cell} python
:tags: [remove-cell]
for joint, value in enumerate(bearings):
    assert abs(damping(learned, joint) - value) < 0.2 * value
```

## Learn everything

If not even the masses are known, `known=False` leaves out the whole model except its geometry, and
the networks learn the inertia as well. This needs shorter pieces at the beginning of the training,
when the robot is still very wrong, and more time:

```python
sizes = {"inertance": 0.5, "damping": 0.3, "energy": 5.0}
unknown = learning.hamiltonian_robot(model, known=False, **sizes)
fit = learning.fit_dynamics(unknown, runs, held_out=new, window=5)
```

It is also possible to go the other way and train some physical Params together with the networks,
for example with `params=[learning.WEIGHTS, "m2.mass"]`.

## Use the learned robot

The learned robot is a `Mechanism` like the others. It can be simulated with `ModelPlant`, used to
[plan a motion](optimize.md), or given to a [safety filter](safety.md), which then predicts the
acceleration better. The weights are an ordinary dictionary of arrays, so numpy can save them:

```{code-cell} python
np.savez("arm-weights.npz", **fit.values)
again = learning.hamiltonian_robot(
    model, inertance=None, damping=0.3, energy=5.0)
again.params.update(dict(np.load("arm-weights.npz")))
```

```{code-cell} python
:tags: [remove-cell]
assert np.array_equal(predict(again, new[1], 0.2), predict(learned, new[1], 0.2))
from pathlib import Path

Path("arm-weights.npz").unlink()
```

## With data from a real robot

- **Move everywhere.** A network knows only what it has seen. Use motions that cover all the angles
  and the speeds of the task, and keep some runs for the test.
- **Check the signals.** The torques must be those that really act on the joints, in N·m, and at the
  same instants as the angles. A delay of a few samples looks like a wrong damping.
- **Choose the length of the pieces.** With a longer `window` the slow effects are easier to see,
  but the training is slower. The speeds of a real robot are noisy, and a longer piece also helps
  against the noise.
- **Start from the best model.** The networks should only correct it. If the training error stays
  high, first look for something large that is missing, such as a payload.

## Other networks and other losses

`fit_dynamics` covers the usual case. For everything else, `TorchFunction` turns any CasADi function
into a function of PyTorch that can be differentiated, on batches of inputs. So the models of this
library can be used inside a training written by hand, with any network and any loss. This example
gives the kinetic and the potential energy of 64 states, and their gradients:

```{code-cell} python
import torch

dynamics = vmc.compile_dynamics(model)
energy = learning.TorchFunction(dynamics.energy)
q = torch.randn(64, 2, dtype=torch.float64, requires_grad=True)
v = torch.randn(64, 2, dtype=torch.float64)
kinetic, potential = energy(q, v, dynamics.live_values(), 0.0)
(kinetic + potential).sum().backward()
q.grad.shape
```

CasADi computes the values and the gradients, on the processor. To have the code of the model in
PyTorch instead, for example to run it on a GPU, [export it](outside.md#pytorch).

## Where to go next

- [Learn a controller](learn-controller.md) uses the same networks for the virtual springs and
  dampers.
- [Port-Hamiltonian networks](../concepts/port-hamiltonian.md) explains why these networks are
  always physical.
- [Fit a model to a recorded run](fit.md) finds the numbers of a formula that is known.
