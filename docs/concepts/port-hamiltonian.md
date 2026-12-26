---
file_format: mystnb
kernelspec:
  name: python3
keywords: >-
  PINN, physics-informed, neural network, deep learning, Hamiltonian, HNN, energy, passivity,
  theory
---

# Port-Hamiltonian networks

A neural network can learn what a model of the robot doesn't say: the friction of the bearings, a
cable that pulls, the shape of a spring that nobody has measured. The simplest way is to let the
network predict the acceleration, or a torque. But nothing tells such a network that energy can't
come from nowhere. Far from the data, it can push the robot faster and faster.

The networks of this library don't predict forces. They predict *energies*, *dampings* and
*inertias*, and the forces follow from the laws of physics. This page explains the structure behind
it, called port-Hamiltonian, and shows why it is safe with any weights, trained or not. To use it,
see [Learn the dynamics](../tutorials/learn-dynamics.md) and [Learn a
controller](../tutorials/learn-controller.md).

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## Energy, losses, port

A port-Hamiltonian system is described by three things: how much energy it contains, where it loses
energy, and through which *port* it exchanges energy with the rest of the world. A robot has the
energy

$$
H(q, v) = \tfrac12\,v^\top M(q)\,v + V(q),
$$

which is the kinetic energy of its masses and the potential energy $V$ of gravity and springs. With
the momentum $p = M(q)\,v$, all its dynamics follow from $H$:

$$
\begin{bmatrix} \dot q \\ \dot p \end{bmatrix} =
\left( \begin{bmatrix} 0 & I \\ -I & 0 \end{bmatrix} -
\begin{bmatrix} 0 & 0 \\ 0 & D(q) \end{bmatrix} \right)
\begin{bmatrix} \partial H/\partial q \\ \partial H/\partial p \end{bmatrix} +
\begin{bmatrix} 0 \\ B(q) \end{bmatrix} u .
$$

The first matrix moves energy between its two forms, and never changes the total. The second one,
with $D \succeq 0$, takes energy away. The last term is the port: the motors, with the torques $u$.
Along any motion this gives

$$
\dot H = u^\top \dot\theta - v^\top D(q)\,v \;\le\; u^\top \dot\theta ,
$$

where $\dot\theta = B^\top v$ are the speeds of the motors. In words, the energy of the robot can
grow only by what the motors put in. This is [passivity](passivity.md), and it needs only two
conditions: $D$ is positive semidefinite, and $H$ has a lower bound.

## A virtual mechanism is one too

A controller made of virtual springs, dampers and masses has the same structure. Its $V$ is the
energy of the springs, its $D$ comes from the dampers, and its port is connected to the port of the
robot. Two port-Hamiltonian systems connected in this way are again one, with the sum of the two
energies. So a network that is safe inside the model of a robot is also safe inside a controller,
and the library uses the same components for both. [Learning a
controller](../tutorials/learn-controller.md) then means learning a virtual mechanism, never a
torque:

| Component | What the network $N$ gives | True for any weights |
|---|---|---|
| `NeuralPotential` | The energy $V = E\,N(y)$, such as a weight or a cable | $V$ is bounded |
| `NeuralSpring` | The energy $V = \tfrac12 y^\top K y + \tfrac12 E\,\lVert N(y) - N(0)\rVert^2$ | $V \ge 0$, and $V = 0$ at the goal |
| `NeuralDamper` | The matrix $D = D_0 + d\,L L^\top$, with $L$ from the network | $D \succeq 0$ |
| `NeuralInertance` | The matrix $M = M_0 + m\,L L^\top$, with $L$ from the network | $M \succ 0$ |

They are normal [components](../tutorials/components.md). They act on any coordinate, and can be
mixed with the other ones. Their weights are Params. CasADi differentiates the networks like
everything else, so their forces, and the Coriolis forces of a learned inertia, are exact.

## A test with random weights

If the structure is what makes the networks safe, it must work before any training. The robot is an
arm with two joints. All its dynamics are given by three networks with random weights: the inertia,
the damping and the potential. It starts with a certain speed, and no torque acts on it. For
comparison, a network with the same neurons gives the acceleration directly from $q$ and $v$, also
with random weights:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import learning

chain = vmc.models.SerialChain(
    ["revolute", "revolute"], axes=[[0, 1, 0]] * 2,
    points=[[0, 0, 0], [0, 0, -0.4]], sites={"tip": (2, [0, 0, -0.75])})
bare = vmc.Mechanism("arm", model=chain)  # only the geometry
q0, v0 = np.array([0.5, -0.3]), np.array([1.0, 1.0])
dt, steps = 0.01, 1500


def physical(seed):
    """Networks for the energy, the damping and the inertia."""
    robot = learning.hamiltonian_robot(bare, known=False, seed=seed)
    rng = np.random.default_rng(seed)
    for name in robot.params.select(patterns=[learning.WEIGHTS]):
        shape = robot.params[name].shape
        robot.params[name].value = rng.normal(size=shape) / 2
    plant, speed = vmc.sim.ModelPlant(robot, q0=q0, v0=v0), []
    energy = [plant.energy()]  # [J]
    for _ in range(steps):
        speed.append(np.linalg.norm(plant.v))
        plant.advance(dt)
        energy.append(plant.energy())
    return speed, energy


def direct(seed):
    """A network for the acceleration."""
    rng = np.random.default_rng(seed)
    sizes = [(16, 4), (16, 16), (2, 16)]
    A, B, C = (rng.normal(size=size) / 2 for size in sizes)
    q, v, speed = q0.copy(), v0.copy(), []
    for _ in range(steps):
        speed.append(np.linalg.norm(v))
        v = v + dt * C @ np.tanh(B @ np.tanh(A @ np.r_[q, v]))
        q = q + dt * v
    return speed


t = dt * np.arange(steps)
runs = [physical(seed) for seed in range(5)]
fig, ax = plt.subplots()
for k in range(5):
    ax.plot(t, direct(k), "--", color="C1",
            label="network for the acceleration" if k == 0 else None)
    ax.plot(t, runs[k][0], color="C0",
            label="networks for the energy" if k == 0 else None)
ax.set_xlabel("time [s]")
ax.set_ylabel("speed of the joints [rad/s]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
for speed, energy in runs:
    assert np.diff(energy).max() < 1e-4 * max(1.0, np.ptp(energy)), np.diff(energy).max()
    assert max(speed[-100:]) < 0.3 * max(speed), (speed[-1], max(speed))
free = [direct(k) for k in range(5)]
assert max(s[-1] for s in free) > 5 * max(max(s) for s, _ in runs)
glue("wild", float(max(s[-1] for s in free)), display=False)
```

When the networks give the energy, the arm swings for a while, and slowly comes to rest. Its energy
decreases at every step of the five runs. Most of the networks for the acceleration push the arm
faster and faster, one of them up to {glue:text}`wild:.0f` rad/s after 15 s. None of these networks
has learned anything, and still only one kind behaves like a robot.

This matters during the training as well. A controller that is being trained is tested on the robot,
or on its simulation, before it is good. If it is passive at every step, it can be bad, but it can't
inject energy without end.

## Physics-informed

The name *physics-informed neural network* is used for two different ideas. In the first one, the
network is free, and the training punishes it when it doesn't satisfy an equation of physics. The
equation then holds approximately, and only near the data. In the second one, which is used here,
the equation is in the structure of the network, and holds exactly, everywhere. The training only
has to find which energy, which damping and which inertia explain the data. The networks can stay
small, and a few minutes of motion are enough.

## What the structure doesn't give

- **It doesn't make the model right.** Far from the data the learned robot is physical, but its
  energy and its damping may be wrong. Test it on motions that were not used for the training.
- **It doesn't remove the effects of sampling.** A learned damper can become so strong that the
  control loop is too slow for it, like any other [damper](../tutorials/tuning.md).
- **It can't learn what isn't physical in this sense.** A motor that adds energy, or a delay, has no
  place in $H$ and $D$. Dry friction is only approximated, because the learned damping is
  proportional to the speed.

## References

- A. van der Schaft and D. Jeltsema, *Port-Hamiltonian systems theory: an introductory overview*,
  Foundations and Trends in Systems and Control, 2014. This is the theory of the first sections.
- S. Greydanus, M. Dzamba and J. Yosinski, [Hamiltonian neural
  networks](https://arxiv.org/abs/1906.01563), 2019, and M. Lutter, C. Ritter and J. Peters, [Deep
  Lagrangian networks](https://arxiv.org/abs/1907.04490), 2019. They learn the energy of a system
  from its motion.
- Y. D. Zhong, B. Dey and A. Chakraborty, [Dissipative
  SymODEN](https://arxiv.org/abs/2002.08860), 2020. It adds the damping and the port, as here.
- M. Raissi, P. Perdikaris and G. E. Karniadakis, *Physics-informed neural networks*, Journal of
  Computational Physics, 2019. This is the first of the two ideas above.
