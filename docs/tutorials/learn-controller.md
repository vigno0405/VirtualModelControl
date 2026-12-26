---
file_format: mystnb
kernelspec:
  name: python3
keywords: >-
  neural network, PyTorch, training, policy, energy shaping, port-Hamiltonian, passive, optimal,
  reinforcement
---

# Learn a controller

A spring and a damper bring the robot to its goal, but the motion that comes out of them may not be
the best one. With more parameters, the spring could pull differently at each distance, and the
damper could brake only where it is useful. Finding these values by hand is hopeless. This tutorial
lets a neural network choose them.

The networks are a [virtual spring and a virtual damper](../concepts/port-hamiltonian.md). They are
trained on the simulated robot, for a task given by a cost. During the training and after it, the
controller is passive, as any controller made of springs and dampers. The training needs PyTorch,
installed with `pip install virtualmodelcontrol[torch]`.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## The task

An arm with two joints has to bring its tip to a goal, starting from anywhere around it:

```{code-cell} python
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import learning, viz

chain = vmc.models.SerialChain(
    ["revolute", "revolute"], axes=[[0, 1, 0]] * 2,
    points=[[0, 0, 0], [0, 0, -0.40]],  # [m], hanging down at q = 0
    sites={"elbow": (1, [0, 0, -0.40]), "tip": (2, [0, 0, -0.75])})
arm = vmc.Mechanism("arm", model=chain)
arm.add_param(vmc.Param("gravity", [0, 0, -9.81], unit="m/s^2"))
arm.add("m1", vmc.PointMass(arm.point("elbow"), 1.0))  # [kg]
arm.add("m2", vmc.PointMass(arm.point("tip"), 0.6))
arm.add("weight", vmc.Gravity(arm))
goal = np.array([0.35, 0.0, -0.35])  # [m]
```

## A controller with networks

`NeuralSpring` is a spring with a stiffness, plus an energy given by a network. The energy is zero
at the goal and positive everywhere else, for any weights, so the goal always stays the point where
the tip comes to rest. `NeuralDamper` has a minimum damping, plus one that the network chooses at
each position:

```{code-cell} python
error = arm.point("tip") - goal
ctrl = vmc.Mechanism("ctrl")
ctrl.add("pull", vmc.NeuralSpring(error, 20.0, energy=2.0, scale=0.3))
ctrl.add("brake", vmc.NeuralDamper(error, 10.0, 2.0, scale=0.3))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
```

The two sizes, 2 J and 10 N·s/m, say how much the networks can matter compared to the fixed values,
20 N/m and 2 N·s/m. `scale` is the typical distance from the goal, in meters.

## The cost and the training

The cost says what a good motion is, at each instant. This one asks for a tip that is near the goal
as soon as possible, with a small penalty on the torques. It is written with CasADi operations:

```{code-cell} python
tip = vmc.Kinematics(arm).functions("tip")


def cost(q, v, u, t):
    miss = tip(q)[0] - ca.DM(goal)  # [m]
    return 100 * ca.sumsqr(miss) + 0.03 * ca.sumsqr(u)
```

`fit_controller` simulates the arm with its controller for 1 s from many starting poses. It computes
the derivative of the mean cost with respect to every weight, through the whole simulation, and
improves the weights a little. This is repeated for a number of epochs:

```{code-cell} python
rng = np.random.default_rng(0)
starts = rng.uniform([-1.0, -1.5], [1.0, 1.5], (24, 2))  # [rad]
fit = learning.fit_controller(system, cost, starts, T=1.0, dt=0.01,
                              epochs=40, batch=8, max_step=0.01)
fig, ax = plt.subplots()
ax.plot(fit.loss)
ax.set_xlabel("epoch")
ax.set_ylabel("mean cost");
```

## Before and after

The test starts from a pose that was not among those of the training. The controller is run as
always, with `VMCController`. The weights are Params of the controller, and get their values with
`params.update`:

```{code-cell} python
q0 = [-0.5, 1.2]  # [rad]


def run():
    controller = vmc.VMCController(vmc.compile(system))
    plant = vmc.sim.ModelPlant(arm, q0=q0)
    return vmc.sim.run(plant, controller, vmc.sim.SimClock(0.01), T=2.0,
                       record=["energy", "elements"])


logs = {"before": run()}
system.params.update(fit.values)
logs["after"] = run()

kin = vmc.Kinematics(arm)
fig, ax = plt.subplots()
far = {}
for name, log in logs.items():
    tips = [kin.position(q, "tip") for q in log.arrays()["q"]]
    far[name] = 100 * np.linalg.norm(tips - goal, axis=1)  # [cm]
    ax.plot(log.arrays()["t"], far[name], label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("tip to goal [cm]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
def settled(x):  # [s], when it stays within 1 cm
    return 0.01 * (np.nonzero(x > 1.0)[0][-1] + 1)


assert settled(far["after"]) < 0.9 < 1.5 < settled(far["before"])
rebound = far["after"][np.argmax(far["after"] < 4.0) :].max()
assert rebound < 8
glue("rebound", float(rebound), display=False)
glue("start", float(far["after"][0]), display=False)
glue("settled", float(settled(far["after"])), display=False)
glue("slow", float(settled(far["before"])), display=False)
```

The tip starts {glue:text}`start:.0f` cm away. Before the training, it is within 1 cm of the goal
only after {glue:text}`slow:.1f` s. After it, the tip arrives much faster, swings back by about
{glue:text}`rebound:.0f` cm, and is within 1 cm after {glue:text}`settled:.1f` s. A slightly
different cost, for example with a term on the speed of the tip, would remove the swing and take a
little longer.

```{code-cell} python
:tags: [remove-output]
viz.animate(arm, logs["after"], "learn-controller.mp4", trace="tip",
            springs=[("tip", goal)], speed=0.5)
```

```{video} learn-controller.mp4
:caption: The trained controller, at half speed. The spring in the picture is the learned one.
```

## What did it learn?

The learned controller is still a spring and a damper, so its parts can be looked at one by one. The
runs above also recorded the force of each element. This is the pull of the spring on the way to the
goal, at each distance:

```{code-cell} python
fig, ax = plt.subplots()
pull = {}
for name, log in logs.items():
    near = np.argmax(far[name] < 4.0)  # the first approach, to 4 cm
    force = log.arrays()["element/ctrl.pull/force"][:near]
    pull[name] = np.linalg.norm(force, axis=1)
    ax.plot(far[name][:near], pull[name], label=name)
ax.set_xlabel("tip to goal [cm]")
ax.set_ylabel("pull of the spring [N]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
assert pull["after"].max() > 1.5 * pull["before"].max()
glue("weak", float(pull["before"].max()), display=False)
glue("strong", float(pull["after"].max()), display=False)
brake = {}
for name, log in logs.items():
    rows = log.arrays()
    speed = np.linalg.norm(rows["element/ctrl.brake/ydot"], axis=1)
    moving = speed > 0.05
    brake[name] = (np.linalg.norm(rows["element/ctrl.brake/force"], axis=1)[moving]
                   / speed[moving])
assert np.ptp(brake["before"]) < 1 and np.ptp(brake["after"]) > 5
glue("same", float(brake["before"].mean()), display=False)
glue("least", float(brake["after"].min()), display=False)
glue("most", float(brake["after"].max()), display=False)
```

The untrained spring is almost linear, and pulls with at most {glue:text}`weak:.0f` N. The trained
one is much stronger, up to {glue:text}`strong:.0f` N. The damper has changed too. Before, it had
about {glue:text}`same:.0f` N·s/m everywhere. Now it goes from {glue:text}`least:.0f` to
{glue:text}`most:.0f` N·s/m during the motion, depending on where the tip is.

## Is it still passive?

Yes, because of the structure and not because of the training. `energy_balance` gives, at each
instant, the energy that the controller can still give to the robot, called the `margin`. For a
passive controller it can't become negative:

```{code-cell} python
for name, log in logs.items():
    margin = vmc.sim.energy_balance(log)["margin"]
    print(f"{name}: at least {margin.min():.2f} J left")
```

```{code-cell} python
:tags: [remove-cell]
assert all(vmc.sim.energy_balance(log)["margin"].min() >= -1e-6 for log in logs.values())
```

So the controller can be tried on the robot at any point of the training. A bad one moves badly, but
it can't feed the robot energy without end. The limits of [sampling](tuning.md) are still there. A
large learned damping needs a fast loop, and this is one reason to put the torques into the cost.

## Good to know

- **The goal can move.** The networks read the distance from the goal, so the trained controller
  works for other goals too. But it was trained for one, and it is best near it.
- **Start from a controller that works.** Set the fixed stiffness and damping by hand first. The
  networks then improve it, instead of starting from zero.
- **The cost decides everything.** If the motion is not the expected one, look at the cost first.
  Terms on the speed or on the forces of a contact are written in the same way.
- **The result depends on the model.** The training uses the simulated robot. If the model is poor,
  [improve it](learn-dynamics.md) first, and train on the learned robot.
- **Limits.** A trained controller doesn't know the limits of the robot. A [safety
  filter](safety.md) can be added after it, as an output stage.
- **Other params.** `params` chooses what is trained. With `params="*.stiffness"`, for example,
  the same function tunes the stiffnesses of a controller without networks.
  [Planning](optimize.md) does the same with solvers, which are better for a few numbers.

## Where to go next

- [Learn the dynamics](learn-dynamics.md) trains the same kind of networks on recorded motion.
- [Port-Hamiltonian networks](../concepts/port-hamiltonian.md) explains why they are always passive.
- [Extend the library](extend.md) shows how to write another component, with a network or without.
