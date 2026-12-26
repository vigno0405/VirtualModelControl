---
file_format: mystnb
kernelspec:
  name: python3
keywords: >-
  neural network, PyTorch, training, policy, energy shaping, port-Hamiltonian, passive, optimal,
  reinforcement, obstacle, repulsor
---

# Learn a controller

A spring and a damper bring the robot to its goal, but the motion that comes out of them may not be
the best one. With more parameters, the spring could pull differently at each position, for example
to go around an obstacle. Finding these values by hand is hopeless. This tutorial learns them.

What is learned is a virtual mechanism, never a torque. The mechanism has a [spring made of a small
network](../concepts/port-hamiltonian.md) and an ordinary repulsor, and the training looks for the
weights of the first and the strength of the second. It does it on the simulated robot, for a task
given by a cost. During the training and after it, the controller is passive, as any controller made
of springs and dampers, and each of its forces can be looked at. The training needs PyTorch,
installed with `pip install virtualmodelcontrol[torch]`.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## The task

An arm with two joints has to bring its tip to a goal as soon as possible, without touching a ball
that is in the way:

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
ball, radius = np.array([0.20, 0.0, -0.50]), 0.06  # [m]
```

## The virtual mechanism

`NeuralSpring` is a spring with a stiffness, plus an energy given by a network. The energy is zero
at the goal and positive everywhere else, for any weights, so the goal always stays the point where
the tip comes to rest. The repulsor is an ordinary one, on the distance from the ball. Its strength
starts at 50 N/m, a first guess. The damper is fixed:

```{code-cell} python
tip = arm.point("tip")
gap = vmc.SphereDistance(tip, ball, radius)  # [m]
strength = vmc.Param("strength", 50.0, unit="N/m", scale=100.0,
                     bounds=(0.0, np.inf), scope="stage")

ctrl = vmc.Mechanism("ctrl")
ctrl.add("pull", vmc.NeuralSpring(tip - goal, 20.0, energy=2.0, scale=0.3))
ctrl.add("push", vmc.SurfaceGaussianSpring(gap, strength, 0.05))
ctrl.add("brake", vmc.LinearDamper(tip, 10.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
```

The size of the learned energy, 2 J, says how much the network can matter compared to the fixed
stiffness of 20 N/m, and `scale` is the typical distance from the goal, in meters. The strength has
a `scale` too. The weights of a network change by about 0.01 at each step of the training, and with
a scale of 100 the strength changes by about 1 N/m.

## The cost and the training

The cost says what a good motion is, at each instant. This one asks for a tip that is near the goal
as soon as possible, with a small penalty on the torques and a large one when the tip is less than
2 cm from the ball. It is written with CasADi operations:

```{code-cell} python
where = vmc.Kinematics(arm).functions("tip")


def cost(q, v, u, t):
    p = where(q)[0]  # [m]
    miss, far = p - ca.DM(goal), ca.norm_2(p - ca.DM(ball)) - radius
    near = ca.fmax(0.02 - far, 0.0)
    return (100 * ca.sumsqr(miss) + 0.03 * ca.sumsqr(u)
            + 3e4 * near**2)
```

`fit_controller` simulates the arm with its controller for 1 s from many starting poses, here all
behind the ball. It computes the derivative of the mean cost with respect to every parameter,
through the whole simulation, and improves the parameters a little. This is repeated for a number of
epochs. `params` names what is trained, the weights of the spring and the strength of the repulsor:

```{code-cell} python
rng = np.random.default_rng(0)
starts = rng.uniform([-0.8, 0.6], [0.2, 1.6], (24, 2))  # [rad]
fit = learning.fit_controller(
    system, cost, starts, T=1.0, dt=0.01,
    params=["ctrl.pull.[Wb]*", "ctrl.push.strength"],
    epochs=40, batch=8, max_step=0.01)
fig, ax = plt.subplots()
ax.plot(fit.loss)
ax.set_xlabel("epoch")
ax.set_ylabel("mean cost");
```

## Before and after

The test starts from a pose that was not among those of the training. The controller is run as
always, with `VMCController`. The learned values are Params of the controller, and are set with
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
tips = {name: np.array([kin.position(q, "tip") for q in log.arrays()["q"]])
        for name, log in logs.items()}
fig, ax = plt.subplots(figsize=(5.6, 5.6))
ax.add_patch(plt.Circle(ball[[0, 2]], radius, color="0.7"))
for name, path in tips.items():
    ax.plot(path[:, 0], path[:, 2], label=name)
viz.draw_goal(ax, goal)
viz.label_axes(ax)
ax.set_aspect("equal")
ax.legend(loc="lower right");
```

```{code-cell} python
:tags: [remove-cell]
far = {name: 100 * np.linalg.norm(path - goal, axis=1) for name, path in tips.items()}  # [cm]
clear = {n: 1000 * (np.linalg.norm(p - ball, axis=1).min() - radius) for n, p in tips.items()}


def settled(x):  # [s], when it stays within 1 cm
    return 0.01 * (np.nonzero(x > 1.0)[0][-1] + 1)


assert clear["before"] < -10 and clear["after"] > 20
assert settled(far["after"]) < 1.0 < 1.5 < settled(far["before"])
glue("inside", float(-clear["before"]), display=False)
glue("clear", float(clear["after"]), display=False)
glue("settled", float(settled(far["after"])), display=False)
glue("slow", float(settled(far["before"])), display=False)
```

Before the training, the tip goes {glue:text}`inside:.0f` mm into the ball, and it is within 1 cm of
the goal only after {glue:text}`slow:.1f` s. After it, the tip goes around the ball,
{glue:text}`clear:.0f` mm away from it, and arrives in {glue:text}`settled:.1f` s.

```{code-cell} python
:tags: [remove-output]
def draw_ball(ax, row):
    ax.add_patch(plt.Circle(ball[[0, 2]], radius, color="0.7"))


viz.animate(arm, logs["after"], "learn-controller.mp4", trace="tip",
            springs=[("tip", goal)], speed=0.5, draw=draw_ball)
```

```{video} learn-controller.mp4
:caption: The trained controller, at half speed. The spring in the picture is the learned one.
```

## What did it learn?

The learned controller is still two springs and a damper, so its parts can be looked at one by one.
The runs above also recorded the force of each element. For the spring, only the part in the plane
of the arm matters:

```{code-cell} python
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.4, 5.6))
for name, log in logs.items():
    rows = log.arrays()
    pull = rows["element/ctrl.pull/force"][:, [0, 2]]  # [N], x and z
    push = rows["element/ctrl.push/force"]  # [N]
    axes[0].plot(rows["t"], np.linalg.norm(pull, axis=1), label=name)
    axes[1].plot(rows["t"], push)
axes[0].set_ylabel("pull [N]")
axes[1].set_ylabel("push [N]")
axes[0].legend()
axes[1].set_xlabel("time [s]");
```

```{code-cell} python
:tags: [remove-cell]
forces = {(e, n): log.arrays()[f"element/ctrl.{e}/force"][:, axes]
          for e, axes in (("pull", [0, 2]), ("push", [0])) for n, log in logs.items()}
most = {key: np.linalg.norm(force, axis=1).max() for key, force in forces.items()}
steep = {n: np.degrees(np.arctan2(*np.abs(forces["pull", n][0])[::-1])) for n in logs}
assert steep["after"] > steep["before"] + 15, steep
assert most["pull", "after"] > 1.3 * most["pull", "before"], most
assert most["push", "after"] < most["push", "before"], most
learned = float(fit.values["ctrl.push.strength"])
assert learned > 52
glue("weak", float(most["pull", "before"]), display=False)
glue("strong", float(most["pull", "after"]), display=False)
glue("strength", learned, display=False)
glue("straight", float(steep["before"]), display=False)
glue("steep", float(steep["after"]), display=False)
```

The untrained spring pulls with at most {glue:text}`weak:.0f` N, straight to the goal, which is
{glue:text}`straight:.0f`° above the horizontal at the start. The trained one starts with
{glue:text}`strong:.0f` N at {glue:text}`steep:.0f`°. So the tip first goes up, and then over the
ball. The strength of the repulsor went from 50 to {glue:text}`strength:.0f` N/m, but it pushes less
than before, because the tip stays away from the ball. The spring learned most of the way around.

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
very stiff learned spring needs a fast loop, and this is one reason to put the torques into the
cost.

## Good to know

- **The goal can move.** The network reads the distance from the goal, so the trained controller
  works for other goals too. But it was trained for one goal and one ball. If the ball moves, the
  repulsor follows it and the learned spring doesn't.
- **Start from a controller that works.** Set the fixed stiffness and the damping by hand first. The
  network then improves it, instead of starting from zero.
- **The cost decides everything.** If the motion is not the expected one, look at the cost first.
  Terms on the speed or on the forces of a contact are written in the same way.
- **The result depends on the model.** The training uses the simulated robot. If the model is poor,
  [improve it](learn-dynamics.md) first, and train on the learned robot.
- **Limits.** The cost only asks to stay away from the ball. To be sure of it, run the trained
  controller in a [safety filter](safety.md), which can also use the same repulsor.
- **Other params.** `params` chooses what is trained, any Param of the virtual mechanism. With
  `params="*.stiffness"`, for example, the same function tunes the stiffnesses of a controller
  without networks. [Planning](optimize.md) does the same with solvers, which are better for a few
  numbers.

## Where to go next

- [Learn the dynamics](learn-dynamics.md) trains the same kind of networks on recorded motion.
- [Port-Hamiltonian networks](../concepts/port-hamiltonian.md) explains why they are always passive.
- [Extend the library](extend.md) shows how to write another component, with a network or without.
