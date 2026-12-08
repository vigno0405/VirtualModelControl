---
file_format: mystnb
kernelspec:
  name: python3
keywords: tendons, coupled joints
---

# Robots with fewer motors than joints

Not every joint of a robot has a motor. The last joint of a finger may simply follow a spring, and a
soft arm can bend in more ways than its tendons can control. On such a robot, a virtual spring asks
for torques that the motors can't all give. What happens then?

This tutorial controls a planar arm with three joints and two motors. It shows which part of the
force is lost, compares the ways in which the library deals with it, and checks that the arm doesn't
gain energy.

## Which controller to use

A joint without a motor is called *passive*. The virtual springs are attached to the whole robot, so
to compute their forces the controller needs an angle for the passive joints too. The controllers of
this page differ in which angle they use:

| Controller | The angle of the passive joints | What it needs | When to use it |
| --- | --- | --- | --- |
| `ua.controller(compiled, "frozen", rest="moving")` | Where they come to rest, for the current angles of the motors | A model of the robot | The first choice. It arrives at the goal and never adds energy. See [The moving rest](#the-moving-rest). |
| `ua.controller(compiled, "frozen")` | Always the same | Nothing | If there is no model, or the robot works around one pose. It never adds energy, but it can stop away from the goal. |
| `ua.controller(compiled, "naive", "passive")` | The measured one | A sensor or an estimate for every passive joint | If something that isn't in the model pushes on the passive joints. It needs a [correction](#the-naive-controller-and-its-correction) for the energy. |

If every joint has a motor, or if the joints without one follow another joint in a fixed way, like
the last joint of a coupled finger, none of this is needed. The normal `VMCController` is enough.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The arm

The arm moves in the vertical plane. Joints 1 and 3 have a motor. Joint 2, marked in the figure, has
only a spring and a damper. `planar.arm` builds the robot, and `planar.add_dynamics` adds gravity
and what is in the passive joint.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.control import underactuated as ua
from virtualmodelcontrol.robots import planar

arm = planar.add_dynamics(planar.arm("three-link"))
kin = vmc.Kinematics(arm)
B = arm.actuation.params["B"].value  # the motors' input matrix
print(B)
```

```{code-cell} python
:tags: [remove-input]
q = np.array([0.5, 0.3, 0.2])
fig, ax = plt.subplots()
viz.draw_robot(ax, arm, q, plane="xy")
passive = viz.skeleton(arm, q)[0][1]  # joint 2
ax.plot(passive[0], passive[1], "o", ms=26, mfc="none", mew=3,
        color=viz.PALETTE[1])
ax.set_xlabel("x [m]")
ax.set_ylabel("height [m]");
```

The matrix $B$ says how the torques $u$ of the motors reach the joints, $\tau = B u$. Its second row
is zero, because joint 2 receives nothing. In the library this is the actuation
`models.Underactuated`. When every joint has a motor, the actuation is `Direct`.

## What the motors can give

A virtual spring on the tip asks for a force $F$, which corresponds to the torques $J^\top F$ on the
joints. The motors can give only a part of them, $B B^+ J^\top F$, where
$B^+ = (B^\top B)^{-1} B^\top$. The rest, $E J^\top F$ with $E = I - B B^+$, is lost. It is called
the torque *defect*. For this arm it is simply the torque on joint 2:

```{code-cell} python
q = np.array([0.5, 0.3, 0.2])
J = kin.jacobian(q, "tip")[:2]  # the tip in the plane: x and y
F = np.array([2.0, -1.0])  # [N]
lost = ua.defect(B, J, F)  # [N·m]
asked = J.T @ F
print("asked", asked, "lost", lost)
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

assert abs(lost[[0, 2]]).max() < 1e-12 and abs(lost[1]) > 0.01
assert np.allclose(lost, ua.projector(B) @ asked)
glue("lost_joint", float(lost[1]), display=False)
glue("asked_joint", float(asked[1]), display=False)
```

The force asked for {glue:text}`asked_joint:.2f` N·m at joint 2, and all of it,
{glue:text}`lost_joint:.2f` N·m, is lost.

Are there forces for which nothing is lost? Yes, those that don't need any torque at joint 2. When
joint 2 turns, the tip moves along a certain direction, and any force perpendicular to that
direction is fine. `feasible` finds them:

```{code-cell} python
basis = ua.feasible(B, J)  # columns: forces the motors give in full
print(basis.T, ua.defect(B, J, 3.0 * basis[:, 0]))
```

The defect of a force in this direction is zero.

For any other force, the passive joint gives way until its own spring balances what the motors can't
give.

## A reach, rendered three ways

Now the tip has to reach a goal. As usual, the controller has a spring, a damper and the
compensation of gravity. `ua.controller(compiled, base, ...)` turns them into torques for the two
motors, and `base` chooses the method. The reasons behind each are explained in [the
theory](../concepts/underactuated.md).

- **`"naive"`** takes the measured state of the whole arm and sends the motors the torques that come
  closest, $u = B^+ J^\top F$. It needs to know the angle and the velocity of every joint, including
  the passive one.
- **`"frozen"`** pretends that the passive joint is always at its rest position. So it needs only
  the motors, and it has an important property, explained below.

The frozen controller has to know where that rest position is. With `rest="constant"`, the default,
it is a fixed angle. With `rest="moving"` it is computed again at every step. Both are explained
[below](#the-frozen-controller-and-its-rest).

The plot compares three of them:

```{code-cell} python
def reach(robot, compensate=True, stiffness=150.0, damping=25.0):
    tip = robot.point("tip")
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.LinearSpring(tip - [0.45, 0.15, 0.0], stiffness))
    ctrl.add("damp", vmc.LinearDamper(tip, damping))
    if compensate:
        ctrl.add("gravity", vmc.GravityCompensation(robot))
    return vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))

def run(compiled, base, correction=None, T=4.0, **options):
    controller = ua.controller(compiled, base, correction, **options)
    plant = vmc.sim.ModelPlant(arm, q0=[0.3, 0.3, 0.3], max_step=1e-4)
    log = vmc.sim.run(plant, controller, vmc.sim.SimClock(5e-4), T=T)
    return log.arrays()

compiled = reach(arm)
runs = {"naive": run(compiled, "naive"),
        "frozen": run(compiled, "frozen"),
        "frozen, moving rest": run(compiled, "frozen", rest="moving")}
```

```{code-cell} python
def tip_error(rows):
    tips = np.array([kin.position(x, "tip")[:2] for x in rows["q"][::10]])
    return np.linalg.norm(tips - [0.45, 0.15], axis=1)  # [m]

fig, ax = plt.subplots()
for name, rows in runs.items():
    ax.plot(np.ravel(rows["t"])[::10], 1000 * tip_error(rows), label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("distance to the goal [mm]")
ax.legend(fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
final = {name: float(tip_error(rows)[-1]) for name, rows in runs.items()}
assert final["naive"] < 1e-3 and final["frozen, moving rest"] < 1e-3 and final["frozen"] > 0.05
bare = reach(arm, compensate=False)
bare_final = {
    "naive": float(tip_error(run(bare, "naive"))[-1]),
    "frozen": float(tip_error(run(bare, "frozen"))[-1]),
    "frozen, moving rest": float(tip_error(run(bare, "frozen", rest="moving"))[-1]),
}
assert bare_final["frozen"] > 1.5 * bare_final["naive"]
assert bare_final["frozen, moving rest"] < bare_final["frozen"]
glue("final_naive", 1000 * final["naive"], display=False)
glue("final_frozen", 1000 * final["frozen"], display=False)
glue("final_moving", 1000 * final["frozen, moving rest"], display=False)
glue("bare_naive", 1000 * bare_final["naive"], display=False)
glue("bare_frozen", 1000 * bare_final["frozen"], display=False)
glue("bare_moving", 1000 * bare_final["frozen, moving rest"], display=False)
```

The naive controller arrives exactly at the goal, within {glue:text}`final_naive:.1e` mm. The frozen
one stops {glue:text}`final_frozen:.0f` mm before. It assumes that joint 2 is at zero, but in
reality the weight of the next links makes it sag. With the moving rest this is taken into account,
and the error becomes {glue:text}`final_moving:.1e` mm.

This comparison is with gravity compensation. Without it, the weight pulls the tip down, and all of
them stop farther away: {glue:text}`bare_naive:.0f` mm for the naive controller,
{glue:text}`bare_moving:.0f` mm with the moving rest and {glue:text}`bare_frozen:.0f` mm for the
frozen one. If the passive joint carries no weight and is at its rest position, the naive and the
frozen controller send the same torques.

## The frozen controller and its rest

If the naive controller is more precise, what is the frozen one good for? It is passive. Its torques
are the gradient of a potential, like those of a real spring. If the motors go around a closed path
and come back, they can't have gained any energy. This is true for any choice of the rest, and the
[theory](../concepts/underactuated.md#why-the-frozen-controller-is-passive) explains why.

This can be checked. If the torques $u(\theta)$ are a gradient, their Jacobian with respect to the
angles of the motors is symmetric. The code computes how far it is from being symmetric, in three
cases: the constant rest at zero, the constant rest computed for the pose where the arm ends, and
the moving rest:

```{code-cell} python
def curl(theta, h=1e-6, **options):
    controller = ua.controller(compiled, "frozen", **options)

    def torque(theta):
        reading = vmc.Signals(0.0, motor_position=theta, q=[0.0] * 3,
                              motor_velocity=[0.0, 0.0], v=[0.0] * 3)
        controller.reset(0.0, reading)
        return np.asarray(controller.step(0.0, reading)["law_torque"])

    jac = np.column_stack([(torque(theta + h * e) - torque(theta - h * e))
                           / (2 * h) for e in np.eye(2)])
    return abs(jac - jac.T).max() / abs(jac).max()

pose = B.T @ runs["naive"]["q"][-1]  # the motor angles where the reach ends
curls = {"constant": curl(pose), "balanced": curl(pose, at=pose),
         "moving": curl(pose, rest="moving")}
```

```{code-cell} python
:tags: [remove-cell]
assert max(curls.values()) < 1e-7
balanced = run(compiled, "frozen", at=pose)
final_balanced = 1000 * float(tip_error(balanced)[-1])
assert final_balanced < 1.0, final_balanced
glue("curl_constant", float(curls["constant"]), display=False)
glue("curl_balanced", float(curls["balanced"]), display=False)
glue("curl_moving", float(curls["moving"]), display=False)
glue("final_balanced", final_balanced, display=False)
```

In all three cases it is symmetric. The differences are {glue:text}`curl_constant:.0e`,
{glue:text}`curl_balanced:.0e` and {glue:text}`curl_moving:.0e`.

So the only problem of the frozen controller is the {glue:text}`final_frozen:.0f` mm of error, and a
better rest position solves it. There are three ways to find one:

- **Compute it once**, for the pose around which the arm works. Pass the angles of the motors in
  that pose as `at=`. Here the error becomes {glue:text}`final_balanced:.1e` mm. The angle that was
  found is in `ua.Frozen(arm.actuation, dynamics, at=pose).rest`. Once it is written into the
  `q_rest` of the actuation, [a plan](#planning-with-these-controllers) uses it too.
- **Let an optimization find it.** `q_rest` is a Param like any other, and the section on planning
  does this.
- **Let it move** with the motors, as explained next.

### The moving rest

The idea is to attach the virtual springs to the shape that the robot takes *when it stops*, and not
to the one it has at this moment. For every position of the motors, there is one angle at which the
spring of joint 2 carries exactly the weight of the links after it. The controller computes this
angle, and acts as if joint 2 were already there. When the motors turn, the weight pulls in a
different way and the angle changes, so the rest *moves*.

This has two consequences:

- **The arm arrives.** When it stops, joint 2 really is at that angle, so the springs see the true
  position of the tip.
- **The controller can't add energy.** The computed shape depends only on the motors, so the energy
  of the virtual springs does too, and the torques are its gradient. Joint 2 can swing as it likes
  without changing them.

A constant rest gives only the second, and the naive controller only the first.

`ua.Moving` does this computation. Here are three positions of the motors, with the links after
joint 2 first horizontal, then higher, and finally almost vertical. The more horizontal they are,
the more joint 2 sags:

```{code-cell} python
dynamics = vmc.compile_dynamics(arm)  # the model: springs and weights
moving = ua.Moving(arm.actuation, dynamics)

def passive_angle(theta):  # where joint 2 rests [rad]
    still = vmc.Signals(0.0, motor_position=theta,
                        motor_velocity=[0.0, 0.0])
    return moving(still)[0][1]

for first in (0.5, 1.2, 1.5):
    print(f"joint 1 at {first} rad: "
          f"joint 2 rests at {passive_angle([first, 0.0]):.3f} rad")
```

To use it in a controller, nothing of this has to be called by hand. It is enough to write
`rest="moving"`:

```{code-cell} python
controller = ua.controller(compiled, "frozen", rest="moving")
```

Is the computed angle right? This plot compares it with the real angle of joint 2, during the motion
shown above:

```{code-cell} python
rows = runs["frozen, moving rest"]
real = rows["q"][::10, 1]
computed = np.array([passive_angle(B.T @ q) for q in rows["q"][::10]])

fig, ax = plt.subplots()
ax.plot(np.ravel(rows["t"])[::10], real, label="real")
ax.plot(np.ravel(rows["t"])[::10], computed, "--", label="moving rest")
ax.axhline(0.0, color="0.5", ls=":", label="constant rest")
ax.set_xlabel("time [s]")
ax.set_ylabel("joint 2 [rad]")
ax.legend(fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
angles = [passive_angle([first, 0.0]) for first in (0.5, 1.2, 1.5)]
assert angles[0] < angles[1] < angles[2] < 0.0, angles
off = np.abs(real - computed)
assert off[-1] < 1e-3 < 0.05 < off.max(), (off[-1], off.max())
assert abs(real[-1]) > 0.1
glue("rest_off", float(off.max()), display=False)
glue("rest_end", float(off[-1]), display=False)
glue("rest_real", abs(float(real[-1])), display=False)
```

While the arm moves the two are different, by up to {glue:text}`rest_off:.2f` rad, because the joint
swings. When the arm stops they agree within {glue:text}`rest_end:.0e` rad, and this is why the tip
arrives at the goal. The constant rest, at zero, is wrong by {glue:text}`rest_real:.2f` rad also at
the end.

#### Is it useful if every joint is measured?

Yes. The moving rest doesn't replace a sensor. It decides what the motors should react to. To see
the difference, both controllers now get a stiffer spring, of 400 N/m, with little damping. The
naive one reads the exact angle and velocity of joint 2:

```{code-cell} python
stiffer = reach(arm, stiffness=400.0, damping=3.0)
measured = {"naive, all measured": run(stiffer, "naive", T=8.0),
            "moving rest": run(stiffer, "frozen", T=8.0, rest="moving")}

fig, ax = plt.subplots()
for name, rows in measured.items():
    ax.plot(np.ravel(rows["t"])[::10], 1000 * tip_error(rows), label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("distance to the goal [mm]")
ax.legend(fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
swing = 1000 * tip_error(measured["naive, all measured"])[-200:].max()
calm = 1000 * tip_error(measured["moving rest"])
assert swing > 30.0 and calm[-1] < 0.1, (swing, calm[-1])
glue("swing", float(swing), display=False)
glue("calm_at", float(5e-3 * (np.flatnonzero(calm > 5.0)[-1] + 1)), display=False)
```

With the naive controller the arm is still swinging after 8 s, with the tip up to
{glue:text}`swing:.0f` mm from the goal. Joint 2 swings, the motors react to it, and their reaction
keeps it swinging. With the moving rest the tip is within 5 mm after {glue:text}`calm_at:.1f` s and
stays there, because the motors don't follow the swing.

The moving rest has two limits:

- **It needs a model** of the robot, with its springs, its weight and any constant load. If the
  model is a little wrong, the arm stops in a slightly wrong place, but the springs and the dampers
  stay passive.
- **It doesn't see what isn't in the model.** If something pushes on the passive joints, they rest
  at another angle, and the tip stops away from the goal.

## The naive controller and its correction

The naive controller reads the real angles, so it also sees a push that isn't in the model. But its
torques are not a gradient, and it can put energy into the arm, as in the last plot. A correction
limits this energy:

- **The passive correction** lets the motors give no more power than the dampers of the arm take
  away, $\dot\theta^\top u \le P_D$. It removes only as much torque as necessary.
- **The tank correction** is more permissive. It starts with a budget of energy, which is refilled
  by the dampers. The motors can give more power as long as the budget isn't empty.

Both need the velocity of the passive joint, so the measurement has to contain $q$ and $v$. Start
with the passive correction, `ua.controller(compiled, "naive", "passive")`. The plot shows the
energy of the arm in the three cases:

```{code-cell} python
p = dynamics.live_values()

def energy(rows):  # [J], kinetic and stored energy of the arm itself
    return np.array([sum(float(e) for e in dynamics.energy(q, v, p, 0.0))
                     for q, v in zip(rows["q"][::10], rows["v"][::10])])

corrected = {name: run(compiled, "naive", name)
             for name in (None, "passive", "tank")}
fig, ax = plt.subplots()
for name, rows in corrected.items():
    ax.plot(np.ravel(rows["t"])[::10], energy(rows),
            label=name or "no correction")
ax.set_xlabel("time [s]")
ax.set_ylabel("energy of the arm [J]")
ax.legend(fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
peak = {name: float(energy(rows).max() - energy(rows)[0]) for name, rows in corrected.items()}
assert peak[None] > 1.0 and peak["passive"] < 0.05 and 0.9 < peak["tank"] < 1.1


def gain(dt):  # [J] the passive correction lets through in the first second
    controller = ua.controller(compiled, "naive", "passive")
    plant = vmc.sim.ModelPlant(arm, q0=[0.3, 0.3, 0.3], max_step=1e-4)
    rows = vmc.sim.run(plant, controller, vmc.sim.SimClock(dt), T=1.0)
    return float(energy(rows.arrays()).max() - energy(rows.arrays())[0])


assert gain(2.5e-4) < 0.5 * gain(5e-4)  # it falls with the control period
glue("peak_none", peak[None], display=False)
glue("peak_passive", peak["passive"], display=False)
glue("peak_tank", peak["tank"], display=False)
```

Without a correction the arm gains up to {glue:text}`peak_none:.2f` J. With the passive correction
it gains at most {glue:text}`peak_passive:.3f` J, which comes from the finite control period and
becomes smaller with a faster loop. With the tank it gains {glue:text}`peak_tank:.2f` J, its initial
budget (1 J by default, set with `tank=`).

The correction starts gradually, and its `width`, in watts, says how gradually. The default is 1 W.
For this small arm it is a lot, and the correction slows it down even when there is little to
correct. After 4 s it is still {glue:text}`slow_default:.0f` mm from the goal, while with
`width=1e-2` the distance is {glue:text}`slow_narrow:.1f` mm. Choose the smallest power that matters
for the robot.

```{code-cell} python
:tags: [remove-cell]
narrow = run(compiled, "naive", "passive", width=1e-2)
slow_default = 1000 * float(tip_error(corrected["passive"])[-1])
slow_narrow = 1000 * float(tip_error(narrow)[-1])
assert slow_default > 10.0 and slow_narrow < 1.0, (slow_default, slow_narrow)
glue("slow_default", slow_default, display=False)
glue("slow_narrow", slow_narrow, display=False)
```

Does the frozen controller need a correction as well, to be extra safe? No. It is already passive,
and the correction would disturb it. When a virtual spring releases its energy it gives power to the
arm, which is perfectly fine, but the correction sees only the power and removes torque. The next
plot measures how much:

```{code-cell} python
def removed(base, T=4.0, dt=5e-4):
    """The torque [N·m s] that the passive correction takes off the law."""
    controller = ua.controller(compiled, base, "passive", width=1e-4)
    plant = vmc.sim.ModelPlant(arm, q0=[0.3, 0.3, 0.3], max_step=1e-4)
    controller.reset(0.0, plant.read())
    total = 0.0
    for _ in range(round(T / dt)):
        command = controller.step(plant.t, plant.read())
        total += dt * float(np.abs(command["law_torque"]
                                   - command["motor_torque"]).sum())
        plant.write(command)
        plant.advance(dt)
    return total

cut = {base: removed(base) for base in ("naive", "frozen")}
```

```{code-cell} python
:tags: [remove-cell]
assert cut["frozen"] > 0.1 and cut["naive"] > 0.1, cut
glue("cut_frozen", float(cut["frozen"]), display=False)
glue("cut_naive", float(cut["naive"]), display=False)
```

During this motion, the correction removes {glue:text}`cut_naive:.1f` N·m·s from the naive
controller, and also {glue:text}`cut_frozen:.1f` N·m·s from the frozen one, which didn't need it.

### Estimate the passive joint

If there is no sensor on the passive joint, its angle can also be estimated, and given to the naive
controller in place of a measurement. When the passive joint moves, it pushes on the other two, and
a Kalman filter with a model of the arm can recognize this from the motors.

The filter is the one of [Estimate the state of a soft arm](estimation.md). Its method `encoder`
knows that this arm has fewer motors than joints, and tells the filter only what the motors see,
$\theta = B^\top q$. Every period updates the filter with the encoders, gives its estimate to the
controller as `q` and `v`, and predicts the next period from the torques that were sent:

```{code-cell} python
from virtualmodelcontrol.estimation import Encoders, KalmanFilter

def estimated_run(stiffness, Q, T=3.0, dt=5e-4, estimate=True):
    compiled = reach(arm, stiffness=stiffness)
    onboard = ua.controller(compiled, "naive")
    plant = vmc.sim.ModelPlant(arm, q0=[0.5, -0.3, 0.8], max_step=1e-4)
    encoders = Encoders(arm, noise=1e-4, rate_noise=1e-3)
    kf = KalmanFilter(compiled.system, dt, Q=Q)
    kf.reset([0.5, -0.1, 0.8])  # the passive joint starts 0.2 rad off
    onboard.reset(0.0, plant.read())
    rows = []
    try:
        for _ in range(round(T / dt)):
            theta, rate = encoders.read(plant.q, plant.v)
            kf.update([kf.encoder(theta, rate, 1e-8, 1e-6)])  # variances
            seen = vmc.Signals(plant.t, motor_position=theta,
                               motor_velocity=rate, q=kf.q, v=kf.v)
            if not estimate:  # the controller reads the true state instead
                seen = plant.read()
            cmd = onboard.step(plant.t, seen)
            plant.write(cmd)
            plant.advance(dt)
            kf.predict(cmd["motor_torque"], plant.t)
            rows.append([plant.t, *plant.q, *kf.q])
    except np.linalg.LinAlgError:  # the covariance is no longer a number
        pass
    return np.array(rows), kf.rejected_total
```

How much should the filter trust the model? This is what `Q` decides. A small value means that the
model is almost perfect. The test starts with an error of 0.2 rad on the passive joint, uses a soft
spring of 30 N/m, and tries two values:

```{code-cell} python
estimates = {"Q = 1e-6": estimated_run(30.0, 1e-6),
             "Q = 1e-3": estimated_run(30.0, 1e-3)}

def tip_gap(rows):  # [m]
    tips = np.array([kin.position(q, "tip")[:2] for q in rows[::20, 1:4]])
    return np.linalg.norm(tips - [0.45, 0.15], axis=1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (name, (rows, _)) in zip(axes, estimates.items()):
    ax.plot(rows[:, 0], rows[:, 2], label="passive joint")
    ax.plot(rows[:, 0], rows[:, 5], "--", label="estimate")
    ax.set_title(name)
    ax.set_xlabel("time [s]")
axes[0].set_ylabel("angle [rad]")
axes[1].legend(fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
tuned, tuned_lost = estimates["Q = 1e-3"]
loose, loose_lost = estimates["Q = 1e-6"]
stiff, stiff_lost = estimated_run(150.0, 1e-3)
gap = np.abs(tuned[:, 2] - tuned[:, 5])
after = tuned[:, 0] > 0.02  # the first 20 ms remove the 0.2 rad of the start
settled = float(tuned[np.flatnonzero(gap >= 5e-3)[-1] + 1, 0])
true_state = estimated_run(30.0, 1e-3, estimate=False)[0]
assert abs(tip_gap(tuned)[-1] - tip_gap(true_state)[-1]) < 2e-3  # as with the true state
assert settled < 2.0 and gap[after].max() < 0.2
assert gap[tuned[:, 0] >= 0.02][0] < 0.05  # the 0.2 rad of the start is gone
assert len(tuned) == 6000 and np.isfinite(tuned).all() and tuned_lost == 0
assert tip_gap(tuned)[-1] < 0.015 and gap[-2000:].max() < 5e-3
assert loose_lost > 0.9 * len(loose) > 1000  # all the readings after the first ones
assert stiff_lost > 100 and tip_gap(stiff)[-1] > 0.3
glue("e_tip", 1000 * float(tip_gap(tuned)[-1]), display=False)
glue("e_gap", 1000 * float(gap[-2000:].max()), display=False)
glue("e_peak", 1000 * float(gap[after].max()), display=False)
glue("e_settle", settled, display=False)
glue("e_lost", int(stiff_lost), display=False)
glue("e_loose", int(loose_lost), display=False)
glue("e_loose_steps", len(loose), display=False)
```

With $Q = 10^{-3}$ the estimate finds the passive joint in 20 ms. During the first swing the error
stays below {glue:text}`e_peak:.0f` mrad, after {glue:text}`e_settle:.1f` s below 5 mrad, and in the
last second below {glue:text}`e_gap:.1f` mrad. The tip stops {glue:text}`e_tip:.1f` mm from the
goal, the same as with the real state. (It isn't exactly at the goal because gravity can't be
compensated completely at the passive joint.)

With the default, $Q = 10^{-6}$, the filter trusts the model too much. During the first swing the
readings don't agree with it, and the filter rejects them as outliers. It rejected
{glue:text}`e_loose` of {glue:text}`e_loose_steps`. Without readings the estimate gets worse and
worse, until the filter fails.

:::{tip}
Look at `kf.rejected_total`. If it grows at every step, the filter has lost its sensors. Increase
`Q`, or accept larger differences with the `gate` of the `KalmanFilter` (40 by default, and `None`
to switch it off).
:::

An estimate also limits how stiff the controller can be. With a spring of 150 N/m instead of 30, the
arm moves faster than the filter can follow. The filter rejects {glue:text}`e_lost` readings, and
the arm goes away from the goal. In such a case use a softer controller, or the frozen one, which
doesn't need the passive joint.

## A force along a direction

To push with a certain force in one direction, use `DirectionalForce`. It changes the stiffness of
the spring in that direction only, $K' = K + s\,n n^\top$, and looks for the value of $s$ for which
the motors really give the desired force. $K'$ always stays symmetric and positive.

The stiffness of the spring has to be a live $3 \times 3$ matrix, even if the arm moves in a plane.
Here the arm is held in a pose, and the desired force is 3 N along $x$. `rate` says how quickly $s$
approaches its final value. The `step` takes the state of the arm and the time between two calls,
here 10 ms:

```{code-cell} python
compiled = reach(arm, stiffness=150.0 * np.eye(3))
controller = ua.controller(compiled, "naive")
tracker = ua.DirectionalForce(controller, "tip", "ctrl.reach.stiffness",
                              [1, 0, 0], 3.0, rate=2.0)
q, v = np.array([0.5, 0.3, 0.2]), np.zeros(3)
motors = B.T
hold = vmc.Signals(0.0, motor_position=motors @ q,
                   motor_velocity=motors @ v, q=q, v=v)
controller.reset(0.0, hold)
controller.step(0.0, hold)
pushed = []
for _ in range(500):
    tracker.step(controller, q, v, 1e-2)
    pushed.append(tracker.reading)
fig, ax = plt.subplots()
ax.plot(1e-2 * np.arange(500), pushed)
ax.axhline(3.0, color=viz.PALETTE[1], ls="--")
ax.set_xlabel("time [s]")
ax.set_ylabel("force along $x$ [N]");
```

```{code-cell} python
:tags: [remove-cell]
K = np.reshape(controller.live_params()["ctrl.reach.stiffness"], (3, 3))
assert abs(pushed[-1] - 3.0) < 0.05 and np.linalg.eigvalsh(K).min() > 0
glue("force_final", float(pushed[-1]), display=False)
glue("force_s", float(tracker.s), display=False)
glue("force_eig", float(np.linalg.eigvalsh(K).min()), display=False)
```

The force settles at {glue:text}`force_final:.2f` N. For this, the stiffness along $x$ changed by
$s$ = {glue:text}`force_s:.1f` N/m. The smallest eigenvalue of the new matrix is
{glue:text}`force_eig:.1f` N/m, so it is still positive. In a control loop, call `tracker.step`
after each control step.

## Harder cases

The library contains two more robots to experiment with. One is an arm with five links, whose joints
2, 3 and 4 are passive. The other is a soft arm with three segments but only two tendons. Everything
on this page works with them too.

```{code-cell} python
robots = {"three-link": planar.arm("three-link"),
          "five-link": planar.arm("five-link"),
          "continuum": planar.continuum()}
for name, robot in robots.items():
    n = robot.model.space.nq
    Bn = robot.actuation.params["B"].value
    rank = round(float(np.trace(ua.projector(Bn))))  # rank of E
    print(f"{name:11s} {n} coordinates, {Bn.shape[1]} motors, "
          f"{rank} passive directions")
```

```{code-cell} python
:tags: [remove-input]
fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2))
poses = {"three-link": [0.5, 0.3, 0.2], "five-link": [0.4, 0.3, 0.2, 0.1, 0.2],
         "continuum": [0.8, 0.5, 0.4]}
for ax, (name, robot) in zip(axes, robots.items()):
    plane = "xz" if name == "continuum" else "xy"
    viz.draw_robot(ax, robot, poses[name], plane=plane)
    ax.set_title(name)
    ax.set_xlabel("x [m]")
axes[0].set_ylabel("height [m]");
```

## Planning with these controllers

In the [optimization of a motion](optimize.md), the plan simulates the robot together with its
controller. So it has to know which controller will run:

| The controller | The plan |
| --- | --- |
| `"frozen"` with a constant rest | `Problem(system)` |
| `"frozen"` with the moving rest | `Problem(system, rest="moving")` |
| `"naive"` | `Problem(system, reads="state")` |

Each plan should end where the corresponding simulation ended:

```{code-cell} python
from virtualmodelcontrol import optimization as opt

def planned_end(base, **options):
    start = runs[base]["q"][-1] + 0.05  # a guess near where it ends
    problem = opt.Problem(compiled.system, **options)
    problem.add(opt.Equilibrium(start))
    q = problem.solve().q[0]
    return 1000 * np.linalg.norm(kin.position(q, "tip")[:2] - [0.45, 0.15])

planned = {"naive": planned_end("naive", reads="state"),
           "frozen": planned_end("frozen"),
           "frozen, moving rest": planned_end("frozen, moving rest",
                                              rest="moving")}
```

```{code-cell} python
:tags: [remove-cell]
for name, mm in planned.items():
    assert abs(mm - 1000 * final[name]) < 0.1, (name, mm)
glue("planned_naive", float(planned["naive"]), display=False)
glue("planned_frozen", float(planned["frozen"]), display=False)
glue("planned_moving", float(planned["frozen, moving rest"]), display=False)
```

The plans end at {glue:text}`planned_naive:.1f`, {glue:text}`planned_frozen:.1f` and
{glue:text}`planned_moving:.1f` mm from the goal, like the simulations above.

The plan can also find the best rest position for the frozen controller. The Param `arm.q_rest` is
free, and the tip has to be at the goal:

```{code-cell} python
goal = [0.45, 0.15, 0.0]
problem = opt.Problem(compiled.system)
problem.add(opt.Equilibrium(runs["frozen"]["q"][-1] + 0.05))
problem.add(opt.Cost(arm.point("tip") - goal, 1.0, name="reach"))
problem.free("arm.q_rest")
best = problem.solve()
tip = kin.position(best.q[0], "tip")[:2]
best_error = 1000 * np.linalg.norm(tip - goal[:2])
best_rest = float(np.ravel(best.params["arm.q_rest"])[1])
```

```{code-cell} python
:tags: [remove-cell]
assert best_error < 0.01 and best_rest < -0.1, (best_error, best_rest)
glue("best_error", float(best_error), display=False)
glue("best_rest", best_rest, display=False)
```

With the rest of the passive joint at {glue:text}`best_rest:.2f` rad, the tip is
{glue:text}`best_error:.1e` mm from the goal.

If the controller uses the passive correction, put it in the plan too, with
`Problem(system, output=[ua.Passivation(dynamics)])`. The tank correction can't be in a plan,
because the plan doesn't keep track of the level of the tank. (`TankBudget` is something else, a
budget for the changes of the Params.)

To verify that the plan really contains the correction, the code simulates a corrected arm, gives
the result to the plan, and asks how much it violates the equations of the plan. If the two describe
the same thing, the violation is zero:

```{code-cell} python
# underdamped, so that the arm gains energy
light = reach(arm, stiffness=150.0, damping=3.0)
stage = ua.Passivation(dynamics, width=1e-2)
corrected = ua.controller(light, "frozen", "passive", width=1e-2)
T, nodes, sub = 0.5, 6, 10
h = T / (nodes - 1) / sub  # [s] the control period

plant = vmc.sim.ModelPlant(arm, q0=[0.3, 0.3, 0.3], max_step=h)
clock = vmc.sim.SimClock(h)
log = vmc.sim.run(plant, corrected, clock, T=T + 2 * h).arrays()
start = {"q": log["q"][::sub][:nodes], "v": log["v"][::sub][:nodes]}

def violation(output):
    stop = {"ipopt.max_iter": 0}  # the solver stops at the start
    problem = opt.Problem(light.system, output=output, options=stop)
    problem.add(opt.Shooting([0.3, 0.3, 0.3], T, nodes, substeps=sub))
    return problem.solve(warm_start=start).violation

gaps = {"with the stage": violation([stage]), "without": violation([])}
```

```{code-cell} python
:tags: [remove-cell]
assert gaps["with the stage"] < 1e-4 < 1e-2 < gaps["without"], gaps
glue("gap_with", float(gaps["with the stage"]), display=False)
glue("gap_without", float(gaps["without"]), display=False)
```

With the correction in the plan, the violation is {glue:text}`gap_with:.0e`, which is only rounding.
Without it, it is {glue:text}`gap_without:.2f`, because that plan describes another controller.

## Take it to the robot

On the robot, create the controller once, and then call `step` at every period with the reading of
the motors. The frozen controller needs only their angles and speeds. A correction also needs $q$
and $v$, measured or estimated as above. This is one period, with a made-up reading and with a tank,
to show where it goes:

```{code-cell} python
compiled = reach(arm)
onboard = ua.controller(compiled, "frozen", "tank", tank=0.5)  # [J]
reading = vmc.Signals(
    0.0, motor_position=[0.3, 0.3], motor_velocity=[0.0, 0.0],
    q=[0.3, 0.3, 0.3], v=[0.0, 0.0, 0.0])
onboard.reset(0.0, reading)
onboard.step(0.0, reading)["motor_torque"]  # [N·m]
```

```{code-cell} python
:tags: [remove-cell]
torque = onboard.step(0.01, reading)["motor_torque"]
assert torque.shape == (2,) and np.isfinite(torque).all()
```

## Good to know

- A correction removes torque, so it can slow the arm down. Take `"passive"` if the arm must never
  gain energy, with a small `width`. Take `"tank"` if it may gain a little for a short time, with a
  `tank` that is enough for the task.
- Compensate the weight of the arm with `GravityCompensation`, as for any robot. The rest position
  only says where the passive joints are.
- `ForceTracking`, `StiffnessTracking`, `PositionRegulation`, `HoldingGoals`, `ContactForce` and
  `TaskStiffness` read the motors of the controller. They work with the plain `"frozen"` controller,
  but not with `"naive"`, nor with `"frozen"` together with `at=` or `rest="moving"`. Those cases
  give a `ValueError`. For a force, use `DirectionalForce` instead.
- `planar.arm(rest=...)` sets the rest angles of the passive joints: one value for all, one for each
  passive joint, or one for each joint. The frozen controller reads them from `q_rest`.
  `add_dynamics` copies them into the springs of the passive joints, so after changing one, change
  the other too.
