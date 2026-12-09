---
file_format: mystnb
kernelspec:
  name: python3
keywords: sensor, measure, observer
---

# Estimate a contact force

A load cell on every fingertip is expensive, and often there is no space for it. But the torques
sent to the motors are known, and there is a model of the robot. Together they give the force of a
contact. This tutorial uses such an estimate to press on a table with a chosen force. It shows what
happens when the model is wrong, how to estimate the force while the finger moves, and how to find
out how soft an object is.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.adaptation import ForceTracking
from virtualmodelcontrol.robots import adapt
```

## The finger and the table

The finger and the table are the same as in [Track a contact force](force.md). The table is 6 cm
from the base of the finger, and a spring of 100 N/m pulls the fingertip to a goal. The law moves
this goal until the force is 2 N. The difference is that now the law doesn't know the real force of
the table, only the estimate:

```{code-cell} python
k = 1e4  # [N/m], a hard table
finger = adapt.add_dynamics(adapt.finger())
tip = finger.point("tip")
gap = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, 0.06])
finger.add("table", vmc.ContactSpring(gap, k))
finger.add("cushion", vmc.ContactDamper(gap, 5.0))  # [N·s/m]

goal = vmc.Ref("goal", 3, value=[0.0, 0.05, 0.06])  # starts on the table
ctrl = vmc.Mechanism("ctrl")
ctrl.add("press", vmc.LinearSpring(tip - goal, 100.0))  # [N/m]
ctrl.add("damp", vmc.LinearDamper(tip, 1.0))
ctrl.add("limits", adapt.joint_limit_spring(finger))
ctrl.add("gravity", vmc.GravityCompensation(finger))
compiled = vmc.compile(vmc.VirtualMechanismSystem(finger, ctrl))
wanted = np.array([0.0, 0.0, 2.0])  # [N]
kin = vmc.Kinematics(finger)
```

## Without a force sensor

When the finger is at rest, all the forces on it must balance. The controller knows what its motors
do. The model knows how much of it is needed to carry the weight and to bend the stiff parts of the
robot. What is left must be the contact. `ContactForce` does this calculation.

Note that it needs a model of the robot *alone*. The simulated finger includes the table, so the
estimate uses a second finger without it:

```{code-cell} python
from virtualmodelcontrol.estimation import ContactForce

def blind(model, steps=3000):
    """One run: the table's force and what the law was told [N]."""
    controller = vmc.VMCController(compiled)
    estimate = ContactForce(controller, "tip", [0, 0, 1], robot=model)
    law = ForceTracking(controller, "tip", "ctrl.press.goal",
                        normal=[0, 0, 1])
    plant = vmc.sim.ModelPlant(finger, q0=[0.8, 0.8], max_step=1e-4)
    t, table, told = [], [], []
    for step in range(steps):  # 500 Hz
        plant.write(controller.step(plant.t, plant.read()))
        below = kin.position(plant.q, "tip")[2] - 0.06  # [m]
        guess = estimate(controller)
        if step > 100:  # let the finger settle on the table first
            law.step(controller, guess, wanted)
        t.append(plant.t)
        table.append(k * max(0.0, below))
        told.append(guess[2])
        plant.advance(1 / 500)
    return {"t": np.array(t), "force": np.array(table),
            "told": np.array(told)}

exact = blind(adapt.add_dynamics(adapt.finger()))
```

The estimate can only be as good as the model. The next test uses a wrong model. In the second run,
the last phalanx weighs 15 g in the model while in reality it weighs 25 g:

```{code-cell} python
light = adapt.add_dynamics(adapt.finger())
light.params["m_dip.mass"].value = 0.015  # [kg]
wrong = blind(light)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
ax.plot(exact["t"], exact["force"], label="exact model")
ax.plot(wrong["t"], wrong["force"], label="last phalanx 10 g too light")
ax.axhline(wanted[2], color="0.5", linestyle=":", label="wanted")
ax.set_ylim(-0.2, 3.0)
ax.set_xlabel("time [s]")
ax.set_ylabel("table's force [N]")
ax.legend(loc="lower right");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

good, bad = exact["force"][-500:].mean(), wrong["force"][-500:].mean()
told = wrong["told"][-500:].mean()
assert abs(good - wanted[2]) < 0.02 and abs(told - wanted[2]) < 0.02
assert 0.05 < bad - wanted[2] < 0.15
glue("blind_exact", float(good), display=False)
glue("blind_wrong", float(bad), display=False)
glue("blind_told", float(told), display=False)
```

With the correct model the force on the table settles at {glue:text}`blind_exact:.2f` N. With the
wrong one the law thinks that it has reached {glue:text}`blind_told:.2f` N, but the table feels
{glue:text}`blind_wrong:.2f` N. Any error of the model goes directly into the force.

A load cell doesn't have this problem. The code is the same, and its reading goes to the law instead
of the estimate.

## While it moves

`ContactForce` assumes that the robot is at rest. While the finger is still moving towards the
table, its answer is wrong. For this case there is the `MomentumObserver`. It follows the momentum
of the robot, $M(q)\dot q$, and compares it with what the model predicts. If the momentum changes in
a way that the model can't explain, there must be a force from outside. It doesn't need the
acceleration, which is always difficult to measure.

The observer reacts like a low-pass filter, and `gain` [1/s] says how quickly. With a high gain it
is fast, but it lets more noise through. As before, it takes the model of the finger without the
table:

```{code-cell} python
from virtualmodelcontrol.estimation import ContactForce, MomentumObserver

world = adapt.add_dynamics(adapt.finger())
tip = world.point("tip")
gap = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, 0.06])
world.add("table", vmc.ContactSpring(gap, 1e4))
world.add("cushion", vmc.ContactDamper(gap, 5.0))
ctrl = vmc.Mechanism("ctrl")
ctrl.add("press", vmc.LinearSpring(tip - [0.0, 0.05, 0.075], 100.0))
ctrl.add("damp", vmc.LinearDamper(tip, 1.0))
ctrl.add("limits", adapt.joint_limit_spring(world))
ctrl.add("gravity", vmc.GravityCompensation(world))
controller = vmc.VMCController(
    vmc.compile(vmc.VirtualMechanismSystem(world, ctrl)))
model = adapt.add_dynamics(adapt.finger())
at_rest = ContactForce(controller, "tip", [0, 0, 1], robot=model)
moving = MomentumObserver(controller.compiled.system, 1 / 500, 300.0,
                          robot=model)  # system, step [s], gain [1/s]

plant = vmc.sim.ModelPlant(world, q0=[0.8, 0.8], max_step=1e-4)
t, true, rest, flow = [], [], [], []
for _ in range(500):  # 500 Hz
    u = controller.step(plant.t, plant.read())["motor_torque"]
    plant.write(vmc.Signals(plant.t, motor_torque=u))
    moving(plant.q, plant.v, u, plant.t)  # q, v and the torques just sent
    pushes = plant.elements()  # what each plant component pushes with
    t.append(plant.t)
    true.append(pushes["table"]["force"][0] + pushes["cushion"]["force"][0])
    rest.append(at_rest(controller)[2])
    flow.append(moving.force("tip", [0, 0, 1])[2])
    plant.advance(1 / 500)
t, true, rest, flow = (np.array(x) for x in (t, true, rest, flow))
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
ax.plot(t, true, label="table's force")
ax.plot(t, rest, label="at rest")
ax.plot(t, flow, label="momentum observer")
ax.set_xlim(0, 0.2)
ax.set_ylim(-3, 8)
ax.set_xlabel("time [s]")
ax.set_ylabel("force on the table [N]")
ax.legend(loc="upper right");
```

```{code-cell} python
:tags: [remove-cell]
early = t < 0.2
error = lambda estimate: float(np.abs(estimate - true)[early].mean())
assert error(flow) < 0.6 * error(rest)
assert np.abs(flow - true)[t > 0.5].max() < 0.02 and abs(rest[0] - true[0]) > 3
glue("rest_start", float(rest[0]), display=False)
glue("rest_error", error(rest), display=False)
glue("flow_error", error(flow), display=False)
```

Before the finger arrives, the first estimate already says {glue:text}`rest_start:.1f` N. It sees
that the controller is pulling, and since it assumes that the finger is at rest, it concludes that
something must be holding it. The observer starts from zero, and follows the real force with a delay
of about $1/\text{gain}$, which is 3 ms.

In the first 0.2 s, the average error of the observer is {glue:text}`flow_error:.2f` N, and that of
the first estimate {glue:text}`rest_error:.2f` N. Once the finger has stopped, they agree.

## An object's compliance

The force also shows how soft an object is. Press it gently, and then a little harder. The fingertip
goes deeper and the force increases. The first change divided by the second is the *compliance* of
the object, in m/N. A soft object has a high compliance.

This doesn't need any sensor on the object. The position of the fingertip comes from the joint
angles, and the force from `ContactForce`. `object_compliance` then does the calculation. It uses
the median of many samples, so a few bad ones don't matter.

The example has three objects, of 4000, 1000 and 250 N/m. A spring of 50 N/m presses on each of them
first, and then springs of 100 and 200 N/m. The goal of the spring is always 1.5 cm inside the
object:

```{code-cell} python
from virtualmodelcontrol.estimation import ContactForce, object_compliance

def probe(stiffness, press, model=None, steps=750):
    """Samples of the tip's position and of the estimated force [N]."""
    world = adapt.add_dynamics(adapt.finger())
    tip = world.point("tip")
    surface = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, 0.06])
    world.add("object", vmc.ContactSpring(surface, stiffness))
    world.add("cushion", vmc.ContactDamper(surface, 5.0))
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("press", vmc.LinearSpring(tip - [0.0, 0.05, 0.075], press))
    ctrl.add("damp", vmc.LinearDamper(tip, 1.0))
    ctrl.add("limits", adapt.joint_limit_spring(world))
    ctrl.add("gravity", vmc.GravityCompensation(world))
    system = vmc.VirtualMechanismSystem(world, ctrl)
    controller = vmc.VMCController(vmc.compile(system))
    model = model or adapt.add_dynamics(adapt.finger())
    estimate = ContactForce(controller, "tip", [0, 0, 1], robot=model)
    plant = vmc.sim.ModelPlant(world, q0=[0.8, 0.8], max_step=1e-4)
    kin, position, force = vmc.Kinematics(world), [], []
    for _ in range(steps):  # 500 Hz
        plant.write(controller.step(plant.t, plant.read()))
        position.append(kin.position(plant.q, "tip"))
        force.append(estimate(controller))
        plant.advance(1 / 500)
    return np.array(position[-150:]), np.array(force[-150:])  # last 0.3 s

found = {}
for stiffness in (4000.0, 1000.0, 250.0):  # [N/m]
    gentle = probe(stiffness, 50.0)
    stiff = [probe(stiffness, press) for press in (100.0, 200.0)]
    found[stiffness] = [1e3 * object_compliance(*s, *gentle) for s in stiff]
    print(f"{1e3 / stiffness:5.2f} mm/N: {found[stiffness][0]:5.2f} and "
          f"{found[stiffness][1]:5.2f} mm/N")
```

```{code-cell} python
:tags: [remove-cell]
for stiffness, values in found.items():
    assert np.allclose(values, 1e3 / stiffness, rtol=0.03), (stiffness, values)
glue("worst_compliance", float(max(abs(np.array(v) * s / 1e3 - 1).max()
                                   for s, v in found.items()) * 100),
     display=False)
```

Each line shows the real compliance of the object, $1/k$, and the two estimates. They agree, with a
difference of at most {glue:text}`worst_compliance:.0e` %, because here the model of the finger is
exact.

What if the model is wrong? The same test can be done with the phalanx that is 10 g too light:

```{code-cell} python
lighter = adapt.add_dynamics(adapt.finger())
lighter.params["m_dip.mass"].value = 0.015  # [kg], 10 g under the plant's
baseline = probe(1000.0, 50.0, lighter)
off = 1e3 * object_compliance(*probe(1000.0, 200.0, lighter), *baseline)
```

```{code-cell} python
:tags: [remove-cell]
glue("wrong_model", float(off), display=False)
assert abs(off - 1.0) < 0.03
```

For this object the correct value is 1.00 mm/N, and the result is {glue:text}`wrong_model:.2f` mm/N.
The result is still good. The error of the model is the same when the finger presses gently and when
it presses harder, so it disappears in the difference.

## What the calls need

**`ContactForce(controller, site, normal=None, robot=None)`** gives the force at rest. It is called
with the controller, after each step.

- `robot` is the model of the robot without its surroundings.
- `normal` is in the base frame. With `frame="site"` it is in the frame of the site, and it turns
  with it, like the pad of a fingertip.
- It uses the torques that the virtual elements ask for, before the output stages, and it ignores
  the velocities.
- The efficiency of the transmission is the one of the system.
- Together with `ForceTracking`, a Param that acts only on a virtual state doesn't change the force
  immediately. The law can't find a direction for it, and leaves it as it is.

**`MomentumObserver(system, dt, gain, robot=None)`** gives the force also during a motion. `dt` is
the time between two calls [s]. Call `observer(q, v, u, t)` once per step, with the configuration,
the velocity and the last torques sent. Then `observer.force(site, normal)` returns the force at a
point.

**`object_compliance(position, force, baseline_position, baseline_force)`** takes the positions [m]
and the forces [N] recorded with the harder press, and then those recorded with the gentle one. Each
is an array with one sample per row. It returns the compliance in m/N.
