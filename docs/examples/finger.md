---
file_format: mystnb
kernelspec:
  name: python3
keywords: ADAPT
---

# Finger: fingertip stiffness and joint limits

The ADAPT finger is a good robot to start with, because it has only two motors. In this example a
virtual spring pulls the fingertip, other springs keep the joints within their limits, and then the
finger presses on a table with a chosen force.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The robot

The finger has three phalanges and two motors. Motor 0 turns the first joint (MCP) through a pulley.
Motor 1 turns the other two joints (PIP and DIP) together, through a cable. The configuration
consists of the two motor angles, $q_0$ and $q_1$.

```{code-cell} python
:tags: [remove-input]
from schematics import finger as schematic
schematic.figure();
```

In the drawing the finger is straight and mounted as in the lab. The $z$ axis points down, like
gravity, and the finger bends down when the joint angles are positive. The wedges show how far each
joint can turn. These are the main parameters:

```{code-cell} python
:tags: [remove-input]
from myst_nb import glue
from schematics import params
from virtualmodelcontrol.robots import adapt

glue("friction", adapt.COMPENSATION[0], display=False)
glue("speed", adapt.COMPENSATION[1], display=False)
glue("limit", adapt.TORQUE_LIMIT, display=False)
glue("eta_mcp", 100 * adapt.MOTOR_EFFICIENCY[0], display=False)
glue("eta_pip", 100 * adapt.MOTOR_EFFICIENCY[1], display=False)
params.table(adapt.finger(), {
    "j1.axis": "axis of the MCP joint (also `j2.axis`, `j3.axis` for PIP, DIP)",
    "j2.point": "PIP joint, at the end of the proximal phalanx",
    "j3.point": "DIP joint, at the end of the middle phalanx",
    "tip.position": "fingertip, at the end of the distal phalanx",
    "coupling": "joint angles (MCP, PIP, DIP) per motor angle",
    "m_mcp.mass": "mass of the proximal phalanx",
    "m_pip.mass": "mass of the middle phalanx",
    "m_dip.mass": "mass of the distal phalanx",
    "dip_cog.position": "center of gravity of the distal phalanx (also `mcp_cog`, `pip_cog`)",
    "gravity": "gravity in the finger's frame, as mounted",
})
```

The real finger also needs `adapt.output_stage()`, which is left out in the simulation. It
compensates friction with {glue:text}`friction:.2f` N·m in the direction of the command, less and
less once the motor turns faster than about {glue:text}`speed:.2f` rad/s. Then it limits the torques
to ±{glue:text}`limit:.1f` N·m.

Part of the torque of the motors is lost. Measurements of the fingertip force show that
{glue:text}`eta_mcp:.0f` % arrives at the MCP and {glue:text}`eta_pip:.0f` % at the PIP
(`adapt.MOTOR_EFFICIENCY`). In the model the efficiency is 1, so nothing is lost.

`adapt.finger(efficiency=adapt.MOTOR_EFFICIENCY)` includes the losses, but it needs some care. If
one virtual spring uses two motors and they have different efficiencies, the force on the finger is
no longer the force of a spring. A simulated finger can then start to vibrate.

The dimensions of the finger can be given as arguments. This one is longer, with a larger pulley on
the MCP joint. This also changes how much the joint turns for each turn of the motor. The ratio is
the radius of the joint's pulley divided by that of the motor pulley, so it becomes $3 / 5 = 0.6$
instead of 2.23 / 5 = 0.446:

```{code-cell} python
import numpy as np
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import adapt

longer = adapt.finger(link_lengths=(0.045, 0.035, 0.02),  # [m]
                      pulley_radius=0.003)  # [m], on the MCP joint
default = adapt.finger().params["coupling"].value.round(3)
default, longer.params["coupling"].value.round(3)  # before and after
```

It is better to measure this ratio than to trust the drawings. Move the MCP joint to some known
angles, read the angles of the motor, and give both to `fit_transmission`. These are the
measurements of a real finger, with the joint from 0° to 75° in steps of 15°:

```{code-cell} python
from virtualmodelcontrol.identification import fit_transmission

joint = [0, 15, 30, 45, 60, 75]  # [deg], set
motor = [0, 40.07, 69.96, 99.93, 129.99, 170.07]  # [deg], read
ratio = fit_transmission(motor, joint)
radius = 1e3 * adapt.MOTOR_RADIUS * ratio  # [mm]
f"ratio {ratio:.4f}, pulley radius {radius:.2f} mm"
```

## A stiff fingertip

The controller is simple. A spring pulls the fingertip to a goal, a damper slows it down, and
gravity compensation cancels the weight of the phalanges. For the simulation, `adapt.add_dynamics`
adds gravity and some damping in the motors. The value of this damping is only an example.

```{code-cell} python
finger = adapt.add_dynamics(adapt.finger(), damping=0.001)  # [N·m·s/rad]
tip = finger.point("tip")

def fingertip(goal, limits=False):
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("tip", vmc.LinearSpring(tip - goal, 100.0))  # [N/m]
    ctrl.add("damp", vmc.LinearDamper(tip, 1.0))  # [N·s/m]
    if limits:
        ctrl.add("limits", adapt.joint_limit_spring(finger))
    ctrl.add("gravity", vmc.GravityCompensation(finger))
    return ctrl

def simulate(ctrl, q0=None):
    system = vmc.VirtualMechanismSystem(finger, ctrl)
    controller = vmc.VMCController(vmc.compile(system))
    plant = vmc.sim.ModelPlant(finger, q0=q0)
    clock = vmc.sim.SimClock(dt=1 / 500)
    return vmc.sim.run(plant, controller, clock, T=1.0)

q = simulate(fingertip([0.0, 0.04, 0.06])).arrays()["q"][-1]  # goal [m]
kin = vmc.Kinematics(finger)
kin.position(q, "tip").round(4), np.degrees(adapt.COUPLING @ q).round(1)
```

The fingertip arrives at the goal. The second line shows the angles of the three joints in degrees.
They are all within their limits, and PIP and DIP turn together, as they should.

## Joint limits

What happens if the goal is in a bad place? If it is above the finger, the MCP joint has to bend
backwards, which the real finger can't do. `adapt.joint_limit_spring` adds a spring for each joint.
It does nothing while the joint is within its limits, and pushes it back when it goes beyond them.
The plot starts from the previous position and compares the two cases. The shaded areas are the
allowed angles:

```{code-cell} python
import matplotlib.pyplot as plt
from virtualmodelcontrol import viz

above = [0.0, 0.08, -0.02]  # [m], z points down
runs = {"no limits": simulate(fingertip(above), q0=q),
        "limit springs": simulate(fingertip(above, limits=True), q0=q)}
colors = (viz.PALETTE[0], viz.PALETTE[3])
fig, axes = plt.subplots(2, 1, figsize=(4.8, 6.0), sharex=True)
for (label, log), color in zip(runs.items(), colors):
    rows = log.arrays()
    angles = np.degrees(rows["q"] @ adapt.COUPLING.T)  # MCP, PIP, DIP
    for k, ax in enumerate(axes):
        ax.plot(rows["t"], angles[:, k], color=color, label=label)
for ax, joint in zip(axes, ("MCP", "PIP")):
    ax.axhspan(*np.degrees(adapt.JOINT_LIMITS[joint]), color="0.9")
    ax.set_ylabel(f"{joint} [deg]")
axes[1].set_xlabel("time [s]")
axes[0].legend();
```

And this is how the fingertip moves in the two cases:

```{code-cell} python
fig, ax = plt.subplots(figsize=(4.8, 4.8))
for (label, log), color in zip(runs.items(), colors):
    qs = log.arrays()["q"]
    path = np.array([kin.position(x, "tip") for x in qs])
    ax.plot(path[:, 1], path[:, 2], color=color, lw=1.5)
    viz.draw_robot(ax, finger, qs[-1], plane="yz", color=color, label=label)
viz.draw_goal(ax, above, plane="yz")
ax.invert_yaxis()  # as mounted: z points down
viz.label_axes(ax, "yz")
ax.legend(loc="lower left");
```

```{code-cell} python
:tags: [remove-cell]
free, held = (log.arrays()["q"][-1] for log in runs.values())
glue("free", float(np.degrees(adapt.COUPLING @ free)[0]), display=False)
glue("held", float(np.degrees(adapt.COUPLING @ held)[0]), display=False)
glue("gap", 1000 * float(np.linalg.norm(kin.position(held, "tip") - above)), display=False)
```

Without the limits, the fingertip reaches the goal, but the MCP joint is at {glue:text}`free:.0f`°.
With them, the MCP stops at {glue:text}`held:.0f`°, just beyond its limit, where the two springs are
in equilibrium. The fingertip remains {glue:text}`gap:.0f` mm away from the goal, as it should. To
keep the joints closer to their limits, increase the `stiffness` of the limit springs.

## Press with a chosen force

Now the finger should press on something with a chosen force. In the lab this is done on a load
cell. Every step looks at the error of the force, and changes one parameter of the controller a
little, in the direction that makes the error smaller. [Track a contact
force](../tutorials/force.md) explains how it works.

Which parameter should change? There are two possibilities. It can be the stiffness of the joints,
or the stiffness can stay as it is while the angles that the spring pulls to move. The example tries
both.

In the simulation the load cell is a table, {glue:text}`table_cm:.1f` cm below the base of the
finger. The fingertip touches it when the joints are at 30°. A spring pulls the joints 12° further,
so the finger presses on the table.

```{code-cell} python
from virtualmodelcontrol.adaptation import ForceTracking

hz = adapt.FINGER_CONTROL_RATE  # [Hz]
rig = adapt.add_dynamics(adapt.finger(), damping=0.001)
touch = np.radians([30.0, 30.0, 30.0])  # joint angles at first contact
q_touch = np.linalg.lstsq(adapt.COUPLING, touch, rcond=None)[0]
table_z = vmc.Kinematics(rig).position(q_touch, "tip")[2]  # [m]
k_table = 1e4  # [N/m]
gap = vmc.PlaneDistance(rig.point("tip"), normal=[0, 0, -1],
                        origin=[0, 0, table_z])
rig.add("table", vmc.ContactSpring(gap, k_table))
rig.add("cushion", vmc.ContactDamper(gap, 5.0))  # [N·s/m]

joints = adapt.joint_angles(rig)
target = vmc.Ref("theta_ref", 3, value=np.radians([42.0] * 3), unit="rad")
ctrl = vmc.Mechanism("ctrl")
K = 0.2 * np.eye(3)  # [N·m/rad]
ctrl.add("hold", vmc.LinearSpring(joints - target, K))
ctrl.add("damp", vmc.LinearDamper(joints, 0.003))  # [N·m·s/rad]
ctrl.add("gravity", vmc.GravityCompensation(rig))
compiled = vmc.compile(vmc.VirtualMechanismSystem(rig, ctrl))
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

glue("table_cm", float(100 * table_z), display=False)
```

The desired force is 0.5 N, and after 10 s it is 0.8 N. The loop reads the force of the table, as
the load cell would, and the adaptation starts after one second. The learning rates are 1e-4 for the
stiffness and 5e-5 for the angles. These are the values used in the lab for this finger, at 900 Hz:

```{code-cell} python
levels = (0.5, 0.8)  # [N]

def track(adapted, learning_rate, hold=10.0):
    controller = vmc.VMCController(compiled)
    law = ForceTracking(controller, "tip", adapted, normal=[0, 0, 1],
                        rate=learning_rate)
    plant = vmc.sim.ModelPlant(rig, q0=0.8 * q_touch, max_step=2e-4)
    kin, log = vmc.Kinematics(rig), []
    for _ in range(int(len(levels) * hold * hz)):
        plant.write(controller.step(plant.t, plant.read()))
        below = kin.position(plant.q, "tip")[2] - table_z  # [m]
        force = np.array([0.0, 0.0, k_table * max(0.0, below)])
        wanted = levels[int(plant.t // hold)]
        if plant.t > 1.0:
            law.step(controller, force, [0.0, 0.0, wanted])
        log.append((plant.t, force[2], wanted))
        plant.advance(1 / hz)
    return np.array(log), controller.live_params()

by_stiffness, stiffness = track("ctrl.hold.stiffness", 1e-4)
by_reference, reference = track("ctrl.hold.theta_ref", 5e-5)
```

```{code-cell} python
:tags: [remove-input]
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(by_stiffness[:, 0], by_stiffness[:, 1], label="stiffness law")
ax.plot(by_reference[:, 0], by_reference[:, 1], "--", label="reference law")
ax.step(by_stiffness[:, 0], by_stiffness[:, 2], color="0.5", linestyle=":",
        label="wanted")
ax.set_ylim(0.0, 1.5)  # leaves out the finger's landing on the table
ax.set_xlabel("time [s]")
ax.set_ylabel("fingertip force [N]")
ax.legend(loc="upper right");
```

```{code-cell} python
:tags: [remove-cell]
n = len(by_stiffness) // 2
for run in (by_stiffness, by_reference):
    for part, level in ((slice(n // 2, n), 0.5), (slice(3 * n // 2, None), 0.8)):
        assert abs(run[part, 1].mean() - level) < 0.03, (level, run[part, 1].mean())
before = by_stiffness[(by_stiffness[:, 0] > 0.8) & (by_stiffness[:, 0] < 1.0), 1]
glue("preload", float(before.mean()), display=False)
glue("k_start", float(K[0, 0]), display=False)
for i, value in enumerate(np.diag(stiffness["ctrl.hold.stiffness"])):
    glue(f"k_end{i}", float(value), display=False)
for i, value in enumerate(np.degrees(reference["ctrl.hold.theta_ref"])):
    glue(f"ref_end{i}", float(value), display=False)
```

At the beginning the finger hits the table (this peak is cut off in the plot), and then presses with
{glue:text}`preload:.2f` N until the adaptation starts. Both methods reach the two forces, but in
different ways:

- The first changes the stiffness of the three joints from {glue:text}`k_start:.1f` N·m/rad to
  {glue:text}`k_end0:.3f`, {glue:text}`k_end1:.3f` and {glue:text}`k_end2:.3f` N·m/rad, while the
  angles of the spring stay at 42°.
- The second changes these angles to {glue:text}`ref_end0:.1f`°, {glue:text}`ref_end1:.1f`° and
  {glue:text}`ref_end2:.1f`°, while the stiffness stays the same.

Another finger, another sensor or another control rate needs other learning rates.

## Animate

`plane="yz"` shows the finger from the side, and with `invert=True` $z$ points down, as in reality.
The motion is fast, so `speed=0.25` shows it four times slower.

```{code-cell} python
:tags: [remove-output]
viz.animate(finger, runs["limit springs"], "finger.mp4", plane="yz",
            invert=True, springs=[("tip", above)], trace="tip", speed=0.25,
            figsize=(5.0, 5.0))
```

```{video} finger.mp4
:caption: The fingertip spring (teal) pulls the tip towards a goal above the finger; the limit springs stop the joints at the ends of their ranges.
```
