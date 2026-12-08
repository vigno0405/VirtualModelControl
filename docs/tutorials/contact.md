---
file_format: mystnb
kernelspec:
  name: python3
keywords: touch, press, table, wall, friction, object
---

# Contact

In the previous tutorials the robots moved in empty space. In this one a fingertip presses on a
table, first with a chosen force and then while it slides with friction. The same elements also make
a wall that isn't there, and that only the controller knows about. The last sections are about other
surfaces, and about objects held between two points.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Signed distances and contact springs

A contact is described by the distance $d$ between a point of the robot and a surface. The distance
has a sign. It is positive outside, zero on the surface, and negative when the point has entered the
surface.

Two components act on this distance. A `ContactSpring` pushes the point out, but only when $d < 0$.
Its energy is $\tfrac12 k \delta^2$, where $\delta = \max(0, -d)$ is how deep the point has gone. A
`ContactDamper` works only during the contact too, and keeps the point from bouncing.

The place where they are added makes a big difference. In the robot mechanism they describe a real
object, which the simulated robot can feel and the controller doesn't know. In the controller they
become a virtual wall.

## A finger above a table

The table is a plane 6 cm from the base of the finger. The $z$ axis of the finger points down, so
the direction that comes out of the table is $-z$.

```{code-cell} python
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import adapt

k = 1e4  # [N/m], a hard table
finger = adapt.add_dynamics(adapt.finger())
tip = finger.point("tip")
to_table = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, 0.06])
finger.add("table", vmc.ContactSpring(to_table, k))
finger.add("cushion", vmc.ContactDamper(to_table, 5.0));  # [N·s/m]
```

## Press the table with a goal

How can a spring press on a table? Its goal has to be *below* the surface. The spring pulls the
fingertip down, the table stops it, and the spring stays stretched. The force is about the stiffness
$K$ of the spring multiplied by the depth of the goal. To be precise it is $K k / (K + k)$ times the
depth, because the table also gives way a little.

```{code-cell} python
K = 100.0  # [N/m]
goal = vmc.Ref("goal", 3, value=[0.0, 0.05, 0.06])  # moved later

ctrl = vmc.Mechanism("ctrl")
ctrl.add("press", vmc.LinearSpring(tip - goal, K))
ctrl.add("damp", vmc.LinearDamper(tip, 1.0))
ctrl.add("limits", adapt.joint_limit_spring(finger))
ctrl.add("gravity", vmc.GravityCompensation(finger))
system = vmc.VirtualMechanismSystem(finger, ctrl)
controller = vmc.VMCController(vmc.compile(system))
```

`adapt.joint_limit_spring` keeps the joints of the finger within their range.

The control loop is written by hand, because the goal has to move while it runs. Every second
`controller.set` puts it 5 mm deeper. Each step also records the force of the table,
$k \max(0, -d)$:

```{code-cell} python
plant = vmc.sim.ModelPlant(finger, q0=[0.8, 0.8], max_step=1e-4)
kin = vmc.Kinematics(finger)
log = {"t": [], "q": [], "depth": [], "force": []}
for step in range(2000):  # 4 s at 500 Hz
    depth = 0.005 * (step // 500)  # 0, 5, 10, 15 mm
    if step % 500 == 0:
        controller.set({"ctrl.press.goal": [0.0, 0.05, 0.06 + depth]})
    plant.write(controller.step(plant.t, plant.read()))
    below = kin.position(plant.q, "tip")[2] - 0.06  # [m] under the surface
    row = (plant.t, plant.q, depth, k * max(0.0, below))
    for name, value in zip(log, row):
        log[name].append(value)
    plant.advance(1 / 500)
log = {name: np.array(values) for name, values in log.items()}

fig, ax = plt.subplots()
ax.plot(log["t"], log["force"], label="contact force")
expected = K * k / (K + k) * log["depth"]  # [N]
ax.plot(log["t"], expected, "--", label=r"$Kk/(K+k)$ depth")
ax.set_xlabel("time [s]")
ax.set_ylabel("force [N]")
ax.legend(loc="upper left");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

glue("press_end", float(log["force"][-1]), display=False)
glue("press_goal", float(K * k / (K + k) * log["depth"][-1]), display=False)
glue("press_peak", float(log["force"][:500].max()), display=False)
ends = log["force"][499::500]  # the force at the end of each second
assert np.all(np.diff(ends) > 0.5 * K * 0.005)  # each deeper goal presses harder
assert abs(log["force"][-1] - K * k / (K + k) * log["depth"][-1]) < 0.02
from virtualmodelcontrol.robots import helyx
glue("eta_arm", helyx.EFFICIENCY, display=False)
glue("eta_mcp", 100 * adapt.MOTOR_EFFICIENCY[0], display=False)
glue("eta_pip", 100 * adapt.MOTOR_EFFICIENCY[1], display=False)
```

When the finger touches the table for the first time there is a small impact, with a peak of
{glue:text}`press_peak:.2f` N. Then the force settles, and it grows by one step every time the goal
goes deeper. At the end it is {glue:text}`press_end:.3f` N, and the expected value is
{glue:text}`press_goal:.3f` N. For a gentler touch, use a softer spring or more damping.

:::{note}
The simulated finger receives the whole torque of its motors. On a real robot, a part of it is lost
in the transmission. The motors of the real finger deliver {glue:text}`eta_mcp:.0f` % and
{glue:text}`eta_pip:.0f` % of their torque (`adapt.MOTOR_EFFICIENCY`), and the tendons of the soft
arm a fraction $\eta$ = {glue:text}`eta_arm:.2f`. For a precise force, the spring has to be
stretched $1/\eta$ times as much. [Transmission efficiency](../concepts/efficiency.md) explains how
to take this into account, together with the stiffness and the weight of the arm.
:::

```{code-cell} python
:tags: [remove-output]
def draw(ax, row):
    ax.axhspan(0.06, 0.09, color="0.88", zorder=0)
    goal = [0.0, 0.05, 0.06 + row["depth"]]
    viz.draw_goal(ax, goal, plane="yz", markersize=10)
    at = kin.position(row["q"], "tip")
    viz.draw_force(ax, at, [0.0, 0.0, -row["force"]], plane="yz",
                   scale=0.015)

viz.animate(finger, log, "contact.mp4", plane="yz", invert=True,
            draw=draw, limits=((-0.01, 0.1), (-0.01, 0.085)))
```

```{video} contact.mp4
:caption: The goal (red cross) steps 5 mm deeper every second; the arrow is the table's force.
```

## Friction

The table pushes the fingertip up, but nothing holds it sideways yet, as if the table were made of
ice. `ContactFriction(distance, stiffness, friction)` adds the friction. It is a force that opposes
the sliding, with the size $\mu F_n$, where $F_n$ is the force of the contact spring.

The friction has to know the stiffness of that spring, so both share one `Param`. A `Param` created
by hand needs `scope="stage"` to be changeable at any [control step](parameters.md#scopes).

The finger presses 1.5 cm below the table, and after one second the goal starts to move sideways at
5 mm/s:

```{code-cell} python
mu = 0.5
rough = adapt.add_dynamics(adapt.finger())
rough_tip = rough.point("tip")
floor = vmc.PlaneDistance(rough_tip, normal=[0, 0, -1], origin=[0, 0, 0.06])
stiffness = vmc.Param("table", 1e4, unit="N/m", scope="stage")  # shared
rough.add("table", vmc.ContactSpring(floor, stiffness))
rough.add("cushion", vmc.ContactDamper(floor, 5.0))
rough.add("rub", vmc.ContactFriction(floor, stiffness, mu))

def moving_goal(t):  # 1.5 cm below the table, moving along it after 1 s
    return ca.vertcat(0.0, 0.05 - 0.005 * ca.fmax(t - 1.0, 0.0), 0.075)

drag = vmc.Mechanism("drag")
aim = vmc.Custom(moving_goal, [vmc.Time()], dim=3, unit="m")
drag.add("pull", vmc.LinearSpring(rough_tip - aim, 100.0))
drag.add("damp", vmc.LinearDamper(rough_tip, 1.0))
drag.add("limits", adapt.joint_limit_spring(rough))
drag.add("gravity", vmc.GravityCompensation(rough))
system = vmc.VirtualMechanismSystem(rough, drag)
controller = vmc.VMCController(vmc.compile(system))
plant = vmc.sim.ModelPlant(rough, q0=[0.8, 0.8], max_step=1e-4)
run_log = vmc.sim.run(plant, controller, vmc.sim.SimClock(1 / 500),
                      T=4.0, record=["elements", "robot"])
rows = run_log.arrays()
```

`record` asks for two more groups of signals. `"robot"` adds the forces that the simulated robot
feels, here those of the table and of the friction. `"elements"` adds the forces of the controller.

```{code-cell} python
t = np.ravel(rows["t"])
normal = rows["robot/table/force"][:, 0]  # [N], the table's push
rub = rows["robot/rub/force"][:, 1]  # [N], opposes the motion
along = rows["element/drag.pull/force"][:, 1]  # [N], the goal's spring

settled = t > 0.3  # leaves out the first bounces on the table
fig, ax = plt.subplots()
ax.plot(t[settled], -along[settled], lw=6, alpha=0.5,
        label="the goal's pull")
ax.plot(t[settled], rub[settled], label="friction")
ax.plot(t[settled], mu * normal[settled], "--", label=r"$\mu F_n$")
ax.set_xlabel("time [s]")
ax.set_ylabel("force along the table [N]")
ax.legend(loc="center right");
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

slide = t > 3.0
assert abs(rub[slide].mean() - mu * normal[slide].mean()) < 0.03 * mu * normal[slide].mean()
assert rub[(t > 0.5) & (t < 1.0)].mean() < 0.3 * mu * normal[slide].mean()  # small at rest
glue("friction_limit", float(mu * normal[slide].mean()), display=False)
glue("friction_slide", float(rub[slide].mean()), display=False)
```

As the goal moves away, its spring pulls more and more. At first the friction grows with the pull
and holds the fingertip. When the pull reaches the limit $\mu F_n$, which is
{glue:text}`friction_limit:.2f` N, the fingertip starts to slide and follows the goal.

While it slides the friction is {glue:text}`friction_slide:.2f` N, a little less than the limit.
This is because the friction is smoothed. Below a speed of 1 mm/s, which can be changed with
`speed`, it decreases linearly to zero. The sliding speed of 5 mm/s is not much higher than that.
For the same reason, a fingertip that should stick creeps very slowly.

## A virtual wall

Now the same two components go in the controller. The simulated finger has no table this time, so
nothing real stops it. But the controller doesn't let it go below the floor, even if the goal is 1.5
cm deeper:

```{code-cell} python
free = adapt.add_dynamics(adapt.finger())
tip = free.point("tip")
floor = vmc.PlaneDistance(tip, normal=[0, 0, -1], origin=[0, 0, 0.06])
k_floor = 2000.0  # [N/m], a gain like any other
depth = 0.015  # [m], the goal below the floor

ctrl = vmc.Mechanism("ctrl")
ctrl.add("press", vmc.LinearSpring(tip - [0.0, 0.05, 0.06 + depth], K))
ctrl.add("damp", vmc.LinearDamper(tip, 1.0))
ctrl.add("floor", vmc.ContactSpring(floor, k_floor))
ctrl.add("cushion", vmc.ContactDamper(floor, 5.0))
ctrl.add("gravity", vmc.GravityCompensation(free))
system = vmc.VirtualMechanismSystem(free, ctrl)
controller = vmc.VMCController(vmc.compile(system))

plant = vmc.sim.ModelPlant(free, q0=[0.8, 0.8], max_step=1e-4)
vmc.sim.run(plant, controller, vmc.sim.SimClock(dt=1 / 500), T=1.5)
past = 1000 * (vmc.Kinematics(free).position(plant.q, "tip")[2] - 0.06)
balance = 1000 * K * depth / (K + k_floor)  # [mm]
print(f"tip {past:.3f} mm past the floor;",
      f"K depth / (K + k_floor) = {balance:.3f} mm")
```

The fingertip stops where the spring of the goal and the floor balance each other, slightly past the
floor. A stiffer floor makes this distance smaller. Its stiffness can change while the robot runs,
with `controller.set`.

## Other surfaces

The surface doesn't have to be a plane. For balls there is `SphereDistance`, and there are also
`CylinderDistance`, `CapsuleDistance`, `TorusDistance` and `BoxDistance`. The sides of a box are
along the axes, and `width=` rounds its edges. `SuperquadricDistance` describes the shapes between
an ellipsoid and a rounded box. It is exact on the surface, and approximate away from it. For any
other shape, write the distance with a `Custom` coordinate.

A contact acts on one point. If a body can touch with its whole length, like a soft arm, put
contacts on several points of it. Here is a pole with a radius of 2 cm near the tip of the soft arm:

```{code-cell} python
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-145-145"))
pole = vmc.CylinderDistance(arm.point(s=1.0), center=[0.1, 0.0, 0.3],
                            axis=[0.0, 0.0, 1.0], radius=0.02,
                            half_height=0.5)
arm.add("pole", vmc.ContactSpring(pole, 2e4))
list(arm.components)  # the pole is now one of the arm's components
```

## Between two points

Two points of a robot can also touch each other, or hold something between them. If the object has a
certain `width`, the contact starts when the distance between the points is smaller than the width.
The object is then `ContactSpring(vmc.Norm(a - b) - width, k)`, where $k$ is its stiffness. The [two
arms](../examples/two-arms.md) hold their object in this way.

A simple example has two masses of 0.5 kg. A virtual spring pulls them together, and they stop on an
object that is 10 cm wide:

```{code-cell} python
pair = vmc.Mechanism("pair", model=vmc.models.JointSpace(2, unit="m"))
a, b = pair.joint(0), pair.joint(1)
for i, coord in enumerate((a, b)):
    pair.add(f"m{i}", vmc.Inertance(coord, 0.5))  # [kg]
distance = (b - a) - 0.10  # [m] to the object's surface; negative inside it
pair.add("object", vmc.ContactSpring(distance, 2e3))  # [N/m]
pair.add("cushion", vmc.ContactDamper(distance, 8.0))

squeeze = vmc.Mechanism("squeeze")
squeeze.add("pull", vmc.LinearSpring(b - a, 50.0))  # [N/m]
system = vmc.VirtualMechanismSystem(pair, squeeze)
controller = vmc.VMCController(vmc.compile(system))
plant = vmc.sim.ModelPlant(pair, q0=[0.0, 0.3], max_step=1e-4)
run_log = vmc.sim.run(plant, controller, vmc.sim.SimClock(1 / 500),
                      T=1.5, record="robot")
rows = run_log.arrays()
gap = rows["q"][:, 1] - rows["q"][:, 0]  # [m]
on_object = rows["robot/object/force"][:, 0]  # [N]
```

```{code-cell} python
:tags: [remove-input]
fig, (top, bottom) = plt.subplots(2, 1, sharex=True)
top.plot(np.ravel(rows["t"]), 100 * gap)
top.axhline(10, color=viz.PALETTE[1], ls="--")
top.set_ylabel("distance [cm]")
bottom.plot(np.ravel(rows["t"]), on_object)
bottom.set_xlabel("time [s]")
bottom.set_ylabel("object's force [N]");
```

```{code-cell} python
:tags: [remove-cell]
assert abs(on_object[-1] - 50.0 * gap[-1]) < 0.05 and gap[-1] < 0.1
glue("squeeze_force", float(on_object[-1]), display=False)
glue("squeeze_sink", float(1e3 * (0.10 - gap[-1])), display=False)
glue("squeeze_gap", float(100 * gap[-1]), display=False)
```

The masses stop {glue:text}`squeeze_sink:.1f` mm inside the object. There, the force of the object
is {glue:text}`squeeze_force:.2f` N, the same as the pull of the virtual spring (50 N/m times the
distance of {glue:text}`squeeze_gap:.2f` cm).

In this example the object has no mass. An object with a mass is added to the robot as a body with
its own joints, as in [Joints and bodies](joints.md). The contacts are the same.

### Friction between two points

Two points that touch can also rub against each other. One of them can be seen as a small sphere,
and the other as a point that slides on it. `vmc.SphereDistance(b - a, [0, 0, 0], width)` is the
same distance as `Norm(b - a) - width`, but written in a form that `ContactFriction` accepts. The
two points receive equal and opposite forces.

In the test, a mass of 1 kg hits one of 2 kg at 1 m/s, not exactly in the center. It runs without
friction, and then with a coefficient of 0.4:

```{code-cell} python
def collide(mu):
    robot = vmc.Mechanism("pair", model=vmc.models.JointSpace(6, unit="m"))
    a, b = robot.joint(slice(0, 3)), robot.joint(slice(3, 6))
    robot.add("ma", vmc.PointMass(a, 1.0))  # [kg]
    robot.add("mb", vmc.PointMass(b, 2.0))
    k = vmc.Param("k", 1e4, unit="N/m", scope="stage")
    robot.add("touch", vmc.ContactSpring(vmc.Norm(b - a) - 0.10, k))
    sphere = vmc.SphereDistance(b - a, [0.0, 0.0, 0.0], 0.10)
    robot.add("rub", vmc.ContactFriction(sphere, k, mu, speed=1e-4))
    system = vmc.VirtualMechanismSystem(robot, vmc.Mechanism("idle"))
    idle = vmc.VMCController(vmc.compile(system))
    plant = vmc.sim.ModelPlant(robot, q0=[0, 0, 0, 0.3, 0.04, 0],
                               v0=[1, 0, 0, 0, 0, 0], max_step=1e-4)
    return vmc.sim.run(plant, idle, vmc.sim.SimClock(1e-3), T=0.3).arrays()

def energy(rows):  # [J], kinetic
    first, second = rows["v"][:, :3], rows["v"][:, 3:]  # 1 kg and 2 kg
    return 0.5 * np.sum(first**2, axis=1) + np.sum(second**2, axis=1)

slick, grippy = collide(0.0), collide(0.4)
```

```{code-cell} python
:tags: [remove-input]
t = np.ravel(slick["t"])
fig, ax = plt.subplots()
ax.plot(t, energy(slick), label=r"$\mu = 0$")
ax.plot(t, energy(grippy), label=r"$\mu = 0.4$")
ax.set_xlabel("time [s]")
ax.set_ylabel("kinetic energy [J]")
ax.legend(loc="lower left");
```

```{code-cell} python
:tags: [remove-cell]
def momentum(rows):
    return rows["v"][:, :3] + 2 * rows["v"][:, 3:]

assert np.ptp(momentum(grippy), axis=0).max() < 1e-6
assert energy(grippy)[-1] < 0.9 * energy(grippy)[0] and energy(slick)[-1] > 0.97 * energy(slick)[0]
glue("kept_slick", float(100 * energy(slick)[-1] / energy(slick)[0]), display=False)
glue("kept_grippy", float(100 * energy(grippy)[-1] / energy(grippy)[0]), display=False)
```

During the collision a part of the energy is in the contact spring, so the kinetic energy goes down
for a moment. Without friction the masses get back {glue:text}`kept_slick:.0f` % of it, and the rest
is lost in the integration. With friction they keep {glue:text}`kept_grippy:.0f` %. The momentum is
the same in both cases, as it should be.

### A soft object

To simulate a soft object, describe it with its own masses and springs. Here the object is 10 cm
wide. Each of its two faces is a mass, and a spring connects them. Each fingertip touches its face
with a contact spring, and the controller pulls the fingertips together with 50 N/m:

```{code-cell} python
hold = vmc.Mechanism("hold", model=vmc.models.JointSpace(4, unit="m"))
tip_a, left, right, tip_b = (hold.joint(i) for i in range(4))
for i, coord in enumerate((tip_a, left, right, tip_b)):
    hold.add(f"m{i}", vmc.Inertance(coord, 0.5))  # [kg]
    hold.add(f"d{i}", vmc.LinearDamper(coord, 5.0))  # [N s/m]
hold.add("body", vmc.LinearSpring((right - left) - 0.10, 500.0))  # [N/m]
hold.add("face_a", vmc.ContactSpring(left - tip_a, 2e3))
hold.add("face_b", vmc.ContactSpring(tip_b - right, 2e3))

pull = vmc.Mechanism("pull")
pull.add("spring", vmc.LinearSpring(tip_b - tip_a, 50.0))  # [N/m]
controller = vmc.VMCController(
    vmc.compile(vmc.VirtualMechanismSystem(hold, pull)))
plant = vmc.sim.ModelPlant(hold, q0=[0.0, 0.05, 0.15, 0.2], max_step=1e-3)
run_log = vmc.sim.run(plant, controller, vmc.sim.SimClock(1 / 500),
                      T=4.0, record="robot")
rows = run_log.arrays()
```

```{code-cell} python
:tags: [remove-cell]
series = 1 / (1 / 500.0 + 2 / 2e3)  # [N/m]
between = series * 0.10 / (series + 50.0)
q = rows["q"][-1]
assert abs((q[3] - q[0]) - between) < 1e-3 * between
assert abs(rows["robot/body/force"][-1][0] - 50.0 * between) < 1e-3 * 50.0 * between
glue("soft_series", float(series), display=False)
glue("soft_gap", float(100 * between), display=False)
glue("soft_force", float(50.0 * between), display=False)
glue("soft_squeeze", float(1e3 * (0.10 - (q[2] - q[1]))), display=False)
```

When everything is at rest, the same force passes through the first contact, the object and the
second contact. They are three springs in series, and together they have a stiffness of
{glue:text}`soft_series:.0f` N/m. The fingertips stop at a distance of {glue:text}`soft_gap:.2f` cm,
with a force of {glue:text}`soft_force:.2f` N, and the object is squeezed by
{glue:text}`soft_squeeze:.1f` mm.

## Choosing the numbers

- **Stiffness.** With a force $F$, the point enters the surface by $F / k$. For hard surfaces use
  between 10³ and 10⁵ N/m, and less for soft objects.
- **Damping.** Without a contact damper the fingertip bounces. The damping ratio is
  $D / (2\sqrt{k m})$.
- **Time step.** The simulation stays stable with any stiffness, but to see an impact correctly the
  steps have to be short. `max_step` should be much smaller than the period of the contact,
  $2\pi\sqrt{m/k}$. For a few grams and 10⁴ N/m this is a few milliseconds, so the examples use
  `max_step=1e-4`.
- **Friction.** A contact spring pushes only perpendicularly to the surface, so without friction a
  fingertip can slide away. Give `ContactFriction` the same stiffness `Param` as the spring.
- **Smoothing.** When a [motion with a contact is planned](optimize-contact.md), the sudden start of
  the force is a problem. With `smoothing=w`, the spring and the damper start gradually over a
  distance $w$ [m].

In this tutorial the depth of the goal decided the force. To ask for a force and let the controller
find the depth, continue with [Track a contact force](force.md).
