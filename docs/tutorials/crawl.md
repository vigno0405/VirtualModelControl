---
file_format: mystnb
kernelspec:
  name: python3
keywords: gait, locomotion, oscillator
---

# Crawl with a flywheel

In this tutorial a small robot crawls on the ground, like a turtle. It has two cranks, one on each
side, and they have to turn together with the right rhythm. A virtual flywheel does this.

The tutorial first builds the controller and makes the robot crawl. Then it changes the stiffness of
the springs during each turn, steers, and lets the robot find its best gait by itself. At the end it
shows what an optimizer can do for this robot, and what it can't.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## One flywheel, two cranks

To crawl, the two cranks must turn with a fixed delay between them. The usual solution is to give
each crank a clock and a moving reference to follow. But a moving reference adds energy that nobody
keeps track of, and two clocks can drift apart.

Here the clock is a physical object. The flywheel is an imaginary wheel with some inertia, driven at
a constant speed, and a spring ties each crank to it. There is only one flywheel, so the two sides
can't lose their rhythm. And since a flywheel and some springs can't create energy, the controller
is passive. If a foot gets stuck, its spring stretches and slows the flywheel down, and the other
crank slows down with it.

Now the equations. The flywheel has an angle $\varphi$, and side $i$ follows it with a delay,
$\varphi_i = \varphi - \Delta_i$. If $q_i$ is the angle of the crank, its spring is stretched by
$e_i = q_i - \varphi_i$. The stiffness of the spring changes during the turn. The stiffness and the
torque on the crank are

$$
K_i = \bar K\,(1 \pm u_s)\,\big[1 + m\cos(\varphi_i - \varphi_K)\big],
\qquad u_i = -K_i e_i - C\dot e_i .
$$

$\bar K$ is the average stiffness and $C$ the damping. The stiffness has its maximum at the phase
$\varphi_K$, and $m$, between 0 and 0.9, says how much it varies. $u_s$ steers, by making one side
stiffer and the other softer.

The flywheel has the inertia $J_v$. It is driven towards the speed $\bar\omega$ with the gain $b_v$,
which is also its friction. With $K_i' = \mathrm{d}K_i/\mathrm{d}\varphi$, it moves according to

$$
J_v\ddot\varphi = \sum_i \Big(K_i e_i - \tfrac12 K_i' e_i^2 + C\dot e_i\Big)
- b_v\dot\varphi + b_v\bar\omega .
$$

Look at the term $-\tfrac12 K_i' e_i^2$. If a spring becomes stiffer while it is stretched, its
energy increases, and this energy has to come from somewhere. Here it comes from the flywheel, which
slows down a little. `PhaseSpring` is a spring that knows both its stretch and the phase, so this
term comes out by itself.

## The controller

The controller needs to know only the two cranks, not the body. So `turtle.robot()` contains just
their angles, left and right. In the controller the flywheel is a virtual state with its inertia,
and a `SpeedRegulator` drives it. Each side then has a `PhaseSpring` and a damper. The right side is
half a turn behind the left one, $\Delta = \pi$:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import turtle

robot = turtle.robot()  # the two cranks
bv = 0.3  # b_v: the flywheel's friction and its drive's gain [N·m·s/rad]

def flywheel(omega, depth=0.0, steer=0.0, peak=0.0, delta=np.pi):
    ctrl = vmc.Mechanism("ctrl")
    phi = ctrl.add_state("flywheel", unit="rad")
    ctrl.add("flywheel", vmc.Inertance(phi, 0.24))  # J_v [kg·m²]
    ctrl.add("drive", vmc.SpeedRegulator(phi, bv, omega, 0.5))
    behind = vmc.Ref("delta", 1, value=delta, unit="rad")
    for i, (phase, side) in enumerate([(phi, 1.0), (phi - behind, -1.0)]):
        e = robot.joint(i) - phase  # the stretch of the spring
        spring = vmc.PhaseSpring(vmc.Stack(e, phase), 1.0, depth=depth,
                                 peak=peak, steer=steer, side=side)
        ctrl.add(f"spring{i}", spring)  # K [N·m/rad]
        ctrl.add(f"damper{i}", vmc.LinearDamper(e, 0.06))  # C
    return ctrl
```

`omega` is the speed of the flywheel in rad/s, which is reached gradually in 0.5 s. `side` says
which spring becomes stiffer in a turn. For a positive `steer` it is the left one.

This calls the controller once, with the robot at rest:

```{code-cell} python
system = vmc.VirtualMechanismSystem(robot, flywheel(omega=6.0, depth=0.5))
controller = vmc.VMCController(vmc.compile(system))
meas = vmc.Signals(0.0, motor_position=[0.0, -np.pi],
                   motor_velocity=[0.0, 0.0])
controller.reset(0.0, meas, z0=turtle.initial_state(meas))
torque = controller.step(0.01, meas)["motor_torque"]
float(abs(torque).max())  # [N·m]
```

The torques are zero, because the cranks are exactly where the springs want them. The real robot
doesn't need anything else. Every step takes the two angles and returns two torques.

## The crawler

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

glue("radius", 100 * turtle.CRAWLER["crank_radius"], display=False)
```

To see the robot crawl, the simulation needs a body. `turtle.crawler()` is a simple one. It is a box
that lies on the ground, with two cranks on its sides, and each crank has a foot
{glue:text}`radius:.0f` cm from its axis. The feet and the four lower corners can touch the ground,
with friction. Only the cranks have motors.

:::{note}
This body is only an example. Its numbers, in `turtle.CRAWLER`, are not measured on a real robot.
:::

The simulator moves the whole body, but the controller still sees only the two cranks. The
configuration of the crawler contains the position of the body, its orientation as a quaternion, and
then the cranks. It starts 4 cm above the ground, facing $+x$, with the left foot down and the right
one up:

```{code-cell} python
def crawl(omega=6.0, depth=0.0, steer=0.0, peak=0.0, T=8.0, **body):
    ctrl = flywheel(omega, depth, steer, peak)
    system = vmc.VirtualMechanismSystem(robot, ctrl)
    controller = vmc.VMCController(vmc.compile(system))
    q0 = [0, 0, 0.04, 1, 0, 0, 0, 0.0, -np.pi]  # x y z, quaternion, cranks
    plant = vmc.sim.ModelPlant(turtle.crawler(**body), q0=q0, max_step=1e-3)
    clock = vmc.sim.SimClock(1 / turtle.CONTROL_RATE)
    return vmc.sim.run(plant, controller, clock, T=T,
                       z0=turtle.initial_state, record=["energy"])

log = crawl()
rows = log.arrays()
t, q = rows["t"].ravel(), rows["q"]
```

The code uses `max_step=1e-3`, because the contacts with the ground need small steps.

```{code-cell} python
:tags: [remove-cell]
q_end = q[-1]
assert q_end[0] > 0.5 and abs(q_end[1]) < 0.05 and 0.029 < q[:, 2].min()
apart = np.abs(np.angle(np.exp(1j * (q[:, 7] - q[:, 8]))))[t > 1.0]
assert apart.min() > 2.8  # half a turn, mod a turn
assert np.abs(q[:, 7] - rows["z"][:, 0])[t > 1.0].max() < 0.4  # follows
speed_x = np.diff(q[:, 0]) / np.diff(t)
assert speed_x.max() > 1.5 * speed_x.mean()
glue("distance", float(q_end[0]), display=False)
glue("surge", float(speed_x.max() / speed_x.mean()), display=False)
```

In eight seconds the robot moved {glue:text}`distance:.2f` m forward. The upper plot shows the
distance, and the lower one the angles of the cranks and of the flywheel. The cranks stay half a
turn apart from the beginning. The body doesn't move at a constant speed. At its fastest, it is
{glue:text}`surge:.1f` times as fast as on average.

```{code-cell} python
:tags: [remove-input]
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 6.0))
top.plot(t, 100 * q[:, 0])
top.set_ylabel("distance [cm]")
bottom.plot(t, rows["z"][:, 0], "--", color=viz.PALETTE[9], label="flywheel")
for k, name in enumerate(turtle.CRANKS):
    bottom.plot(t, q[:, 7 + k], color=viz.PALETTE[k], label=name)
bottom.set_xlabel("time [s]")
bottom.set_ylabel("angle [rad]")
bottom.legend();
```

## The flywheel under load

The flywheel should turn at 6 rad/s, but since it has to move the cranks, it turns more slowly. This
is useful, because it shows how hard the robot is working. Over complete turns, the average torque
on the cranks is $b_v(\bar\omega - \langle\dot\varphi\rangle)$. No sensor is needed for this:

```{code-cell} python
omega = 6.0  # the commanded speed [rad/s]
phi, torque = rows["z"][:, 0], rows["motor_torque"]
turns = np.floor(phi / (2 * np.pi)).astype(int)
first, last = (int(np.argmax(turns >= n)) for n in (2, turns.max()))
speed = (phi[last] - phi[first]) / (t[last] - t[first])  # [rad/s]
load = torque[first:last].sum(axis=1).mean()  # [N·m]
print(f"speed {speed:.2f} rad/s, b_v (omega - speed) = "
      f"{bv * (omega - speed):.3f} N·m, mean torque {load:.3f} N·m")
```

```{code-cell} python
:tags: [remove-cell]
assert abs(bv * (omega - speed) - load) < 0.03 * load
assert 0.8 * omega < speed < 0.95 * omega
glue("droop", float(100 * (omega - speed) / omega), display=False)
glue("agree", float(100 * abs(bv * (omega - speed) / load - 1)), display=False)
glue("speed", float(speed), display=False)
```

The flywheel turns at {glue:text}`speed:.2f` rad/s, {glue:text}`droop:.0f`% slower than requested.
The two torques agree within {glue:text}`agree:.0f`%.

## The shape of the stiffness

```{code-cell} python
:tags: [remove-cell]
glue("ratio", (1 + 0.9) / (1 - 0.9), display=False)
```

Should the spring be stiff when the foot pushes on the ground, or when it swings back? This can be
tested. `depth` is $m$. With 0 the stiffness is constant, and with 0.9 it is {glue:text}`ratio:.0f`
times higher at its maximum than half a turn later. `peak` is $\varphi_K$, the phase of the maximum.
The left foot touches the ground at phase 0, so with `peak=0` the spring is stiff when the foot
pushes. The test tries eight values:

```{code-cell} python
peaks = np.linspace(0, 2 * np.pi, 8, endpoint=False)
logs = {a: crawl(depth=0.9, peak=a) for a in peaks}
reach = np.array([100 * log.arrays()["q"][-1, 0] for log in logs.values()])
plain = 100 * q[-1, 0]  # [cm], the plain spring of the first run

fig, ax = plt.subplots()
ax.axhline(plain, color=viz.PALETTE[9], ls="--", label="plain spring")
ax.plot(peaks, reach, "o-", label="$m$ = 0.9")
ax.set_xlabel(r"peak phase $\varphi_K$ [rad]")
ax.set_ylabel("distance in 8 s [cm]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
margins = [vmc.sim.energy_balance(log)["margin"].min() for log in logs.values()]
assert min(margins) >= 0.0  # passive whatever the peak
best = int(np.argmax(reach))
assert abs(peaks[best] - np.pi) < 1e-9 and reach[best] > 1.2 * plain
assert reach[0] < plain
glue("plain_cm", float(plain), display=False)
glue("stiff_cm", float(reach[0]), display=False)
glue("soft_cm", float(reach[best]), display=False)
glue("gain", float(100 * (reach[best] / plain - 1)), display=False)
```

With a constant stiffness the robot moves {glue:text}`plain_cm:.0f` cm. With a spring that is stiff
when the foot pushes it moves {glue:text}`stiff_cm:.0f` cm. With the opposite, soft when the foot
pushes, it moves {glue:text}`soft_cm:.0f` cm, {glue:text}`gain:.0f`% more than with the constant
one.

This result is for the simulated body, and a real one may prefer something else. What doesn't change
is that the controller is passive in all these runs. The `margin` of `vmc.sim.energy_balance`,
explained in [Energy and passivity](energy.md), always stays above zero.

## Steering

To turn, one side has to push harder than the other. With `steer`, the stiffness of the left spring
is multiplied by $(1 + u_s)$ and that of the right one by $(1 - u_s)$. Here are the paths seen from
above, after twelve seconds, for three values:

```{code-cell} python
paths = {u: crawl(depth=0.5, steer=u, T=12.0) for u in (-0.8, 0.0, 0.8)}

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for u, log in paths.items():
    q_u = log.arrays()["q"]
    ax.plot(100 * q_u[:, 0], 100 * q_u[:, 1], label=f"$u_s$ = {u}")
ax.set_aspect("equal")
ax.set_xlabel("forward [cm]")
ax.set_ylabel("left [cm]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
def yaw(q):  # the heading of a body from its quaternion (w, x, y, z)
    w, x, y, z = q[3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

turn = {}
for u, log in paths.items():
    r = log.arrays()
    k = np.floor(r["z"][:, 0] / (2 * np.pi)).astype(int)
    steps = [int(np.argmax(k >= n)) for n in range(2, k.max() + 1)]
    heading = np.unwrap([yaw(x) for x in r["q"]])  # [rad]
    turn[u] = float(np.diff(heading[steps]).mean())
assert turn[0.8] > 0.1 and turn[-0.8] < -0.1 and abs(turn[0.0]) < 0.005
assert abs(turn[0.8] + turn[-0.8]) < 0.05 * turn[0.8]
glue("turn", turn[0.8], display=False)
```

With a positive value the robot turns to the left, and with a negative one to the right. At
$|u_s|$ = 0.8 it turns by {glue:text}`turn:.2f` rad for each turn of the flywheel. The rhythm doesn't
change, because both sides still follow the same flywheel.

On another body the stiffer side could push less instead of more, so check the direction on the real
robot. And keep $|u_s|$ below 1, because otherwise one of the springs disappears.

## Let the crawler find its gait

The best `peak` depends on the body, which may be unknown. So the robot can find it while it crawls.
`DitherSeeking` moves the parameter slowly back and forth around its current estimate, and watches
if the robot becomes faster or slower. Then it moves the estimate in the better direction.

- `window` is the period of this movement. It has to be slow compared with the steps of the robot.
  Here it is six seconds, while a step takes about one.
- `frequency` is $2\pi n/$`window`, where $n$ is an integer. To tune several parameters together,
  give each a different $n$.
- `amplitude` says how far to move the parameter, in radians, and `gain` how quickly to change the
  estimate.

Every change passes through a `Tank`, which collects the energy taken by the dampers of the
controller. If a change would cost more than the tank contains, only a part of it is applied. So
even while it learns, the robot stays passive, as explained in
[Passivity](../concepts/passivity.md). The two springs share one `Param`, so they change together:

```{code-cell} python
from virtualmodelcontrol.adaptation import DitherSeeking
from virtualmodelcontrol.control import Tank

peak = vmc.Param("peak", 0.0, unit="rad", scope="stage",
                 bounds=(-np.inf, np.inf))  # one Param, both springs
system = vmc.VirtualMechanismSystem(robot, flywheel(6.0, 0.9, peak=peak))
tank = Tank(vmc.VMCController(vmc.compile(system)), capacity=1.0)
window = 6.0  # [s]
law = DitherSeeking(tank, "ctrl.spring0.peak", amplitude=0.8,
                    frequency=2 * np.pi / window, gain=12.0, window=window)
plant = vmc.sim.ModelPlant(turtle.crawler(), max_step=1e-3,
                           q0=[0, 0, 0.04, 1, 0, 0, 0, 0.0, -np.pi])
tank.reset(0.0, plant.read(), z0=turtle.initial_state(plant.read()))
dt = 1 / turtle.CONTROL_RATE
seen = []
for step in range(int(120 / dt)):
    plant.write(tank.step(plant.t, plant.read()))
    law.step(tank, -plant.v[0], plant.t)  # the cost: minus the speed [m/s]
    if step % 45 == 0:
        seen.append((plant.t, plant.v[0], law.estimate[0], tank.level))
    plant.advance(dt)
seen = np.array(seen)
```

```{code-cell} python
:tags: [remove-input]
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 6.0))
smooth = np.convolve(seen[:, 1], np.ones(10) / 10, mode="valid")  # a second
top.plot(seen[9:, 0], 100 * smooth)
top.set_ylabel("speed [cm/s]")
bottom.plot(seen[:, 0], seen[:, 2])
bottom.set_xlabel("time [s]")
bottom.set_ylabel(r"estimate of $\varphi_K$ [rad]");
```

```{code-cell} python
:tags: [remove-cell]
early, late = seen[:, 0] < 15, seen[:, 0] > 105
v0, v1 = seen[early, 1].mean(), seen[late, 1].mean()
assert v1 > 1.3 * v0 and seen[:, 3].min() >= -1e-9
glue("seek_start", float(100 * v0), display=False)
glue("seek_end", float(100 * v1), display=False)
glue("seek_gain", float(100 * (v1 / v0 - 1)), display=False)
glue("seek_peak", float(np.mod(seen[-1, 2], 2 * np.pi)), display=False)
off = abs(np.angle(np.exp(1j * (seen[-1, 2] - np.pi))))  # from the pi
assert off < 0.5
glue("seek_off", float(off), display=False)
```

The robot starts at {glue:text}`seek_start:.1f` cm/s, with the spring that is stiff when the foot
pushes. After two minutes it crawls at {glue:text}`seek_end:.1f` cm/s, {glue:text}`seek_gain:.0f`%
faster. The estimate arrives at {glue:text}`seek_peak:.1f` rad, not counting full turns. This is
within {glue:text}`seek_off:.1f` rad of $\pi$, the value that was good also in the plot above.

On a real robot the speed is measured, and the robot is left alone for a while.

## Plan the crawler

Could an optimizer find the gait faster? It can certainly simulate the robot. With
`Problem(system, plant=body)`, the dynamics are those of the whole crawler, while the controller
still sees only the two cranks.

The plan lasts 0.8 s, with 120 steps at 150 Hz, starting with a flywheel that already turns. The
first check is that the plan and the simulator describe the same thing. The plan takes a simulated
run, and the code prints whether it satisfies its equations:

```{code-cell} python
from virtualmodelcontrol import optimization as opt

peak = vmc.Param("peak", 0.0, unit="rad", scope="stage",
                 bounds=(-np.pi, np.pi))
gait = flywheel(6.0, 0.9, peak=peak)
gait.params["drive.ramp_time"].value = 0.0  # the flywheel starts at speed
body = turtle.crawler()
dt, n = 1 / 150, 120  # a control step [s], and the steps of the plan
q0 = [0, 0, 0.04, 1, 0, 0, 0, 0.0, -np.pi]
start = [0.0, 6.0]  # the flywheel's angle [rad] and speed [rad/s]

def simulate(angle):
    peak.value = angle
    system = vmc.VirtualMechanismSystem(robot, gait)
    plant = vmc.sim.ModelPlant(body, q0=q0, max_step=dt)
    controller = vmc.VMCController(vmc.compile(system))
    return vmc.sim.run(plant, controller, vmc.sim.SimClock(dt),
                       T=(n + 1) * dt, z0=lambda meas: np.array(start)
                       ).arrays()

run = simulate(0.0)
system = vmc.VirtualMechanismSystem(robot, gait)
problem = opt.Problem(system, plant=body)
problem.add(opt.Shooting(q0, n * dt, n + 1, v0=np.zeros(8), z0=start,
                         running=False))
guess = {"q": run["q"][: n + 1], "v": run["v"][: n + 1],
         "z": np.vstack([start, run["z"][:n]])}  # z is logged after a step
plan = problem.solve(warm_start=guess)
print(plan.status, plan.iterations, plan.violation)
```

```{code-cell} python
:tags: [remove-cell]
assert plan.converged and plan.violation < 1e-9
assert np.abs(plan.q[:-1] - run["q"][:n]).max() < 1e-9
assert np.abs(plan.u[:-1] - run["law_torque"][:n]).max() < 1e-9
glue("plan_cm", float(100 * plan.q[-1, 0]), display=False)
```

It does, up to rounding, and the robot moves {glue:text}`plan_cm:.1f` cm. So the plan includes the
contacts, the friction and the flywheel exactly like the simulator.

The next question is whether the optimizer can find the best `peak`. Before that, the plot shows how
the distance depends on it:

```{code-cell} python
angles = np.linspace(-np.pi, np.pi, 25)
reach = np.array([simulate(a)["q"][n, 0] for a in angles])  # [m]
fig, ax = plt.subplots()
ax.plot(angles, 100 * reach, "o-")
ax.set_xlabel(r"peak [rad]")
ax.set_ylabel("distance after 0.8 s [cm]");
```

This curve goes up and down many times. Now the `peak` is free, and the robot has to go as close as
possible to a point 1 m ahead, which is farther than it can get. The search starts from 0:

```{code-cell} python
peak.value = 0.0
problem.add(opt.Cost(body.joint(0) - 1.0, 1.0, t_from=(n - 1) * dt,
                     name="forward"))
problem.free("ctrl.spring0.peak")
planned = problem.solve(warm_start=guess)
planned.params["ctrl.spring0.peak"]
```

```{code-cell} python
:tags: [remove-cell]
assert 100 * np.ptp(reach) > 2.0  # centimetres, over the peaks
assert planned.converged
found = float(planned.params["ctrl.spring0.peak"])
assert abs(found) < 0.05  # it stays near its start
glue("swing_cm", float(100 * np.ptp(reach)), display=False)
glue("best_cm", float(100 * reach.max()), display=False)
maxima = int(np.sum((reach[1:-1] > reach[:-2]) & (reach[1:-1] > reach[2:])))
assert maxima >= 2
glue("maxima", maxima, display=False)
glue("plan_peak", found, display=False)
glue("plan_far", float(100 * planned.q[-1, 0]), display=False)
assert reach.max() > planned.q[-1, 0] + 0.005
```

The optimizer stops at {glue:text}`plan_peak:.2f` rad, very close to where it started, with
{glue:text}`plan_far:.1f` cm. The best value in the plot gives {glue:text}`best_cm:.1f` cm.

The reason is in the curve above. It varies by {glue:text}`swing_cm:.0f` cm and has
{glue:text}`maxima` maxima, because the feet stick and slip in a different way for each value. An
optimizer that follows the slope stops at the first maximum it finds. `DitherSeeking` worked better
because it moves slowly, over many steps, and sees the average.

So use the optimizer for problems that are smooth. For a gait with contacts, it is better to try.

## Going further

- If a spring is stretched too much, its torque can become very large.
  `PhaseSpring(..., limit=e_max)` limits the torque to $\bar K(1 + |u_s|)\,e_{max}$, and the
  controller stays passive. Don't limit the torque afterwards, because the flywheel wouldn't feel
  the difference.
- The body can be changed. `friction`, `crank_radius`, `mass` and the other numbers of
  `turtle.CRAWLER` are arguments of `turtle.crawler`. For example, with `crawl(friction=0.4)` the
  feet have less grip.
