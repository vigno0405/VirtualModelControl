---
file_format: mystnb
kernelspec:
  name: python3
keywords: sensors, Kalman, state, camera, IMU
---

# Estimate the state of a soft arm

The controller of a soft arm needs to know its shape, and how fast it is changing. The simplest way
is to compute them from the angles of the motors. But tendons become slack and stretch, so what the
motors say is not exactly what the arm does. More sensors give a better result, if they are combined
in the right way.

This tutorial simulates a soft arm with three kinds of sensors. A Kalman filter combines them, and
also uses the dynamics of the arm to predict how it will move. Then the tutorial shows what happens
when a sensor is wrong, or stops working.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

These are the three sensors:

| Sensor | What it sees | How to use it |
| --- | --- | --- |
| Encoders | The whole configuration and its velocity, but through the tendons | `kf.encoder(theta, theta_dot, ...)` |
| Motion capture | The position of some markers on the arm, but not their speed | `Inversion` computes $q$, and `VelocityFilter` computes $v$ |
| IMUs | How much each segment bends ($D_x$ and $D_y$), but not its length ($D_l$) | `ImuFilter` computes both the bend and its rate |

The coordinates $(D_x, D_y, D_l)$ of a segment are explained in [Soft-arm
kinematics](../concepts/pcc.md).

## The arm and its run

The robot is the arm that points up. A spring pulls its tip to a goal that waits for 0.3 s and then
moves on a circle with a radius of 10 cm. The simulation gives the true $q$ and $v$, which are kept
to check the estimates later:

```{code-cell} python
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("290-145-145"))
tip = arm.point(s=1.0)

def goal(t):  # still for 0.3 s, then a circle of 10 cm
    u = ca.fmin(ca.fmax((t - 0.3) / 1.0, 0.0), 1.0)
    r = 0.10 * (3 * u**2 - 2 * u**3)
    return ca.vertcat(r * ca.cos(4 * (t - 0.3)),
                      r * ca.sin(4 * (t - 0.3)), 0.55)

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(
    tip - vmc.Custom(goal, [vmc.Time()], dim=3), 400.0))
ctrl.add("damp", vmc.LinearDamper(tip, 5.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))

dt = 1 / helyx.CONTROL_RATE
log = vmc.sim.run(vmc.sim.ModelPlant(arm), controller,
                  vmc.sim.SimClock(dt), T=4.0)
rows = log.arrays()
t, q, v = np.ravel(rows["t"]), rows["q"], rows["v"]
u = rows["motor_torque"]  # what the motors were told at each step
```

## What the sensors read

The next step is what the sensors would have measured during this motion. `Encoders`, `Markers` and
`Imus` take the true state and return a reading with noise. There is also a `LoadCell`, which isn't
needed here. The sensors are made realistic:

- The encoders have an error of a few tenths of a radian, because of the slack in the tendons.
- There are three markers, one at the end of each segment.
- There is an IMU on the base and one at the end of each segment. They measure the angular velocity
  and the direction of gravity, and their gyroscopes have a bias.

```{code-cell} python
from virtualmodelcontrol.estimation import Encoders, Imus, Markers

n = len(t)
encoders = Encoders(arm, noise=0.01, rate_noise=0.05, slack=0.4, seed=1)
theta, theta_dot = (np.array(x) for x in
                    zip(*[encoders.read(qk, vk) for qk, vk in zip(q, v)]))

kin = vmc.Kinematics(arm)
at = [0.5, 0.75, 1.0]  # markers at the ends of the three sections
mocap = Markers(arm, at, noise=3e-4, seed=2)  # [m]
markers = np.array([mocap.read(qk) for qk in q])

sites = ["base", "seg1", "seg2", "tip"]  # an IMU on each
imus = Imus(arm, sites, bias=0.02, gyro_noise=0.005, acc_noise=0.05, seed=3)
gyro, acc = (np.array(x) for x in
             zip(*[imus.read(qk, vk) for qk, vk in zip(q, v)]))
```

## The filter

A `KalmanFilter` keeps an estimate of $q$ and $v$, and of how uncertain it is. Every control step
has two parts. `predict` takes the torques that were sent, and computes where the arm should be now.
`update` takes the measurements that have arrived, and corrects the estimate.

A measurement is written as `Measurement(q, v, Rq, Rv, name=...)`, where `Rq` and `Rv` are the
variances of its values. The smaller the variance, the more the filter trusts it. Each sensor is
treated as follows:

- **Encoders.** `kf.encoder(theta, theta_dot, 1.5e-3**2, 1e-2**2)` does the conversion through the
  tendons. The last two numbers mean that $q$ is trusted to 1.5 mm and $v$ to 1 cm/s.
- **Markers.** `Inversion` finds the configuration that puts the points of the arm on the markers.
  `VelocityFilter` computes the velocity from one frame to the next, and smooths it.
- **IMUs.** `ImuFilter` gives the bending of each segment and its rate. `observed` says that these
  are only some of the coordinates.

The markers and the IMUs arrive once every three control steps, as they would in reality. The filter
starts at rest, with `kf.reset(q0)`, from the configuration given by the first reading of the
encoders.

```{code-cell} python
from virtualmodelcontrol.estimation import (
    ImuFilter, Inversion, KalmanFilter, Measurement, VelocityFilter)

Q = np.diag([1e-12] * 9 + [1e-5] * 9)  # the model's error, on q then v
every = 3  # steps between two frames of the markers, or of the IMUs

def estimate(sensors, markers=markers, gate=40.0, lost=()):
    """Run the filter over the recorded readings; the frames in ``lost``
    never arrive. ``gate`` is explained in "Outliers and dropouts"."""
    kf = KalmanFilter(system, dt, Q=Q, P0=1e-4, gate=gate)
    inversion = Inversion(arm, at)
    velocity = VelocityFilter(every * dt)
    imu = ImuFilter(arm)
    imu.calibrate(gyro[:90], acc[:90])  # the arm is still at first
    kf.reset(kf.encoder(theta[0], None, 1.5e-3**2).y)  # encoders start
    out, missing = [np.concatenate([kf.q, kf.v])], 0
    for k in range(1, n):
        kf.predict(u[k - 1])
        seen = [kf.encoder(theta[k], theta_dot[k], 1.5e-3**2, 1e-2**2)]
        asked = ["encoder"]
        if "mocap" in sensors and k % every == 0:
            asked.append("mocap")
            if k not in lost:
                qm = inversion(markers[k])
                seen.append(Measurement(qm, velocity.update(qm), 0.5e-3**2,
                                        5e-2**2, name="mocap"))
        if "imu" in sensors and k % every == 1:
            asked.append("imu")
            qi, vi = imu.update(gyro[k], acc[k], every * dt)
            seen.append(Measurement(qi, vi, 2e-3**2, 5e-2**2,
                                    observed=imu.observed, name="imu"))
        kf.update(seen, expected=asked)
        missing += len(kf.missing)
        if "mocap" in kf.rejected or "mocap" in kf.missing:
            velocity.reset()  # the next frame has nothing to differ from
            inversion.reset(kf.q)  # and its fit starts from the estimate
        out.append(np.concatenate([kf.q, kf.v]))
    return np.array(out), kf.rejected_total, missing
```

There are two more numbers to choose. `P0` is how uncertain the starting state is. `Q` is the
uncertainty of the model. Here the model is perfect, so `Q` can be small. On a real arm it has to
account for everything that the model doesn't know. The variances of the measurements are the noise
of the sensors, and those of the encoders include the slack.

:::{note}
Some sensors see a combination of the coordinates, for example the length of a tendon. In that case,
give the measurement a `matrix`, and the filter will compare it with `matrix @ q` and `matrix @ v`.
For [robots with fewer motors than joints](underactuated.md), `kf.encoder` does this by itself.
:::

:::{note}
`predict` approximates the dynamics with a linear model around the estimate. This is fine if the
state is known within a few millimeters. If it is much more uncertain, use
`KalmanFilter(system, dt, unscented=True)`. This filter takes $4n + 1$ points around the estimate,
for $n$ coordinates, and simulates where each of them goes. Here it took
{glue:text}`unscented_cost:.0f` times as long.
:::

```{code-cell} python
:tags: [remove-cell]
import time
from myst_nb import glue

plain = KalmanFilter(system, dt, Q=Q, P0=1e-4)
sigma = KalmanFilter(system, dt, Q=Q, P0=1e-4, unscented=True)
cost = []
for kf in (plain, sigma):
    kf.predict(u[0])  # the first call loads SciPy and warms up
    batches = []
    for _ in range(5):  # the fastest of five: a busy machine does not count
        kf.reset(kf.encoder(theta[0], None, 1.5e-3**2).y)
        start = time.perf_counter()
        for k in range(20):
            kf.predict(u[k])
        batches.append(time.perf_counter() - start)
    cost.append(min(batches))
assert np.abs(plain.q - sigma.q).max() < 1e-4  # close, after the same steps
assert cost[1] > 3 * cost[0]  # far more work; a loose bound, it is a timing
glue("unscented_cost", float(cost[1] / cost[0]), display=False)
```

## One estimate, three sensors

Which sensors are really worth having? The filter runs with different combinations, and the table
compares the estimate with the true state after the first second:

```{code-cell} python
truth = np.hstack([q, v])
combos = {"encoders": ("encoder",),
          "encoders + IMUs": ("encoder", "imu"),
          "encoders + markers": ("encoder", "mocap"),
          "all three": ("encoder", "mocap", "imu")}
runs = {name: estimate(sensors) for name, sensors in combos.items()}

def rms(error):  # [mm] and [mm/s]
    return 1e3 * np.sqrt(np.mean(error[t > 1.0] ** 2))

print(f"{'sensors':20s}{'q [mm]':>10s}{'v [mm/s]':>10s}")
for name, (est, _, _) in runs.items():
    e = est - truth
    print(f"{name:20s}{rms(e[:, :9]):10.2f}{rms(e[:, 9:]):10.2f}")
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

err = {name: rms((est - truth)[:, :9]) for name, (est, _, _) in runs.items()}
assert err["encoders + markers"] < 0.5 * err["encoders"]
assert err["encoders + IMUs"] < err["encoders"]
assert err["all three"] <= err["encoders + markers"]
assert err["encoders + IMUs"] > err["encoders + markers"]  # the IMUs help less
err_v = {name: rms((est - truth)[:, 9:]) for name, (est, _, _) in runs.items()}
assert err_v["encoders"] > 2 * err_v["encoders + markers"]
glue("enc_error", float(err["encoders"]), display=False)
glue("mocap_error", float(err["encoders + markers"]), display=False)
glue("ratio", float(err["encoders"] / err["encoders + markers"]), display=False)
glue("vratio", float(err_v["encoders"] / err_v["encoders + markers"]), display=False)
glue("rejected_clean", runs["all three"][1], display=False)
readings = (n - 1) + sum(k % every in (0, 1) for k in range(1, n))
glue("frames", readings, display=False)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
for name, (est, _, _) in runs.items():
    e = (est - truth)[:, :9]
    ax.plot(t, 1e3 * np.sqrt(np.mean(e**2, axis=1)), label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("error of $q$ [mm]")
ax.legend();
```

With the encoders alone the error is {glue:text}`enc_error:.2f` mm, because they can't see the
slack. The markers make the largest difference. With them the error becomes
{glue:text}`mocap_error:.2f` mm, {glue:text}`ratio:.1f` times smaller, and the velocity is
{glue:text}`vratio:.1f` times better too.

The IMUs help less, since they see how the segments bend but not how long they are. They are still
useful on an arm without markers, where they reduce the error of the encoders.

## Outliers and dropouts

Real sensors sometimes give wrong values. A motion capture system can exchange two markers, for
example, and for a moment the arm seems to be somewhere else.

The filter protects itself with a *gate*. Before using a measurement, it compares it with what it
expected, and if the difference is too large the measurement is rejected. The difference is measured
in standard deviations, and the limit is $d^2 = 40$. For a reading with 18 values this means that
about two good readings in a thousand are lost. In the run above, where nothing was wrong, it
rejected {glue:text}`rejected_clean` of {glue:text}`frames` readings.

This can be tested. All the markers are moved by 10 cm along each axis, for two frames, and the
filter runs with and without the gate:

```{code-cell} python
bad = markers.copy()
bad[700:706] += 0.1  # [m], two frames of the markers
both = ("encoder", "mocap")
gated = estimate(both, markers=bad)
ungated = estimate(both, markers=bad, gate=None)
window = (t > 2.1) & (t < 2.7)
fits = {"gate": gated, "no gate": ungated}
worst = {name: round(float(1e3 * abs((est - truth)[window, :9]).max()), 2)
         for name, (est, _, _) in fits.items()}
worst, gated[1], ungated[1]  # the worst error [mm], and the frames rejected
```

```{code-cell} python
:tags: [remove-cell]
assert worst["gate"] < 0.6 * worst["no gate"] and ungated[1] == 0
glue("worst_gate", float(worst["gate"]), display=False)
glue("worst_free", float(worst["no gate"]), display=False)
glue("rejected_bad", gated[1], display=False)
glue("rejected_same", runs["encoders + markers"][1], display=False)
```

```{code-cell} python
:tags: [remove-input]
fig, ax = plt.subplots()
for name, (est, _, _) in (("with the gate", gated), ("without it", ungated)):
    e = (est - truth)[:, :9]
    ax.plot(t[window], 1e3 * np.sqrt(np.mean(e[window] ** 2, axis=1)),
            label=name)
ax.axvspan(t[700], t[705], color="0.9", zorder=0)
ax.set_xlabel("time [s]")
ax.set_ylabel("error of $q$ [mm]")
ax.legend();
```

Without the gate the error reaches {glue:text}`worst_free:.2f` mm, and with it only
{glue:text}`worst_gate:.2f` mm. The gate rejected {glue:text}`rejected_bad` frames. Two of them were
the wrong ones, and the other {glue:text}`rejected_same` were rejected also in the run without
errors.

One thing needs attention after a rejected frame. The velocity is computed from the previous frame,
which is no longer valid. This is why the function `estimate` resets the velocity filter, and lets
the next inversion start from the current estimate.

It can also happen that a frame doesn't arrive at all, because a marker is hidden.
`update(..., expected=[...])` tells the filter which sensors should have answered. Those that didn't
are listed in `kf.missing`, and those that were rejected in `kf.rejected`. Here the markers
disappear for a third of a second:

```{code-cell} python
dropout = estimate(both, lost=set(range(600, 700)))
shown = (t > 1.0)
dropped = 1e3 * np.sqrt(np.mean((dropout[0] - truth)[shown, :9] ** 2))
print(f"{dropout[2]} frames missing, error {dropped:.2f} mm")
```

```{code-cell} python
:tags: [remove-cell]
assert dropout[2] > 30 and dropped < err["encoders"]
glue("dropped", float(dropped), display=False)
```

The error is {glue:text}`dropped:.2f` mm. With all the frames it was {glue:text}`mocap_error:.2f`
mm, and with the encoders alone {glue:text}`enc_error:.2f` mm. During the gap the filter continues
with the encoders and the model, and when the markers come back it uses them again.

## A window of readings

A Kalman filter uses each reading once and then forgets it. `MovingHorizon` keeps the readings of
the last few steps instead. At every step it looks for the motion that agrees best with all of them,
with the dynamics of the arm, and with the estimate from before the window. It is used in almost the
same way:

```{code-cell} python
from virtualmodelcontrol.optimization import MovingHorizon

first = 330  # the first second only: the window costs more than a filter
mhe = MovingHorizon(system, dt, window=3, Q=Q, P=1e-4)
inversion = Inversion(arm, at)
mhe.reset(mhe.encoder(theta[0], None, 1.5e-3**2).y)
states = []
for k in range(1, first):
    seen = [mhe.encoder(theta[k], theta_dot[k], 1.5e-3**2, 1e-2**2)]
    if k % every == 0:
        qm = inversion(markers[k])
        seen.append(Measurement(qm, None, 0.5e-3**2, name="mocap"))
    states.append(mhe.step(u[k - 1], seen))
states = np.array(states)
```

```{code-cell} python
:tags: [remove-cell]
late = t[1:first] > 0.5
e_window = 1e3 * np.sqrt(np.mean((states[:, :9] - q[1:first])[late] ** 2))
filtered = runs["encoders + markers"][0][1:first, :9] - q[1:first]
e_filter = 1e3 * np.sqrt(np.mean(filtered[late] ** 2))
assert e_window < 0.5 * err["encoders"] and e_window < 1.5 * e_filter
glue("window_error", float(e_window), display=False)
glue("filter_error", float(e_filter), display=False)
```

In the second half of this run the error of the window is {glue:text}`window_error:.2f` mm, and that
of the filter {glue:text}`filter_error:.2f` mm. So here there is no real advantage. The arm stays
close to one pose, where its dynamics are almost linear, and for a linear robot the two methods are
the same.

The window is better when the arm moves a lot, or when the errors of the sensors are not Gaussian.
But it is slower, and it becomes slower still with a longer window. Use it to analyze recorded data,
for slow robots, or to check a filter. `iterations` limits its iterations. After each step, `cost`
says how well the window fits the readings, and `P` how uncertain the estimate is.

## On a real arm

In this tutorial the noise of each sensor was known, because it was simulated. On a real arm it has
to be measured. The recommended procedure is this:

1. Hold the arm still, record the sensors, and compute the variance of each one.
2. Choose `Q` by trying. The estimate should be smooth, but it should still follow a quick movement.
3. Look at `kf.rejected_total`. If the gate rejects many readings, the variances are too small, or a
   sensor is wrong.

The markers have to be in the base frame of the arm. If the motion capture system gives them in the
frame of the room, convert them first with $R^\top (p - b)$, where $R$ and $b$ are the rotation and
the position of the base.

`Inversion` starts each fit from the previous result. The first time it starts from the straight
arm, and it works if no segment is bent by more than 0.6 rad. After a long interruption, give it a
starting configuration with `q0`.

## Take it to the robot

On the robot, the filter goes in the loop that reads the sensors. At every period, predict with the
last torques sent, and update with what has arrived. The controller then uses `kf.q` and `kf.v`.
This is one period with the encoders only, using the readings recorded above:

```{code-cell} python
kf = KalmanFilter(system, dt, Q=Q, P0=1e-4)
kf.reset(kf.encoder(theta[0], None, 1.5e-3**2).y)

def estimate_step(command, theta, theta_dot):
    """The torques last sent and the encoders' reading, in; q and v, out."""
    kf.predict(command)
    kf.update([kf.encoder(theta, theta_dot, 1.5e-3**2, 1e-2**2)])
    return kf.q, kf.v

q_hat, v_hat = estimate_step(u[0], theta[1], theta_dot[1])
```
