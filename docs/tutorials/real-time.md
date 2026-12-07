---
file_format: mystnb
kernelspec:
  name: python3
keywords: hardware, motors, loop, rate, plant, safety
---

# Real-time runs

This page is about connecting a controller to a real robot. Very little changes compared with a
simulation, because the same loop reads the robot, asks the controller for the torques and sends
them. But on a real robot readings arrive late, programs slow down, and mistakes can break things.

Part 1 connects a robot and runs on it. Part 2 tests a controller in simulation, including what
happens when something goes wrong.

:::{warning}
Read the whole page, and in particular [Before the first run](#before-the-first-run), before sending
a torque to a real robot.
:::

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## Part 1: On a robot

### Describe the robot and the controller

A real robot doesn't need a model of its stiffness or its damping, because the robot itself takes
the place of the simulator. It needs only the kinematics, the motors, and the masses for gravity
compensation. It also needs a *hardware profile*, which contains the order of the motors, their
signs and their units:

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.arm("145-290-290")  # kinematics, tendons, masses
profile = helyx.hardware("145-290-290")  # motor order, signs, units
tip = arm.point(s=1.0)

ctrl = vmc.Mechanism("ctrl")
ctrl.add("reach", vmc.LinearSpring(tip - [0.05, 0.0, 0.70], 100.0))
ctrl.add("damp", vmc.LinearDamper(tip, 2.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))
```

### Wrap the driver in a plant

The library doesn't talk to the motors. This is the job of the driver of the robot, and only a small
object between the two has to be written, called the plant. It has three members:

- `t` is the current time [s].
- `read()` returns the angles [rad] and the speeds [rad/s] of the motors, with the time of the
  reading.
- `write(cmd)` sends the torques in `cmd["motor_torque"]` [N·m].

The profile converts the units:

```{code-cell} python
class Plant:
    def __init__(self, driver):
        self.driver = driver

    t = property(lambda self: self.driver.time())

    def read(self):
        deg, deg_s = self.driver.read()  # from the start pose
        return vmc.Signals(
            self.t,
            motor_position=profile.angles_from_degrees(deg),
            motor_velocity=profile.angles_from_degrees(deg_s),
        )

    def write(self, cmd):
        self.driver.write(profile.bus_torques(cmd["motor_torque"]))

    def close(self):
        self.driver.write(np.zeros(9))  # no torque at the end
```

`driver` is the object that talks to the motors. To run this page without a robot, the next class
behaves like the motors but has a simulated arm inside:

```{code-cell} python
class Driver:
    """Stands in for a real driver: a simulated arm, in degrees."""

    def __init__(self):
        arm = helyx.add_dynamics(helyx.arm("145-290-290"))
        self.sim = vmc.sim.ModelPlant(arm)

    def time(self):  # [s]
        return self.sim.t

    def read(self):
        meas = self.sim.read()
        return (profile.degrees(meas["motor_position"]),
                profile.degrees(meas["motor_velocity"]))

    def write(self, torques):  # this profile's conversion undoes itself
        tau = profile.bus_torques(torques)
        self.sim.write(vmc.Signals(self.time(), motor_torque=tau))
```

### Run

For the real robot, nothing else has to be written. `WallClock` follows the clock of the computer:

```python
clock = vmc.sim.WallClock(dt=1 / 330, stale=0.05)  # [s]
# `driver` talks to the motors, as in the Plant above
log = vmc.sim.run(Plant(driver), controller, clock, T=10.0)
```

With `T=None`, it runs until Ctrl-C.

On this page the time comes from the simulated arm instead, so that nothing has to wait:

```{code-cell} python
driver = Driver()
clock = vmc.sim.WallClock(1 / 330, 0.05, now=driver.time,
                          sleep=driver.sim.advance)
log = vmc.sim.run(Plant(driver), controller, clock, T=1.0)
log.info
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

assert log.info["steps"] == 330 and log.info["overruns"] == 0
glue("rate", log.info["rate"], display=False)
```

`log.info` says how the run went, and should be checked every time:

- `rate` is the number of steps per second. Here it is {glue:text}`rate:.0f`, as requested.
- `overruns` counts the steps that took longer than they should.
- `stale` counts the readings that were refused because they were too old.
- `guard_trips` counts the readings that were missing or were not valid numbers.

When a reading is refused, the robot receives zero torque for that step. The log also contains `dt`,
the real duration of each step. The controller always uses the measured time and not the nominal
one, so a step that takes longer doesn't confuse it.

A run that lasts for hours shouldn't be kept in memory as a whole. `window` keeps only the last
seconds. To take a part out of any log, use `log.crop(t_min, t_max)`:

```{code-cell} python
driver = Driver()
clock = vmc.sim.WallClock(1 / 330, 0.05, now=driver.time,
                          sleep=driver.sim.advance)
long = vmc.sim.run(Plant(driver), controller, clock, T=3.0, window=1.0)
kept = long.arrays()["t"].ravel()
last = long.crop(t_min=kept[-1] - 0.5)  # the last half second
len(kept), len(last.arrays()["t"])
```

```{code-cell} python
:tags: [remove-cell]
assert long.info["steps"] == 990 and 330 <= len(kept) <= 413
assert abs(kept[-1] - 989 / 330) < 1e-9 and 160 <= len(last.arrays()["t"]) <= 167
glue("kept", len(kept), display=False)
```

Of the 990 steps, {glue:text}`kept` are kept. This is slightly more than one second, because the log
is trimmed only every now and then. `log.info["steps"]` still counts all of them.

One more thing: `run` doesn't close the plant when it ends. Do it with `try` and `finally`, so that
the motors are switched off even if there is an error:

```python
plant = Plant(driver)
try:
    log = vmc.sim.run(plant, controller, clock, T=10.0)
finally:
    plant.close()  # a real plant stops its motors
```

### An existing loop

Some robots already have a control loop. Then `run` isn't needed, and the loop can call the
controller directly:

```python
controller.reset(plant.t, plant.read())
while running:
    meas = plant.read()
    plant.write(controller.step(plant.t, meas))
```

### Before the first run

:::{warning}
Never run anything on a robot without the agreement of the person who is responsible for it. The
library can't guarantee that a controller is safe.
:::

The recommended steps are these, in this order:

1. **Run the same controller in simulation**, as explained in Part 2, with the same rate. Look at
   the torques and at the energies ([Run logs](run-logs.md)).
2. **Check the signs and the units.** With the torque off, move the robot by hand, and check that
   `motor_position` and `motor_velocity` change as the model says. A wrong sign turns a spring into
   something that pushes away.
3. **Run without sending anything.** Make `write` do nothing, and look at `log.info`. The rate
   should be right, and there should be no old readings.
4. **Limit the torques.** Nothing limits them by default. With
   `vmc.VMCController(compiled, [vmc.control.output.TorqueLimit(0.5)])` no motor ever receives more
   than 0.5 N·m. Also add springs that keep the joints within their range, and choose a goal that
   the robot can reach.
5. **Prepare a way to stop.** The motors keep the last torque until something changes it. So the
   driver has to switch them off when it exits, and also when the loop stops sending commands (this
   is called a watchdog). Keep somebody close to the power switch.
6. **Decide when a reading is too old.** Set `stale` to a few control periods.
7. **Start gently.** Use a low stiffness, enough damping, and a goal close to where the robot is.
   The first torques should be small.
8. **Then increase the gains**, a little at a time, with `controller.set`. After each run, check
   `stale` and `guard_trips`.

## Part 2: In simulation

This part continues with the `arm`, the `system` and the `controller` of Part 1.

### The same controller on a simulated arm

The simulation also needs the stiffness of the arm, its damping and gravity, which
`helyx.add_dynamics` adds. `ModelPlant` is then the plant, and `SimClock` the clock:

```{code-cell} python
helyx.add_dynamics(arm)  # adds them to this arm, and returns it
plant = vmc.sim.ModelPlant(arm)
sim = vmc.sim.run(plant, controller, vmc.sim.SimClock(1 / 330), T=3.0)
sim.arrays()["motor_torque"].shape
```

The controller and the function `run` are the same as before. The simulation is the right place to
choose the [parameters](parameters.md) and to look at the [energies](energy.md).

### A faster simulation

For many simulations, for example to try different values, `vmc.sim.rollout` is faster. It computes
the whole run in one compiled call, and returns the same signals:

```{code-cell} python
r = vmc.sim.rollout(system, np.zeros(9), T=3.0, dt=1 / 330)
float(np.abs(r["q"] - sim.arrays()["q"]).max())  # [m]
```

`integrator` chooses how the robot is integrated. The default, `"implicit"`, is stable also for
stiff robots like the soft arm. `"rk4"` is for robots that are not stiff, and `"cvodes"` is for when
the accuracy matters more than the speed. If `p` is a CasADi symbol, the result can also be
differentiated with respect to the live Params.

`vmc.sim.ode(system)` returns the equations in continuous time, to use with SciPy:

```{code-cell} python
from scipy.integrate import solve_ivp

f = vmc.sim.ode(system)
sol = solve_ivp(f, (0.0, 1.0), np.zeros(18), method="Radau")
float(np.abs(sol.y[:9, -1] - r["q"][330]).max())  # [m]
```

```{code-cell} python
:tags: [remove-cell]
glue("same", float(np.abs(r["q"] - sim.arrays()["q"]).max()), display=False)
glue("cont", float(np.abs(sol.y[:9, -1] - r["q"][330]).max()), display=False)
assert float(np.abs(r["q"] - sim.arrays()["q"]).max()) < 1e-10
```

The rollout and `run` differ by {glue:text}`same:.0e` m, which is only rounding. The solution in
continuous time differs by {glue:text}`cont:.0e` m after one second. This is the effect of computing
the torques 330 times per second and not continuously.

### The real-time loop under faults

What happens if the robot is late, or stops answering? It is better to find out in simulation. The
next classes are a simulated arm with some faults that can be switched on, and a controller that
sometimes takes too long:

```{code-cell} python
dt = 1 / 330  # [s]


class Faulty:
    """The simulated arm on the clock's time, with faults to switch on."""

    def __init__(self, lag=0.0, blind=(1.0, 0.0)):
        self.sim = vmc.sim.ModelPlant(arm)
        self.lag, self.blind = lag, blind

    t = property(lambda self: self.sim.t)

    def read(self):
        meas = self.sim.read()
        meas.t -= self.lag  # an old reading
        if self.blind[0] <= self.t < self.blind[1]:  # no velocity reading
            meas.set("motor_velocity", np.full(9, np.nan))
        return meas

    def write(self, cmd):
        self.sim.write(cmd)


class Slow:
    """The controller, some of whose steps take long (a busy computer)."""

    def __init__(self, plant, slow=()):
        self.plant, self.slow, self.steps = plant, slow, 0
        self.controller = vmc.VMCController(vmc.compile(system))

    def reset(self, t, meas=None, z0=None):
        self.controller.reset(t, meas, z0)

    def step(self, t, meas):
        self.steps += 1
        if self.steps in self.slow:
            self.plant.sim.advance(0.02)  # [s]
        return self.controller.step(t, meas)


def go(plant, ctrl, T=0.5, stale=0.05):
    clock = vmc.sim.WallClock(dt, stale, now=lambda: plant.t,
                              sleep=plant.sim.advance)
    return vmc.sim.run(plant, ctrl, clock, T)
```

**A step takes too long.** Suppose that the computer is busy, and three steps take 20 ms instead of
3 ms. The loop doesn't try to catch up with a series of very short steps, because this could disturb
the controller. It continues from the moment when the long step ended. It counts these steps, and
gives a warning at the end:

```{code-cell} python
import warnings

plant = Faulty()
ok = go(plant, Slow(plant))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    plant = Faulty()
    late = go(plant, Slow(plant, slow=(40, 80, 120)))
str(caught[0].message), late.info["overruns"]
```

```{code-cell} python
fig, ax = plt.subplots()
for name, result, style in (("three late steps", late, "-"),
                            ("healthy", ok, "--")):
    ax.plot(1000 * result.arrays()["dt"][1:], style, label=name)
ax.set_xlabel("step")
ax.set_ylabel("step length [ms]")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
          fontsize=18);
```

```{code-cell} python
:tags: [remove-cell]
steps = late.arrays()["dt"].ravel()[1:]
assert steps.min() > 0.99 * dt, "a step was squeezed: rewrite"
glue("late", 1000 * float(steps.max()), display=False)
glue("nominal", 1000 * dt, display=False)
```

The long steps take {glue:text}`late:.0f` ms instead of {glue:text}`nominal:.1f` ms, and no step is
shorter than it should be.

**A reading is old.** Over a network or a serial line, the readings can arrive late. With
`stale=0.05`, the loop refuses the readings that are more than 50 ms old, and sends zero torque.
Here all of them are 80 ms old:

```{code-cell} python
plant = Faulty(lag=0.08)
old = go(plant, Slow(plant), T=0.2)
old.info["stale"], bool(old.arrays()["motor_torque"].any())
```

All the readings were refused, one per step. The second value is `False`, which means that no torque
was ever sent.

**A reading is missing.** If a reading is missing or is not a valid number, the guard sends zero
torque. Here the velocities are lost between 0.2 s and 0.3 s:

```{code-cell} python
plant = Faulty(blind=(0.2, 0.3))
blind = go(plant, Slow(plant))
rows = blind.arrays()
silent = (rows["t"] > 0.2) & (rows["t"] < 0.3)
blind.info["guard_trips"], bool(rows["motor_torque"][silent.ravel()].any())
```

The guard intervened at about every step of that tenth of a second, and again no torque was sent in
the meantime.

```{code-cell} python
:tags: [remove-cell]
assert old.info["stale"] == len(old.arrays()["t"])
assert not old.arrays()["motor_torque"].any() and blind.info["guard_trips"] > 20
```

**Ctrl-C is pressed.** The run ends, and the log up to that point is still returned. The current
step is completed first, because an interruption in the middle of a computation could lose the log.
If the program is really stuck, press Ctrl-C a second time to stop it at once. Here it is simulated
at the 60th step:

```{code-cell} python
class Stop(Slow):
    def step(self, t, meas):
        if self.steps == 60:
            raise KeyboardInterrupt
        return super().step(t, meas)


plant = Faulty()
len(go(plant, Stop(plant), T=None).arrays()["t"])
```
