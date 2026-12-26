---
file_format: mystnb
kernelspec:
  name: python3
keywords: custom, plugin, register, own component, barrier, neural network, simulator
---

# Extend the library

Some projects need an element that the library doesn't have. This tutorial shows how to add a new
spring, network, coordinate, barrier, kind of robot and plant, without changing the library. At the
end they are registered, so that other projects and configuration files can use them by name.

This table shows what can be added, and what has to be written for it:

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

| What to add | What to write | Registered as |
|---|---|---|
| A spring, a damper or a source | A subclass of `Component` | `"component"` |
| An element with a neural network | A subclass of `vmc.mechanisms.Neural` | `"component"` |
| A limit that the safety filter keeps | A subclass of `vmc.safety.Barrier` | `"barrier"` |
| A quantity to act on | A `Custom` coordinate, or a subclass of `Coordinate` | `"coordinate"` |
| A kind of robot | A class with `space`, `params`, `sites`, `q_unit` and `frame` | `"model"` |
| The dynamics of a robot | `Equations`, with a residual and optionally an energy, for a `FunctionModel` | Not registered, because a function can't be written to a file |
| A transmission | A class that follows the protocol `vmc.models.Actuation` | `"actuation"` |
| A simulator or some hardware | `t`, `read()` and `write(cmd)`. A simulator also needs `advance(dt)`. A `close()` is optional, and has to be called explicitly at the end. | Not registered, it is passed to `run` |

The next sections go through the most common ones. For a transmission, start from
`vmc.models.Direct`, which is the simplest example. The methods to write are `params`,
`motor_sizes`, `motor_angles`, `motor_rates`, `generalized_force` (which computes $\tau = B(q)\,u$),
`allocate` (which finds the $u$ for a given $\tau$), `config_from_motors` and
`velocity_from_motors`.

## A new component

The first example is a spring that is very soft near the goal and very stiff far from it. A storage
component needs only its energy $V(y)$, and the library computes the force
$f = -\partial V / \partial y$ by differentiating it.

The numbers of the component should be Params, so that they can be changed and optimized. They are
created with `self._param(...)`. Inside the energy, `ctx.param(...)` reads their value, where `ctx`
is an argument passed by `compile`.

```{code-cell} python
import casadi as ca
import numpy as np
import virtualmodelcontrol as vmc
from virtualmodelcontrol.mechanisms import Component


@vmc.register("component", "quartic_spring")
class QuarticSpring(Component):
    """V = ¼ k ‖y‖⁴: soft near the goal, stiff far from it."""

    kind = "storage"

    def __init__(self, coord, stiffness):
        super().__init__(coord)
        self.stiffness = self._param("stiffness", stiffness,
                                     unit="N/m^3", scope="stage")

    def energy(self, ctx, y):
        return 0.25 * ctx.param(self.stiffness) * ca.sumsqr(y) ** 2
```

If the cell that defines the class runs a second time, the new version replaces the old one. A
different class with a name that is already taken is refused, so a component can't be overwritten by
accident.

It works like any other spring:

```{code-cell} python
from virtualmodelcontrol.robots import helyx

arm = helyx.arm("145-145-145")
tip = arm.point(s=1.0)
ctrl = vmc.Mechanism("ctrl")
ctrl.add("soft", QuarticSpring(tip - [0.1, 0.0, 0.40], 2.0e4))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))
meas = vmc.Signals(0.0, motor_position=np.zeros(9),
                   motor_velocity=np.zeros(9))
controller.step(0.0, meas)["motor_torque"].round(4)  # [N·m]
```

Since it is registered, it can also be used in a [configuration file](configurations.md). Its type
is `quartic_spring`, and the other arguments have the same names as in Python. Here is the same
controller, written as the dictionary that the file would contain:

```{code-cell} python
experiment = vmc.config.load({
    "robot": {"template": "helyx.arm", "geometry": "145-145-145"},
    "coordinates": {"tip": {"point": {"s": 1.0}}},
    "controller": {"elements": {"soft": {
        "type": "quartic_spring",
        "coordinate": {"difference": ["tip", [0.1, 0.0, 0.40]]},
        "stiffness": 2.0e4}}},
})
experiment.controller.step(0.0, meas)["motor_torque"].round(4)  # [N·m]
```

```{code-cell} python
:tags: [remove-cell]
by_name = experiment.controller.step(0.0, meas)["motor_torque"]
assert np.array_equal(by_name, controller.step(0.0, meas)["motor_torque"])
```

A damper has `force(ctx, y, yd)` instead of the energy. The only rule is that it must never add
energy, so $f \cdot \dot y \le 0$. The dampers of the library have one more property. Their force is
the gradient of a [Rayleigh function](../concepts/passivity.md#dampers-and-the-rayleigh-function),
and this is true for a new one as well unless it mixes its axes in an unusual way (with a skew
part). A source also has `force`, and the library keeps track of the power that it adds.

### With a network

A component can also contain a neural network. `NeuralDamper` learns a damping that depends on the
position. But the friction of a bearing depends on the speed. It is large at low speed, and smaller
when the parts slide. A subclass of `Neural` gets a network ready to use, `self.network(ctx, x)`,
and its weights are Params that [the trainings](learn-dynamics.md) find by themselves:

```{code-cell} python
from virtualmodelcontrol.mechanisms import Neural


@vmc.register("component", "learned_friction")
class LearnedFriction(Neural):
    """f = −d N(ẏ)² ẏ: a damping that depends on the speed."""

    kind = "dissipation"

    def __init__(self, coord, damping, *, scale=1.0, seed=0):
        super().__init__(coord, scale=scale, seed=seed, start=1.0)
        self.damping = self._param("damping", damping,
                                   unit="N*m*s/rad", scope="episode")

    def force(self, ctx, y, yd):
        return -ctx.param(self.damping) * self.network(ctx, yd)**2 * yd


shaft = vmc.Mechanism("shaft", model=vmc.models.JointSpace(1))
shaft.add("rotor", vmc.Inertance(shaft.joint(0), 0.01))  # [kg·m²]
shaft.add("bearing", LearnedFriction(shaft.joint(0), 0.05))
shaft.params.select(patterns=[vmc.learning.WEIGHTS])
```

The important part is the square. With it, the force is opposite to the speed for any weights, so
the new component is a damper even before the training. Write the law so that this holds, as in
[Port-Hamiltonian networks](../concepts/port-hamiltonian.md).

## A new coordinate

To act on a new quantity, the quickest way is `Custom`. It takes a function of other coordinates,
written with CasADi operations. Here it is the height of the tip above the middle of the arm, and a
spring holds it at a certain value:

```{code-cell} python
height = vmc.Custom(lambda tip, mid: tip[2] - mid[2],
                    [arm.point(s=1.0), arm.point(s=0.5)], dim=1, unit="m")
ctrl = vmc.Mechanism("ctrl")
ctrl.add("height", vmc.LinearSpring(height - [0.36], 50.0))
vmc.compile(vmc.VirtualMechanismSystem(arm, ctrl)).live  # its live Params
```

For a coordinate that is needed in many places, write a subclass of `Coordinate`. It says its `dim`
and its `unit`, computes its `value(ctx)` with CasADi operations, and returns its Params from
`params()` and the coordinates it depends on from `children()`.

## A new barrier

The [safety filter](safety.md) keeps the margins of its barriers positive. Most new barriers need no
class, because `Barrier` accepts any [function of the
state](safety.md#any-quantity-the-energy-and-the-power), such as `lambda s: s.kinetic`.

A class is useful when the margin itself is different from a distance to a bound. It is a subclass
of `Barrier` with its own `margin(ctx, y, yd)`, from the value `y` and the rate `yd` of the
coordinate. `self.bounded(ctx, y)` gives the distances from the bounds.

This barrier uses the braking that the robot has, in rad/s² for a joint. The joint can move at full
speed until the last moment, and then brakes with this value, $\dot y \le \sqrt{2\,a\,h}$:

```{code-cell} python
from virtualmodelcontrol import safety


@vmc.register("barrier", "braking")
class BrakingBarrier(safety.Barrier):
    """Slow enough to stop before ``maximum``, slowing down at ``rate``."""

    def __init__(self, coord, maximum, rate, *, decay=20.0):
        super().__init__(coord, maximum=maximum, decay=decay)
        self.rate = self._param("rate", rate, unit="rad/s^2",
                                scope="episode")

    def margin(self, ctx, y, yd):
        room = ca.fmax(self.bounded(ctx, y), 0.0)
        fastest = ca.sqrt(2 * ctx.param(self.rate) * room + 1e-9)
        return fastest - yd


angle = shaft.joint(0)
ctrl = vmc.Mechanism("ctrl")
ctrl.add("motor", vmc.ForceSource(angle, [0.2]))  # towards the limit
ctrl.add("stop", vmc.SurfaceGaussianSpring(1.0 - angle, 0.0, 0.5))
law = vmc.compile(vmc.VirtualMechanismSystem(shaft, ctrl))
stop = BrakingBarrier(angle, maximum=1.0, rate=4.0)
keep = safety.SafetyFilter(vmc.VMCController(law), {"stop": stop},
                           tune=["ctrl.stop.strength"])
plant = vmc.sim.ModelPlant(shaft)
vmc.sim.run(plant, keep, vmc.sim.SimClock(0.001), T=2.0)
plant.q.round(3)  # [rad]
```

```{code-cell} python
:tags: [remove-cell]
assert 0.95 < plant.q[0] < 1.001
```

The filter differentiates the margin, and finds by itself whether it contains the rate.

## A new kind of model

For a new kind of robot, the essential part is a function `frame(q, at, p)`. It returns the rotation
and the position of a site, for a configuration `q` and the Params `p`. It also needs the
configuration space, the Params, the names of the sites and the unit of `q`. Everything else works
without changes: coordinates, components, controllers, simulation. As an example, here is a pendulum
that swings about $z$:

```{code-cell} python
@vmc.register("model", "pendulum")
class Pendulum:
    """Pendulum about z; q = angle [rad]. Params: ``L`` length [m]."""

    q_unit = "rad"

    def __init__(self, length):
        self.space = vmc.Euclidean(1)
        self.params = vmc.ParamSet(
            [vmc.Param("L", length, unit="m", scope="design")])
        self.sites = ("bob",)

    def frame(self, q, at, p):
        c, s = ca.cos(q[0]), ca.sin(q[0])
        R = ca.vertcat(ca.horzcat(c, -s, 0), ca.horzcat(s, c, 0),
                       ca.horzcat(0, 0, 1))
        return R, p["L"] * ca.vertcat(c, s, 0)

    # a registered model writes itself, and reads itself back
    def to_dict(self):
        return {"type": "pendulum", "length": float(self.params["L"].value)}

    @classmethod
    def from_dict(cls, data):
        return cls(data["length"])


robot = vmc.Mechanism("pendulum", model=Pendulum(0.5))
vmc.Kinematics(robot).jacobian([0.0], "bob")  # [m/rad]
```

If the robot doesn't have to be saved to a file, the function alone is enough, without the class.
`FunctionModel` takes it together with the number of joints, the Params and the sites:

```{code-cell} python
def bob_frame(q, at, p):
    c, s = ca.cos(q[0]), ca.sin(q[0])
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]], [p["L"] * c, p["L"] * s, 0]


length = vmc.Param("L", 0.5, unit="m", scope="design")
bob = vmc.models.FunctionModel(bob_frame, 1, [length], sites=("bob",))
vmc.Kinematics(bob).position([0.3], "bob")  # [m]
```

CasADi has to differentiate `frame`, and this limits how it can be written. Use CasADi operations
and not numpy, use `casadi.if_else` and not a Python `if`, and pay attention to the poses where
something is divided by zero. Then let `check_model` look for mistakes, as in [Build a
robot](build-a-robot.md):

```{code-cell} python
from virtualmodelcontrol.testing import check_model

worst = check_model(bob)
{name: f"{error:.0e}" for name, error in worst.items()}
```

### Dynamics from a function

Normally the dynamics of a robot come from its parts: masses, springs, dampers. But the equations of
motion may come from somewhere else, for example from a rigid-body library, from a learned model, or
from a derivation by hand. In that case, give them to the `FunctionModel` as
`equations=Equations(residual, energy)`. The residual is the function

$$
r(q, v, a, \tau, f) = M(q)\,a + h(q, v) - \tau - f ,
$$

which is zero when the robot moves according to its dynamics. It takes `(q, v, a, tau, f, p)`, and
it must be linear in the acceleration $a$, apart from a constant. $\tau$ is what the motors do. $f$
is the force of any component added later, such as a spring, a damper or a contact. The masses and
the weight are already in the equations, so don't add them again.

The example is a single link of mass $m$ and length $L$. Its angle starts from the horizontal, so
the link hangs down at $q = \pi/2$:

```{code-cell} python
L, mass, g = 0.5, 1.2, 9.81  # [m], [kg], [m/s²]


def residual(q, v, a, tau, f, p):
    return mass * L**2 * a - mass * g * L * ca.cos(q) - tau - f


def stored(q, v, p):  # kinetic and potential energy [J]
    return 0.5 * mass * L**2 * v[0] ** 2, -mass * g * L * ca.sin(q[0])


def frame(q, at, p):
    c, s = ca.cos(q[0]), ca.sin(q[0])
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]], [L * c, 0, -L * s]


def black_box(energy=stored):
    model = vmc.models.FunctionModel(
        frame, 1, sites=("tip",),
        equations=vmc.models.Equations(residual, energy))
    robot = vmc.Mechanism("link", model=model)
    robot.add("friction", vmc.LinearDamper(robot.joint(0), 0.05))
    return robot
```

For comparison, the same link is built from its parts, with a point mass and gravity. Both get the
same controller, a spring to a goal, and are simulated. `vmc.sim.rollout(system, q0, T, dt)` is a
quick way to do this. It starts from `q0` and runs for `T` seconds, with one control step every
`dt`:

```{code-cell} python
import matplotlib.pyplot as plt

chain = vmc.models.SerialChain(
    ["revolute"], axes=[(0, 1, 0)], points=[(0, 0, 0)],
    sites={"tip": (1, (L, 0, 0))})
parts = vmc.Mechanism("link", model=chain)
parts.add_param(vmc.Param("gravity", [0, 0, -g], scope="design"))
parts.add("bob", vmc.PointMass(parts.point("tip"), mass))
parts.add("weight", vmc.Gravity(parts))
parts.add("friction", vmc.LinearDamper(parts.joint(0), 0.05))


def swing(robot, T=3.0):
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("hold", vmc.LinearSpring(robot.joint(0) - 0.6, 6.0))
    ctrl.add("damp", vmc.LinearDamper(robot.joint(0), 0.4))
    system = vmc.VirtualMechanismSystem(robot, ctrl)
    return vmc.sim.rollout(system, [1.2], T, 0.002, max_step=0.001)


runs = {"parts": swing(parts), "equations": swing(black_box())}
fig, ax = plt.subplots()
for name, run in runs.items():
    ax.plot(run["t"], run["q"][:, 0], label=name)
ax.set_xlabel("time [s]")
ax.set_ylabel("joint angle [rad]")
ax.legend();
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

gap = np.abs(runs["parts"]["q"] - runs["equations"]["q"]).max()
swung = np.ptp(runs["parts"]["q"])
assert gap < 1e-9 and swung > 0.2, (gap, swung)
glue("eq_swing", float(swung), display=False)
```

The link swings by {glue:text}`eq_swing:.2f` rad, and the two runs differ by less than a nanoradian.
With several joints the difference would be slightly larger, because the simulator linearizes the
whole acceleration in the first case, and only the springs and the dampers in the second.

`check_model` works here too. It checks that the mass matrix is symmetric and positive and, if there
is an energy, that the simulation never gains any:

```{code-cell} python
worst = check_model(black_box())
{name: f"{error:.0e}" for name, error in worst.items()
 if name in ("mass_symmetric", "mass_positive", "energy_growth")}
```

The energy is optional. Without it the robot can still be simulated, planned and controlled. But two
things need to know how much energy the robot dissipates, and they refuse to work: the energy of a
simulation, and the passivity correction for [robots with fewer motors than
joints](underactuated.md).

```{code-cell} python
plant = vmc.sim.ModelPlant(black_box(energy=None), q0=[1.2])
plant.advance(0.1)  # simulating needs none
try:
    plant.energy()
except ValueError as error:
    refusal = str(error)
refusal
```

```{code-cell} python
:tags: [remove-cell]
assert "needs the energy" in refusal
```

## A new plant

A plant is what the controller controls. For the hardware it is an object with `read` and `write`.
For a simulation it also has the time `t` and a method `advance(dt)`, and then `vmc.sim.run` can use
it.

Another simulator is connected in the same way. `advance(dt)` moves it forward with the last
command, and `reset()` brings it back to the start. A complete example is `MujocoPlant`, in the file
`sim/mujoco_plant.py` of the library.

An existing plant can also be wrapped to change its behavior. On a real robot, for example, every
command arrives a little late. This wrapper applies each command one control period later:

```{code-cell} python
class Late:
    """A simulated plant that applies each command one step late."""

    def __init__(self, plant):
        self.plant, self.u = plant, np.zeros_like(plant.u)

    @property
    def t(self):
        return self.plant.t

    def read(self):
        return self.plant.read()

    def write(self, cmd):
        self.plant.write(vmc.Signals(self.t, motor_torque=self.u))
        self.u = np.array(cmd["motor_torque"], dtype=float)

    def advance(self, dt):
        self.plant.advance(dt)

    def close(self):
        self.plant.close()


arm = helyx.add_dynamics(helyx.arm("145-145-145"))
ctrl = vmc.Mechanism("ctrl")
goal = [0.1, 0.0, 0.40]  # [m]
ctrl.add("reach", vmc.LinearSpring(arm.point(s=1.0) - goal, 300.0))
ctrl.add("gravity", vmc.GravityCompensation(arm))
system = vmc.VirtualMechanismSystem(arm, ctrl)
controller = vmc.VMCController(vmc.compile(system))
late = Late(vmc.sim.ModelPlant(arm))
log = vmc.sim.run(late, controller, vmc.sim.SimClock(dt=1 / 330), T=0.5)
log.arrays()["motor_torque"].shape  # one row per step
```

```{code-cell} python
:tags: [remove-output]
from virtualmodelcontrol import viz

viz.animate(arm, log, "extend.mp4", springs=[(1.0, goal)], trace=1.0)
```

```{video} extend.mp4
:caption: The arm driven through the late plant: each torque arrives one control period late.
```

[Tuning](tuning.md) uses the same idea to show that the delay limits the damping.

## Register from another project

Suppose that some components are in a separate package, and a configuration file should use their
names without importing them every time. Add an entry point to the `pyproject.toml` of that package:

```toml
[project.entry-points."virtualmodelcontrol.plugins"]
my_project = "my_project.vmc_plugins"
```

The library imports `my_project.vmc_plugins` the first time it doesn't find a name, and the
`register(...)` decorators run. If one of the plugins can't be imported, the others are still
loaded, and the error names the broken one.

Besides those in the first table, it is possible to register a robot template as `"robot"`, the
dynamics of a simulation as `"dynamics"`, an output stage as `"output"`, a controller template as
`"controller"`, and the hand map of a grasp as `"hand"` (a function that takes the robot). A
`"coordinate"` is a function `(args, scope, path)` that builds the coordinate. A `"model"` and an
`"actuation"` need the methods `to_dict` and `from_dict`, so that they can be saved and loaded
again.

## Output stages and state readers

Two more things can be replaced, but this is needed less often.

**An output stage** is a function `stage(u, meas)` that returns the corrected torques of the motors.
If it remembers something from one step to the next, as `Slip` does, give it a `reset()`. To use it
in a plan or in a rollout, add a method `symbolic(u)` that does the same with CasADi expressions. A
stage whose correction depends on the robot sets `needs_plant = True`, and its method becomes
`symbolic(u, plant)`. There `plant.rates` contains the speeds of the motors [rad/s], and
`plant.dissipation` the power that the robot's own dampers take away [W]. The passive correction for
[robots with fewer motors than joints](underactuated.md) is written in this way.

**A reader** tells a `StateController` which configuration and velocity to use. It is a function
`read(meas)`, and the default one takes `q` and `v` from the measurement. A reader that computes the
configuration from the angles of the motors can also have a method `pullback(meas)` that returns
$(q, v, P)$ with $P = \partial q/\partial\theta$, together with `law` and `torque`. The springs and
the dampers are then transformed correctly through $P$. An example is
`control.underactuated.Moving`, which plans and rollouts use with `rest="moving"`.
