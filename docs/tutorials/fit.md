---
file_format: mystnb
kernelspec:
  name: python3
keywords: identify, identification, parameters, calibrate
---

# Fit Params to a run

A simulation is only as good as its numbers. To behave like the real robot, it needs the right
masses, stiffnesses and dampings, and often these can't be measured directly. This tutorial finds
them from a recorded motion. The robot is very simple, so that the correct answer is known.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The run

It is a mass that slides along $x$, held by a spring and a damper. A controller moves it with a
virtual spring whose goal goes back and forth at two different frequencies, so the motion is both
slow and fast. This robot is the truth, and the fit will see only its log:

```{code-cell} python
import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import virtualmodelcontrol as vmc


def slider(mass, stiffness, damping):
    line = vmc.models.JointSpace(1, unit="m")
    robot = vmc.Mechanism("slider", model=line)
    x = robot.joint(0)
    robot.add("m", vmc.Inertance(x, mass))  # [kg]
    robot.add("spring", vmc.LinearSpring(x, stiffness))  # [N/m]
    robot.add("damper", vmc.LinearDamper(x, damping))  # [N·s/m]
    return robot

truth = slider(2.0, 40.0, 1.5)
goal = vmc.Custom(lambda t: 0.1 * ca.sin(2 * t) + 0.05 * ca.sin(9 * t),
                  [vmc.Time()], dim=1, unit="m")
ctrl = vmc.Mechanism("ctrl")
ctrl.add("pull", vmc.LinearSpring(truth.joint(0) - goal, 60.0))
ctrl.add("damp", vmc.LinearDamper(truth.joint(0), 3.0))
controller = vmc.VMCController(
    vmc.compile(vmc.VirtualMechanismSystem(truth, ctrl)))
plant = vmc.sim.ModelPlant(truth, max_step=1e-3)
log = vmc.sim.run(plant, controller, vmc.sim.SimClock(1 / 200), T=10.0)
```

## The fit

Now suppose that the numbers are unknown. The fit starts from a robot with the same structure and
wrong values, and from the list of the Params to find. Their names are made of the component and the
parameter, as in `spring.stiffness`. `robot.params` lists them all.

`fit_params` takes the robot, the names and one or more runs. It looks for the values with which the
equations of motion agree best with the torques that were sent. A run can be a log of `vmc.sim.run`,
or a dictionary of arrays with `t`, `q`, `v` and `motor_torque`. If the accelerations were measured
too, add them as `a`.

```{code-cell} python
from virtualmodelcontrol.identification import fit_params

guess = slider(1.0, 10.0, 0.2)
names = ["m.inertance", "spring.stiffness",
         "damper.damping"]  # component.Param
fit = fit_params(guess, names, [log], smoothing=11)
for name in names:
    value, std = float(fit.values[name]), float(fit.std[name])
    print(f"{name:18s} {value:8.4f} ± {std:.1e}")
```

```{code-cell} python
:tags: [remove-cell]
from myst_nb import glue

for name, true in zip(names, (2.0, 40.0, 1.5)):
    assert abs(float(fit.values[name]) - true) < 0.05 * true
glue("fit_rms", fit.rms, display=False)
off = abs(float(fit.values["damper.damping"]) - 1.5)  # [N·s/m]
assert off > 10 * float(fit.std["damper.damping"])  # far outside its ±
glue("damp_off", 100 * off / 1.5, display=False)
glue("damp_sigma", off / float(fit.std["damper.damping"]), display=False)
```

```{code-cell} python
:tags: [remove-cell]
def drive(robot, target):
    law = vmc.Mechanism("ctrl")
    law.add("pull", vmc.LinearSpring(robot.joint(0) - target, 60.0))
    law.add("damp", vmc.LinearDamper(robot.joint(0), 3.0))
    system = vmc.VirtualMechanismSystem(robot, law)
    return vmc.sim.run(vmc.sim.ModelPlant(robot, max_step=1e-3),
                       vmc.VMCController(vmc.compile(system)),
                       vmc.sim.SimClock(1 / 200), T=10.0)


def saturating(damping):
    robot = vmc.Mechanism("slider", model=vmc.models.JointSpace(1, unit="m"))
    robot.add("m", vmc.Inertance(robot.joint(0), 2.0))
    robot.add("spring", vmc.LinearSpring(robot.joint(0), 40.0))
    robot.add("damper", vmc.TanhDamper(robot.joint(0), damping, 0.8))
    return robot


# a run that stays at the spring's rest leaves every Param at its guess
at_zero = vmc.Custom(lambda t: 0.0 * t, [vmc.Time()], dim=1, unit="m")
quiet = fit_params(slider(1.0, 10.0, 0.2), names, [drive(slider(2.0, 40.0, 1.5), at_zero)])
assert [float(quiet.values[n]) for n in names] == [1.0, 10.0, 0.2]
assert all(float(quiet.std[n]) == np.inf for n in names)
# one held 0.1 m away from it gives the stiffness, and only that
still = np.ones((400, 1))
held = {"t": np.arange(400) / 200, "q": 0.1 * still, "v": 0.0 * still,
        "motor_torque": 4.0 * still}  # [N]
away = fit_params(slider(1.0, 10.0, 0.2), names, [held])
assert abs(float(away.values["spring.stiffness"]) - 40.0) < 1e-6
assert [n for n in names if float(away.std[n]) == np.inf] == [names[0], names[2]]
# a saturating damper is fitted the same way
tanh_fit = fit_params(saturating(0.2), ["damper.damping"],
                      [drive(saturating(1.5), goal)], smoothing=11)
assert abs(float(tanh_fit.values["damper.damping"]) - 1.5) < 0.1
```

The true values are 2 kg, 40 N/m and 1.5 N·s/m, so the fit is close. `fit.rms` says how much the
equations are still wrong on average, which here is {glue:text}`fit_rms:.4f` N.

The log doesn't contain the accelerations, so the fit has to compute them by smoothing the velocity
and differentiating it. `smoothing` is the number of samples it uses for this, an odd number of at
least 5. This is where most of the error comes from.

:::{warning}
Don't read the numbers after ± as the error of the result. They are the standard errors, and they
would be right only if what is left over were random noise. Here it comes from the smoothing
instead. The damping, for example, is wrong by {glue:text}`damp_off:.1f` %, which is
{glue:text}`damp_sigma:.0f` times its standard error. These numbers are useful to compare which
Params are determined better by the data.
:::

## What it asks of the data

A parameter can be found only if the motion depends on it. The mass shows itself when the robot
accelerates, the stiffness when it is away from its rest position, and the damping when it moves. If
the robot is held still, away from its rest position, only the stiffness can be found. So record
motions that are varied, both slow and fast.

If the runs don't say anything about a Param, it keeps its initial value, and its standard error is
`inf`.

This works also for components that are not linear, such as `TanhDamper`. In that case the fit
proceeds by iterations, starting from the values that the robot has. It always keeps every Param
within its bounds.

To use the result, write the values into the robot, with
`guess.params[name].value = fit.values[name]` for each name. From then on, simulations and plans use
them.

If no formula is known for what is missing, [a network can learn it](learn-dynamics.md).

The fitted model can be used for [tuning](tuning.md) or for [planning a
motion](optimize.md). For a complete example with a soft arm, see [The hanging
arm](../examples/hanging-arm.md). It finds the stiffness and the damping with another function,
`fit_stiffness_damping`.
