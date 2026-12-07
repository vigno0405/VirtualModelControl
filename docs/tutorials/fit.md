---
file_format: mystnb
kernelspec:
  name: python3
keywords: identify, identification, parameters, calibrate
---

# Fit Params to a run

In this tutorial we find the mass, the stiffness and the damping of a robot from a log of its
motion, as one does when a model has to match a real robot.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

## The run

The robot is a mass on a spring and a damper that slides along $x$. A controller moves it with a
virtual spring to a goal that wanders, which gives motions at several speeds, and we log
the run. This robot is the truth, and the fit does not see its numbers:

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

We start from a model that has the right structure and the wrong numbers, and name the Params
to find. A Param is named after its component and its own name: the mass of the `Inertance` added as
`m` is `m.inertance`, the stiffness of `spring` is `spring.stiffness` (`robot.params` lists them all; see
[Parameters](parameters.md)). `fit_params` takes the robot, the names (or globs) of its Params and the runs: each a log from
`vmc.sim.run`, or a dict of arrays with one row per sample, `t`, `q`, `v` and `motor_torque`, and
`a` too if you have the accelerations. It asks
which values make the robot's own dynamics, at the logged motion, agree with the torques that
were sent. It returns the fitted `values` and their standard errors `std`, each by name, and the
root-mean-square `rms` of what is left over:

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

The true values are 2 kg, 40 N/m and 1.5 N·s/m. The log holds no accelerations, so the fit
gets them by smoothing the velocity and differentiating it, which is where its error comes from
(`smoothing` is the number of samples of the smoothing: an odd number, at least 5). A run that has an `a` of its own, as a
simulation can give, is used as it is. After the fit, {glue:text}`fit_rms:.4f` N is left over
per sample. The numbers after ± are the standard errors: how far the values may be off if what is
left over is noise. Here it is not noise, it is the smoothing, so the errors are much larger than
the ± says (the damping is {glue:text}`damp_off:.1f` % off, {glue:text}`damp_sigma:.0f` times its
standard error). Read the ± to compare how well the run determines one Param against another,
not as a bound on the error.

## What it asks of the data

A Param shows only in motion that depends on it. The mass shows in the accelerations, the
stiffness in the position, the damping in the velocity. So a run held still away from the
spring's rest gives the stiffness alone, and one that stays at the rest gives nothing. A Param
that the runs do not determine keeps the value it started from, with a standard error of `inf`.

A Param of a nonlinear component, such as the saturating damper `TanhDamper`, is fitted the same
way, by iterating from the values the robot has, and the fit keeps every Param within its bounds.

To use a result, put its values into the robot: `guess.params[name].value = fit.values[name]`
for each name. The robot then simulates, plans and is controlled with the fitted numbers.
[The hanging arm](../examples/hanging-arm.md) fits the stiffness and damping of a soft arm from
logged steps (`fit_stiffness_damping`), and [Tuning](tuning.md) and
[Optimizing a virtual mechanism](optimize.md) use such a model.
