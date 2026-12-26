---
file_format: mystnb
kernelspec:
  name: python3
keywords: modules, architecture, structure
---

# How the library is organized

This page is a map of the library. It helps to find the right module for a task.

The library is built in layers, and each layer uses only the ones below it. The robots and the
figures are at the sides. They can use everything, but nothing depends on them.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
```

```{code-cell} python
:tags: [remove-input]
from schematics import library_map
library_map.figure();
```

From the bottom to the top, the layers are:

1. `core`, with the Params and the signals,
2. `math`, `mechanisms`, `models` and `system`, to describe a robot and its virtual elements,
3. `compiler` and `dynamics`, then `control` and `sim`, to run a controller and simulate it,
4. `estimation`, `identification`, `learning` and `safety`, next to each other,
5. `adaptation`, `grasp` and `optimization`.

At the sides there are `robots`, `hardware`, `viz`, `config` and `testing`.

A controller needs only the layers up to `control`. `models` describes the robot, `mechanisms` adds
virtual elements, a `VirtualMechanismSystem` puts the two together, `compile` turns it into a
function, and `VMCController` runs it. The simulator, the figures and the ready-made robots are
optional.

The library doesn't depend on ROS or on any other robot middleware. Signals go in and come out as
arrays, and the connection to the robot is left open. An automatic check makes sure that this, and
the order of the layers, stays true with every change.

## Where things are

| Task | Use |
|---|---|
| Start from an existing robot | `virtualmodelcontrol.robots`: `helyx`, `bimanual`, `adapt`, `franka`, `turtle`, `ur5`, `planar` |
| Load a robot from a URDF | `virtualmodelcontrol.robots.urdf` ([Load a robot from its URDF](../tutorials/urdf.md)) |
| Describe a new robot | `vmc.models`: `PCC`, `SerialChain`, `RigidTree`, `JointSpace`, `LinearCoupling`, `Assembly`, `TendonTransmission` |
| Add virtual elements | `vmc.Mechanism`, coordinates, and components such as `vmc.LinearSpring` |
| Compile and run a controller | `vmc.VirtualMechanismSystem`, `vmc.compile`, `vmc.VMCController` |
| Adjust the commands for a real robot | `vmc.control.output`: friction compensation, slip pulses, pretension, a tension floor, limits |
| Compute positions, Jacobians, Hessians | `vmc.Kinematics` |
| Get the equations of motion of a robot | `vmc.compile_dynamics` (from the components, or from a function with `vmc.models.Equations`) |
| Simulate the robot with its controller | `vmc.sim`: `ModelPlant`, `run`, `SimClock` |
| Simulate it in MuJoCo | `vmc.sim.MujocoPlant` ([Simulate in MuJoCo](../tutorials/mujoco.md)) |
| Keep the robot within limits | `vmc.safety`: `SafetyFilter`, `Barrier`, `joint_limits`, `torque_limits`, `clearance` ([Keep the robot within limits](../tutorials/safety.md)) |
| Estimate the state, forces and stiffness | `vmc.estimation`: `KalmanFilter`, `ContactForce`, `TaskStiffness` |
| Adapt a controller while it runs, to track a goal | `vmc.adaptation`: `ForceTracking`, `StiffnessTracking`, `DitherSeeking` |
| Fit stiffness, damping and efficiencies to data | `vmc.identification` |
| Plan a motion and optimize the Params of a controller | `vmc.optimization`: `Problem`, `Collocation`, `Shooting`, `Effort`, `Cost`, `Bound` ([Planning with the full dynamics](../tutorials/optimize.md)) |
| Tune a controller again and again while it runs | `vmc.optimization`: `QuasiStatic`, `Retuner`, `Change`, `TankBudget` ([Quasi-static tuning](../tutorials/quasistatic.md)) |
| Hold an object with a hand | `vmc.grasp`: `compile`, `PhaseController`, `feasibility`, `fit` ([Grasp templates](grasping.md)) |
| Learn a motion from demonstrations | `vmc.learning`: `ProMP` ([Learn templates](../tutorials/learn-templates.md)) |
| Learn the dynamics or a controller with networks | `vmc.learning`: `fit_dynamics`, `fit_controller`, and `vmc.NeuralSpring` and the others ([Learn the dynamics](../tutorials/learn-dynamics.md)) |
| Record, save, replay and compare runs | `vmc.sim`: `RunLog`, `replay`, `compare` |
| Describe an experiment in a file | `vmc.config`: `load`, `Experiment` |
| Draw and animate | `vmc.viz` |
| Run a model without CasADi, or as C | `backend="numpy"`, `"torch"` or `"scaly"`, `Dynamics.export`, `Compiled.export` |
| Work with parameters, units and scopes | `vmc.Param`, `vmc.ParamSet` ([Parameters](../tutorials/parameters.md)) |

## One symbolic source

Every model is written only once, with CasADi. The Jacobians, the Hessians, the controller and the
dynamics of the robot all come from the same expression by automatic differentiation, so they always
agree with each other. The dynamics have the same form for every robot:

$$
\begin{aligned}
&M(q)\,\dot v + h(q, v) \\
&\quad - B(q)\,u - \textstyle\sum_k J_k^\top f_k = 0,
\end{aligned}
$$

where $M$ is the mass matrix, $h$ contains the Coriolis and centrifugal terms, and $B$ says how the
motors act on the robot. $f_k$ are the forces of the robot's own springs, dampers and gravity, and
$J_k$ are the Jacobians of their coordinates with respect to the velocity. For a robot that isn't
made of such elements, this equation can be given directly, as a function.

The numpy, PyTorch and scaly versions of a model aren't written by hand either. They are generated
from the same expression, as explained in [Use a model outside
CasADi](../tutorials/outside.md).

The best place to start is [A first controller](../tutorials/first-controller.md).
