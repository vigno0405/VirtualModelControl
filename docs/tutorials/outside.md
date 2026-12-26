---
file_format: mystnb
kernelspec:
  name: python3
keywords: numpy, PyTorch, scaly, export, network, C code
---

# Use a model outside CasADi

Everything in this library is a CasADi function: the kinematics of a robot, its dynamics, the law of
a controller. Sometimes one of them is needed where CasADi is not available. It may be a small
computer that has only numpy, a neural network in PyTorch that is trained through the model, or the
code of another group.

For these cases the library can write a model as plain Python, for numpy or for PyTorch. The code is
generated from the same expressions, so it gives the same numbers. It can also rebuild a model in
[scaly](https://github.com/PREDICT-EPFL/scaly), which compiles it to C.

```{code-cell} python
:tags: [remove-cell]
import docs_setup
from myst_nb import glue
```

## A model as numpy code

Ask `Kinematics.functions` for the numpy version with `backend="numpy"`. The arguments and the
results are the same as those of the CasADi function. Here they are the position, the rotation, the
Jacobians and the Hessian of the tip of a soft arm:

```{code-cell} python
import numpy as np
import virtualmodelcontrol as vmc
from virtualmodelcontrol.robots import helyx

arm = helyx.add_dynamics(helyx.arm("145-290-290"))
kin = vmc.Kinematics(arm)
tip = kin.functions(1.0, backend="numpy")  # the end of the arm, s = 1
reference = kin.functions(1.0)  # CasADi's

q = np.random.default_rng(0).normal(size=9) * 0.004
position, rotation, J, Jw, H = tip(q)
print(position, J.shape, H.shape)
```

```{code-cell} python
:tags: [remove-cell]
gap = max(np.abs(np.asarray(a) - np.array(b).reshape(np.shape(a))).max()
          for a, b in zip(tip(q), reference(q), strict=True))
lines = tip.source.count("\n")
assert gap < 1e-14 and lines > 1000 and "casadi" not in tip.source.lower().split("def ")[1]
assert np.allclose(H.reshape(3, 9, 9), kin.hessian(q, 1.0), rtol=0, atol=1e-12)
assert all(np.shape(a)[0] == 1000 for a in tip(np.tile(q, (1000, 1))))  # a batch
glue("bound", 1e-14, display=False)
glue("lines", lines, display=False)
```

```{code-cell} python
:tags: [remove-cell]
import time


def per_call(fn, arg, repeat=100):  # [s]
    fn(arg)
    start = time.perf_counter()
    for _ in range(repeat):
        fn(arg)
    return (time.perf_counter() - start) / repeat


casadi_call, numpy_call = per_call(reference, q), per_call(tip, q)
batch = next(n for n in (10, 30, 100, 300, 1000, 3000)
             if per_call(tip, np.tile(q, (n, 1)), 10) / n < casadi_call)
assert numpy_call > 2 * casadi_call  # for one input CasADi is faster
glue("slow", numpy_call / casadi_call, display=False)
glue("batch", batch, display=False)
```

The results agree with CasADi to better than {glue:text}`bound:.0e`, because the code does the same
operations in the same order. The code is in `tip.source`. It has {glue:text}`lines` lines, one for
each operation, and it imports only numpy. These are the first ones:

```{code-cell} python
body = tip.source.split("def kinematics")[1].splitlines()
print("def kinematics" + "\n".join(body[:14]))
```

One detail to remember is that the Hessian comes with its three coordinates stacked, with shape
`(27, 9)`. `H.reshape(3, 9, 9)` is the same as `kin.hessian` in the [kinematics
tutorial](kinematics.md).

Many configurations can also be computed in one call. Any extra dimension at the beginning is a
batch, so if `Q` has shape `(1000, 9)`, `tip(Q)` returns arrays whose first dimension is 1000.

## Take the code away

To use the model somewhere else, it is enough to copy this text. This can be tested. The code below
writes it to a file, and runs it in a separate Python where CasADi is blocked on purpose:

```{code-cell} python
import pathlib
import subprocess
import sys
import tempfile

folder = pathlib.Path(tempfile.mkdtemp())
(folder / "tip.py").write_text(tip.source)
np.save(folder / "q.npy", q)
program = f"""
import sys
sys.modules["casadi"] = None  # any import of casadi fails
import numpy as np
sys.path.insert(0, {str(folder)!r})
import tip
print(repr(tip.kinematics(np.load({str(folder / "q.npy")!r}))[0].tolist()))
"""
run = subprocess.run([sys.executable, "-I", "-c", program],
                     capture_output=True, text=True)
print(np.array(eval(run.stdout)), run.stderr[-200:])
```

```{code-cell} python
:tags: [remove-cell]
assert run.returncode == 0, run.stderr
assert np.allclose(eval(run.stdout), position, rtol=0, atol=1e-15)
```

## A controller as numpy code

A compiled controller can be exported in the same way, with `compiled.export("numpy")`. The function
for a control loop is called `fast`. It takes one vector with the angles and the speeds of the
motors, the virtual state, the live Params and the time. It returns the torques of the motors,
followed by the rate of change of the virtual state.

The example is the arm with three joints and two motors of [the underactuated
tutorial](underactuated.md), held at a goal by a spring and a damper. The code computes one step in
numpy, and compares it with the controller of that tutorial that needs only the angles of the
motors:

```{code-cell} python
from virtualmodelcontrol.control import underactuated as ua
from virtualmodelcontrol.robots import planar

link = planar.add_dynamics(planar.arm("three-link"))
ctrl = vmc.Mechanism("ctrl")
end = link.point("tip")
ctrl.add("reach", vmc.LinearSpring(end - [0.45, 0.15, 0.0], 150.0))
ctrl.add("damp", vmc.LinearDamper(end, 25.0))
ctrl.add("gravity", vmc.GravityCompensation(link))
compiled = vmc.compile(vmc.VirtualMechanismSystem(link, ctrl))
law = compiled.export("numpy").fast  # no CasADi from here on

theta, rate, t = np.array([0.3, 0.5]), np.array([0.1, -0.2]), 0.0
# the state, the live Params and the time (no virtual state here)
x = np.concatenate([theta, rate, compiled.live_values(), [t]])
u = law(x)[: compiled.n_u]  # [N·m]: the first n_u outputs, one per motor

frozen = ua.controller(compiled, "frozen")
reading = vmc.Signals(t, motor_position=theta, motor_velocity=rate)
frozen.reset(t, reading)
print(u, frozen.step(t, reading)["law_torque"])
```

```{code-cell} python
:tags: [remove-cell]
assert np.allclose(u, frozen.step(0.01, reading)["law_torque"], rtol=1e-12, atol=1e-12)
assert np.abs(u).max() > 0.1
```

The two agree. The control loop calls `law(x)` once per period, and needs nothing else from the
library.

## PyTorch

With `backend="torch"` the code uses torch tensors. PyTorch can then differentiate through the
model, and compute many states at once. This needs PyTorch, which is installed with
`pip install virtualmodelcontrol[torch]`. This example computes the accelerations of the soft arm
for 64 states, and their derivatives:

```python
import torch

dynamics = vmc.compile_dynamics(arm)
model = dynamics.export("torch")  # forward, residual, mass, ...
p = torch.as_tensor(dynamics.live_values())
# a batch of 64 states
q_batch = torch.zeros(64, 9, dtype=torch.float64, requires_grad=True)
v_batch = torch.zeros_like(q_batch)
u_batch = torch.zeros_like(q_batch)
acceleration = model.forward(q_batch, v_batch, u_batch, p, 0.0)  # (64, 9)
acceleration.sum().backward()  # d(acceleration)/dq, from the same graph
```

The tests compare these values and their derivatives with CasADi, and they agree to $10^{-10}$ of
the largest entry or better. The accelerations of the soft arm are the exception, with a tolerance
of $10^{-9}$. The `sin` and `cos` of PyTorch differ from the usual ones in the last digit, and the
mass matrix of this arm amplifies the difference.

To train a model of the library with PyTorch, there is a shorter way. `vmc.learning.TorchFunction`
makes any CasADi function differentiable in PyTorch without generating code, as explained in [Learn
the dynamics](learn-dynamics.md).

## Scaly

[scaly](https://github.com/PREDICT-EPFL/scaly) is a compiler for optimal control. It differentiates
expression graphs, writes them as C and builds solvers around them. With `backend="scaly"` a model
becomes a scaly function, rebuilt operation by operation from the CasADi one. This needs Python 3.12
or newer and a C compiler, and scaly is installed with `pip install virtualmodelcontrol[scaly]`.
The first call of a function compiles it: a few seconds for a controller of the hand, about ten for
the dynamics of the soft arm. Later calls run the compiled code. This example uses the controller of
the arm above:

```python
from pathlib import Path

import scaly as sc
from scaly.codegen import write_module

law = compiled.export("scaly").fast  # law, energy, power, ... as well
u = law(x)[: compiled.n_u]
du_dx = sc.jacobian(law, "out", "x")(x)  # the derivative, by scaly
# generated/fast.c, with CasADi's calling convention
write_module(law, Path("generated"), casadi=True)
```

The C file needs nothing else. Built as a library, with
`cc -O2 -fPIC -shared generated/fast.c -lm -o libfast.so`, it is loaded by
`casadi.external("fast", "libfast.so")`, also on Python 3.10, where scaly cannot be installed.

The tests compare the values and the derivatives with CasADi, as for PyTorch. A few things differ:

- **Branches and kinks.** scaly 0.1 has no comparisons and no `if_else`, and it can't differentiate
  `fmax`, `fmin` or `fabs`. The library writes them with exact tests, so the values are those of
  CasADi, and so are the derivatives at the kinks. An `if_else` keeps only the branch taken, and so
  does its derivative in forward mode (`sc.jacobian`). In reverse mode (`sc.gradient` and the
  Hessians) a branch not taken is still differentiated. If it is singular there, as in the energy of
  a `TanhSpring` without stiffness, the derivative is `nan` where CasADi's is zero.
- **One state per call.** There are no batch dimensions. `sc.vmap` maps a function over many states.
- **A young library.** scaly changes its interface between minor versions, so the library asks for
  0.1 (`scaly<0.2`).

## Good to know

- **It is portable, not fast.** The generated code is a long list of Python instructions. For a
  single input, CasADi is about {glue:text}`slow:.0f` times faster (measured here, with the
  kinematics of the arm). With many inputs together numpy catches up, and it is faster from a batch
  of {glue:text}`batch`.
- **Almost everything can be exported.** It works for anything made of CasADi's scalar operations,
  and this includes all the models and controllers of the library. It doesn't work for a function
  that calls external code. If an operation can't be translated, the error says which one.
- **The Params.** The kinematics contain the values that the Params had at the export, so export
  again after changing one. The dynamics and the controllers take the live Params as an argument.
- **Types.** numpy always uses float64. The torch code uses the type and the device of its
  arguments.
- **Branches.** An `if_else` becomes a `where`, which computes both branches. If the unused branch
  is not a valid number, the gradient in PyTorch becomes `nan`, so keep both branches finite.
