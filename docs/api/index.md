---
keywords: reference, classes, functions, modules
---

# API

Scripts start with `import virtualmodelcontrol as vmc`: the classes and functions of the
tutorials, and the modules `vmc.sim`, `vmc.viz` and the others below, are available from there.
The robot templates are the one exception: import them as
`from virtualmodelcontrol.robots import helyx` (or `adapt`, `bimanual`, `planar`, `turtle`, `ur5`).
To find a class or a function, press `/` and type its name. The modules, from the bottom layer
up:

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:
   :nosignatures:

   ~virtualmodelcontrol.core
   ~virtualmodelcontrol.math
   ~virtualmodelcontrol.mechanisms
   ~virtualmodelcontrol.models
   ~virtualmodelcontrol.system
   ~virtualmodelcontrol.compiler
   ~virtualmodelcontrol.dynamics
   ~virtualmodelcontrol.control
   ~virtualmodelcontrol.sim
   ~virtualmodelcontrol.estimation
   ~virtualmodelcontrol.identification
   ~virtualmodelcontrol.learning
   ~virtualmodelcontrol.adaptation
   ~virtualmodelcontrol.optimization
   ~virtualmodelcontrol.grasp
   ~virtualmodelcontrol.hardware
   ~virtualmodelcontrol.viz
   ~virtualmodelcontrol.robots
   ~virtualmodelcontrol.config
   ~virtualmodelcontrol.testing
```
