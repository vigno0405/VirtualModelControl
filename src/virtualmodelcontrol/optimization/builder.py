"""What a block adds to: variables, constraints and costs, and the system's compiled functions."""

from __future__ import annotations

from typing import Any

import casadi as ca
import numpy as np

from ..compiler import compile as compile_system
from ..control.output import apply_symbolic, plant_state
from ..control.underactuated import Moving
from ..core.params import Binding, Param, ParamSet
from ..dynamics import compile_dynamics, reads_motors
from ..mechanisms.coordinates.base import Context, Coordinate, walk
from ..mechanisms.coordinates.joints import State
from .nlp import NLP
from .trajectory import Trajectory
from .variables import Variables

OPTS = {"cse": True}


def param_bounds(param: Param) -> tuple[np.ndarray, np.ndarray]:
    """The Param's lower and upper bounds, one entry per entry of its value (column by column)."""
    flat = []
    for bound in param.bounds:
        b = np.asarray(bound, dtype=float)
        flat.append(np.broadcast_to(b.reshape(()) if b.size == 1 else b, param.shape).ravel("F"))
    return flat[0], flat[1]


def literal(name: str) -> str:
    """A Param name as a glob pattern that matches only itself."""
    return "".join(f"[{c}]" if c in "*?[" else c for c in name)


class Builder:
    """Assembles one problem. A Param is a decision variable (``free``), an input of the program
    (``parameters``, set at every solve) or a constant at its current value."""

    def __init__(
        self,
        system: Any,
        params: Any,
        free: list[str],
        parameters: list[str],
        plant: Any = None,
        output: Any = (),
        reads: str | None = None,
        rest: str = "constant",
    ) -> None:
        if reads not in (None, "state", "motors"):
            raise ValueError(f"reads is 'state' or 'motors', not {reads!r}")
        if rest not in ("constant", "moving"):
            raise ValueError(f"rest is 'constant' or 'moving', not {rest!r}")
        self.system = system
        self.plant = system.robot if plant is None else plant
        self.stages = tuple(output)
        self.params = params
        self.free = free
        self.parameters = parameters
        declared = [literal(name) for name in (*free, *parameters)]
        self.compiled = compile_system(system, runtime=declared)
        own = self.plant is system.robot
        if reads == "state" and not own:
            raise ValueError("a controller for other coordinates than the plant's reads its motors")
        self.dynamics = compile_dynamics(self.plant, declared, system.actuation if own else None)
        space = self.plant.model.space
        fewer = own and reads_motors(system.actuation, space)
        self.motors = not own or reads == "motors" or (reads is None and fewer)
        self.moving: Moving | None = None
        self._model = self.dynamics  # the controller's model of the robot, for the moving rest
        if rest == "moving":
            if not (self.motors and reads_motors(system.actuation, system.robot.model.space)):
                raise ValueError(
                    "the moving rest is for the frozen controller of a robot with fewer motors "
                    "than coordinates, which reads the motors"
                )
            if not own:
                self._model = compile_dynamics(system.robot, declared, system.actuation)
            self.moving = Moving(system.actuation, self._model)
        if not own and self.dynamics.n_u != self.compiled.n_motors[1]:
            raise ValueError(
                f"the controller commands {self.compiled.n_motors[1]} motors and the plant "
                f"{self.plant.name!r} has {self.dynamics.n_u}"
            )
        self.variables = Variables()
        self.trajectory: Trajectory | None = None
        self._constraints: list[tuple[str, Any, Any, Any]] = []
        self._costs: list[tuple[str, Any]] = []
        self._outputs: dict[str, Any] = {}
        self._values: dict[int, Any] = {}
        self._free_ids = {id(params[name]) for name in free}
        self._free_shapes: dict[str, tuple[int, ...]] = {}
        self._made_free = False
        self._p_slices: dict[str, slice] = {}
        size = sum(params[name].size for name in parameters)
        self._p = ca.MX.sym("p", size)
        offset = 0
        for name in parameters:
            param = params[name]
            self._p_slices[name] = slice(offset, offset + param.size)
            self._values[id(param)] = self._p[offset : offset + param.size]
            offset += param.size
        self._functions: dict[int, tuple[ca.Function, list[str]]] = {}
        self._p_plant: Any = None

    def command(self, compiled: Any, q: Any, v: Any, z: Any, p: Any, t: Any) -> tuple[Any, Any]:
        """The motor torques of ``compiled`` and the rate of its virtual state at the plant's state
        (q, v): its law, or, if the controller reads the plant's motors (it is for other
        coordinates than the plant's, or the robot has fewer motors than coordinates), the law of
        the motors the plant reports, as a controller in a simulation reads them, then the output
        stages. With the moving rest the motors give the configuration π(θ) and the springs and
        dampers are pulled back through P = ∂π/∂θ."""
        if self.moving is not None:
            qf, vf, P = self._moved(q, v)
            u = self.moving.law(compiled, qf, vf, P, z, p, t)
            zdot = compiled.law(qf, vf, z, p, t)[1]
        elif not self.motors:
            u, zdot = compiled.law(q, v, z, p, t)
        else:
            out = compiled.fast(self._at_motors(q, v, z, p, t))
            u, zdot = out[: compiled.n_u], out[compiled.n_u :]
        u = apply_symbolic(
            self.stages, u, lambda: plant_state(self.dynamics, q, v, self._plant_p(), t)
        )
        return u, zdot

    def stored(self, compiled: Any, q: Any, v: Any, z: Any, p: Any, t: Any) -> Any:
        """The energy [J] of ``compiled`` at the plant's state: stored plus virtual kinetic."""
        if self.moving is not None:
            qf, vf, _ = self._moved(q, v)
            return sum(compiled.energy(qf, vf, z, p, t))
        if not self.motors:
            return sum(compiled.energy(q, v, z, p, t))
        return compiled.fast_energy(self._at_motors(q, v, z, p, t))

    def dissipation(self, compiled: Any, q: Any, v: Any, z: Any, p: Any, t: Any) -> Any:
        """The power [W] that the dampers of ``compiled`` take at the plant's state."""
        if self.moving is not None:
            qf, vf, _ = self._moved(q, v)
            return compiled.power(qf, vf, z, p, t)[1]
        if not self.motors:
            return compiled.power(q, v, z, p, t)[1]
        return compiled.fast_power(self._at_motors(q, v, z, p, t))[3]

    def _moved(self, q: Any, v: Any) -> tuple[Any, Any, Any]:
        """(π(θ), P θ̇, P) for the motors the plant reports, at the moving rest."""
        assert self.moving is not None
        theta, rate = self.dynamics.motors(q, v, self._plant_p())
        if self._model is self.dynamics:
            model_p = self._plant_p()
        else:
            model_p = self.pack(self._model.params, self._model.live)
        return self.moving.symbolic(theta, rate, model_p)

    def _at_motors(self, q: Any, v: Any, z: Any, p: Any, t: Any) -> Any:
        """The controller's packed inputs [θ, θ̇, z, p, t] at the plant's state."""
        theta, rate = self.dynamics.motors(q, v, self._plant_p())
        return ca.vertcat(theta, rate, z, p, t)

    def _plant_p(self) -> Any:
        """The plant's live Params, packed, as the plan sees them."""
        if self._p_plant is None:
            self._p_plant = self.pack(self.dynamics.params, self.dynamics.live)
        return self._p_plant

    def value(self, param: Param) -> Any:
        """The Param as a column: a decision variable, an input or a constant."""
        if id(param) in self._free_ids:
            self.make_free()
        if id(param) in self._values:
            return self._values[id(param)]
        return ca.DM(param.value.ravel(order="F"))

    def make_free(self) -> None:
        """Create the decision variables of the free Params, in the order they were declared."""
        if self._made_free:
            return
        self._made_free = True
        for name in self.free:
            param = self.params[name]
            shape = param.shape
            lower, upper = param_bounds(param)
            self._values[id(param)] = self.variables.add(
                f"param:{name}",
                param.size,
                lower,
                upper,
                param.value.ravel(order="F"),
                param.scale,
            )
            self._free_shapes[name] = shape

    def pack(self, params: Any, live: list[str]) -> Any:
        """The vector ``p`` of a compiled function: its live Params, in its order."""
        parts = [self.value(params[name]) for name in live]
        return ca.vertcat(*parts) if parts else ca.DM.zeros(0, 1)

    def constrain(self, name: str, expr: Any, lower: Any, upper: Any) -> None:
        """Add the rows ``lower ≤ expr ≤ upper`` as a group called ``name``."""
        if any(name == existing for existing, *_ in self._constraints):
            raise ValueError(f"a constraint group named {name!r} already exists; rename the term")
        self._constraints.append((name, expr, lower, upper))

    def cost(self, name: str, expr: Any) -> None:
        """Add a term ``expr`` (a scalar) to the cost, under ``name``."""
        self._costs.append((name, expr))

    def output(self, name: str, expr: Any) -> None:
        """Make ``expr`` available as a function of (x, p) after the solve."""
        self._outputs[name] = expr

    def evaluate(
        self, coord: Coordinate, qs: list[Any], vs: list[Any], ts: list[Any]
    ) -> tuple[list[Any], list[Any]]:
        """Value and rate of a coordinate at the given nodes and times (numbers or expressions)."""
        fn, live = self._coordinate(coord)
        p = self.pack(self.params, live)
        ys, yds = [], []
        for q, v, t in zip(qs, vs, ts, strict=True):
            y, yd = fn(q, v, p, t)
            ys.append(y)
            yds.append(yd)
        return ys, yds

    def _coordinate(self, coord: Coordinate) -> tuple[ca.Function, list[str]]:
        """y(q, v, p, t) and ẏ of a coordinate, built once."""
        key = id(coord)
        if key not in self._functions:
            if any(isinstance(node, State) for node in walk(coord)):
                raise ValueError(
                    "a task coordinate can depend on the robot, the Params and time only, "
                    "not on a controller's virtual states"
                )
            space = self.plant.model.space
            q, v, t = ca.SX.sym("q", space.nq), ca.SX.sym("v", space.nv), ca.SX.sym("t")
            params = self.params
            if self.plant is not self.system.robot:  # a site of the plant: its Params are constants
                params = ParamSet()
                for name, param in self.params.items():
                    params.add(param, name)
                params.merge(self.dynamics.params, "plant")
            binding = Binding(params, [*self.free, *self.parameters])
            y = Context(q, binding, t=t).value(coord)
            Jq = ca.mtimes(ca.jacobian(y, q), space.velocity_map(q))
            yd = ca.mtimes(Jq, v) + ca.jacobian(y, t)
            fn = ca.Function("coordinate", [q, v, binding.p, t], [y, yd], OPTS)
            self._functions[key] = (fn, binding.live)
        return self._functions[key]

    def finish(self) -> NLP:
        """The program: variables, parameters, cost and constraints, as built."""
        if self.trajectory is None:
            raise ValueError(
                "add a Collocation, Shooting, QuasiStatic or Equilibrium to the problem before "
                "solving it"
            )
        self.make_free()
        variables = self.variables
        rows: dict[str, slice] = {}
        g, lbg, ubg, start = [], [], [], 0
        for name, expr, lower, upper in self._constraints:
            n = int(expr.shape[0])
            g.append(expr)
            lbg.append(np.broadcast_to(np.asarray(lower, dtype=float), n))
            ubg.append(np.broadcast_to(np.asarray(upper, dtype=float), n))
            rows[name] = slice(start, start + n)
            start += n
        x, p = variables.x, self._p
        f = sum((expr for _, expr in self._costs), ca.MX(0))
        names = [name for name, _ in self._costs]
        outputs = {name: ca.Function(name, [x, p], [expr]) for name, expr in self._outputs.items()}
        return NLP(
            x=x,
            p=p,
            f=f,
            g=ca.vertcat(*g),
            lbx=variables.lower,
            ubx=variables.upper,
            x0=variables.init,
            lbg=np.concatenate(lbg),
            ubg=np.concatenate(ubg),
            variables=variables,
            constraints=rows,
            costs=ca.Function("costs", [x, p], [expr for _, expr in self._costs]),
            cost_names=names,
            outputs=outputs,
            free=dict(self._free_shapes),
            parameters=dict(self._p_slices),
            trajectory=self.trajectory,
        )
