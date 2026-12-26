"""SafetyFilter: keeps barriers by changing the numbers of the virtual mechanism."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike

from ..control import StateController, VMCController
from ..core.params import Binding, ParamSet
from ..core.signals import Signals
from ..mechanisms import Mechanism
from ..system import VirtualMechanismSystem
from .barriers import Barrier
from .model import NAME, Model, barrier_mechanism, state_reader
from .nearest import nearest

SOFT = 1e-7  # a miss costs 1/SOFT times as much as the change of the Params that would mend it
BLIND = 1e-12  # a barrier that needs a change of 1/BLIND typical sizes is out of reach
NEARLY = 1 - 1e-4  # the part of what the bounds allow that a barrier may ask for: the last bit
# would push to their bounds also the Params that hardly matter
ROUNDING = 1e-5  # a miss below this part of the condition's own terms is not reported
PASSES, SHORTER, SETTLED = 4, 6, 1e-3  # a step starts from the last choice: few are enough


@dataclass
class FilterStatus:
    """What the filter did at its last step.

    ``holding`` names the barriers that hold the tuned Params away from their nominal values: none
    when the controller runs as designed. ``missed`` tells by how much a barrier's condition could
    not be kept, because of the Params' bounds, of another barrier, or because the tuned elements
    do not reach the robot there: in the unit of the quantity for a barrier on a torque or on the
    power, per second for one on a speed or an energy, per second squared for one on a distance.
    ``power`` [W] is what the change of the Params adds to the energy of the virtual mechanism.
    ``solved`` is false when the search stopped before the nearest values: the next step goes on.
    """

    holding: list[str] = field(default_factory=list)
    missed: dict[str, float] = field(default_factory=dict)
    power: float = 0.0
    solved: bool = True


class SafetyFilter:
    """Runs a controller and keeps ``barriers`` by changing the Params of its virtual mechanism.

    The torques are always those of the springs, dampers and sources, with the numbers they have at
    that moment: the filter never touches a torque. Used in place of the controller::

        controller = SafetyFilter(
            VMCController(compiled),
            {"wall": Barrier(gap, minimum=0.02)},
            tune=["ctrl.push.strength"],
        )

    ``tune`` names the live Params of the virtual mechanism that the filter may change: names, or
    patterns, which leave out the Params that a barrier reads (an obstacle's center). As a dict it
    also gives the typical size of each, which tells how to share a change between Params of
    different units; by default it is the Param's ``scale``.

    At each step the filter predicts the motion with the dynamics of the robot, and takes the values
    nearest to the nominal ones, inside the Params' ``bounds``, for which every barrier holds. They
    are the nominal values themselves when no barrier is at risk. The answer is exact when the
    torques are linear in the tuned Params (a strength, a stiffness, a gate) and takes a few passes
    otherwise (the goal of a saturating spring). When the barriers cannot all hold, each is missed
    a little, one with a larger ``weight`` less, and ``status`` tells it.

    ``set`` changes the nominal values, the goals, and the barriers' own Params
    (``safety.<barrier>.<param>``, when they match ``runtime``). A Param that a barrier shares with
    the controller keeps the controller's name, and one ``set`` changes it for both. ``tuned`` holds
    the values in use.

    ``step`` [s] is how long a command is held. ``robot`` is the model that predicts the motion, by
    default the controller's: give one without weight if the real arm compensates it itself.
    ``read(meas)`` returns the state (q, v); by default it comes from the motors, or from
    ``meas["q"]`` and ``meas["v"]`` when the robot has fewer motors than coordinates, or from the
    ``read`` of a ``StateController``. Schedules, swaps and tanks go around the filter. Output
    stages of the controller act after it, and it does not know them.
    """

    def __init__(
        self,
        controller: VMCController,
        barriers: Mapping[str, Barrier],
        tune: str | Iterable[str] | Mapping[str, ArrayLike],
        *,
        step: float = 1e-3,
        runtime: Iterable[str] = (),
        robot: Mechanism | None = None,
        read: Callable[[Signals], tuple[Any, Any]] | None = None,
    ) -> None:
        if not isinstance(controller, VMCController):
            hint = (
                "to correct the torques of a robot, as before 3.6, use TorqueFilter"
                if isinstance(controller, Mechanism)
                else "schedules, swaps and tanks go around the filter"
            )
            raise TypeError(
                f"a SafetyFilter runs a VMCController or a StateController, got "
                f"{type(controller).__name__}: {hint}"
            )
        if not step > 0.0:
            raise ValueError(f"step is how long a command is held [s], got {step}")
        compiled = controller.compiled
        self.controller, self.barriers, self.period = controller, dict(barriers), float(step)
        self.robot = compiled.system.robot if robot is None else robot
        system = VirtualMechanismSystem(self.robot, barrier_mechanism(self.robot, self.barriers))
        if robot is None:
            system.actuation = compiled.system.actuation
        self._share_params(system, tuple(runtime))
        self._tuned = {name: compiled.live_slices()[name] for name in self._chosen(tune)}
        entries = np.arange(controller.params.size)
        self._at = np.concatenate([entries[where] for where in self._tuned.values()])
        self._size = self._sizes(tune)
        bounds = [compiled.params[name].bounds for name in self._tuned]
        self._low = self._entries(low for low, _ in bounds)
        self._high = self._entries(high for _, high in bounds)
        self._build(
            Model(
                self.robot,
                system.actuation,
                self.barriers,
                self._binding,
                self.period,
                self._binding.p[self._at.tolist()],
            )
        )
        if read is not None:
            self._read = read
        elif isinstance(controller, StateController):
            self._read = controller.read
        else:
            self._read = state_reader(self.robot, system.actuation, self._binding, self._live)
        self.nominal = controller.params[self._at]
        self._forget()

    # What the filter may change, and what may change in it

    def _share_params(self, system: VirtualMechanismSystem, runtime: tuple[str, ...]) -> None:
        """One vector for the live Params of the controller, then those that only the barriers (or
        the filter's own model of the robot) have."""
        theirs, params, read = self.controller.compiled, ParamSet(), ParamSet()
        read.merge(system.virtual.params, NAME)
        params.merge(theirs.params)
        params.merge(read)
        if self.robot is not theirs.system.robot:
            for more in (self.robot.params, system.actuation.params):
                params.merge(more, f"{NAME}.robot")
        own = [name for name in params.select(runtime, ["stage"]) if name not in theirs.params]
        self._binding, self._own = Binding(params, [*theirs.live, *own]), {}
        self._read_by_barriers = {id(param) for param in read.values()}
        offset = 0
        for name in own:
            self._own[name] = slice(offset, offset + params[name].size)
            offset += params[name].size
        self._extra = params.vector(own)

    def _live(self) -> np.ndarray:
        return np.concatenate([self.controller.params, self._extra])

    def _chosen(self, tune: Any) -> list[str]:
        """The names of the Params to tune, in the order of the controller's live Params."""
        compiled, virtual = self.controller.compiled, ParamSet()
        for name, param in compiled.params.by_name().items():
            if not compiled.params.name_of(param).startswith(f"{compiled.system.robot.name}."):
                virtual.add(param, name)
        found: list[str] = []
        for pattern in [tune] if isinstance(tune, str) else list(tune):
            names = virtual.select([pattern])
            if pattern not in virtual.by_name():
                names = [n for n in names if id(virtual[n]) not in self._read_by_barriers]
            if not names:
                raise ValueError(
                    f"tune: {pattern!r} finds no Param of the virtual mechanism to change; it has "
                    f"{list(virtual)}"
                )
            found += names
        if not found:
            raise ValueError("tune: name at least one Param that the filter may change")
        fixed = [name for name in dict.fromkeys(found) if name not in compiled.live]
        if fixed:
            raise ValueError(
                f"tune: {fixed} cannot change while running: compile with runtime={fixed}"
            )
        return [name for name in compiled.live if name in found]

    def _entries(self, values: Iterable[Any]) -> np.ndarray:
        """One number per entry of the tuned Params, from one value (or array) per Param."""
        parts = []
        for name, value in zip(self._tuned, values, strict=True):
            shape = self.controller.compiled.params[name].shape
            parts.append(np.broadcast_to(np.asarray(value, dtype=float), shape).ravel(order="F"))
        return np.concatenate(parts)

    def _sizes(self, tune: Any) -> np.ndarray:
        params = self.controller.compiled.params
        sizes: dict[str, Any] = {name: params[name].scale for name in self._tuned}
        if isinstance(tune, Mapping):
            for pattern, size in tune.items():
                sizes.update({name: size for name in params.select([pattern]) if name in sizes})
        out = self._entries(sizes.values())
        if not np.all((out > 0.0) & np.isfinite(out)):
            raise ValueError("tune: the typical size of a Param is a positive number")
        return out

    # The prediction

    def _build(self, model: Model) -> None:
        """``law``: the controller's torques and energy, with their slopes by the tuned Params.
        ``motion``: the dynamics and the conditions on the acceleration. ``choice``: the conditions
        on what the Params decide at once (torques, energy), with their slopes."""
        controller, options = self.controller, {"cse": True}
        space, n_u = self.robot.space, model.n_u
        x = ca.SX.sym("x", controller._fast.size1_in(0))
        self._in_x = x.numel() - 1 - controller.params.size + self._at
        self._in_state = space.nq + space.nv + self._at
        theta = x[self._in_x.tolist()]
        u, E = controller._fast(x)[:n_u], controller._fast_energy(x)
        U, slope = ca.jacobian(u, theta), ca.jacobian(E, theta)
        self._law = ca.Function("law", [x], [_flat(u, U, E, slope)], options)

        self._slices, chosen = model.slices, model.chosen
        self._moves, self._direct = np.flatnonzero(~model.direct), np.flatnonzero(model.direct)
        C, c0 = model.C[self._moves.tolist(), :], model.c0[self._moves.tolist()]
        self._braked = np.where(model.braked[self._moves], 1.0, 0.0)  # of the rows of C
        mass = model.mass if model.braked.any() else ca.SX.zeros(space.nv, space.nv)
        motion = _flat(model.M, model.r, model.B, C, c0, model.weights, mass)
        self._motion = ca.Function("motion", [model.x], [motion], options)
        g, args = model.condition[self._direct.tolist()], [model.x, model.u, model.energy]
        by_u, by_E, by_p = (ca.jacobian(g, y) for y in (model.u, model.energy[0], chosen))
        self._choice = ca.Function("choice", args, [_flat(g, by_u, by_E, by_p)], options)
        self._margins = ca.Function("margins", args, [model.h], options)

        decided = ca.vertcat(model.u, model.energy[0], chosen)
        self._even = not ca.depends_on(ca.vertcat(U, slope), theta)  # the law, in the tuned Params
        self._linear = (
            self._even
            and not model.braked.any()
            and not ca.depends_on(ca.horzcat(by_u, by_E, by_p), decided)
        )

    def _predict(self, x: np.ndarray, state: np.ndarray, before: float) -> _Conditions:
        """The conditions at the inputs ``x`` of the law and the ``state`` (q, v, p, t) of the
        filter, with ``before`` the energy [J] that the Params of the last step give here."""
        nv, nu, m = self.robot.space.nv, self.controller.compiled.n_u, self._moves.size
        out = np.asarray(self._motion(state)).ravel()
        if not np.isfinite(out).all():
            raise ValueError("the state holds NaN or infinity: the filter cannot predict from it")
        sizes = [nv * nv, nv, nv * nu, m * nv, m, m + self._direct.size]
        M, r, B, C, c0, weights, mass = np.split(out, np.cumsum(sizes))
        drive = np.column_stack([B.reshape(nu, nv).T, -r])
        accelerate = np.linalg.solve(M.reshape(nv, nv).T, drive)
        return _Conditions(
            self, x, state, before, accelerate, C.reshape(nv, m).T, c0, weights, mass
        )

    # Running

    def _forget(self) -> None:
        """The tuned Params are at their nominal values, and nothing is known of the past."""
        self._use(self.nominal)
        self._held: list[int] = []
        n_u = self.controller.compiled.n_u
        self._decided: tuple[np.ndarray, np.ndarray] = (np.zeros(n_u), np.zeros(2))
        self.status = FilterStatus()

    def _use(self, theta: np.ndarray) -> None:
        params = self.controller.params.copy()
        params[self._at] = theta
        self.controller.params, self._used = params, theta.copy()

    def reset(self, t: float, meas: Signals | None = None, z0: ArrayLike | None = None) -> None:
        """Restart the controller at time ``t`` [s], the tuned Params at their nominal values."""
        self._forget()
        self.controller.reset(t, meas, z0)

    def step(self, t: float, meas: Signals) -> Signals:
        """One control step at time ``t`` [s]: chooses the tuned Params, then runs the
        controller."""
        self.controller.look(t, meas)
        x, (q, v) = self.controller.inputs(), self._read(meas)
        assert x is not None
        state = np.concatenate([q, v, self._live(), x[-1:]])
        x[self._in_x] = self._used
        before = float(self.controller._fast_energy(x))
        self._use(self._choose(self._predict(x, state, before)))
        return self.controller.step(t, meas)

    def _choose(self, conditions: _Conditions) -> np.ndarray:
        """The tuned Params nearest to the nominal ones that keep the barriers."""
        nominal = self.nominal
        here = conditions.at(nominal)
        if here.c.min() >= 0.0:
            self._held = []
            return self._chose(conditions, here, np.zeros(here.c.size), True)
        if self._linear:
            theta, force, solved = self._program(here, conditions.weights)
            return self._chose(conditions, here.moved(theta), force, solved)
        reach = here.reach(self._size)
        if self._held:  # start from the last choice, which is near
            here = conditions.at(np.clip(self._used, self._low, self._high))
        for _ in range(PASSES):
            theta, force, solved = self._program(here, conditions.weights)
            reach = np.maximum(reach, here.reach(self._size))
            there = self._along(conditions, here, theta - here.theta, reach)
            move, here = np.abs((there.theta - here.theta) / self._size).max(), there
            if move <= SETTLED * (1.0 + np.abs(here.theta / self._size).max()):
                break
        else:
            solved = False
        return self._chose(conditions, here, force, solved)

    def _along(
        self, conditions: _Conditions, here: _Point, move: np.ndarray, reach: np.ndarray
    ) -> _Point:
        """The best point along a ``move``: the whole of it where the conditions are nearly linear,
        shorter where they are not (a spring that saturates hardly feels its goal, far from it, and
        the slope there asks for too much). ``reach`` is what each condition was seen to feel."""
        felt = reach > 0.0
        give = SOFT * reach[felt] ** 2 / conditions.weights[felt]

        def cost(point: _Point) -> float:
            change = (point.theta - self.nominal) / self._size
            return float(change @ change + (np.minimum(point.c[felt], 0.0) ** 2 / give).sum())

        best, least = here, cost(here)
        for k in range(SHORTER):
            there = conditions.at(here.theta + 0.25**k * move)
            now = cost(there)
            if now <= least:
                best, least = there, now
                error = np.abs(there.c - here.c - 0.25**k * here.J @ move)[felt] / reach[felt]
                if error.max(initial=0.0) <= 0.1 * np.linalg.norm(0.25**k * move / self._size):
                    break
            elif best is not here:
                break
        return best

    def _program(self, at: _Point, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """The nearest Params that keep the conditions as they are, linear, around a point. Each
        condition gives in proportion to what the Params can do for it."""
        reach = at.reach(self._size)
        blind = reach <= BLIND * np.abs(at.c)
        give = np.where(blind, 1.0, SOFT * reach**2 / weights)
        rows = np.where(blind[:, None], 0.0, at.J)
        metric, low, high = np.diag(self._size**2), self._low, self._high
        best = np.where(rows > 0.0, high, np.where(rows < 0.0, low, 0.0))
        start = rows @ self.nominal
        most = start + NEARLY * ((rows * best).sum(axis=1) - start)
        least = np.where(blind, -np.inf, np.minimum(rows @ at.theta - at.c, most))
        found = nearest(self.nominal, rows, least, metric, low, high, give, self._held)
        self._held = found.held
        return found.x, found.force, found.solved

    def _chose(
        self, conditions: _Conditions, at: _Point, force: np.ndarray, solved: bool
    ) -> np.ndarray:
        """Notes the choice in ``status``."""
        terms = np.abs(at.c) + np.abs(at.J) @ np.abs(at.theta - self.nominal)
        missed = np.where(-at.c > ROUNDING * terms, -at.c, 0.0)
        energy = np.array([at.energy, conditions.before])
        self._decided = at.u, energy
        self.status = FilterStatus(
            holding=[name for name, k in self._slices.items() if force[k].max() > 0.0],
            missed={n: float(missed[k].max()) for n, k in self._slices.items() if missed[k].any()},
            power=float(energy[0] - energy[1]) / self.period,
            solved=solved,
        )
        return at.theta

    # What the controller offers, with the filter's own Params

    @property
    def tuned(self) -> dict[str, np.ndarray]:
        """The values of the tuned Params in use, each in the Param's shape."""
        live = self.controller.live_params()
        return {name: live[name] for name in self._tuned}

    def set(self, values: Mapping[str, ArrayLike] | None = None, **kwargs: ArrayLike) -> float:
        """Change live Params at once: those of the controller, with the nominal values of the
        tuned ones, and those of the barriers. Returns the jump of the controller's energy [J]."""
        theirs, extra = self._sorted({**(values or {}), **kwargs})
        jump = self.controller.set(theirs)
        self._extra, nominal, offset = extra, self.nominal.copy(), 0
        for name, where in self._tuned.items():
            size = where.stop - where.start
            if name in theirs:
                nominal[offset : offset + size] = self.controller.params[where]
            offset += size
        self.nominal = nominal
        return jump

    def jump(self, values: Mapping[str, ArrayLike] | None = None, **kwargs: ArrayLike) -> float:
        """The jump of the controller's energy [J] that ``set`` would give, changing nothing."""
        return self.controller.jump(self._sorted({**(values or {}), **kwargs})[0])

    def live_params(self) -> dict[str, np.ndarray]:
        """The live Params of the controller, with the tuned ones as they are now, and those of
        the barriers, each in the Param's shape."""
        params = self._binding.params
        own = {
            name: np.reshape(self._extra[where], params[name].shape, order="F").copy()
            for name, where in self._own.items()
        }
        return {**self.controller.live_params(), **own}

    def _sorted(self, values: Mapping[str, ArrayLike]) -> tuple[dict[str, Any], np.ndarray]:
        """``values`` as those of the controller and the vector of the filter's own Params."""
        theirs, extra = {}, self._extra.copy()
        for name, value in values.items():
            if name in self._own:
                if np.size(value) != self._binding.params[name].size:
                    raise ValueError(f"{name!r} has {self._binding.params[name].size} entries")
                extra[self._own[name]] = np.ravel(np.asarray(value, dtype=float), order="F")
            elif name.startswith(f"{NAME}."):
                raise KeyError(
                    f"{name!r} is not a live Param here: make the filter with runtime=[{name!r}] "
                    f"to change it while running; live now: {list(self._own)}"
                )
            else:
                theirs[name] = value
        return theirs, extra

    def margins(self, q: ArrayLike, v: ArrayLike, t: float = 0.0) -> dict[str, np.ndarray]:
        """Each barrier's margins h at a state: positive where it holds. Those on what the filter
        chooses (a torque, the power) are the margins of its last choice."""
        state = np.concatenate([q, v, self._live(), [t]])
        h = np.array(self._margins(state, *self._decided)).ravel()
        return {name: h[where] for name, where in self._slices.items()}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or "controller" not in self.__dict__:  # copy and pickle ask early
            raise AttributeError(name)
        return getattr(self.controller, name)


class _Point(NamedTuple):
    """The conditions c ≥ 0 at some tuned Params ``theta``, and what they come from: the torques u
    and the energy of the virtual mechanism; J, U and ``slope`` are the slopes of the three."""

    theta: np.ndarray
    c: np.ndarray
    J: np.ndarray
    u: np.ndarray
    U: np.ndarray
    energy: float
    slope: np.ndarray

    def reach(self, size: np.ndarray) -> np.ndarray:
        """How much each condition feels a change of the tuned Params, by their typical sizes."""
        return np.asarray(np.linalg.norm(self.J * size, axis=1))

    def moved(self, theta: np.ndarray) -> _Point:
        """The same at other Params, for conditions that are linear in them."""
        move = theta - self.theta
        c, u = self.c + self.J @ move, self.u + self.U @ move
        return self._replace(theta=theta, c=c, u=u, energy=self.energy + float(self.slope @ move))


class _Conditions:
    """The conditions of one step as a function of the tuned Params: C a + c₀ ≥ 0 for those on the
    motion, with the acceleration a that the torques give, and those of ``choice``."""

    def __init__(
        self,
        owner: SafetyFilter,
        x: np.ndarray,
        state: np.ndarray,
        before: float,
        accelerate: np.ndarray,
        C: np.ndarray,
        c0: np.ndarray,
        weights: np.ndarray,
        mass: np.ndarray,
    ) -> None:
        self.owner, self.x, self.state, self.before, self.weights = owner, x, state, before, weights
        self.drive, self.rest = accelerate[:, :-1], accelerate[:, -1]  # a = drive u + rest
        self.A, self.b = C @ self.drive, C @ self.rest + c0
        self.mass = mass.reshape(self.rest.size, self.rest.size)
        self.law: tuple[np.ndarray, ...] | None = None  # θ, u, U, energy and slope, when it is even

    def at(self, theta: np.ndarray) -> _Point:
        """The conditions at ``theta``."""
        owner, nu, n = self.owner, self.A.shape[1], theta.size
        self.x[owner._in_x] = self.state[owner._in_state] = theta
        if self.law is None:
            out = np.asarray(owner._law(self.x)).ravel()
            u, U, energy, slope = np.split(out, np.cumsum([nu, nu * n, 1]))
            U = U.reshape(n, nu).T
            if owner._even:
                self.law = theta, u, U, energy, slope
        else:  # a line through the first point
            first, u, U, energy, slope = self.law
            u, energy = u + U @ (theta - first), energy + slope @ (theta - first)
        c, J = np.empty(self.weights.size), np.empty((self.weights.size, n))
        moving, slopes = self.A @ u + self.b, self.A @ U
        if owner._braked.any():  # the kinetic energy also grows by ½ step aᵀ M a
            a = self.drive @ u + self.rest
            push = owner.period * (self.mass @ a)
            moving -= 0.5 * float(a @ push) * owner._braked
            slopes -= np.outer(owner._braked, push @ self.drive @ U)
        c[owner._moves], J[owner._moves] = moving, slopes
        k = owner._direct.size
        if k:
            out = np.asarray(owner._choice(self.state, u, [energy[0], self.before])).ravel()
            g, by_u, by_E, by_p = np.split(out, np.cumsum([k, k * nu, k]))
            c[owner._direct] = g
            J[owner._direct] = (
                by_u.reshape(nu, k).T @ U + np.outer(by_E, slope) + by_p.reshape(n, k).T
            )
        if not np.isfinite(c).all():
            raise ValueError("the state holds NaN or infinity: the filter cannot predict from it")
        return _Point(theta, c, J, u, U, float(energy[0]), slope)


def _flat(*parts: Any) -> Any:
    """Expressions packed into one column, each column by column."""
    return ca.vertcat(*[ca.vec(ca.densify(part)) for part in parts])
