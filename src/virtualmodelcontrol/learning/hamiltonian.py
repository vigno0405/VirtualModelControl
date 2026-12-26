"""Port-Hamiltonian learning: networks in a robot's dynamics or a controller, and their training.

The networks are the components of ``mechanisms.components.neural``: they give energies, dampings
and inertias, so the learned robot or controller keeps its energy balance and its passivity for any
weights. ``fit_dynamics`` trains them on logged motion and ``fit_controller`` through the simulated
closed loop. CasADi computes the gradients and PyTorch optimizes.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import casadi as ca
import numpy as np

from ..core.params import Param, ParamSet
from ..dynamics import compile_dynamics
from ..mechanisms import (
    Coordinate,
    Custom,
    Mechanism,
    NeuralDamper,
    NeuralInertance,
    NeuralPotential,
)
from ..mechanisms.components.neural import HIDDEN
from ..sim.rollout import rollout
from ..sim.runlog import read_log
from ..system import VirtualMechanismSystem
from .torch_function import TorchFunction, import_torch

WEIGHTS = "*.[Wb][0-9]*"
"""The names of the networks' weights, as a pattern for Params."""


@dataclass
class Training:
    """The result of a training: ``values`` by Param name, for ``params.update(values)``, and the
    ``loss`` of every epoch, with that on the runs held out in ``held_out``, if there are any."""

    values: dict[str, np.ndarray]
    loss: np.ndarray
    held_out: np.ndarray = field(default_factory=lambda: np.zeros(0))


def features(robot: Mechanism) -> Coordinate:
    """What the networks of ``hamiltonian_robot`` read: the cosine and the sine of each joint that
    turns, so that a whole turn changes nothing, and the other coordinates as they are."""
    joints = robot.joint(slice(None))
    kinds = getattr(robot.model, "joints", None)
    if kinds is None or len(kinds) != joints.dim:
        return joints

    def read(q: Any) -> Any:
        rows = []
        for i, kind in enumerate(kinds):
            rows += [ca.cos(q[i]), ca.sin(q[i])] if kind == "revolute" else [q[i]]
        return ca.vertcat(*rows)

    return Custom(read, [joints], dim=sum(2 if k == "revolute" else 1 for k in kinds))


def hamiltonian_robot(
    robot: Mechanism,
    *,
    known: bool = True,
    inertance: Any = 1.0,
    damping: Any = 1.0,
    energy: Any = 1.0,
    on: Coordinate | None = None,
    hidden: Sequence[int] = HIDDEN,
    scale: Any = 1.0,
    seed: int = 0,
) -> Mechanism:
    """A copy of ``robot`` with networks for what its model does not say: a port-Hamiltonian system
    with the energy H = ½ vᵀ M(q) v + V(q) and the damping matrix D(q).

    With ``known``, the networks correct the robot's own components: more inertia
    (``learned_inertance``), more damping (``learned_damping``) and any potential
    (``learned_potential``). Without, only its geometry and its motors stay, and the networks are
    all of its dynamics. ``inertance`` [kg·m², or kg], ``damping`` [N·m·s/rad, or N·s/m] and
    ``energy`` [J] are the expected sizes of the three, and the first two start near them; ``None``
    leaves one out. The networks read ``on`` (by default ``features(robot)``), whose typical change
    is ``scale``, through ``hidden`` neurons per layer.
    """
    if robot.space.nq != robot.space.nv:
        raise ValueError(
            "the networks act on the joints, and this robot has a floating base or a ball joint: "
            "add neural components to its parts by hand"
        )
    out = Mechanism(robot.name, model=robot.model, actuation=robot.actuation)
    for name, param in robot._own_params.items():
        out._own_params[name] = param
    if known:
        for name, component in robot.components.items():
            out.add(name, component)
    elif inertance is None:
        raise ValueError("without the known dynamics, the robot needs a learned inertance")
    joints = robot.joint(slice(None))
    x = features(robot) if on is None else on
    options: dict[str, Any] = {"hidden": hidden, "scale": scale}
    if inertance is not None:
        least = 0.0 if known else 0.01 * np.asarray(inertance, dtype=float)
        out.add(
            "learned_inertance",
            NeuralInertance(joints, inertance, least, on=x, seed=seed, **options),
        )
    if damping is not None:
        out.add("learned_damping", NeuralDamper(joints, damping, on=x, seed=seed + 1, **options))
    if energy is not None:
        out.add("learned_potential", NeuralPotential(x, energy, seed=seed + 2, **options))
    return out


def fit_dynamics(
    robot: Mechanism,
    logs: Iterable[Any],
    params: str | Iterable[str] = WEIGHTS,
    *,
    held_out: Iterable[Any] = (),
    window: int = 10,
    stride: int | None = None,
    substeps: int = 1,
    epochs: int = 200,
    batch: int = 64,
    rate: float = 1e-2,
    optimizer: Callable[[list[Any]], Any] | None = None,
    threads: int | None = None,
    seed: int = 0,
) -> Training:
    """Train the ``params`` of ``robot`` (names or patterns; by default every network's weights) so
    that its simulation follows logged runs. Returns the values; the robot stays as it was.

    Each run is a ``RunLog``, or has ``t`` [s], ``q``, ``v`` and the motor torques (``motor_torque``
    or ``u``). The runs are cut into pieces of ``window`` steps, one every ``stride`` (by default,
    end to end). From the first state of a piece, the robot is simulated under the logged torques
    with ``Dynamics.step`` (``substeps`` per sample), and the loss is the mean square distance to
    the logged q and v: 0 is a perfect prediction, 1 is as good as saying that nothing changes. So
    no acceleration is needed. Physical Params (``"mass_*.mass"``) can be trained along, and stay
    within their bounds.

    ``optimizer`` makes a PyTorch optimizer from a list of tensors (by default, Adam); its ``rate``
    falls to a hundredth along the ``epochs`` (half a cosine). Each Param is trained in units of its
    ``scale``: give one to a number that is far from 1, as a strength in N/m. With runs
    ``held_out``, the values returned are those of the epoch that predicts these best.
    """
    names = robot.params.select(patterns=[params] if isinstance(params, str) else params)
    if not names:
        raise ValueError(f"no Param of {robot.name!r} matches {params}: {list(robot.params)}")
    full = [f"{robot.name}.{name}" for name in names]
    dynamics = compile_dynamics(robot, runtime=full)
    space, n_u = robot.space, dynamics.n_u
    nq, nx = space.nq, space.nq + space.nv
    pieces = _pieces(logs, space, n_u, window, stride)
    kept = list(held_out)
    test = _pieces(kept, space, n_u, window, stride) if kept else None

    x, u = ca.MX.sym("x", nx), ca.MX.sym("u", n_u)
    p, t, h = ca.MX.sym("p", dynamics.live_values().size), ca.MX.sym("t"), ca.MX.sym("h")
    after: Any = x
    part = h / substeps
    for k in range(substeps):
        after = ca.vertcat(*dynamics.step(after[:nq], after[nq:], u, p, t + k * part, part))
    advance = ca.Function("advance", [x, u, p, t, h], [after])

    theta, x0 = ca.MX.sym("theta", robot.params.size(names)), ca.MX.sym("x0", nx)
    U, target = ca.MX.sym("U", n_u, window), ca.MX.sym("target", nx, window)
    T, H = ca.MX.sym("T", window), ca.MX.sym("H", window)
    live = _with(dynamics.live_values(), dynamics.params, dynamics.live, full, theta)
    path = advance.mapaccum(window)(x0, U, ca.repmat(live, 1, window), T.T, H.T)
    size = ca.DM(_change(pieces, space))
    misses = [
        ca.vertcat(space.difference(path[:nq, k], target[:nq, k]), path[nq:, k] - target[nq:, k])
        / size
        for k in range(window)
    ]
    count = window * int(np.isfinite(np.array(size)).sum())
    loss = ca.Function(
        "loss", [theta, x0, U, T, H, target], [ca.sumsqr(ca.vertcat(*misses)) / count]
    )
    best, losses, checks = _descend(
        TorchFunction(loss, _threads(threads)),
        robot.params.vector(names),
        _scales(robot.params, names),
        _bounds(robot.params, names),
        pieces,
        test,
        (epochs, batch, rate, optimizer, seed),
    )
    return Training(_unpack(robot.params, names, best), losses, checks)


def fit_controller(
    system: VirtualMechanismSystem,
    cost: Callable[[Any, Any, Any, Any], Any],
    starts: Iterable[Any],
    T: float,
    dt: float,
    params: str | Iterable[str] = WEIGHTS,
    *,
    epochs: int = 100,
    batch: int = 16,
    rate: float = 1e-2,
    optimizer: Callable[[list[Any]], Any] | None = None,
    threads: int | None = None,
    seed: int = 0,
    **options: Any,
) -> Training:
    """Train the ``params`` of a virtual mechanism through its simulated closed loop, by default
    every network's weights. Returns the values; the controller stays as it was.

    ``params`` are names or patterns in ``system.params``. What is learned is the virtual mechanism,
    never a torque: a pattern leaves out the Params of the robot, also those that the controller
    shares with it (its masses, in a gravity compensation). One that starts with the robot's name
    (``arm.*.stiffness``) picks them, to design the robot together with its controller.

    ``cost(q, v, u, t)`` is a scalar of the state, the motor torques [N·m] and the time [s] at one
    step, written in CasADi operations. The loss is its mean over the steps ``dt`` [s] of a run of
    ``T`` [s] and over the ``starts``: configurations q₀, or pairs (q₀, v₀). The gradient goes
    through the whole run (``sim.rollout``, which takes the other ``options``: ``max_step``,
    ``output``). The controller stays passive at every step of the training when its elements are,
    so a run cannot blow up while it learns. ``epochs``, ``rate`` and ``optimizer`` are those of
    ``fit_dynamics``.
    """
    every, robot = system.params, f"{system.robot.name}."
    patterns = [params] if isinstance(params, str) else list(params)
    found = {
        name
        for pattern in patterns
        for name in every.select([pattern])
        if pattern.startswith(robot) or not name.startswith(robot)
    }
    names = [name for name in every if name in found]
    if not names:
        raise ValueError(
            f"no Param of the virtual mechanism matches {patterns}: {list(every)}. Those of the "
            f"robot need a pattern that starts with {robot!r}"
        )
    space = system.robot.space
    pairs = [x if isinstance(x, tuple) else (x, np.zeros(space.nv)) for x in starts]
    data = tuple(
        np.array([np.asarray(x, dtype=float) for x in xs]) for xs in zip(*pairs, strict=True)
    )

    theta = ca.MX.sym("theta", every.size(names))
    q0, v0 = ca.MX.sym("q0", space.nq), ca.MX.sym("v0", space.nv)
    live = every.select(patterns=names, scopes=["stage"])
    p = _with(every.vector(live), every, live, names, theta)
    run = rollout(system, q0, T, dt, v0=v0, p=p, runtime=names, **options)
    n = len(run["t"])
    q, v, u = (ca.SX.sym(name, run[name].shape[1]) for name in "qvu")
    t = ca.SX.sym("t")
    step = ca.Function("cost", [q, v, u, t], [cost(q, v, u, t)])
    total = ca.sum2(step.map(n)(run["q"].T, run["v"].T, run["u"].T, ca.DM(run["t"]).T)) / n
    loss = ca.Function("loss", [theta, q0, v0], [total])
    best, losses, _ = _descend(
        TorchFunction(loss, _threads(threads)),
        every.vector(names),
        _scales(every, names),
        _bounds(every, names),
        data,
        None,
        (epochs, batch, rate, optimizer, seed),
    )
    return Training(_unpack(every, names, best), losses)


def _threads(given: int | None) -> int:
    return max(1, min(4, (os.cpu_count() or 1) // 2)) if given is None else int(given)


def _with(start: np.ndarray, params: ParamSet, live: list[str], names: list[str], x: Any) -> Any:
    """The live Params at ``start``, with those called ``names`` replaced by the symbol ``x``."""
    p, at, offset = ca.MX(ca.DM(start)), {}, 0
    for name in live:
        at[name] = slice(offset, offset + params[name].size)
        offset += params[name].size
    offset = 0
    for name in names:
        n = params[name].size
        p[at[name]] = x[offset : offset + n]
        offset += n
    return p


def _bounds(params: ParamSet, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = (
        np.concatenate(
            [np.broadcast_to(params[n].bounds[side], params[n].shape).ravel("F") for n in names]
        ).astype(float)
        for side in (0, 1)
    )
    return lower, upper


def _scales(params: ParamSet, names: list[str]) -> np.ndarray:
    return np.concatenate([np.full(params[name].size, params[name].scale) for name in names])


def _unpack(params: ParamSet, names: list[str], x: np.ndarray) -> dict[str, np.ndarray]:
    out, offset = {}, 0
    for name in names:
        param: Param = params[name]
        out[name] = x[offset : offset + param.size].reshape(param.shape, order="F")
        offset += param.size
    return out


def _pieces(
    logs: Iterable[Any], space: Any, n_u: int, window: int, stride: int | None
) -> tuple[np.ndarray, ...]:
    """Pieces of the runs: the first state, the torques, the times and the steps, and the states
    that follow, one piece per row."""
    out: list[tuple[np.ndarray, ...]] = []
    for run in logs:
        _, t, q, v, u, keep = read_log(run)
        if u.shape != (len(t), n_u) or q.shape != (len(t), space.nq):
            raise ValueError(
                f"the robot has {space.nq} coordinates and {n_u} motors, a run has q {q.shape} and "
                f"torques {u.shape}"
            )
        x = np.hstack([q, v])
        for k in range(0, len(t) - window, window if stride is None else stride):
            if keep[k : k + window + 1].all():
                piece = slice(k, k + window)
                steps = np.diff(t[k : k + window + 1])
                out.append((x[k], u[piece].T, t[piece], steps, x[k + 1 : k + window + 1].T))
    if not out:
        raise ValueError(f"no run is longer than a piece of {window} steps")
    return tuple(np.array(column) for column in zip(*out, strict=True))


def _change(pieces: tuple[np.ndarray, ...], space: Any) -> np.ndarray:
    """How much each coordinate and rate changes along a piece (root mean square): the error of
    who predicts no change. Infinite for what never moves."""
    x0, target = pieces[0], pieces[-1]
    nq = space.nq
    moved = np.array(
        [
            np.concatenate([space.difference(after[:nq], x[:nq]), after[nq:] - x[nq:]])
            for x, row in zip(x0, target, strict=True)
            for after in row.T
        ]
    )
    size = np.sqrt(np.mean(moved**2, axis=0))
    return np.where(size > 1e-12, size, np.inf)


def _descend(
    loss: TorchFunction,
    start: np.ndarray,
    scale: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    data: tuple[np.ndarray, ...],
    test: tuple[np.ndarray, ...] | None,
    how: tuple[int, int, float, Callable[[list[Any]], Any] | None, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mini-batch descent on the mean ``loss`` of the rows of ``data``, with the parameters in units
    of their ``scale``: the parameters (the last, or the best on ``test``), and the losses by
    epoch."""
    torch = import_torch()
    epochs, batch, rate, optimizer, seed = how
    x = torch.tensor(start / scale, dtype=torch.float64, requires_grad=True)
    lower, upper = (torch.as_tensor(b / scale) for b in bounds)
    unit = torch.as_tensor(scale)
    steps = torch.optim.Adam([x], lr=rate) if optimizer is None else optimizer([x])
    fall = torch.optim.lr_scheduler.LambdaLR(
        steps,
        lambda k: 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(k / max(epochs, 1), 1.0))),
    )
    rows = [torch.as_tensor(column) for column in data]
    kept = None if test is None else [torch.as_tensor(column) for column in test]
    n, rng = len(rows[0]), np.random.default_rng(seed)
    batch = min(batch, n)
    losses, checks, best = [], [], start.copy()
    for _ in range(epochs):
        order, seen = rng.permutation(n), []
        for k in range(0, n - batch + 1, batch):
            pick = torch.as_tensor(order[k : k + batch])
            steps.zero_grad()
            value = loss(x * unit, *[column[pick] for column in rows]).mean()
            value.backward()
            steps.step()
            with torch.no_grad():
                x.clamp_(lower, upper)
            seen.append(float(value.detach()))
        fall.step()
        losses.append(float(np.mean(seen)))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(
                f"the training diverged at epoch {len(losses)}: lower the rate, or shorten the runs"
            )
        if kept is not None:
            with torch.no_grad():
                checks.append(float(loss(x * unit, *kept).mean()))
            if checks[-1] <= min(checks):
                best = x.detach().numpy() * scale
    if kept is None:
        best = x.detach().numpy() * scale
    return best, np.array(losses), np.array(checks)
