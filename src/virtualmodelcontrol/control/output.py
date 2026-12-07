"""Output stages: optional corrections applied, in order, to the torques before they are sent.

None of them is on by default. Each takes the controller's motor torques u [N·m] and the
measurement and returns new torques. Motor angles follow the library convention (θ > 0 pulls).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike

from ..core.params import Param
from ..core.registry import register
from ..core.signals import Signals
from ..dynamics import needs_energy


@register("output", "friction_compensation")
@dataclass
class FrictionCompensation:
    """Friction compensation per motor, on the robot: u + F̂ exp(−(θ̇/v)²) σ(u).

    At rest it adds ``max_torque`` F̂ [N·m] (scalar or per motor) in the direction of the
    command, and it fades once the motor turns faster than about 2 ``velocity`` v [rad/s]. σ is
    the sign of u, or with ``width`` w [N·m] > 0 the smooth sign u / √(u² + w²), which adds only
    part of F̂ to commands smaller than w. The library has no friction model, so a plan has no
    friction and takes no compensation. It adds energy, so it has to be turned on explicitly.
    """

    max_torque: ArrayLike
    velocity: float
    width: float = 0.0

    def __call__(self, u: np.ndarray, meas: Signals) -> np.ndarray:
        """Add the friction torque in the direction of the command."""
        v = meas["motor_velocity"]
        sign = np.sign(u) if self.width == 0 else u / np.sqrt(u * u + self.width**2)
        return u + np.asarray(self.max_torque) * np.exp(-((v / self.velocity) ** 2)) * sign


@register("output", "pretension")
@dataclass
class Pretension:
    """Linear pretension u − W ∘ θ; with ``threshold`` [rad], only where θ < −threshold.

    ``weights`` W [N·m/rad], scalar or per motor. Without a threshold it acts at every angle; with
    one, it acts only on tendons released past the threshold (a soft stop).
    """

    weights: ArrayLike
    threshold: float | None = None

    def __call__(self, u: np.ndarray, meas: Signals) -> np.ndarray:
        """Subtract the pretension torque."""
        theta = meas["motor_position"]
        tau = np.asarray(self.weights) * theta
        if self.threshold is not None:
            tau = np.where(theta < -self.threshold, tau, 0.0)
        return u - tau


@register("output", "torque_offset")
@dataclass
class TorqueOffset:
    """A constant torque added to every command [N·m], scalar or per motor."""

    offset: ArrayLike

    def __call__(self, u: np.ndarray, meas: Signals) -> np.ndarray:
        """Add the offset."""
        return u + np.asarray(self.offset)


@register("output", "torque_limit")
@dataclass
class TorqueLimit:
    """Clips every command to ±limit [N·m] (scalar or per motor)."""

    limit: ArrayLike

    def __call__(self, u: np.ndarray, meas: Signals) -> np.ndarray:
        """Clip."""
        lim = np.asarray(self.limit)
        return np.clip(u, -lim, lim)


@register("output", "tension_floor")
@dataclass
class TensionFloor:
    """A floor under the torques of tendons that only pull, so that none is told to push.

    A motor commanded to push a tendon unwinds without end. The torques of each group of ``group``
    consecutive motors (the tendons of a segment) are lifted together, by as much as the lowest one
    is short of ``floor`` [N·m]. When the tendons of a segment are spaced evenly around it, equal
    torques on all of them add only an axial squeeze, so the bend that the command makes is the
    same. The corner is rounded over ``width`` [N·m], so a tendon is never below the floor and the
    lift is at most (ln ``group`` + ln 2) ``width`` above the exact one. ``symbolic`` is the same
    smooth map for a plan (``Problem(output=)``). With ``floor`` 0, no tendon pushes and nothing
    more: the needed tendons pull and the others do nothing.
    """

    floor: float
    width: float = 0.001
    group: int = 3

    def __post_init__(self) -> None:
        if not self.width > 0.0:
            raise ValueError(
                f"width must be positive, got {self.width} (a small width, such as 1e-4, makes "
                "the floor nearly exact)"
            )
        if self.group < 1:
            raise ValueError(f"group must be at least 1, got {self.group}")

    def _lift(self, u: list[Any], fmin: Any, exp: Any, log: Any, fmax: Any, fabs: Any) -> Any:
        """The lift of one group's torques ``u``: a soft max(0, floor - min(u))."""
        w, lowest = self.width, u[0]
        for x in u[1:]:
            lowest = fmin(lowest, x)
        soft_min = lowest - w * log(sum(exp(-(x - lowest) / w) for x in u))
        short = self.floor - soft_min
        return fmax(0.0, short) + w * log(1.0 + exp(-fabs(short) / w))

    def _check(self, n: int) -> None:
        if n % self.group:
            raise ValueError(f"{n} motor torques are not groups of {self.group} tendons")

    def __call__(self, u: np.ndarray, meas: Signals) -> np.ndarray:
        """Lift each group to the floor."""
        u = np.array(u, dtype=float)
        self._check(u.size)
        for k in range(0, u.size, self.group):
            group = u[k : k + self.group]
            group += self._lift(list(group), np.minimum, np.exp, np.log, np.maximum, np.abs)
        return u

    def symbolic(self, u: Any) -> Any:
        """The same map for CasADi expressions."""
        n = int(u.shape[0])
        self._check(n)
        parts = []
        for k in range(0, n, self.group):
            group = [u[k + i] for i in range(self.group)]
            lift = self._lift(group, ca.fmin, ca.exp, ca.log, ca.fmax, ca.fabs)
            parts.append(u[k : k + self.group] + lift)
        return ca.vertcat(*parts)


SLIP_FACTOR = Param("slip.factor", 1.5, unit="", bounds=(0.0, 3.0))
"""The pulses of ``Slip``, in breakaway torques."""
SLIP_PERIOD = Param("slip.period", 0.2, unit="s", bounds=(1e-3, np.inf))
"""The period [s] of ``Slip``: one push and one pull in each."""
SLIP_PULSE = Param("slip.pulse", 0.02, unit="s", bounds=(0.0, np.inf))
"""How long [s] each pulse of ``Slip`` lasts."""
SLIP_RAMP = Param("slip.ramp", 3.0, unit="s", bounds=(0.0, np.inf))
"""The time [s] over which the pulses of ``Slip`` grow from 0 to full size."""


def _number(x: Any) -> Any:
    value = np.asarray(getattr(x, "value", x), dtype=float)
    return float(value) if value.size == 1 else value


@register("output", "slip")
@dataclass
class Slip:
    """Short pulses above the motors' breakaway torque, which unstick them without moving them
    on average: u + f F_b during the first ``pulse`` of each ``period``, u − f F_b during the
    first ``pulse`` of its second half, u in between.

    ``breakaway`` F_b [N·m] (scalar or per motor) is the torque at which a motor at rest starts
    to turn; ``factor`` f (``SLIP_FACTOR``, 1.5, from 0 to 3), ``period`` (0.2 s), ``pulse``
    (0.02 s) and ``ramp`` (3 s, over which f grows linearly from 0) are Params or numbers.
    ``enable``, one flag per motor, leaves the others alone. The pulses have zero mean over a
    period. Time counts from the first call after a reset (``VMCController.reset`` resets its
    stages). Put it after the law and any ``TensionFloor`` and before ``TorqueLimit``, so that
    the limit still holds: law, TensionFloor, Slip, TorqueLimit. It has no symbolic form: a plan
    leaves it out.
    """

    breakaway: Any
    factor: Any = SLIP_FACTOR
    period: Any = SLIP_PERIOD
    pulse: Any = SLIP_PULSE
    ramp: Any = SLIP_RAMP
    enable: Any = None

    def __post_init__(self) -> None:
        f, period, pulse = _number(self.factor), _number(self.period), _number(self.pulse)
        if not 0.0 <= f <= 3.0:
            raise ValueError(f"the factor of Slip is between 0 and 3 breakaway torques, got {f}")
        if not 0.0 <= pulse <= period / 2:
            raise ValueError(f"a pulse ({pulse} s) lasts at most half a period ({period} s)")
        self._t0: float | None = None

    def reset(self) -> None:
        """Start the period and the ramp again at the next call."""
        self._t0 = None

    def offset(self, t: float) -> np.ndarray:
        """The pulse [N·m] at ``t`` [s] from the start, per motor (before ``enable``)."""
        period, pulse, ramp = _number(self.period), _number(self.pulse), _number(self.ramp)
        size = _number(self.factor) * np.asarray(_number(self.breakaway), dtype=float)
        if ramp > 0.0:
            size = size * min(max(t / ramp, 0.0), 1.0)
        phase = (t + 1e-9) % period  # a time on an edge, up to rounding, is on its later side
        if phase < pulse:
            return size
        if period / 2 <= phase < period / 2 + pulse:
            return -size
        return 0.0 * size

    def __call__(self, u: np.ndarray, meas: Signals) -> np.ndarray:
        """Add the pulse of the moment."""
        if self._t0 is None:
            self._t0 = meas.t
        pulse = np.broadcast_to(self.offset(meas.t - self._t0), np.shape(u))
        if self.enable is not None:
            pulse = np.where(np.asarray(self.enable, dtype=bool), pulse, 0.0)
        return np.asarray(u, dtype=float) + pulse


@dataclass
class PlantState:
    """What a stage that corrects for the robot sees in a plan or a rollout, as CasADi expressions:
    the motor ``rates`` [rad/s] and the power [W] that the robot's own dampers take
    (``dissipation``, at least 0)."""

    rates: Any
    dissipation: Any


def plant_state(dynamics: Any, q: Any, v: Any, p: Any, t: Any) -> PlantState:
    """The plant's ``PlantState`` at (q, v), with ``p`` the packed live Params of ``dynamics``."""
    _, power = needs_energy(dynamics, "a correction that depends on the plant")
    rates = dynamics.motors(q, v, p)[1]
    return PlantState(rates, -power(q, v, ca.DM.zeros(dynamics.n_u), p, t)[1])


def apply_symbolic(stages: Iterable[Any], u: Any, plant: Callable[[], PlantState]) -> Any:
    """Run the stages' ``symbolic`` forms in order. A stage with ``needs_plant`` set takes the
    ``PlantState`` as a second argument (``plant()`` makes it, once); the others take only ``u``."""
    state = None
    for stage in stages:
        if getattr(stage, "needs_plant", False):
            state = plant() if state is None else state
            u = stage.symbolic(u, state)
        else:
            u = stage.symbolic(u)
    return u


def apply(stages: list[Any], u: np.ndarray, meas: Signals) -> np.ndarray:
    """Run the stages in order."""
    for stage in stages:
        u = stage(u, meas)
    return u
