"""Run a template's phases: the phase z in [0, 1] sets the gates and the scheduled Params, and
every change goes through an energy tank.

z follows time, the quintic 10s³ − 15s⁴ + 6s⁵ of s = t/T over the duration T, or a live Param an
operator sets. At each step the controller asks the tank for the gates and scheduled values at
z; the tank applies what it can pay for, and the rest is asked again at the next step. A family
swap blends two phase controllers with ``SwapController``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..control.blending import blend_weight
from ..control.tank import Tank
from ..core.params import Param
from ..core.signals import Signals

DURATION = Param("phase.duration", 2.0, unit="s", bounds=(0.0, np.inf))
"""The default time [s] z takes from 0 to 1."""
TANK_LEVEL = Param("tank.level", 1.0, unit="J", bounds=(0.0, np.inf))
"""The energy [J] the tank starts with, when the phase controller makes one."""
TANK_CAPACITY = Param("tank.capacity", 2.0, unit="J", bounds=(0.0, np.inf))
"""The most energy [J] the tank holds, when the phase controller makes one."""


class PhaseController:
    """Steps ``controller`` (compiled from ``template``'s mechanism) with the gates and the
    scheduled Params of the template's phases at z.

    ``duration`` [s]: z goes from 0 to 1 over it, smoothly, from the first step; None: z is the
    live Param ``z_live`` (``phase.z``), which an operator sets. A ``controller`` that is not a
    ``Tank`` is wrapped in one with ``level`` and ``capacity`` [J] (``TANK_LEVEL``,
    ``TANK_CAPACITY``). ``set`` takes the template's own Param names too, and goes through the
    tank. The returned Signals hold ``phase`` (z), ``gate/<group>`` and ``force/<site>`` [N], the
    force each contact spring presses with at contact once its gate is open, so that a run logs
    them.
    """

    def __init__(
        self,
        controller: Any,
        template: Any,
        duration: Any = DURATION,
        *,
        level: Any = TANK_LEVEL,
        capacity: Any = TANK_CAPACITY,
    ) -> None:
        self._level: float | None = None  # of the tank made here, at the start of each run
        if not isinstance(controller, Tank):
            self._level = _scalar(level)
            controller = Tank(controller, self._level, _scalar(capacity))
        self.tank = controller
        self.template = template
        self.duration = None if duration is None else _scalar(duration)
        self.z_live = Param("phase.z", 0.0, unit="", scope="stage", bounds=(0.0, 1.0))
        compiled = self._inner().compiled
        live = set(compiled.live_slices())
        self.names: dict[str, str] = {}
        for local, param in template.mechanism.params.items():
            if compiled.params.has(param) and compiled.params.name_of(param) in live:
                self.names[local] = compiled.params.name_of(param)
        self._driven = [f"gate.{g}" for g in template.gates]  # what the phase sets
        self._driven += [schedule.param for schedule in template.schedules]
        missing = [n for n in self._driven if n not in self.names]
        if missing:
            raise ValueError(f"the controller does not have these template Params live: {missing}")
        self._t0: float | None = None
        self.phase = 0.0

    def _inner(self) -> Any:
        inner = self.tank.controller
        while not hasattr(inner, "compiled"):
            inner = inner.controller
        return inner

    def reset(self, t: float, meas: Signals | None = None, z0: ArrayLike | None = None) -> None:
        """Start again at time ``t`` [s], as the first time: the phase from its beginning, the
        gates and the scheduled Params at their own values, and the tank with its starting
        ``level`` (a ``Tank`` given to the phase controller keeps the level it has)."""
        inner = self._inner()
        names = [self.names[n] for n in self._driven]
        inner.set({name: inner.compiled.params[name].value for name in names})
        if self._level is not None:
            self.tank.level = self._level
        self.tank.reset(t, meas, z0=z0)
        self._t0, self.phase = None, 0.0

    def value(self, t: float) -> float:
        """z at time ``t`` [s]."""
        if self.duration is None:
            return float(np.clip(np.ravel(self.z_live.value)[0], 0.0, 1.0))
        if self._t0 is None:
            self._t0 = t
        return blend_weight(t - self._t0, self.duration)

    def set(self, values: Mapping[str, ArrayLike] | None = None, **kwargs: ArrayLike) -> float:
        """Change live Params, by their compiled or template names, through the tank; returns
        the energy jump applied [J]."""
        goal = {self.names.get(n, n): v for n, v in {**(values or {}), **kwargs}.items()}
        return float(self.tank.set(goal))

    def template_values(self) -> dict[str, np.ndarray]:
        """The controller's values of the template's live Params, by their template names."""
        live = self._inner().live_params()
        return {local: live[name] for local, name in self.names.items()}

    def step(self, t: float, meas: Signals) -> Signals:
        """Ask the tank for the gates and scheduled values at z, then step."""
        self.phase = z = self.value(t)
        live = self._inner().live_params()
        goal = {}
        for local, value in self.template.targets(z).items():
            name = self.names[local]
            if not np.allclose(live[name], value, rtol=0.0, atol=1e-12):
                goal[name] = value
        if goal:
            self.tank.set(goal)
        out = self.tank.step(t, meas)
        live = self._inner().live_params()
        out.set("phase", z)
        for group in self.template.gates:
            out.set(f"gate/{group}", live[self.names[f"gate.{group}"]])
        for site, force in self.template.forces(self.template_values()).items():
            out.set(f"force/{site}", force)
        return out

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or "tank" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.tank, name)


def _scalar(x: Any) -> float:
    return float(np.ravel(getattr(x, "value", x))[0])
