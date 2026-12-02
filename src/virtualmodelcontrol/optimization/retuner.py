"""Retuner: the Params of a running controller tuned again and again, on a quasi-static path."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .problem import Problem
from .quasistatic import QuasiStatic
from .result import Result
from .tank import TankBudget


class Retuner:
    """Tunes the Params of a running controller again at every call, from the measured
    configuration, and applies them.

    ``problem`` holds a ``QuasiStatic`` (with the Params it tunes in ``steps``) and the terms.
    The program is built once: the measured configuration, the controller's Params now, the
    tank's level (with a ``TankBudget``) and the references are the parameters of each solve.
    ``step`` solves, starting from the last answer, and sets the tuned Params on the controller
    through ``controller.set``, so that a ``Tank`` around it bounds what changes. An answer whose
    solve did not converge is not applied, and the next solve starts from the measured
    configuration; ``applied`` says whether the last answer was. ``start`` and ``poll`` do the
    same in a thread, so that a control loop is not held while it solves (a solve lets the other
    threads run); ``start`` waits until the last answer has been polled, and ``reset`` drops one
    that is being made. The solver is created with the Retuner, so set the problem's solver and
    options before it: ``"sqp"`` solves to convergence with the exact Hessian.
    """

    def __init__(self, problem: Problem) -> None:
        blocks = problem._blocks
        path = next((b for b in blocks if isinstance(b, QuasiStatic)), None)
        if path is None:
            raise ValueError("a Retuner tunes on a QuasiStatic: add one to the problem")
        self.problem = problem
        self._start = f"{path.name}.q0"
        self._level = next((f"{b.name}.level" for b in blocks if isinstance(b, TankBudget)), None)
        extra = [self._level] if self._level else []
        problem.parameter(self._start, *path.steps, *extra)
        self.nlp = problem.build()
        problem.warm_up()  # a thread only runs the solver, it does not create it
        self.names = list(self.nlp.trajectory.stepped)  # type: ignore[attr-defined]
        self.nodes = len(self.nlp.trajectory.t)
        self.result: Result | None = None
        self._warm: dict[str, Any] | None = None
        self._thread: threading.Thread | None = None
        self._pending: Result | None = None
        self._error: BaseException | None = None
        self._epoch = 0  # counts the resets: an answer made before one is dropped
        self._lock = threading.Lock()  # an answer is stored, or dropped by a reset, whole
        self.applied = False

    def reset(self) -> None:
        """Forget the last answer, also one that is being made: the next solve starts from the
        measured configuration."""
        with self._lock:
            self._warm, self.result, self._pending = None, None, None
            self._epoch += 1
        if self._thread is not None and not self._thread.is_alive():  # an answer nobody polled
            self._thread.join()
            self._thread, self._error = None, None

    def step(
        self, controller: Any, q: ArrayLike, references: dict[str, ArrayLike] | None = None
    ) -> float:
        """Tune from the measured configuration ``q`` and apply the answer to ``controller`` (or
        a ``Tank``). ``references`` are the values of the problem's other parameters. Returns the
        jump of the controller's energy [J] that was applied, as the adaptation laws do."""
        result = self._solve(self._inputs(controller, q, references), self._epoch)
        return self._apply(controller, result)

    def start(
        self, controller: Any, q: ArrayLike, references: dict[str, ArrayLike] | None = None
    ) -> bool:
        """Start tuning in a thread, from the measured configuration, so that a control loop goes
        on meanwhile. Returns False, and does nothing, while the last answer is being made or has
        not been polled yet."""
        if self._thread is not None:
            return False
        inputs = self._inputs(controller, q, references)
        self._pending, self._error = None, None
        self._thread = threading.Thread(target=self._run, args=(inputs, self._epoch), daemon=True)
        self._thread.start()
        return True

    @property
    def busy(self) -> bool:
        """True while an answer started with ``start`` is being made."""
        return self._thread is not None and self._thread.is_alive()

    def poll(self, controller: Any) -> float | None:
        """Apply the answer started with ``start`` once it is ready, and return the jump of the
        controller's energy [J]; None while it is not."""
        if self._thread is None or self._thread.is_alive():
            return None
        self._thread.join()
        self._thread = None
        if self._error is not None:
            raise self._error
        pending, self._pending = self._pending, None
        if pending is None:  # a reset dropped it
            return None
        return self._apply(controller, pending)

    def _run(self, inputs: tuple[dict[str, Any], dict[str, Any]], epoch: int) -> None:
        try:
            result = self._solve(inputs, epoch)
            with self._lock:
                self._pending = result if epoch == self._epoch else None
        except BaseException as error:  # raised again by poll, in the control loop
            self._error = error

    def _inputs(
        self, controller: Any, q: ArrayLike, references: dict[str, ArrayLike] | None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """What a solve needs from the controller and the measurement, read at this moment."""
        q = np.asarray(q, dtype=float).ravel()
        live = {name: np.array(value) for name, value in controller.live_params().items()}
        refs: dict[str, Any] = {**(references or {}), self._start: q}
        refs.update({name: live[name] for name in self.names})
        if self._level is not None:
            refs[self._level] = controller.level
        return refs, live

    def _solve(self, inputs: tuple[dict[str, Any], dict[str, Any]], epoch: int) -> Result:
        refs, live = inputs
        warm = self._warm
        if warm is None:  # the robot stays where it is, the Params at their values now
            warm = {
                "q": np.tile(refs[self._start], (self.nodes, 1)),
                "steps": {name: np.stack([live[name]]) for name in self.names},
            }
        result = self.problem.solve(refs, warm_start=warm)
        with self._lock:
            if epoch == self._epoch:  # not after a reset: the answer is of the past
                self.result = result
                self._warm = (
                    {"q": result.q, "v": result.v, "steps": result.steps}
                    if result.converged
                    else None
                )
        return result

    def _apply(self, controller: Any, result: Result) -> float:
        """Set the tuned Params, if the solve converged."""
        self.applied = result.converged
        if not self.applied:
            return 0.0
        return float(result.apply(controller, 0) or 0.0)
