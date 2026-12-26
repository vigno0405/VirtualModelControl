"""The small quadratic program of the safety filter, solved to rounding in a few steps."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

TOLERANCE = 1e-10
SOFTEST = 1e-13  # the least give of a row in its own scale, so that parallel rows can hold together
STEPS = 200


class Nearest(NamedTuple):
    """The solution x, the multiplier (force) of each row of A, the rows that hold x back (those of
    A, then the limits), and whether the method got to the end."""

    x: np.ndarray
    force: np.ndarray
    held: list[int]
    solved: bool


def nearest(
    x0: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    metric: np.ndarray,
    limit: np.ndarray,
    penalty: float,
    start: Sequence[int] = (),
) -> Nearest:
    """The x nearest to ``x0`` with A x + s ≥ b and ``|x| ≤ limit``.

    It minimizes ½ (x − x0)ᵀ S⁻¹ (x − x0) + ½ ``penalty`` ‖s‖², with S the ``metric``. The slack
    s ≥ 0 lets a row be missed when the limits, which always hold, leave no other way: it is the
    row's force over the penalty, near zero otherwise. ``limit`` may hold infinities. The ``held``
    rows of a similar problem, given as ``start``, save steps and change nothing else.

    A dual active-set method (Goldfarb and Idnani, 1983, in the form of Lawson and Hanson's
    non-negative least squares): it starts from x0, adds the row that is violated most, solves for
    the forces of the rows it holds, and drops those that would pull.
    """
    n, m = x0.size, b.size
    short = np.concatenate([b - A @ x0, -limit - x0, x0 - limit])
    if short.max() <= 0.0:
        return Nearest(x0.copy(), np.zeros(m), [], True)
    rows = np.vstack([A, np.eye(n), -np.eye(n)])
    pushed = rows @ metric
    gram = pushed @ rows.T
    give = np.zeros(short.size)
    give[:m] = 1.0 / penalty
    scale = np.sqrt(gram.diagonal() + give)
    gram, short, pushed = gram / np.outer(scale, scale), short / scale, pushed / scale[:, None]
    gram.flat[: m * (short.size + 1) : short.size + 1] += np.maximum(
        give[:m] / scale[:m] ** 2, SOFTEST
    )

    force = np.zeros(short.size)
    held = [row for row in start if np.isfinite(short[row])]
    while held:  # what is left of the start pushes, all of it
        now = np.linalg.solve(gram[np.ix_(held, held)], short[held])
        if now.min() > 0.0:
            force[held] = now
            break
        held = [row for row, f in zip(held, now, strict=True) if f > 0.0]
    solved = False
    for _ in range(STEPS):
        violation = short - force[held] @ gram[held]
        violation[held] = -np.inf
        worst = int(np.argmax(violation))
        if violation[worst] <= TOLERANCE:
            solved = True
            break
        held.append(worst)
        while held:
            target = np.linalg.solve(gram[np.ix_(held, held)], short[held])
            now = force[held]
            pulling = target <= 0.0
            if not pulling.any():
                force[held] = target
                break
            now += np.min(now[pulling] / (now[pulling] - target[pulling])) * (target - now)
            force[held] = 0.0
            keep = now > 1e-14
            force[np.array(held)[keep]] = now[keep]
            held = [row for row, k in zip(held, keep, strict=True) if k]
        if worst not in held:  # its violation is only rounding
            solved = True
            break
    x = np.clip(x0 + force @ pushed, -limit, limit)
    for row in held:  # a limit that holds x back is met exactly
        if row >= m:
            i = (row - m) % n
            x[i] = -limit[i] if row < m + n else limit[i]
    return Nearest(x, (force / scale)[:m], held, solved)
