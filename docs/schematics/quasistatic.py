"""A path without inertia: implicit Euler steps down a potential, then one long step to rest."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from ._draw import BLUE, GREY, NAVY, RED

HILL, WIDTH, HEIGHT = np.array([-0.75, 0.35]), 0.35, 0.6  # a bump in the way [m], [m], [J]
DAMPING, MASS = 1.0, 1.0  # [N·s/m], [kg]


def force(q: np.ndarray) -> np.ndarray:
    """-grad U of a unit bowl around the origin and a Gaussian hill."""
    d = q - HILL
    bump = HEIGHT / WIDTH**2 * np.exp(-(d @ d) / (2 * WIDTH**2)) * d
    return -q + bump


def stiffness(q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """-d force / d q, by central differences."""
    return -np.column_stack(
        [(force(q + eps * e) - force(q - eps * e)) / (2 * eps) for e in np.eye(2)]
    )


def implicit_step(q: np.ndarray, h: float) -> np.ndarray:
    """D (x - q) / h = force(x), solved by Newton from q."""
    x = q.copy()
    for _ in range(50):
        r = DAMPING * (x - q) / h - force(x)
        x = x - np.linalg.solve(DAMPING / h * np.eye(2) + stiffness(x), r)
        if np.linalg.norm(r) < 1e-12:
            break
    return x


def figure(start: tuple[float, float] = (-1.6, 0.9), h: float = 0.4, nodes: int = 6) -> Any:
    """The level sets of the potential, the motion with inertia and the quasi-static path."""
    q0 = np.array(start)
    path = [q0]
    for _ in range(nodes - 1):
        path.append(implicit_step(path[-1], h))
    rest = implicit_step(path[-1], 10 * h * (nodes - 1))
    path = np.array(path)

    q, v, moved = q0.copy(), np.zeros(2), [q0]  # the same robot with its mass
    for _ in range(12000):
        v = v + 1e-3 * (force(q) - DAMPING * v) / MASS
        q = q + 1e-3 * v
        moved.append(q.copy())
    moved = np.array(moved)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    x, y = np.meshgrid(np.linspace(-2.0, 1.0, 200), np.linspace(-0.9, 1.3, 150))
    hill = np.exp(-((x - HILL[0]) ** 2 + (y - HILL[1]) ** 2) / (2 * WIDTH**2))
    ax.contour(x, y, 0.5 * (x**2 + y**2) + HEIGHT * hill, levels=14, colors="0.85")
    ax.plot(moved[:, 0], moved[:, 1], color=GREY, ls="--", label="with inertia")
    ax.plot(path[:, 0], path[:, 1], "o-", color=BLUE, label="path without inertia")
    ax.annotate(
        "",
        xy=rest,
        xytext=path[-1],
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 2},
    )
    ax.plot(*rest, "*", color=RED, markersize=16, label="rest node: one long step")
    ax.plot(*q0, "o", color=NAVY, markersize=9)
    ax.text(q0[0], q0[1] + 0.12, "start", ha="center")
    ax.text(*HILL, "hill", ha="center", va="center", color=GREY)
    ax.set_aspect("equal")
    ax.set_xlabel("$q_1$")
    ax.set_ylabel("$q_2$")
    ax.legend(loc="lower right", fontsize=12)
    return fig
