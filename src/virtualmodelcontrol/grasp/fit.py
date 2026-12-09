"""Templates from recordings: the contact forces and posture targets that explain a held grasp,
and primitives fitted to points of an object's surface.

``fit`` takes one static recording of a hand holding an object: its configuration q, the motor
torques it applied, and which sites touched the object. It finds the smallest posture
corrections w and contact forces p for which a template would apply the same torques, within
each motor's breakaway torque F_b (a motor at rest anywhere in that band does not move), by the
linear program ::

    minimize  Σ (w⁺ + w⁻) + γ Σ p
    subject to  |τ_meas − τ_template(w, p)| ≤ F_b,  p ≥ ε where a site touches, p = 0 elsewhere,

with τ_template = τ_gravity + Cᵀ K (w⁺ − w⁻) − Σ J_sᵀ n_s p_s / η_s: posture springs of stiffness K
on the joint angles C q, at rest at the recorded angles plus w, and contact forces p_s along the
inward normals −n_s. η_s is the efficiency of the motors seen along the push of site s
(``ProjectedEfficiency``; 1 when the hand's robot has no efficiency): a template commands its
contact springs 1/η_s times stronger, so p_s are the forces the object felt. It returns a family
in the hand-agnostic syntax and a lookup table of the hand's numbers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.params import Param
from ..mechanisms.coordinates.joints import projected_efficiency
from .allocation import vf2_digits
from .data import Primitive
from .data import family as load_family
from .place import _transform, _turned

GAMMA = Param("fit.gamma", 0.1, unit="rad/N", bounds=(0.0, np.inf))
"""The weight of the contact forces against the posture corrections in the fit."""
EPS = Param("fit.eps", 0.01, unit="N", bounds=(0.0, np.inf))
"""The least force of a site that touches."""


@dataclass
class Fit:
    """What ``fit`` found: the ``forces`` [N] per touching site, the posture ``targets`` [rad]
    per digit (the recorded joint angles plus the corrections), the ``residual`` torques [N·m]
    left within the breakaway band, the ``family`` (a mapping, the family file) and the
    ``table`` of the hand's numbers (forces, targets, λ)."""

    forces: dict[str, float]
    targets: dict[str, np.ndarray]
    residual: np.ndarray
    family: dict[str, Any] = field(default_factory=dict)
    table: dict[str, Any] = field(default_factory=dict)


def fit(
    hand: Any,
    q: Any,
    torque: Any,
    contact: Mapping[str, bool] | Sequence[str],
    normals: Mapping[str, Any],
    *,
    family: Any = "precision_pad",
    gravity: Any = None,
    gamma: Any = GAMMA,
    eps: Any = EPS,
    stiffness: float | None = None,
) -> Fit:
    """Fit a template to one static recording of ``hand``: configuration ``q``, motor
    ``torque`` [N·m] (n_q), the sites in ``contact`` (names, or flags by name, as the
    potentiometers or the skin tell) and their outward surface ``normals`` (in the hand's base
    frame; see ``Primitive.gap`` for a fitted primitive).

    ``gravity`` [N·m] is the torque that holds up the hand at q (zero if None); ``stiffness`` K
    [N·m/rad] of the posture springs defaults to the ``family``'s ``posture`` element. The
    breakaway band is ``hand.breakaway``. Raises when no template explains the recording.
    """
    from scipy.optimize import linprog

    from ..models import Kinematics

    fam = load_family(family)
    q = np.asarray(q, dtype=float)
    tau = np.asarray(torque, dtype=float)
    touching = (
        [s for s, on in contact.items() if on] if isinstance(contact, Mapping) else list(contact)
    )
    unknown = [s for s in touching if s not in hand.sites]
    if unknown:
        raise KeyError(f"the hand map {hand.name!r} has no sites {unknown}")
    k = float(
        stiffness if stiffness is not None else fam.elements.get("posture", {}).get("k", 0.05)
    )
    band = np.broadcast_to(np.ravel(hand.breakaway.value), tau.shape)
    g = np.zeros_like(tau) if gravity is None else np.asarray(gravity, dtype=float)
    kin = Kinematics(hand.robot)
    C = hand.coupling
    m = C.shape[0]
    P = k * C.T  # torque per unit of target correction
    Jn = np.zeros((hand.n_q, len(touching)))
    for j, name in enumerate(touching):
        site = hand.sites[name]
        n = np.asarray(normals[name], dtype=float)
        J = kin.jacobian(q, site.site, offset=site.offset if any(site.offset) else None)
        Jn[:, j] = -(J.T @ (n / np.linalg.norm(n)))  # the torque of pressing with 1 N
    seen = [projected_efficiency(hand.robot, q, push) for push in Jn.T]  # the motors' η_s
    Jn = Jn / np.asarray(seen, dtype=float)
    A = np.hstack([P, -P, Jn])  # τ_template − τ_gravity = A x
    c = np.concatenate(
        [
            np.ones(2 * m),
            float(np.ravel(getattr(gamma, "value", gamma))[0]) * np.ones(len(touching)),
        ]
    )
    least = float(np.ravel(getattr(eps, "value", eps))[0])
    bounds = [(0.0, None)] * (2 * m) + [(least, None)] * len(touching)
    A_ub = np.vstack([A, -A])
    b_ub = np.concatenate([band + tau - g, band - tau + g])
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if result.status != 0:
        raise ValueError(
            f"no template explains this recording within the breakaway band ({result.message}); "
            "check the contact flags, the normals and the gravity torque"
        )
    x = result.x
    w = x[:m] - x[m : 2 * m]
    forces = {name: float(f) for name, f in zip(touching, x[2 * m :], strict=True)}
    angles = C @ q + w
    targets = {d: angles[e["joints"]] for d, e in hand.digits.items()}
    residual = tau - g - A @ x
    out = Fit(forces, targets, residual)
    out.family, out.table = _family(fam, hand, forces, targets)
    return out


def _family(fam: Any, hand: Any, forces: dict[str, float], targets: dict[str, np.ndarray]):
    """The family file (hand-agnostic: digits, groups, the split) and the hand's table."""
    digits = list(hand.digits)
    touching = [d for d in digits if any(s.startswith(f"{d}.") for s in forces)]
    vf1 = [d for d in fam.vf1 if d in touching]
    vf2 = [d for d in touching if d not in vf1 and d != "thumb"]
    per_digit = {d: sum(f for s, f in forces.items() if s.startswith(f"{d}.")) for d in touching}
    out = fam.to_dict()
    out["family"] = f"{fam.name}_fitted"
    out["vf2"] = {"options": [vf2], "default": vf2}
    split = [per_digit.get(d, 0.0) for d in vf2_digits(fam, vf2)]
    out["allocation"] = {**out.get("allocation", {}), "split": [round(s, 6) for s in split]}
    for spec in out["elements"].values():
        if spec.get("coordinate") == "joints":
            spec["target"] = "fitted"
    lam = sum(per_digit[d] for d in vf1) if vf1 else sum(split)
    table = {
        "hand": hand.name,
        "lambda": lam,
        "forces": dict(forces),
        "postures": {"fitted": {d: np.round(a, 6).tolist() for d, a in targets.items()}},
    }
    return out, table


# ---------------------------------------------------------------------------------------------
# Primitives from points
# ---------------------------------------------------------------------------------------------


def fit_primitive(
    points: Any, normals: Any = None, type: str = "sphere"
) -> tuple[Primitive, np.ndarray]:
    """The primitive of ``type`` (sphere, cylinder or box) that best fits ``points`` (k, 3) [m]
    on an object's surface, by least squares on their distance to its surface, and its pose
    (4x4) in the points' frame.

    A cylinder or a box is fitted from several orientations, around the principal axes of the
    ``normals`` (k, 3) if they are given and of the points otherwise, and the best fit is kept. It
    ends where the points end: seen from one side, an object's hidden part is not guessed."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    x = np.atleast_2d(np.asarray(points, dtype=float))
    if len(x) < 4:
        raise ValueError("fit a primitive to at least four points")
    if type == "sphere":
        A = np.hstack([2 * x, np.ones((len(x), 1))])  # |x|² = 2 c·x + (r² − |c|²)
        sol = np.linalg.lstsq(A, np.sum(x**2, axis=1), rcond=None)[0]
        c0, r0 = sol[:3], np.sqrt(max(sol[3] + sol[:3] @ sol[:3], 1e-12))

        def off_sphere(v: np.ndarray) -> np.ndarray:
            return np.linalg.norm(x - v[:3], axis=1) - v[3]

        v = least_squares(off_sphere, np.concatenate([c0, [r0]])).x
        return Primitive("sphere", (abs(v[3]),)), _transform(np.eye(3), v[:3])
    if type not in ("cylinder", "box"):
        raise ValueError(f"fit_primitive fits a sphere, a cylinder or a box, not {type!r}")
    if normals is not None:
        n = np.atleast_2d(np.asarray(normals, dtype=float))
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        axes = np.linalg.eigh(n.T @ n)[1]
    else:
        axes = np.linalg.eigh(np.cov(x.T))[1]
    axes = axes * np.sign(np.linalg.det(axes))
    if type == "cylinder":  # its axis along each principal axis and each diagonal between them
        along = np.vstack([np.eye(3), [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]])
        starts = [_turned(2, axes @ d, 0, axes[:, 0]) for d in along]
    else:  # as they are, and turned by 45° about each
        turns = [np.zeros(3), *(np.pi / 4 * np.eye(3))]
        starts = [axes @ Rotation.from_rotvec(turn).as_matrix() for turn in turns]

    def solve(R0: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, Primitive]:
        local = x @ R0
        low, high = local.min(axis=0), local.max(axis=0)
        half = (high - low) / 2
        size0 = [max(half[0], half[1]), half[2]] if type == "cylinder" else half

        def unpack(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, Primitive]:
            R = R0 @ Rotation.from_rotvec(v[3:6]).as_matrix()
            return v[:3], R, Primitive(type, tuple(np.abs(v[6:]) + 1e-9))

        def residual(v: np.ndarray) -> np.ndarray:
            c, R, prim = unpack(v)
            return prim.gap((x - c) @ R)

        v0 = np.concatenate([R0 @ ((low + high) / 2), np.zeros(3), size0])
        best = least_squares(residual, v0)
        return (float(best.cost), *unpack(best.x))

    _, c, R, prim = min((solve(R0) for R0 in starts), key=lambda fitted: fitted[0])
    # A side that no point reaches could be anywhere beyond them: bring it back to the points.
    local, half = (x - c) @ R, prim.half_extents
    low, high = np.maximum(local.min(axis=0), -half), np.minimum(local.max(axis=0), half)
    if type == "cylinder":
        low[:2], high[:2] = -half[:2], half[:2]
    half = (high - low) / 2
    size = (prim.size[0], half[2]) if type == "cylinder" else tuple(half)
    return Primitive(type, size), _transform(R, c + R @ ((low + high) / 2))
