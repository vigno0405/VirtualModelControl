"""Where a template puts the object in the hand, unless it is told.

The object's thinnest axis lies along the push that holds it, the palm's normal in a palm family
and the thumb's push in a pad family, and its longest axis as near the knuckle line (the first of
the palm's axes) as that leaves.

In a palm family the object lies on the palm. Where along the palm, the fingers decide: among the
places where they hold it, the middle one. A disk (a cylinder no longer than its diameter) lies on
its face, as the taxonomy draws the power disk (10) and the palmar (30). It and a flat box are held
where each digit's tip touches the object's own surface without pushing it off the palm, and the
palm's friction holds the rest: equal pushes add up to one within atan(μ) of the palm's normal. Any
other object is held where a cylinder of its thickness is (``cylinder_offsets``).

In a pad family the object's center is one where the same digits hold a ball of its thickness
(``sphere_centers``): the one at which the thumb opposes the fingers best, among those where the
object itself stays off the palm, every pressing site touches its surface and the thumb opposes
the fingers within atan(μ). A disk between the thumb's tip and four fingertips faces the palm and
is held around its rim, as the taxonomy draws the precision disk (12); fewer fingers, or the
phalanges too, pinch it by its faces.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .allocation import vf2_digits
from .data import Family, HandMap, Primitive, _outward, _pose
from .feasible import (
    CONE,
    GRAZE,
    TOLERANCE,
    _home_bones,
    _home_samples,
    _opposed,
    _palm,
    _vf2_options,
    cylinder_offsets,
    sphere_centers,
)
from .taxonomy import shape_of


def place(
    hand: HandMap, fam: Family, prim: Primitive, vf2: Any, pose: Any, mu: float
) -> tuple[tuple[str, ...], np.ndarray]:
    """The VF2 and the pose (4x4) of ``prim`` in the hand's base frame: those given, else the
    family's default VF2, or the option with the most fingers, that holds it, and where."""
    if vf2 is None:
        options = _vf2_options(hand, fam)
        options.sort(key=lambda o: (o != fam.vf2_default, -len(o)))
    else:
        options = [tuple(vf2)]
        missing = [d for d in vf2_digits(fam, vf2) if d not in hand.digits]
        if missing:
            raise ValueError(f"the hand {hand.name!r} has no {' nor '.join(missing)} for VF2")
    if fam.palm:
        _palm(hand)  # refuses a hand map without one
    if not options:
        raise ValueError(f"the hand {hand.name!r} has the digits of no VF2 option of {fam.name}")
    if pose is not None:
        return options[0], _pose(pose)
    for option in options:
        found = (_on_palm if fam.palm else _between)(hand, fam, prim, option, mu)
        if found is not None:
            return option, found
    tried = " or ".join("-".join(o) for o in options)
    raise ValueError(
        f"{fam.name} on the hand {hand.name!r} finds no place where {tried} holds "
        f"{_described(prim)} (see vmc.grasp.feasibility() for what it can hold); pass pose= to "
        "set its pose"
    )


def _described(prim: Primitive) -> str:
    """The object in words, for messages."""
    x, y, z = (f"{2000 * h:.0f}" for h in prim.half_extents)
    if prim.type == "sphere":
        return f"a sphere {x} mm across"
    if prim.type == "cylinder":
        name, side = ("disk", "thick") if shape_of(prim)[0] == "disk" else ("cylinder", "long")
        return f"a {name} {x} mm across and {z} mm {side}"
    return f"a {prim.type} of {x} by {y} by {z} mm"


def _axes(prim: Primitive) -> tuple[int, int]:
    """Its thinnest axis and its longest. A disk's thinnest is its own axis."""
    if shape_of(prim)[0] == "disk":
        return 2, 0
    order = np.argsort(prim.half_extents, kind="stable")
    return int(order[0]), int(order[2])


def _turned(thin: int, push: np.ndarray, long: int, across: np.ndarray) -> np.ndarray:
    """The rotation that lays the axis ``thin`` along ``push`` and the axis ``long`` as near
    ``across`` as that leaves."""
    push = push / np.linalg.norm(push)
    side = across - (across @ push) * push
    if np.linalg.norm(side) < 1e-6:  # across is the push: any side does
        side = np.cross(push, np.eye(3)[np.argmin(np.abs(push))])
    R = np.zeros((3, 3))
    R[:, thin], R[:, long] = push, side / np.linalg.norm(side)
    other = 3 - thin - long
    R[:, other] = np.cross(R[:, (other + 1) % 3], R[:, (other + 2) % 3])
    return R


def _transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _pushes(
    hand: HandMap, prim: Primitive, T: np.ndarray, digit: str, sites: Sequence[str]
) -> np.ndarray:
    """The directions (k, 3) in which ``digit`` can push ``prim`` at the pose ``T``: one for each
    sample whose every site in ``sites`` touches the surface within ``TOLERANCE``, its pad facing
    it within ``CONE``, with the digit's bone out of the object; the resultant of equal pushes of
    the sites, in the hand's base frame."""
    tol, cos = float(TOLERANCE.value), np.cos(float(CONE.value))
    R, t = T[:3, :3], T[:3, 3]
    samples = _home_samples(hand, [digit])[digit]
    ok: np.ndarray = np.arange(len(samples.q))
    total: np.ndarray = np.zeros((len(ok), 3))
    for site in sites:
        x = (samples.positions[site][ok] - t) @ R
        near = np.abs(prim.gap(x) - hand.sites[site].skin) <= tol
        ok, x, total = ok[near], x[near], total[near]
        n, pad = _outward(prim, x), samples.normals[site][ok] @ R
        facing = -np.sum(n * pad, axis=1) >= cos * np.linalg.norm(pad, axis=1)
        ok, total = ok[facing], total[facing] - n[facing]
    if len(ok):
        bones = (_home_bones(hand, digit)[ok] - t) @ R
        out = prim.gap(bones.reshape(-1, 3)).reshape(bones.shape[:2]).min(axis=1)
        total = total[out >= hand.sites[f"{digit}.tip"].skin - float(GRAZE.value) - tol]
    return (total / (np.linalg.norm(total, axis=1, keepdims=True) + 1e-18)) @ R.T


def _on_palm(
    hand: HandMap, fam: Family, prim: Primitive, vf2: tuple[str, ...], mu: float
) -> np.ndarray | None:
    """The pose of ``prim`` lying on the palm where ``vf2`` holds it, or None."""
    palm = _palm(hand)
    thin, long = _axes(prim)
    thickness = float(prim.half_extents[thin])
    R = _turned(thin, palm.normal, long, palm.across)

    def at(offset: float) -> np.ndarray:
        height = thickness + palm.skin
        return _transform(R, palm.origin + offset * palm.along + height * palm.normal)

    def held(T: np.ndarray) -> bool:
        total = np.zeros(3)
        for digit in vf2_digits(fam, vf2):
            pushes = _pushes(hand, prim, T, digit, [f"{digit}.tip"])
            if not len(pushes) or (pushes @ palm.normal).min() > 1e-6:
                return False
            total += pushes[np.argmin(pushes @ palm.normal)]
        onto = -float(total @ palm.normal)
        return bool(np.linalg.norm(total + onto * palm.normal) <= mu * onto)

    if shape_of(prim)[0] in ("disk", "flat"):
        offsets = np.array([x for x in palm.offsets() if held(at(x))])
    else:
        offsets = cylinder_offsets(hand, fam, vf2, 2 * thickness)
    return at(float(offsets[len(offsets) // 2])) if len(offsets) else None


def _between(
    hand: HandMap, fam: Family, prim: Primitive, vf2: tuple[str, ...], mu: float
) -> np.ndarray | None:
    """The pose of ``prim`` between the thumb and ``vf2``, or None."""
    palm = _palm(hand) if hand.palm else None
    across = np.array([1.0, 0.0, 0.0]) if palm is None else palm.across
    thin, long = _axes(prim)
    disk = shape_of(prim)[0] == "disk"
    facing = palm if disk and fam.sites == "tips" and len(vf2) == 4 else None
    size = 2 * float(prim.half_extents[thin if facing is None else long])
    check = sphere_centers(hand, fam, vf2, size, mu=mu)
    for k in np.argsort(check.angles, kind="stable"):
        push = check.axes[k] if facing is None else facing.normal
        T = _transform(_turned(thin, push, long, across), check.centers[k])
        if prim.type == "sphere":  # the check was on the object itself
            return T
        if _off_palm(hand, prim, T) and _opposes(hand, fam, prim, T, vf2, mu):
            return T
    return None


def _off_palm(hand: HandMap, prim: Primitive, T: np.ndarray) -> bool:
    """Whether ``prim`` at the pose ``T`` stays off the palm."""
    if not hand.palm:
        return True
    palm = _palm(hand)
    step = max(palm.skin, 0.005)  # [m] between the points of the palm that are checked
    u, v = (np.linspace(-h, h, int(np.ceil(2 * h / step)) + 1) for h in palm.half)
    grid = u[:, None, None] * palm.across + v[None, :, None] * palm.along
    points = palm.origin + grid.reshape(-1, 3)
    gaps = prim.gap((points - T[:3, 3]) @ T[:3, :3])
    return bool(gaps.min() >= palm.skin - float(TOLERANCE.value))


def _opposes(
    hand: HandMap, fam: Family, prim: Primitive, T: np.ndarray, vf2: tuple[str, ...], mu: float
) -> bool:
    """Whether the thumb and ``vf2`` hold ``prim`` at the pose ``T``: every pressing site touches
    it, and the thumb opposes the fingers within atan(μ)."""
    pushes = []
    for digit, which in (("thumb", "tips"), *((d, fam.sites) for d in vf2)):
        pushes.append(_pushes(hand, prim, T, digit, hand.pressing(digit, which)))
        if not len(pushes[-1]):
            return False
    return bool(_opposed(pushes[0], pushes[1:])[0] <= np.arctan(mu))
