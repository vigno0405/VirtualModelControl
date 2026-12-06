"""Contact forces from an object's weight, for frictionless contacts.

The squeeze that holds an object of mass m against its weight with friction μ at the contacts is
λ = margin · m g / μ. Each virtual finger pushes with λ: the thumb (VF1) alone, or the palm, which
needs no element since the arm places it; the digits of VF2 share λ, equally unless ``split``
says otherwise, and a digit's share is divided among its pressing sites. In the abducted palm
family the thumb is one more digit of VF2.

A contact spring f = −F tanh(k (d − d_ref)/F) on the surface distance d presses with
F tanh(−k d_ref / F) at contact (d = 0), so its rest d_ref = −(F/k) atanh(f/F) gives the force f.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.params import Param
from .data import _fingers
from .data import family as load_family

MU = Param("mu", 0.5, unit="", bounds=(1e-3, 10.0))
"""The friction coefficient at the contacts, from a tilt test of a hand's skin."""
GRAVITY = 9.81  # [m/s²]


@dataclass
class Allocation:
    """The squeeze ``lam`` λ [N] and the force [N] of each pressing site, ``forces``; the digits
    of ``vf1`` and ``vf2``, and the ``split`` of λ among VF2's digits."""

    lam: float
    forces: dict[str, float]
    vf1: tuple[str, ...]
    vf2: tuple[str, ...]
    split: np.ndarray = field(default_factory=lambda: np.ones(0))

    def digit(self, digit: str) -> float:
        """The force a digit presses with, the sum over its sites [N]."""
        return float(sum(f for site, f in self.forces.items() if site.split(".")[0] == digit))


def pressing_sites(digit: str, sites: str) -> list[str]:
    """The abstract sites a digit presses with: its tip, and its middle phalanx too when
    ``sites`` is ``tips_and_middles``. A thumb that is VF1 presses with its tip only."""
    return [f"{digit}.tip"] + ([f"{digit}.middle"] if sites == "tips_and_middles" else [])


def vf2_digits(family: Any, vf2: Sequence[str]) -> tuple[str, ...]:
    """The digits that share VF2's force: the fingers, and the thumb in a palm family whose
    thumb presses (the abducted one). Refuses a VF2 with a name that is no digit, with one twice,
    or with the thumb when it is VF1."""
    digits = _fingers(vf2, family.vf1, family.name)
    if family.palm and family.thumb == "contact" and "thumb" not in digits:
        digits = (*digits, "thumb")
    return digits


def allocate(
    family: Any,
    mass: float,
    mu: Any = None,
    g: float = GRAVITY,
    margin: float = 1.0,
    *,
    vf2: Sequence[str] | None = None,
    split: Any = None,
) -> Allocation:
    """The contact forces that hold an object of ``mass`` [kg] in a grasp of ``family``.

    λ = ``margin`` m ``g`` / ``mu`` (μ defaults to ``MU``, 0.5), one force per virtual finger,
    split equally among the digits of VF2 (``vf2``, the family's default if None) or by the weights
    ``split`` (one per digit, a Param or numbers). Returns an ``Allocation``.
    """
    family = load_family(family)
    mu = float(np.asarray(getattr(mu, "value", MU.value if mu is None else mu)))
    if not mu > 0.0:
        raise ValueError(f"mu must be positive, got {mu}")
    if not mass >= 0.0 or not g >= 0.0 or not margin > 0.0:
        raise ValueError(
            f"mass and g must be at least 0 and margin positive, got {mass}, {g} and {margin}"
        )
    vf2 = default_vf2(family) if vf2 is None else vf2
    lam = margin * mass * g / mu
    digits = vf2_digits(family, vf2)
    weights = np.ones(len(digits)) if split is None else np.ravel(getattr(split, "value", split))
    if weights.size != len(digits) or np.any(weights < 0) or not weights.sum() > 0:
        raise ValueError(
            f"split needs {len(digits)} weights of at least 0 ({digits}), got {weights}"
        )
    weights = weights / weights.sum()
    forces: dict[str, float] = {}
    if not family.palm:
        for digit in family.vf1:
            sites = pressing_sites(digit, "tips")
            for site in sites:
                forces[site] = float(lam / len(family.vf1) / len(sites))
    for digit, w in zip(digits, weights, strict=True):
        sites = pressing_sites(digit, family.sites)
        for site in sites:
            forces[site] = float(lam * w / len(sites))
    vf1 = () if family.palm else tuple(family.vf1)
    return Allocation(float(lam), forces, vf1, tuple(vf2), weights)


def default_vf2(family: Any) -> tuple[str, ...]:
    """The family's default VF2: its ``vf2.default``, else its option with the most fingers."""
    if family.vf2_default is not None:
        return tuple(family.vf2_default)
    return max((tuple(v) for v in family.vf2_options), key=len)


def rest_offset(force: Any, stiffness: Any, max_force: Any) -> Any:
    """The rest d_ref = −(F/k) atanh(f/F) [m] at which a contact spring of stiffness k [N/m] and
    saturation F [N] presses with ``force`` f [N] at contact; refused for f ≥ F."""
    f, k, F = (np.asarray(x, dtype=float) for x in (force, stiffness, max_force))
    if not np.all(k > 0):
        raise ValueError(f"a contact spring needs a positive stiffness to press, got {k} N/m")
    if np.any(f < 0) or np.any(f >= F):
        raise ValueError(
            f"a contact spring of saturation F = {F} N cannot press with {f} N: the force must "
            "be at least 0 and less than F (raise F, up to the hand's force limit, or lower the "
            "mass, the margin or the squeeze)"
        )
    return -(F / k) * np.arctanh(f / F)


def contact_force(rest: Any, stiffness: Any, max_force: Any) -> Any:
    """The force [N] a contact spring with rest ``rest`` d_ref [m] presses with at contact,
    F tanh(k ‖d_ref‖ / F)."""
    d, k, F = (np.asarray(x, dtype=float) for x in (rest, stiffness, max_force))
    return F * np.tanh(k * np.abs(d) / F)
