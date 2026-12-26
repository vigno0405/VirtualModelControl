"""Franka Research 3: the seven-joint arm, alone or with the Franka Hand, from Franka's own URDF.

The numbers are those of ``franka_description`` 1.3.0 (Franka Robotics GmbH, Apache License 2.0),
without the meshes: see the folder ``franka_description`` next to this file.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

import numpy as np

from ..core.registry import register
from ..mechanisms import Mechanism
from . import urdf as _urdf
from .urdf import GRAVITY, LinkPoint

HOME = (0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4)
"""Franka's ready pose [rad]: the elbow bent, the flange pointing down."""
OPENING = 0.08
"""The width [m] between the fingers of the open hand."""


def urdf(hand: bool = False, opening: float = OPENING) -> str:
    """The URDF of the arm as text, for ``urdf.load``, MuJoCo or another program: seven joints,
    and with ``hand`` the Franka Hand, its two fingers held ``opening`` [m] apart."""
    source = files(__package__) / "franka_description" / "fr3.urdf"
    root = _urdf.read(source.read_text(encoding="utf-8"))
    if hand:
        if not 0.0 <= opening <= OPENING:
            raise ValueError(f"the hand opens from 0 to {OPENING} m, not {opening}")
        return _urdf.text(_urdf.lock(root, {"fr3_finger_joint1": opening / 2}))
    names = {"fr3_hand", "fr3_hand_tcp", "fr3_leftfinger", "fr3_rightfinger"}
    for element in list(root):
        child = element.find("child")
        if element.get("name") in names or (child is not None and child.get("link") in names):
            root.remove(element)
    return _urdf.text(root)


@register("robot", "franka.arm")
def arm(
    name: str = "fr3",
    *,
    hand: bool = False,
    gravity: Any = GRAVITY,
    opening: float = OPENING,
) -> Mechanism:
    """The FR3; q holds its seven joint angles [rad], and the commands are joint torques [N·m].

    Every link of the URDF is a site; ``flange`` is the end of the arm and, with ``hand``, ``tcp``
    the point between the fingertips (held ``opening`` [m] apart). ``gravity`` is in the base frame
    [m/s²]. The real arm compensates its own weight, and that of the end effector set in Franka's
    Desk, before it adds the commanded torques: for it, use ``gravity=None``. The limits of the
    joints are Params, as for any robot of ``urdf.load``.
    """
    sites = {"flange": "fr3_link8", **({"tcp": "fr3_hand_tcp"} if hand else {})}
    return _urdf.load(urdf(hand, opening), name, gravity=gravity, sites=sites)


def link_points(hand: bool = False, spacing: float = 0.1) -> list[LinkPoint]:
    """Spheres that cover the moving links, from Franka's collision capsules
    (``urdf.link_points``). The fingers have no capsules of their own: only what is inside the
    hand's capsules is covered."""
    return _urdf.link_points(urdf(hand), spacing)
