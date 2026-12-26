"""Rigid trees: chains of joints that branch, by the product of exponentials."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import casadi as ca

from ...core.registry import register
from ...math import exp_so3
from .poe import SerialChain


@register("model", "tree")
class RigidTree(SerialChain):
    """Joints that branch: a ``SerialChain`` in which each joint names the one it is mounted on.

    ``parents`` has one entry per joint, the number (from 1) of the joint that carries it, or 0 for
    a joint on the base; a joint comes after its parent. Everything else is as for the chain: the
    axes, points and sites are given in the base frame with every joint at 0, and a site moves with
    the joint ``after`` (1-based) and with the ones that carry it. ``joint_names`` are optional, one
    per joint (``joint_index`` finds a joint by its name).
    """

    def __init__(
        self,
        joints: Sequence[str | Sequence[Any]],
        axes: Sequence[Any],
        points: Sequence[Any],
        sites: Mapping[str, tuple[Any, ...]],
        parents: Sequence[int],
        joint_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__(joints, axes, points, sites)
        self.parents = [int(parent) for parent in parents]
        if len(self.parents) != len(self.joints):
            raise ValueError("give one parent per joint")
        if any(not 0 <= parent <= i for i, parent in enumerate(self.parents)):
            raise ValueError("a joint comes after its parent, a number from 1 (0 is the base)")
        self.joint_names = None if joint_names is None else tuple(joint_names)
        if self.joint_names is not None and len(set(self.joint_names)) != len(self.joints):
            raise ValueError("give one name per joint, each once")

    def path(self, joint: int) -> list[int]:
        """The joints (from 1) that move what is mounted on ``joint``, base to tip."""
        out: list[int] = []
        while joint:
            out.append(joint)
            joint = self.parents[joint - 1]
        return out[::-1]

    def joint_index(self, name: str) -> int:
        """Where the coordinate of the joint ``name`` sits in q (the first, for a joint with
        several)."""
        if self.joint_names is None or name not in self.joint_names:
            raise KeyError(f"unknown joint {name!r}; joints: {self.joint_names}")
        return int(self._start[self.joint_names.index(name)])

    def frame(self, q: Any, at: str, p: dict[str, Any]) -> tuple[Any, Any]:
        """(R, position) of a site."""
        if at not in self.site_joint:
            raise KeyError(f"unknown site {at!r}; sites: {self.sites}")
        R, pos = self._pose(self.site_joint[at], q, p)
        R_site = exp_so3(ca.reshape(p[f"{at}.rotation"], 3, 1))
        return ca.mtimes(R, R_site), pos + ca.mtimes(R, ca.reshape(p[f"{at}.position"], 3, 1))

    def _pose(self, joint: int, q: Any, p: dict[str, Any]) -> tuple[Any, Any]:
        """The motion of what is mounted on ``joint`` (from 1), from its place at q = 0."""
        R, pos = ca.DM.eye(3), ca.DM.zeros(3, 1)
        for i in self.path(joint):
            Ri, ti = self._joint(i - 1, q, p)
            R, pos = ca.mtimes(R, Ri), pos + ca.mtimes(R, ti)
        return R, pos

    def joint_points(self, q: Any, p: dict[str, Any]) -> list[Any]:
        """Positions of the joints' axis points at q, in the order of the joints (for drawing)."""
        out = []
        for i, parent in enumerate(self.parents):
            R, pos = self._pose(parent, q, p)
            out.append(pos + ca.mtimes(R, ca.reshape(p[f"j{i + 1}.point"], 3, 1)))
        return out

    def branches(self) -> list[list[int]]:
        """The path (joints from 1, base to tip) to each joint that carries no other."""
        return [self.path(i) for i in range(1, len(self.joints) + 1) if i not in set(self.parents)]

    def to_dict(self) -> dict[str, Any]:
        """Constructor arguments at the current Param values."""
        names = None if self.joint_names is None else list(self.joint_names)
        return {**super().to_dict(), "type": "tree", "parents": self.parents, "joint_names": names}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RigidTree:
        """Inverse of ``to_dict``."""
        sites = {name: tuple(spec) for name, spec in data["sites"].items()}
        return cls(
            data["joints"],
            data["axes"],
            data["points"],
            sites,
            data["parents"],
            data.get("joint_names"),
        )
