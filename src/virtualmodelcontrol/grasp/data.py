"""Grasp data: families, hand maps, objects and environments, from YAML files or dictionaries.

A family says which digits press and how; a hand map says where a hand's digits and sites are; an
object entry gives the primitive the hand closes on and its mass; an environment gives planes the
fingers must stay out of. None of them names a motor ID: the hand map is the only place that
knows the robot, through the robot mechanism it carries.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import casadi as ca
import numpy as np

from ..core.backends import translate
from ..core.params import Binding, Param, ParamSet
from ..mechanisms import (
    BoxDistance,
    Context,
    Coordinate,
    CylinderDistance,
    Joint,
    SphereDistance,
    SuperquadricDistance,
)
from ..mechanisms.coordinates.geometry import SurfaceDistance
from . import taxonomy

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
"""The digits, thumb first; a hand map lists the ones its hand has."""

FAMILY_NAMES = tuple(taxonomy.FAMILIES)
"""The families shipped with the library."""

GROUP_ON = ("vf1", "vf2", "thumb", "idle", "fingers", "all")
"""What an element of a family acts on: the digits of VF1 or VF2, the thumb, the fingers in
neither (idle), the four fingers, or every digit."""

GATES = (0, 1, "ramp")


def _where(path: Sequence[str]) -> str:
    return ".".join(str(p) for p in path) or "(top)"


def _check(spec: Any, path: Sequence[str], allowed: Sequence[str], required=()) -> dict:
    if not isinstance(spec, Mapping):
        raise ValueError(f"{_where(path)}: expected a mapping, got {spec!r}")
    unknown = sorted(set(spec) - set(allowed))
    if unknown:
        raise ValueError(f"{_where(path)}: unknown keys {unknown}; allowed: {sorted(allowed)}")
    missing = [k for k in required if k not in spec]
    if missing:
        raise ValueError(f"{_where(path)}: missing keys {missing}")
    return dict(spec)


def _fingers(vf2: Any, vf1: Sequence[str], where: str) -> tuple[str, ...]:
    """VF2 as a tuple: at least one digit, each once, none of them in ``vf1``."""
    digits = () if isinstance(vf2, str) else tuple(vf2)
    allowed = [d for d in DIGITS if d not in vf1]
    if not digits or len(set(digits)) < len(digits) or any(d not in allowed for d in digits):
        raise ValueError(f"{where}: VF2 lists digits among {allowed}, each once, got {vf2!r}")
    return digits


def _orthonormal(M: np.ndarray) -> np.ndarray | None:
    """The orthonormal matrix nearest to ``M`` (3, 3), so that the numbers a file rounds give one,
    or None when M is not within 0.01 of one."""
    if M.shape != (3, 3) or not np.allclose(M @ M.T, np.eye(3), atol=0.01):
        return None
    u, _, v = np.linalg.svd(M)
    return u @ v


def _read(source: Any) -> tuple[dict, str]:
    """A mapping, or the YAML file at a path, and a name for messages."""
    import yaml

    if isinstance(source, Mapping):
        return copy.deepcopy(dict(source)), "(dict)"
    path = Path(source)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}, str(path)


# ---------------------------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------------------------


@dataclass
class Phase:
    """A phase of a grasp: its ``name``, its range of the phase variable ``z`` [0, 1], and the
    gate of each element group: 0 (off), 1 (on) or ``"ramp"`` (from the previous phase's value to
    the next one's, linearly in z). A group a phase does not name is on."""

    name: str
    z: tuple[float, float]
    gates: dict[str, Any] = field(default_factory=dict)


@dataclass
class Family:
    """A grasp family: what VF1 is (``palm`` or ``thumb``), the thumb's mode (``contact`` or
    ``posture``), the VF2 options, the pressing sites (``tips`` or ``tips_and_middles``), the
    element groups, the phases, the allocation and the optional schedules over z.

    ``elements`` maps a group name to its spec: ``on`` (see ``GROUP_ON``), ``coordinate``
    (``surface_distance`` or ``joints``), one of ``spring`` (``tanh``, ``linear``), ``damper``
    (``linear``) or ``source`` (``gravity_compensation``), and its gains in SI units: ``k``
    [N/m on a distance, N·m/rad on joints], ``F`` [N], ``c`` [N·s/m], ``target`` (a posture of the
    hand map).
    """

    name: str
    taxonomy: dict[str, str]
    cells: tuple[int, ...]
    vf1: tuple[str, ...]
    vf2_options: tuple[tuple[str, ...], ...]
    sites: str
    elements: dict[str, dict[str, Any]]
    phases: list[Phase]
    allocation: dict[str, Any]
    thumb: str
    schedules: list[dict[str, Any]] = field(default_factory=list)
    vf2_default: tuple[str, ...] | None = None

    @property
    def palm(self) -> bool:
        """True when the palm is VF1 (palm opposition)."""
        return self.vf1 == ("palm",)

    @property
    def groups(self) -> list[str]:
        """The element groups that carry a gate (every group but a source)."""
        return [g for g, spec in self.elements.items() if "source" not in spec]

    def to_dict(self) -> dict[str, Any]:
        """The family as the mapping its file holds."""
        vf2: dict[str, Any] = {"options": [list(o) for o in self.vf2_options]}
        if self.vf2_default is not None:
            vf2["default"] = list(self.vf2_default)
        out: dict[str, Any] = {
            "family": self.name,
            "taxonomy": dict(self.taxonomy),
            "cells": list(self.cells),
            "vf1": list(self.vf1),
            "thumb": self.thumb,
            "vf2": vf2,
            "sites": self.sites,
            "elements": copy.deepcopy(self.elements),
            "phases": [
                {"name": p.name, "z": list(p.z), "gates": dict(p.gates)} for p in self.phases
            ],
            "allocation": dict(self.allocation),
        }
        if self.schedules:
            out["schedules"] = copy.deepcopy(self.schedules)
        return out


_FAMILY_KEYS = (
    "family",
    "taxonomy",
    "cells",
    "vf1",
    "thumb",
    "vf2",
    "sites",
    "elements",
    "phases",
    "allocation",
    "schedules",
)
_GAINS = {
    ("tanh", "spring", "surface_distance"): ("k", "F"),
    ("linear", "damper", "surface_distance"): ("c",),
    ("linear", "spring", "joints"): ("k", "target"),
}
"""The elements a family can have, and the gains each one takes."""
_OPTIONAL = {("tanh", "spring", "surface_distance"): ("max_power", "d_ref")}
"""The gains an element may also take: a contact spring's power limit [W], and the penetration its
sites start at [m]."""


def family(source: Any) -> Family:
    """A family: a shipped one by name (``"precision_pad"``), a YAML file, or a mapping."""
    import yaml

    if isinstance(source, Family):
        return source
    if isinstance(source, str) and source in FAMILY_NAMES:
        text = resources.files(__package__).joinpath(f"families/{source}.yaml").read_text("utf-8")
        spec, where = yaml.safe_load(text), f"families/{source}.yaml"
    else:
        spec, where = _read(source)
    return _family(spec, where)


def _element(spec: Any, path: Sequence[str]) -> dict[str, Any]:
    """One element of a family, checked: what it is (``_GAINS``), what it acts on and its gains,
    with the coordinate it has by default (``joints``) filled in."""
    if isinstance(spec, Mapping) and True in spec:  # YAML 1.1 reads a bare `on` as True
        spec = {("on" if k is True else k): v for k, v in spec.items()}
    kind_keys = ("spring", "damper", "source")
    keys = ("on", "coordinate", *kind_keys, "k", "F", "c", "target", "max_power", "d_ref")
    out = _check(spec, path, keys)
    kinds = [k for k in kind_keys if k in out]
    if len(kinds) != 1:
        raise ValueError(f"{_where(path)}: give one of spring, damper or source")
    if kinds == ["source"]:
        if out["source"] != "gravity_compensation":
            raise ValueError(f"{_where(path)}: unknown source {out['source']!r}")
        return _check(out, path, ("source",))
    on = out.get("on", "all")
    for o in [on] if isinstance(on, str) else on:
        if o not in GROUP_ON:
            raise ValueError(f"{_where(path)}.on: {o!r} is not one of {GROUP_ON}")
    kind, coordinate = kinds[0], out.setdefault("coordinate", "joints")
    gains = _GAINS.get((out[kind], kind, coordinate))
    if gains is None:
        known = ", ".join(f"a {law} {what} on {y}" for law, what, y in _GAINS)
        raise ValueError(
            f"{_where(path)}: no {out[kind]} {kind} on {coordinate}; an element is one of: {known}"
        )
    optional = tuple(g for g in _OPTIONAL.get((out[kind], kind, coordinate), ()) if g in out)
    _check(out, path, ("on", "coordinate", kind, *gains, *optional), gains)
    for gain in (*gains, *optional):
        if gain != "target" and not float(out[gain]) >= 0.0:
            raise ValueError(f"{_where(path)}.{gain}: must be at least 0, got {out[gain]}")
    return out


def _family(spec: dict, where: str) -> Family:
    spec = _check(spec, (where,), _FAMILY_KEYS, ("family", "vf1", "vf2", "elements", "phases"))
    if spec["vf1"] not in (["thumb"], ["palm"], ("thumb",), ("palm",)):
        raise ValueError(f"{where}.vf1: [thumb] or [palm], got {spec['vf1']!r}")
    vf1 = tuple(spec["vf1"])
    thumb = spec.get("thumb", "contact" if vf1 == ("thumb",) else "posture")
    if thumb not in ("contact", "posture"):
        raise ValueError(f"{where}.thumb: contact or posture, got {thumb!r}")
    vf2 = _check(spec["vf2"], (where, "vf2"), ("options", "default"), ("options",))
    options = tuple(
        _fingers(o, vf1, f"{where}.vf2.options[{k}]") for k, o in enumerate(vf2["options"])
    )
    default = _fingers(vf2["default"], vf1, f"{where}.vf2.default") if vf2.get("default") else None
    elements = {
        name: _element(element, (where, "elements", name))
        for name, element in (spec["elements"] or {}).items()
    }
    phases = []
    for k, phase in enumerate(spec["phases"]):
        path = (where, "phases", str(k))
        phase = _check(phase, path, ("name", "z", "gates"), ("name", "z"))
        gates = dict(phase.get("gates") or {})
        for group, gate in gates.items():
            if group not in elements:
                raise ValueError(f"{_where(path)}.gates: no element group named {group!r}")
            if gate not in GATES:
                raise ValueError(f"{_where(path)}.gates.{group}: {gate!r} is not 0, 1 or ramp")
        z = (float(phase["z"][0]), float(phase["z"][1]))
        phases.append(Phase(str(phase["name"]), z, gates))
    edges = [p.z for p in phases]
    if (
        not edges
        or edges[0][0] != 0.0
        or edges[-1][1] != 1.0
        or any(a[1] != b[0] for a, b in itertools.pairwise(edges))
        or any(start > end for start, end in edges)
    ):
        raise ValueError(f"{where}.phases: the phases must cover z from 0 to 1 in order")
    allocation = spec.get("allocation") or {"model": "frictionless_squeeze"}
    allocation = _check(allocation, (where, "allocation"), ("model", "mu", "split"))
    for key, known in (("model", "frictionless_squeeze"), ("split", "equal_per_vf")):
        value = allocation.get(key, known)
        if isinstance(value, str) and value != known:
            raise ValueError(f"{where}.allocation.{key}: unknown {value!r}; known: {known!r}")
    sites = spec.get("sites", "tips")
    if sites not in ("tips", "tips_and_middles"):
        raise ValueError(f"{where}.sites: tips or tips_and_middles, got {sites!r}")
    keys, needed = ("param", "points", "interpolation"), ("param", "points")
    schedules = [
        _check(schedule, (where, "schedules", str(k)), keys, needed)
        for k, schedule in enumerate(spec.get("schedules") or [])
    ]
    return Family(
        name=str(spec["family"]),
        taxonomy=dict(spec.get("taxonomy") or {}),
        cells=tuple(spec.get("cells") or taxonomy.FAMILIES.get(spec["family"], ())),
        vf1=vf1,
        vf2_options=options,
        sites=sites,
        elements=elements,
        phases=phases,
        allocation=allocation,
        thumb=thumb,
        schedules=schedules,
        vf2_default=default,
    )


# ---------------------------------------------------------------------------------------------
# Hand maps
# ---------------------------------------------------------------------------------------------


@dataclass
class Site:
    """An abstract site of a hand (``index.tip``): the robot's ``site`` and an ``offset`` [m] in
    that site's frame, on the bone axis; ``skin`` [m] from there to the pad's surface, along the
    pad's ``normal`` in the same frame (a unit vector, on the palm side)."""

    site: str
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    skin: float = 0.0
    normal: tuple[float, float, float] = (0.0, 1.0, 0.0)


@dataclass
class HandMap:
    """What grasp code knows of a hand, as data.

    ``robot`` is the robot mechanism; ``digits`` maps each digit to the rows of its joints in the
    hand's joint angles (``joints``, the coupling times q, or q itself) and their names;
    ``sites`` maps abstract sites (``thumb.tip``, ``index.middle``, ...) to ``Site``; ``palm``
    holds the palm's plane on the bone side (``origin``, ``normal``, ``axes`` across and along it,
    ``half_sizes`` [m]) and its ``skin`` [m], and is empty if the file gives none; ``postures``
    maps names (open, pregrasp, abducted, adducted, extended) to joint angles [rad] per digit;
    ``approach`` maps family names to the wrist angles [rad]; ``actuation`` is ``full`` (the
    coupling is invertible) or ``under``; ``coupling`` is the joint angles per q; ``limits`` the
    lower and upper joint angles [rad]; ``breakaway`` [N·m] per motor, for ``Slip``;
    ``force_limit`` [N], the upper bound of every contact spring's saturation force;
    ``loop_delay`` [s], for simulations; ``shared`` the rows of q that move more than one digit.
    """

    name: str
    robot: Any
    digits: dict[str, dict[str, Any]]
    sites: dict[str, Site]
    palm: dict[str, Any]
    postures: dict[str, dict[str, list[float]]]
    approach: dict[str, dict[str, Any]]
    actuation: str
    coupling: np.ndarray
    limits: tuple[np.ndarray, np.ndarray]
    breakaway: Param
    force_limit: Param
    loop_delay: Param
    shared: tuple[int, ...] = ()
    home: np.ndarray | None = None

    @property
    def n_joints(self) -> int:
        """The number of joint angles."""
        return int(self.coupling.shape[0])

    @property
    def n_q(self) -> int:
        """The number of the robot's coordinates q (its motor angles on a coupled hand)."""
        return int(self.coupling.shape[1])

    def posture(self, name: str, digit: str) -> np.ndarray:
        """The joint angles [rad] of ``digit`` in posture ``name``."""
        try:
            return np.asarray(self.postures[name][digit], dtype=float)
        except KeyError:
            raise KeyError(
                f"the hand map {self.name!r} has no posture {name!r} for {digit!r}"
            ) from None

    def q_of(self, joints: np.ndarray) -> np.ndarray:
        """The q that gives the joint angles ``joints`` best (least squares, exact on a fully
        actuated hand)."""
        return np.linalg.lstsq(self.coupling, np.asarray(joints, dtype=float), rcond=None)[0]

    def joints_of(self, postures: Mapping[str, str] | str) -> np.ndarray:
        """Joint angles from one posture name, or a posture name per digit."""
        out = np.zeros(self.n_joints)
        for digit, spec in self.digits.items():
            name = postures if isinstance(postures, str) else postures.get(digit, "open")
            out[spec["joints"]] = self.posture(name, digit)
        return out

    def pressing(self, digit: str, which: str) -> list[str]:
        """The abstract sites of ``digit`` that press: ``tips`` or ``tips_and_middles``."""
        names = [f"{digit}.tip"] + ([f"{digit}.middle"] if which == "tips_and_middles" else [])
        missing = [n for n in names if n not in self.sites]
        if missing:
            raise KeyError(f"the hand map {self.name!r} has no sites {missing}")
        return names


_HAND_KEYS = (
    "hand",
    "actuation",
    "digits",
    "sites",
    "skin",
    "palm",
    "postures",
    "approach",
    "force_limit",
    "breakaway",
    "loop_delay",
)


def hand_map(
    source: Any,
    robot: Any,
    *,
    coupling: Any = None,
    limits: Any = None,
    breakaway: Any = None,
) -> HandMap:
    """A hand map from a YAML file or a mapping, for the robot mechanism ``robot``.

    ``coupling`` (joint angles per q; the robot model's coupling if it has one, else identity) and
    ``limits`` (lower and upper joint angles [rad]) come from the robot's own module, since they
    are its data already; ``breakaway`` [N·m] overrides the file's.
    """
    spec, where = _read(source)
    spec = _check(spec, (where,), _HAND_KEYS, ("hand", "digits", "sites", "postures"))
    if coupling is None:
        model_coupling = getattr(getattr(robot, "model", None), "coupling", None)
        n = robot.model.space.nq
        coupling = np.eye(n) if model_coupling is None else model_coupling.value
    coupling = np.atleast_2d(np.asarray(coupling, dtype=float))
    n_joints = coupling.shape[0]
    if limits is None:
        limits = (np.full(n_joints, -np.pi), np.full(n_joints, np.pi))
    lower, upper = (np.asarray(x, dtype=float) for x in limits)
    actuation = spec.get("actuation", "full")
    if actuation not in ("full", "under"):
        raise ValueError(f"{where}.actuation: full or under, got {actuation!r}")
    skin = float(spec.get("skin", 0.0))
    sites = {}
    for name, entry in spec["sites"].items():
        keys = ("site", "offset", "skin", "normal")
        entry = _check(entry, (where, "sites", name), keys, ("site",))
        offset = tuple(float(x) for x in entry.get("offset", (0.0, 0.0, 0.0)))
        n = np.asarray(entry.get("normal", (0.0, 1.0, 0.0)), dtype=float)
        if n.shape != (3,) or not np.linalg.norm(n) > 0.0:
            raise ValueError(f"{where}.sites.{name}.normal: three numbers, not all zero, got {n}")
        sites[name] = Site(
            str(entry["site"]),
            offset,  # type: ignore[arg-type]
            float(entry.get("skin", skin)),
            tuple((n / np.linalg.norm(n)).tolist()),
        )
    digits = {}
    for digit, entry in spec["digits"].items():
        if digit not in DIGITS:
            raise ValueError(f"{where}.digits: unknown digit {digit!r}")
        entry = _check(entry, (where, "digits", digit), ("joints", "names"), ("joints",))
        digits[digit] = {"joints": list(entry["joints"]), "names": list(entry.get("names", []))}
    palm = _palm(spec["palm"], where, skin) if spec.get("palm") else {}
    postures = {k: _check(v, (where, "postures", k), DIGITS) for k, v in spec["postures"].items()}
    approach = {
        k: _check(v, (where, "approach", k), ("wrist",))
        for k, v in (spec.get("approach") or {}).items()
    }
    motors = np.abs(coupling) > 1e-12
    owners = [
        {d for d, e in digits.items() if motors[e["joints"], m].any()}
        for m in range(coupling.shape[1])
    ]
    shared = tuple(m for m, o in enumerate(owners) if len(o) > 1)
    n_motors = coupling.shape[1]
    value = spec.get("breakaway", 0.0) if breakaway is None else breakaway
    return HandMap(
        name=str(spec["hand"]),
        robot=robot,
        digits=digits,
        sites=sites,
        palm=palm,
        postures=postures,
        approach=approach,
        actuation=actuation,
        coupling=coupling,
        limits=(lower, upper),
        breakaway=Param(
            "breakaway",
            np.broadcast_to(value, (n_motors,)).copy(),
            unit="N*m",
            bounds=(0.0, np.inf),
        ),
        force_limit=Param(
            "force_limit", spec.get("force_limit", np.inf), unit="N", bounds=(0.0, np.inf)
        ),
        loop_delay=Param("loop_delay", spec.get("loop_delay", 0.0), unit="s", bounds=(0, 1)),
        shared=shared,
    )


def _palm(spec: Any, where: str, skin: float) -> dict[str, Any]:
    """The palm's plane, checked, with its ``normal`` and ``axes`` made orthonormal."""
    needed = ("origin", "normal", "axes", "half_sizes")
    palm = _check(spec, (where, "palm"), (*needed, "skin"), needed)
    rows = np.array([palm["normal"], *palm["axes"]], dtype=float)
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    frame = _orthonormal(rows / np.where(length > 0.0, length, 1.0))
    if frame is None:
        raise ValueError(
            f"{where}.palm: the normal and the two axes must be at right angles, and none zero, "
            f"got {rows.tolist()}"
        )
    palm.setdefault("skin", skin)
    return {**palm, "normal": frame[0].tolist(), "axes": frame[1:].tolist()}


# ---------------------------------------------------------------------------------------------
# Objects and environments
# ---------------------------------------------------------------------------------------------

PRIMITIVES = {
    "sphere": ("radius",),
    "cylinder": ("radius", "half_height"),
    "box": ("half_x", "half_y", "half_z"),
    "superquadric": ("a", "b", "c", "e1", "e2"),
}
"""The primitives and what their ``size`` lists [m, and exponents for the superquadric], in their
own frame: a cylinder along its z axis, a box with its sides along the axes."""


def _pose(spec: Any) -> np.ndarray:
    """A pose as a 4x4 transform, from one or from a mapping of ``position`` [m] and ``rotation``
    (3x3). Its rotation must be one within 0.01, and comes back as the nearest true one."""
    T = np.eye(4)
    if isinstance(spec, Mapping):
        _check(spec, ("a pose",), ("position", "rotation"))
        T[:3, :3] = np.reshape(spec.get("rotation", np.eye(3)), (3, 3))
        T[:3, 3] = np.reshape(spec.get("position", np.zeros(3)), 3)
    elif spec is not None:
        T = np.array(spec, dtype=float)
    if T.shape != (4, 4) or not np.allclose(T[3], (0, 0, 0, 1)) or not np.all(np.isfinite(T)):
        raise ValueError(
            "a pose is a 4x4 transform, with the last row (0, 0, 0, 1), or a mapping of position "
            f"and rotation, got {T.tolist()}"
        )
    R = _orthonormal(T[:3, :3])
    if R is None or np.linalg.det(R) < 0.0:
        raise ValueError(
            "the 3x3 part of a pose must be a rotation, not scaled, sheared or mirrored, got "
            f"{T[:3, :3].tolist()}"
        )
    T[:3, :3] = R
    return T


@dataclass
class Primitive:
    """A shape to grasp: ``type`` (see ``PRIMITIVES``), ``size`` [m] and ``pose_in_marker``, its
    frame in the frame of the marker that tracks it (4x4)."""

    type: str
    size: tuple[float, ...]
    pose_in_marker: np.ndarray = field(default_factory=lambda: np.eye(4))

    def __post_init__(self) -> None:
        if self.type not in PRIMITIVES:
            raise ValueError(f"no primitive {self.type!r}; known: {sorted(PRIMITIVES)}")
        need = len(PRIMITIVES[self.type])
        self.size = tuple(float(s) for s in np.atleast_1d(self.size))
        if len(self.size) != need or not all(s > 0.0 for s in self.size):
            raise ValueError(
                f"a {self.type} has the size {PRIMITIVES[self.type]}, all positive, got "
                f"{list(self.size)}"
            )

    @property
    def half_extents(self) -> np.ndarray:
        """Its half sizes along its own x, y and z axes [m]."""
        s = self.size
        if self.type == "sphere":
            return np.full(3, s[0])
        if self.type == "cylinder":
            return np.array([s[0], s[0], s[1]])
        return np.array(s[:3])

    @property
    def opening(self) -> float:
        """The size [m] that sets the hand's opening: its thinnest extent."""
        return float(2 * self.half_extents.min())

    def surface(self, n: int = 24) -> np.ndarray:
        """Points [m] on its surface, in its own frame, (k, 3): for drawings."""
        u = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)[:, None]
        v = np.linspace(-np.pi, np.pi, n, endpoint=False)[None, :]
        s = self.size
        if self.type == "cylinder":
            z = np.linspace(-s[1], s[1], 5)[:, None]
            ring = np.stack(np.broadcast_arrays(s[0] * np.cos(v), s[0] * np.sin(v), z), -1)
            return ring.reshape(-1, 3)
        half = self.half_extents
        e1, e2 = (
            (1.0, 1.0) if self.type == "sphere" else (0.1, 0.1) if self.type == "box" else s[3:]
        )

        def power(x: np.ndarray, e: float) -> np.ndarray:
            return np.sign(x) * np.abs(x) ** e

        cu, su, cv, sv = power(np.cos(u), e1), power(np.sin(u), e1), np.cos(v), np.sin(v)
        x = half[0] * cu * power(cv, e2)
        y = half[1] * cu * power(sv, e2)
        z = half[2] * su * np.ones_like(v)
        return np.stack(np.broadcast_arrays(x, y, z), -1).reshape(-1, 3)

    def gap(self, points: Any) -> np.ndarray:
        """The signed distance [m] of ``points`` (k, 3), in its own frame, to its surface: the
        values of ``distance`` (a box is sharp)."""
        return _gap(self.type)(np.atleast_2d(points), self.size)

    def params(self) -> dict[str, Param]:
        """Its size as live Params (``stage`` scope), for a template: ``object.radius`` and
        ``object.half_height`` [m], ``object.half_sizes`` [m], or ``object.sizes`` [m] and
        ``object.exponents``, as fit its type."""
        s, m = self.size, {"unit": "m", "scope": "stage", "bounds": (0.0, np.inf)}
        if self.type == "sphere":
            return {"radius": Param("object.radius", s[0], **m)}  # type: ignore[arg-type]
        if self.type == "cylinder":
            return {
                "radius": Param("object.radius", s[0], **m),  # type: ignore[arg-type]
                "half_height": Param("object.half_height", s[1], **m),  # type: ignore[arg-type]
            }
        if self.type == "box":
            return {"half_sizes": Param("object.half_sizes", s, **m)}  # type: ignore[arg-type]
        return {
            "sizes": Param("object.sizes", s[:3], **m),  # type: ignore[arg-type]
            "exponents": Param(
                "object.exponents", s[3:], unit="", scope="stage", bounds=(0.05, 4.0)
            ),
        }

    def distance(
        self, point: Coordinate, *, width: Any = None, params: Mapping[str, Param] | None = None
    ) -> SurfaceDistance:
        """The signed distance [m] of ``point`` (a coordinate in the primitive's own frame) to its
        surface. A box takes rounded edges of ``width`` [m]. ``params`` (from ``params``) gives its
        size as Params; by default it is the numbers of ``size``."""
        s, zero, p = self.size, (0.0, 0.0, 0.0), dict(params or {})
        if self.type == "sphere":
            return SphereDistance(point, zero, p.get("radius", s[0]))
        if self.type == "cylinder":
            return CylinderDistance(
                point, zero, (0.0, 0.0, 1.0), p.get("radius", s[0]), p.get("half_height", s[1])
            )
        if self.type == "box":
            return BoxDistance(point, zero, p.get("half_sizes", s), width=width)
        return SuperquadricDistance(point, p.get("sizes", s[:3]), p.get("exponents", s[3:]))


@cache
def _gap(type: str) -> Callable[..., np.ndarray]:
    """``Primitive.distance`` as a numpy function of points (k, 3) and a size, for a ``type``."""
    prim = Primitive(type, (1.0,) * len(PRIMITIVES[type]))
    size = prim.params()
    d = prim.distance(Joint(slice(0, 3), unit="m"), params=size)
    binding = Binding(ParamSet(d.params().values()), live=[p.name for p in size.values()])
    x = ca.SX.sym("x", 3)
    return translate(ca.Function("gap", [x, binding.p], [Context(x, binding).value(d)]))


def _outward(prim: Primitive, points: np.ndarray) -> np.ndarray:
    """The unit normals (k, 3) of ``prim``'s surface at ``points`` (k, 3), outward, in its own
    frame: the gradient of ``gap``, by central differences."""
    h = 1e-4  # [m]
    grad = [(prim.gap(points + h * e) - prim.gap(points - h * e)) / (2 * h) for e in np.eye(3)]
    n = np.stack(grad, axis=1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-18)


def _sized(prim: Primitive, params: Mapping[str, Param]) -> Primitive:
    """``prim`` at the size its live Params (``Primitive.params``) have in ``params``, by name."""
    size = [np.ravel(params[p.name].value) for p in prim.params().values()]
    return replace(prim, size=tuple(np.concatenate(size)))


@dataclass
class Object:
    """An object entry: its ``primitive``, its ``mass`` [kg], the ``marker`` id that tracks it,
    and optionally the ``family`` and ``vf2`` to grasp it with."""

    primitive: Primitive
    mass: float
    marker: int | None = None
    family: str | None = None
    vf2: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """The entry as a mapping."""
        T = self.primitive.pose_in_marker
        out: dict[str, Any] = {
            "primitive": {
                "type": self.primitive.type,
                "size": list(self.primitive.size),
                "pose_in_marker": {
                    "position": T[:3, 3].tolist(),
                    "rotation": T[:3, :3].tolist(),
                },
            },
            "mass": self.mass,
        }
        if self.marker is not None:
            out["marker"] = self.marker
        if self.family is not None:
            out["family"] = self.family
        if self.vf2 is not None:
            out["vf2"] = list(self.vf2)
        return out


def object_entry(source: Any) -> Object:
    """An object entry from a mapping or a YAML file: ``primitive`` ({type, size,
    pose_in_marker}), ``mass`` [kg], optional ``marker``, ``family`` and ``vf2``."""
    if isinstance(source, Object):
        return source
    spec, where = _read(source)
    spec = _check(
        spec, (where,), ("marker", "primitive", "mass", "family", "vf2"), ("primitive", "mass")
    )
    p = _check(
        spec["primitive"],
        (where, "primitive"),
        ("type", "size", "pose_in_marker"),
        ("type", "size"),
    )
    primitive = Primitive(str(p["type"]), tuple(p["size"]), _pose(p.get("pose_in_marker")))
    mass = float(spec["mass"])
    if not mass >= 0.0:
        raise ValueError(f"{where}.mass: must be zero or positive, got {mass}")
    vf2 = _fingers(spec["vf2"], (), f"{where}.vf2") if spec.get("vf2") else None
    return Object(primitive, mass, spec.get("marker"), spec.get("family"), vf2)


@dataclass
class Plane:
    """A plane of the environment, in the object's frame: ``normal`` (the free side), ``origin``
    [m] and the stiffness ``k`` [N/m] of the one-sided spring that keeps the sites out of it."""

    normal: tuple[float, float, float]
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    k: float = 300.0


@dataclass
class Environment:
    """Planes (a table, a wall) by name."""

    planes: dict[str, Plane] = field(default_factory=dict)


def environment(source: Any) -> Environment:
    """An environment from a mapping or a YAML file: ``planes: {name: {normal, origin, k}}``."""
    if source is None or isinstance(source, Environment):
        return source if source is not None else Environment()
    spec, where = _read(source)
    spec = _check(spec, (where,), ("planes",))
    planes = {}
    for name, plane in (spec.get("planes") or {}).items():
        plane = _check(plane, (where, "planes", name), ("normal", "origin", "k"), ("normal",))
        if not np.any(plane["normal"]) or not float(plane.get("k", 0.0)) >= 0.0:
            raise ValueError(
                f"{where}.planes.{name}: the normal must not be zero, nor k negative, got {plane}"
            )
        planes[name] = Plane(
            tuple(float(x) for x in plane["normal"]),  # type: ignore[arg-type]
            tuple(float(x) for x in plane.get("origin", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            float(plane.get("k", 300.0)),
        )
    return Environment(planes)
