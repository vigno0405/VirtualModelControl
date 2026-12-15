"""Compile a grasp family, a hand map and an object into a template: a mechanism of passive
elements, the gates of its element groups over the phase z, and an approach pose.

Each pressing site gets a contact spring along the inward normal of the object's surface,
f = F tanh(k (squeeze d_ref − depth)/F), depth = −d with d the site's distance to the surface
(negative inside): its rest lies at the penetration squeeze d_ref inside the surface, so that on
the surface it presses with F tanh(k squeeze d_ref / F) ≈ k squeeze d_ref. Each site has its own
stiffness k and penetration d_ref, live Params; d_ref starts at the family's, if it gives one, else
at f_site/k, f_site from the allocation (``allocate``). The skin is not in the spring: d_ref takes
its place. Its power can be limited (``max_power``). A damper acts on the same distance. When the
hand's motors lose some of their torque (its robot's efficiency), both are ``Scaled`` by 1/η, the
efficiency seen along the distance (``ProjectedEfficiency``), so that the object feels f. Idle
digits hold a posture with springs on their joint angles; the thumb holds one or presses, as the
family says.
The palm gets no element: the arm places it. ``place`` decides where in the hand the object is.
Planes of the environment push the sites out with one-sided springs. Every number is a ``stage``
Param, live once compiled: the gates, the squeeze, each site's stiffness and penetration, the
gains, the posture targets, the object's pose and size. λ and its split only start the
penetrations, and stay in ``Template.allocation``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import casadi as ca
import numpy as np

from ..control.schedule import Schedule
from ..core.params import Param
from ..mechanisms import (
    ContactSpring,
    Custom,
    Gated,
    GravityCompensation,
    LinearDamper,
    LinearSpring,
    Mechanism,
    PlaneDistance,
    ProjectedEfficiency,
    Ref,
    Scaled,
    TanhSpring,
)
from ..mechanisms.coordinates.joints import motor_efficiency
from .allocation import GRAVITY, MU, Allocation, allocate, pressing_sites
from .data import Family, HandMap, Object, Phase, _element, _outward, _sized, object_entry
from .data import environment as load_environment
from .data import family as load_family
from .feasible import CONE, GRAZE, TOLERANCE, _home_bones, _home_samples
from .place import place

FREE = (-np.inf, np.inf)
_OPTIONS = ("vf2", "mu", "margin", "g", "split", "squeeze", "pose", "width")


@dataclass
class Approach:
    """Where the hand starts a grasp: ``pose``, the hand's base frame in the object's frame
    (4x4), ``wrist``, the wrist angles [rad] from the hand map, and ``posture``, the hand map's
    posture that the fingers of VF2 preshape to (the target of the family's first posture
    springs on them)."""

    pose: np.ndarray
    wrist: tuple[float, ...] = ()
    posture: str = "pregrasp"


@dataclass
class Template:
    """A compiled grasp: the ``mechanism`` (named after the family; compile it with the hand's
    robot), the ``family``, ``hand`` and ``object`` it came from, the ``vf2`` chosen, the
    ``allocation``, the ``approach``, the ``gates`` (group to Schedule over z) and the family's
    ``schedules`` over z, and the pressing ``sites`` that carry a contact spring.

    Param names here are the mechanism's own (``gate.contact``, ``squeeze``); in a compiled
    system they are prefixed by the mechanism's name.
    """

    mechanism: Mechanism
    family: Family
    hand: HandMap
    object: Object
    vf2: tuple[str, ...]
    allocation: Allocation
    approach: Approach
    gates: dict[str, Schedule]
    schedules: list[Schedule] = field(default_factory=list)
    sites: tuple[str, ...] = ()
    _groups: dict[str, str] = field(default_factory=dict, repr=False)  # of each contact spring

    @property
    def params(self) -> Any:
        """The mechanism's Params, by their names in the mechanism."""
        return self.mechanism.params

    def targets(self, z: float) -> dict[str, np.ndarray]:
        """The value of every gate and scheduled Param at phase ``z`` [0, 1], by name."""
        z = float(np.clip(z, 0.0, 1.0))
        out: dict[str, np.ndarray] = {}
        for group, schedule in self.gates.items():
            out[f"gate.{group}"] = np.asarray(schedule.value(z), dtype=float)
        for schedule in self.schedules:
            value = schedule.value(z)
            if value is not None:
                out[schedule.param] = np.asarray(value, dtype=float)
        return out

    def phase(self, z: float) -> Phase:
        """The phase that holds ``z``."""
        for p in self.family.phases:
            if z < p.z[1]:
                return p
        return self.family.phases[-1]

    def forces(self, values: Mapping[str, Any] | None = None) -> dict[str, float]:
        """The force [N] each contact spring presses with, its site on the surface and its gate
        open: F tanh(k squeeze d_ref / F), with the site's own k and d_ref. ``values`` gives
        Params by name; the others keep their own."""
        get = self._getter(values)
        out = {}
        for site, group in self._groups.items():
            k, F = get(f"{group}.stiffness.{site}"), get(f"{group}.max_force")
            depth = get("squeeze") * get(f"{group}.d_ref.{site}")
            out[site] = float(F * np.tanh(k * depth / F)) if F > 0 else 0.0
        return out

    def _getter(self, values: Mapping[str, Any] | None) -> Callable[[str], float]:
        values, ps = dict(values or {}), self.mechanism.params
        return lambda name: float(np.ravel(values[name] if name in values else ps[name].value)[0])

    def grasped(self) -> np.ndarray:
        """A configuration q of the hand holding the object at its pose: each pressing digit at
        the sample (see ``feasibility``) whose sites best touch the surface with their pads
        facing it while its bone stays a skin's width out of the object and its other sites do
        not touch it, the other digits at their posture targets, shared motors at HOME. For
        drawings and starting points; the controller finds its own."""
        hand, ps = self.hand, self.mechanism.params
        prim = _sized(self.object.primitive, ps)
        R, t = ps["pose.rotation"].value, np.ravel(ps["pose.position"].value)
        joints = np.zeros(hand.n_joints)
        for group, spec in self.family.elements.items():  # the postures held at the end
            if spec.get("coordinate") == "joints":
                for digit in _digits(spec.get("on", "all"), self.family, self.vf2, hand):
                    rows = hand.digits[digit]["joints"]
                    joints[rows] = np.ravel(ps[f"{group}.target.{digit}"].value)
        q = hand.q_of(joints)
        q[list(hand.shared)] = 0.0
        pressing = sorted({s.split(".")[0] for s in self.sites}, key=list(hand.digits).index)
        samples = _home_samples(hand, pressing)
        cos = np.cos(float(CONE.value))
        for digit in pressing:
            s = samples[digit]
            cost = np.zeros(len(s.q))
            for site in (x for x in self.sites if x.startswith(f"{digit}.")):
                x = (s.positions[site] - t) @ R  # in the object's frame
                gap = prim.gap(x) - hand.sites[site].skin
                n = s.normals[site] @ R
                facing = -np.sum(_outward(prim, x) * n, axis=1) / np.linalg.norm(n, axis=1)
                cost += gap**2 + (0.01 * np.maximum(cos - facing, 0.0)) ** 2
            idle = [x for x in s.positions if x.startswith(f"{digit}.") and x not in self.sites]
            for site in idle:  # a site that does not press keeps off the object
                gap = prim.gap((s.positions[site] - t) @ R) - hand.sites[site].skin
                cost += np.where(gap < float(TOLERANCE.value), 1.0, 0.0)
            bones = (_home_bones(hand, digit) - t) @ R
            depth = hand.sites[f"{digit}.tip"].skin - prim.gap(bones.reshape(-1, 3))
            inside = np.maximum(depth.reshape(bones.shape[:2]) - float(GRAZE.value), 0.0)
            cost += np.sum(inside**2, axis=1)
            own = [m for m in range(hand.n_q) if m not in hand.shared]
            rows = hand.digits[digit]["joints"]
            mine = [m for m in own if np.any(np.abs(hand.coupling[rows, m]) > 1e-12)]
            q[mine] = s.q[int(np.argmin(cost)), mine]
        return q

    def rests(self, values: Mapping[str, Any] | None = None) -> dict[str, float]:
        """How deep inside the surface [m] each contact spring rests, squeeze times its
        penetration d_ref (``values`` as in ``forces``)."""
        get = self._getter(values)
        return {s: get("squeeze") * get(f"{g}.d_ref.{s}") for s, g in self._groups.items()}


def compile(
    family: Any,
    hand: HandMap,
    obj: Any,
    environment: Any = None,
    **overrides: Any,
) -> Template:
    """A template for grasping ``obj`` (an object entry) with ``family`` (a name, file or
    mapping; None for the one the object names) on ``hand`` (a hand map), with the planes of
    ``environment``.

    ``overrides``: ``vf2``, the fingers (by default the object's, if it names some for this
    family; else the first that can hold it of the family's default and its options, most fingers
    first); ``mu``, ``margin``, ``g`` and ``split`` (for ``allocate``, which starts each site's
    penetration at f_site/k); ``squeeze`` (1, a live factor on every penetration);
    ``pose``, the object's frame in the hand's base frame (a 4x4 transform, or a mapping of
    ``position`` and ``rotation``); ``width``, rounded box edges [m]; and an element group's name
    with a mapping of its entries to change (``contact={"k": 80, "max_power": 0.1}``). A
    grasp is never refused for its force: F only caps each spring. ``contact={"d_ref": 0.01}``
    starts every contact spring at that penetration [m], whatever the mass; one that reaches the
    middle of the object, where the nearest face changes and the push turns around, is refused.

    Without ``pose`` the object goes where the fingers hold it, its thinnest axis along the push
    that holds it: on the palm, or between the thumb and the fingers. A disk (a cylinder no longer
    than its diameter) faces the palm where the taxonomy draws it so: lying on the palm in the palm
    families (10, 30), held around its rim by the thumb and four fingertips (12). An object that
    finds no place is refused.
    """
    obj = object_entry(obj)
    if family is None and obj.family is None:
        raise ValueError("compile: give a family, or an object that names one")
    fam = copy.deepcopy(load_family(obj.family if family is None else family))
    env = load_environment(environment)
    options = {k: overrides.pop(k) for k in list(overrides) if k in _OPTIONS}
    for group, change in overrides.items():
        if group not in fam.elements:
            raise ValueError(
                f"compile: {group!r} is neither an option {list(_OPTIONS)} nor an element group "
                f"of {fam.name} {list(fam.elements)}"
            )
        spec = {**fam.elements[group], **dict(change)}
        fam.elements[group] = _element(spec, (fam.name, "elements", group))
    mu = options.get("mu", fam.allocation.get("mu", MU))
    mu = float(np.ravel(getattr(mu, "value", mu))[0])
    squeezed = options.get("squeeze", 1.0)
    squeezed = float(np.ravel(getattr(squeezed, "value", squeezed))[0])
    if not squeezed >= 0.0:
        raise ValueError(f"compile: the squeeze must be at least 0, got {squeezed}")
    vf2 = options.get("vf2")
    if vf2 is None and obj.family in (None, fam.name):
        vf2 = obj.vf2
    vf2, pose = place(hand, fam, obj.primitive, vf2, options.get("pose"), mu)
    allocation = allocate(
        fam,
        obj.mass,
        mu,
        options.get("g", GRAVITY),
        options.get("margin", 1.0),
        vf2=vf2,
        split=options.get("split", _listed(fam.allocation.get("split"))),
    )
    m = Mechanism(fam.name)

    def own(name: str, value: Any, unit: str, bounds: tuple[Any, Any]) -> Param:
        return m.add_param(Param(name, value, unit=unit, scope="stage", bounds=bounds))

    gates = {g: _gate_schedule(fam.phases, g) for g in fam.groups}
    gate = {g: own(f"gate.{g}", s.value(0.0), "", (0.0, 1.0)) for g, s in gates.items()}
    squeeze = own("squeeze", squeezed, "", (0.0, 10.0))
    rotation = own("pose.rotation", pose[:3, :3], "", (-1.0, 1.0))
    position = own("pose.position", pose[:3, 3], "m", FREE)
    size = obj.primitive.params()
    for p in size.values():
        m.add_param(p)
    width = options.get("width")
    if width is not None:
        width = own("object.width", width, "m", (0.0, float(min(obj.primitive.half_extents))))

    skins: dict[float, Param] = {}

    def skin(value: float) -> Param:
        if value not in skins:
            name = "skin" if not skins else f"skin{len(skins) + 1}"
            skins[value] = own(name, value, "m", (0.0, 0.05))
        return skins[value]

    local: dict[str, Any] = {}

    def site_point(name: str) -> Any:
        """The site in the object's frame: Rᵀ (p − t)."""
        if name not in local:
            site = hand.sites[name]
            offset = site.offset if any(site.offset) else None
            point = hand.robot.point(site.site, offset=offset)
            local[name] = Custom(
                lambda p, rotation, position: ca.mtimes(rotation.T, p - position),
                [point],
                dim=3,
                unit="m",
                params={"rotation": rotation, "position": position},
            )
        return local[name]

    distances: dict[str, Any] = {}

    def distance(name: str) -> Any:
        if name not in distances:
            distances[name] = obj.primitive.distance(site_point(name), width=width, params=size)
        return distances[name]

    lossless = _lossless(hand.robot)
    gains: dict[str, Any] = {}

    def through(element: Any, name: str) -> Any:
        """A contact element scaled by 1/η of the site, so that it presses with its own force
        through motors that lose some of their torque (unchanged when they lose none)."""
        if lossless:
            return element
        if name not in gains:
            eta = ProjectedEfficiency(hand.robot, distance(name))
            gains[name] = Custom(lambda e: 1.0 / e, [eta], dim=1)
        return Scaled(element, gains[name])

    joints = Custom(
        lambda q, coupling: ca.mtimes(coupling, q),
        [hand.robot.joint(slice(0, hand.n_q))],
        dim=hand.n_joints,
        unit="rad",
        params={"coupling": Param("coupling", hand.coupling, scope="fixed")},
    )
    groups: dict[str, str] = {}
    for group, spec in fam.elements.items():  # _element checked what each one is
        if "source" in spec:
            m.add(group, GravityCompensation(hand.robot))
            continue
        digits = _digits(spec.get("on", "all"), fam, vf2, hand)
        if spec["coordinate"] == "surface_distance":
            pressing = [s for d in digits for s in pressing_sites(d, fam.sites)]
            sites = [s for s in pressing if s in allocation.forces]
            if "spring" in spec:
                k0, F = float(spec["k"]), float(spec["F"])
                limit = float(np.ravel(hand.force_limit.value)[0])
                if F > limit:
                    raise ValueError(
                        f"{fam.name}.elements.{group}: F = {F} N is above the force limit of the "
                        f"hand {hand.name!r}, {limit} N"
                    )
                F_param = own(f"{group}.max_force", F, "N", (0.0, limit))
                fixed, middle = spec.get("d_ref"), float(min(obj.primitive.half_extents))
                if fixed is not None and float(fixed) >= middle:
                    raise ValueError(
                        f"{fam.name}.elements.{group}: d_ref = {fixed} m reaches the middle of the "
                        f"object, {middle:.4g} m deep, where the push turns around"
                    )
                P = spec.get("max_power")
                P_param = None if P is None else own(f"{group}.max_power", P, "W", (0.0, np.inf))
                for s in sites:
                    k = own(f"{group}.stiffness.{s}", k0, "N/m", (0.0, np.inf))
                    rest = allocation.forces[s] / k0 if k0 > 0 else 0.0
                    rest = rest if fixed is None else float(fixed)
                    d_ref = own(f"{group}.d_ref.{s}", rest, "m", FREE)
                    y = _contact(distance(s), d_ref, squeeze)
                    spring = through(TanhSpring(y, k, F_param, max_power=P_param), s)
                    m.add(f"{group}.{s}", Gated(spring, gate[group]))
                    groups[s] = group
            else:
                c = own(f"{group}.damping", float(spec["c"]), "N*s/m", (0.0, np.inf))
                for s in sites:
                    damper = through(LinearDamper(distance(s), c), s)
                    m.add(f"{group}.{s}", Gated(damper, gate[group]))
        else:
            k = own(f"{group}.stiffness", float(spec["k"]), "N*m/rad", (0.0, np.inf))
            lo, hi = hand.limits
            for d in digits:
                rows = hand.digits[d]["joints"]
                target = own(
                    f"{group}.target.{d}",
                    hand.posture(spec["target"], d),
                    "rad",
                    (lo[rows], hi[rows]),
                )
                angles = joints[rows] - Ref(target.name, value=target)
                m.add(f"{group}.{d}", Gated(LinearSpring(angles, k), gate[group]))
    for name, plane in env.planes.items():
        normal = own(f"{name}.normal", plane.normal, "", FREE)
        origin = own(f"{name}.origin", plane.origin, "m", FREE)
        k = own(f"{name}.stiffness", plane.k, "N/m", (0.0, np.inf))
        for s in hand.sites:
            to_plane = PlaneDistance(site_point(s), normal, origin)
            gap = Custom(
                lambda d, skin: d - skin,
                [to_plane],
                dim=1,
                unit="m",
                params={"skin": skin(hand.sites[s].skin)},
            )
            m.add(f"{name}.{s}", ContactSpring(gap, k))
    schedules = [_schedule(spec, m) for spec in fam.schedules]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = pose[:3, :3].T, -pose[:3, :3].T @ pose[:3, 3]
    wrist = tuple(hand.approach.get(fam.name, {}).get("wrist", ()))
    preshapes = [
        spec["target"]
        for spec in fam.elements.values()
        if "target" in spec and set(vf2) <= set(_digits(spec.get("on", "all"), fam, vf2, hand))
    ]
    return Template(
        mechanism=m,
        family=fam,
        hand=hand,
        object=obj,
        vf2=tuple(vf2),
        allocation=allocation,
        approach=Approach(T, wrist, *preshapes[:1]),
        gates=gates,
        schedules=schedules,
        sites=tuple(groups),
        _groups=groups,
    )


def _listed(split: Any) -> Any:
    """A family's split when it lists weights (``equal_per_vf`` and the like name a rule)."""
    return split if isinstance(split, (list, tuple)) else None


def _lossless(robot: Any) -> bool:
    """Whether the robot's motors deliver the torques they are commanded (efficiency 1, its
    linear part), so that a contact element needs no gain."""
    E = motor_efficiency(robot, np.zeros(robot.model.space.nq))
    return bool(np.allclose(E, np.eye(len(E))))


def _contact(d: Any, d_ref: Param, squeeze: Param) -> Custom:
    """y = squeeze d_ref − depth, the site's depth inside the surface (depth = −d, with d its
    signed distance, negative inside) from the rest squeeze d_ref inside it: the spring
    −F tanh(k y / F) on y presses along the inward normal with
    F tanh(k (squeeze d_ref − depth) / F)."""

    def fn(d: Any, d_ref: Any, squeeze: Any) -> Any:
        return squeeze * d_ref + d  # squeeze d_ref − depth

    return Custom(fn, [d], dim=1, unit="m", params={"d_ref": d_ref, "squeeze": squeeze})


def _digits(on: Any, fam: Family, vf2: Sequence[str], hand: HandMap) -> list[str]:
    """The digits a group acts on."""
    vf1 = [] if fam.palm else list(fam.vf1)
    every = list(hand.digits)
    which = {
        "vf1": vf1,
        "vf2": list(vf2),
        "thumb": ["thumb"],
        "idle": [d for d in every if d not in vf1 and d not in vf2 and d != "thumb"],
        "fingers": [d for d in every if d != "thumb"],
        "all": every,
    }
    out: list[str] = []
    for o in [on] if isinstance(on, str) else on:
        out += [d for d in which[o] if d in hand.digits and d not in out]
    return out


def _gate_schedule(phases: Sequence[Phase], group: str) -> Schedule:
    """A group's gate over z: constant within a phase that gives 0 or 1 (on when not named),
    linear in a ``ramp`` phase from the previous phase's value to the next one's (0 before the
    first, 1 after the last)."""
    values = [p.gates.get(group, 1) for p in phases]

    def held(k: int, step: int, default: float) -> float:
        while 0 <= k < len(values):
            if values[k] != "ramp":
                return float(values[k])
            k += step
        return default

    points: list[tuple[float, float]] = []
    for k, (p, v) in enumerate(zip(phases, values, strict=True)):
        a, b = (held(k - 1, -1, 0.0), held(k + 1, 1, 1.0)) if v == "ramp" else (v, v)
        points += [(p.z[0], float(a)), (p.z[1], float(b))]
    return Schedule(f"gate.{group}", points)


def _schedule(spec: Mapping[str, Any], m: Mechanism) -> Schedule:
    """A family's schedule over z of one of the template's Params."""
    name = spec["param"]
    if name not in m.params.by_name():
        raise ValueError(f"{m.name}.schedules: the template has no Param {name!r}")
    points = [(float(z), v) for z, v in spec["points"]]
    return Schedule(name, points, spec.get("interpolation", "linear"))
