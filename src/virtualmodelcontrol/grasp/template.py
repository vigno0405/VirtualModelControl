"""Compile a grasp family, a hand map and an object into a template: a mechanism of passive
elements, the gates of its element groups over the phase z, and an approach pose.

Each pressing site gets a contact spring f = −F tanh(k (d − s − d_ref)/F) on its distance d to
the object's surface, s the skin, whose rest d_ref = −(F/k) atanh(f_site/F) lies inside the
surface, so that the spring presses with f_site at contact; f_site comes from the allocation
(``allocate``), scaled by a squeeze. A damper acts on the same distance. Idle digits hold a
posture with springs on their joint angles; the thumb holds one or presses, as the family says.
The palm gets no element: the arm places it. Planes of the environment push the sites out with
one-sided springs. Every number is a ``stage`` Param, live once compiled: the gates, the squeeze,
λ and its split, the gains, the posture targets, the object's pose and size.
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
    Ref,
    TanhSpring,
)
from .allocation import GRAVITY, MU, Allocation, allocate, pressing_sites, rest_offset, vf2_digits
from .data import Environment, Family, HandMap, Object, Phase, environment, object_entry
from .data import family as load_family
from .feasible import CONE, _home_bones, _home_samples, cylinder_offsets, sphere_centers

FREE = (-np.inf, np.inf)
_OPTIONS = ("vf2", "mu", "margin", "g", "split", "squeeze", "pose", "width")
_GRAZE = 0.001  # [m] how far a bone may come into the skin's width in grasped()


@dataclass
class Approach:
    """Where the hand starts a grasp: ``pose``, the hand's base frame in the object's frame
    (4x4), ``wrist``, the wrist angles [rad] from the hand map, and ``posture``, the hand map's
    posture to preshape to."""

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
    _shares: dict[str, Callable[[np.ndarray], float]] = field(default_factory=dict, repr=False)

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
        """The force [N] each contact spring presses with at contact: squeeze times λ times the
        site's share; from ``values`` by name where given, else the Params' own values."""
        values = dict(values or {})
        ps = self.mechanism.params

        def get(name: str) -> np.ndarray:
            return np.ravel(values[name] if name in values else ps[name].value)

        scale = float(get("squeeze")[0] * get("lambda")[0])
        split = get("split")
        return {site: float(scale * share(split)) for site, share in self._shares.items()}

    def grasped(self) -> np.ndarray:
        """A configuration q of the hand holding the object at its pose: each pressing digit at
        the sample (see ``feasibility``) whose sites best touch the surface with their pads
        facing it while its bone stays a skin's width out of the object, the other digits at
        their posture targets, shared motors at HOME. For drawings and starting points; the
        controller finds its own."""
        hand, prim = self.hand, self.object.primitive
        ps = self.mechanism.params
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
                h = 1e-4
                grad = np.stack(
                    [(prim.gap(x + h * e) - prim.gap(x - h * e)) / (2 * h) for e in np.eye(3)], 1
                )
                grad /= np.linalg.norm(grad, axis=1, keepdims=True) + 1e-18
                n = s.normals[site] @ R
                facing = -np.sum(grad * n, axis=1) / np.linalg.norm(n, axis=1)
                cost += gap**2 + (0.01 * np.maximum(cos - facing, 0.0)) ** 2
            bones = (_home_bones(hand, digit) - t) @ R
            depth = hand.sites[f"{digit}.tip"].skin - prim.gap(bones.reshape(-1, 3))
            inside = np.maximum(depth.reshape(bones.shape[:2]) - _GRAZE, 0.0)
            cost += np.sum(inside**2, axis=1)
            own = [m for m in range(hand.n_q) if m not in hand.shared]
            rows = hand.digits[digit]["joints"]
            mine = [m for m in own if np.any(np.abs(hand.coupling[rows, m]) > 1e-12)]
            q[mine] = s.q[int(np.argmin(cost)), mine]
        return q

    def rests(self, values: Mapping[str, Any] | None = None) -> dict[str, float]:
        """The rest d_ref [m] of each contact spring (negative: inside the surface)."""
        values = dict(values or {})
        ps = self.mechanism.params
        k = float(np.ravel(values.get("contact.stiffness", ps["contact.stiffness"].value))[0])
        F = float(np.ravel(values.get("contact.max_force", ps["contact.max_force"].value))[0])
        return {s: float(rest_offset(f, k, F)) for s, f in self.forces(values).items()}


def compile(
    family: Any,
    hand: HandMap,
    obj: Any,
    environment: Any = None,
    **overrides: Any,
) -> Template:
    """A template for grasping ``obj`` (an object entry) with ``family`` (a name, file or
    mapping) on ``hand`` (a hand map), with the planes of ``environment``.

    ``overrides``: ``vf2`` (by default the option with the most fingers that can hold the
    object's thinnest size, from ``feasibility``), ``mu``, ``margin``, ``g`` and ``split``
    (for ``allocate``), ``squeeze`` (1), ``pose`` (the object's frame in the hand's base frame,
    4x4; by default a feasible one), ``width`` (rounded box edges [m]); and an element group's
    name with a mapping of its entries to change (``contact={"k": 80}``).
    """
    fam = copy.deepcopy(load_family(family))
    obj = object_entry(obj)
    env = _environment(environment)
    options = {k: overrides.pop(k) for k in list(overrides) if k in _OPTIONS}
    for group, change in overrides.items():
        if group not in fam.elements:
            raise ValueError(
                f"compile: {group!r} is neither an option {list(_OPTIONS)} nor an element group "
                f"of {fam.name} {list(fam.elements)}"
            )
        fam.elements[group].update(dict(change))
    mu = options.get("mu", fam.allocation.get("mu", MU))
    vf2, pose = _place(hand, fam, obj, options.get("vf2"), options.get("pose"), mu)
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
    lam = own("lambda", allocation.lam, "N", (0.0, np.inf))
    split = own("split", allocation.split, "", (0.0, np.inf))
    squeeze = own("squeeze", options.get("squeeze", 1.0), "", (0.0, 10.0))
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

    shares = _shares(fam, allocation)
    joints = Custom(
        lambda q, coupling: ca.mtimes(coupling, q),
        [hand.robot.joint(slice(0, hand.n_q))],
        dim=hand.n_joints,
        unit="rad",
        params={"coupling": Param("coupling", hand.coupling, scope="fixed")},
    )
    contact_sites: list[str] = []
    for group, spec in fam.elements.items():
        if "source" in spec:
            if spec["source"] != "gravity_compensation":
                raise ValueError(f"{fam.name}.elements.{group}: unknown source {spec['source']!r}")
            m.add(group, GravityCompensation(hand.robot))
            continue
        digits = _digits(spec.get("on", "all"), fam, vf2, hand)
        coordinate = spec.get("coordinate", "joints")
        if coordinate == "surface_distance":
            sites = [s for d in digits for s in pressing_sites(d, fam.sites) if s in shares]
            if "spring" in spec:
                if spec["spring"] != "tanh":
                    raise ValueError(f"{fam.name}.elements.{group}: a contact spring is tanh")
                k = own(f"{group}.stiffness", float(spec["k"]), "N/m", (0.0, np.inf))
                F = float(spec["F"])
                limit = float(np.ravel(hand.force_limit.value)[0])
                if F > limit:
                    raise ValueError(
                        f"{fam.name}.elements.{group}: F = {F} N is above the force limit of the "
                        f"hand {hand.name!r}, {limit} N"
                    )
                F_param = own(f"{group}.max_force", F, "N", (0.0, limit))
                for s in sites:
                    rest_offset(allocation.forces[s], float(spec["k"]), F)  # refuses f >= F
                    y = _contact(
                        distance(s),
                        shares[s],
                        lam,
                        split,
                        squeeze,
                        k,
                        F_param,
                        skin(hand.sites[s].skin),
                    )
                    m.add(f"{group}.{s}", Gated(TanhSpring(y, k, F_param), gate[group]))
                    contact_sites.append(s)
            else:
                c = own(f"{group}.damping", float(spec["c"]), "N*s/m", (0.0, np.inf))
                for s in sites:
                    m.add(f"{group}.{s}", Gated(LinearDamper(distance(s), c), gate[group]))
        elif coordinate == "joints":
            if spec.get("spring", "linear") != "linear":
                raise ValueError(f"{fam.name}.elements.{group}: a posture spring is linear")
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
        else:
            raise ValueError(f"{fam.name}.elements.{group}: unknown coordinate {coordinate!r}")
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
    return Template(
        mechanism=m,
        family=fam,
        hand=hand,
        object=obj,
        vf2=tuple(vf2),
        allocation=allocation,
        approach=Approach(T, wrist),
        gates=gates,
        schedules=schedules,
        sites=tuple(contact_sites),
        _shares={s: shares[s] for s in contact_sites},
    )


def _listed(split: Any) -> Any:
    """A family's split when it lists weights (``equal_per_vf`` and the like name a rule)."""
    return split if isinstance(split, (list, tuple)) else None


def _environment(source: Any) -> Environment:
    return environment(source)


def _contact(
    d: Any, share: Any, lam: Param, split: Param, squeeze: Param, k: Param, F: Param, skin: Param
) -> Custom:
    """y = d − skin − d_ref, d_ref = −(F/k) atanh(f/F) with f = squeeze λ share(split); the
    ratio f/F is held below 1 so that a squeeze past F saturates the spring."""

    def fn(d: Any, lam: Any, split: Any, squeeze: Any, k: Any, F: Any, skin: Any) -> Any:
        f = squeeze * lam * share(split)
        ratio = ca.fmin(ca.fmax(f / F, 0.0), 1.0 - 1e-9)
        return d - skin + F / ca.fmax(k, 1e-12) * ca.atanh(ratio)

    params = {"lam": lam, "split": split, "squeeze": squeeze, "k": k, "F": F, "skin": skin}
    return Custom(fn, [d], dim=1, unit="m", params=params)


def _shares(fam: Family, allocation: Allocation) -> dict[str, Callable[[Any], Any]]:
    """Each pressing site's share of λ, as a function of the split (CasADi or numpy)."""
    out: dict[str, Callable[[Any], Any]] = {}
    for digit in allocation.vf1:
        sites = pressing_sites(digit, "tips")
        for s in sites:
            out[s] = _share(len(sites) * len(allocation.vf1))
    for i, digit in enumerate(vf2_digits(fam, allocation.vf2)):
        sites = pressing_sites(digit, fam.sites)
        for s in sites:
            out[s] = _share(len(sites), i)
    return out


def _share(n: int, i: int | None = None) -> Callable[[Any], Any]:
    """A site's share of λ: 1/n of VF1's push, or 1/n of the share ``i`` of the split in VF2."""
    if i is None:
        return lambda split: 1.0 / n
    return lambda split: split[i] / _sum(split) / n


def _sum(x: Any) -> Any:
    return ca.sum1(x) if isinstance(x, (ca.SX, ca.MX, ca.DM)) else np.sum(x)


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


# ---------------------------------------------------------------------------------------------
# Placing the object
# ---------------------------------------------------------------------------------------------


def _place(
    hand: HandMap, fam: Family, obj: Object, vf2: Any, pose: Any, mu: Any
) -> tuple[tuple[str, ...], np.ndarray]:
    """The VF2 and the object's pose in the hand's base frame (4x4): those given, else the
    option with the most fingers that holds the object, at a feasible place."""
    prim = obj.primitive
    options = [tuple(vf2)] if vf2 is not None else sorted(fam.vf2_options, key=len, reverse=True)
    if pose is not None:
        return (options[0], np.asarray(pose, dtype=float))
    half = prim.half_extents
    for option in options:
        if fam.palm:
            long = 2 if prim.type == "cylinder" else int(np.argmax(half))
            thin = min((i for i in range(3) if i != long), key=lambda i: half[i])
            offsets = cylinder_offsets(hand, fam, option, float(2 * half[thin]))
            if len(offsets):
                return option, _palm_pose(hand, float(np.median(offsets)), half, long, thin)
        else:
            thin = int(np.argmin(half))
            check = sphere_centers(hand, fam, option, float(2 * half[thin]), mu=mu)
            if len(check.centers):
                best = int(np.argmin(check.angles))
                T = np.eye(4)
                T[:3, :3] = _turn(np.eye(3)[thin], check.axes[best])
                T[:3, 3] = check.centers[best]
                return option, T
    raise ValueError(
        f"{fam.name} on the hand {hand.name!r} has no VF2 among {options} that holds an object "
        f"{2000 * float(min(half)):.0f} mm thick (see vmc.grasp.feasibility()); pass vf2= and pose="
    )


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation that turns the unit vector ``a`` onto ``b``."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-12:  # opposite: half a turn about any axis normal to a
        n = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        n /= np.linalg.norm(n)
        return 2 * np.outer(n, n) - np.eye(3)
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + V + V @ V / (1 + c)


def _palm_pose(hand: HandMap, offset: float, half: np.ndarray, long: int, thin: int) -> np.ndarray:
    """The object across the palm, tangent to it: its ``long`` axis along the knuckle line, its
    ``thin`` axis along the palm's normal, at ``offset`` [m] along the palm."""
    palm = hand.palm
    normal = np.asarray(palm["normal"], dtype=float)
    normal /= np.linalg.norm(normal)
    across, along = (np.asarray(a, dtype=float) for a in palm["axes"])
    R = np.zeros((3, 3))
    R[:, long], R[:, thin] = across, normal
    other = 3 - long - thin
    cyclic = (long, thin, other) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    R[:, other] = np.cross(across, normal) if cyclic else np.cross(normal, across)
    T = np.eye(4)
    T[:3, :3] = R
    height = float(half[thin]) + float(palm.get("skin", 0.0))
    T[:3, 3] = np.asarray(palm["origin"]) + offset * along + height * normal
    return T
