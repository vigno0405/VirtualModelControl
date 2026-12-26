"""Robots from a URDF file: links, joints, masses, inertias and limits, as a mechanism.

URDF is the format in which most robots are published (ROS, MuJoCo, Gazebo). ``load`` reads the
whole tree of a file with Python's own XML reader. Meshes are never opened.
"""

from __future__ import annotations

import copy
import math
import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..core.params import Param
from ..core.registry import register
from ..core.units import M_S2, NM
from ..mechanisms import (
    FrameRotation,
    Gravity,
    LinearDamper,
    Mechanism,
    PointMass,
    RotationalInertia,
)
from ..models import LinearCoupling, RigidTree
from ..models.rigid.poe import COORDINATES

GRAVITY = (0.0, 0.0, -9.81)
"""Gravity in the base frame [m/s²], base on a table: URDF frames have z up."""
KINDS = {
    "revolute": "revolute",
    "continuous": "revolute",
    "prismatic": "prismatic",
    "floating": "floating",
}
"""The joint types of URDF that move, and the library's name of each."""
XACRO = ("http://www.ros.org/wiki/xacro", "http://ros.org/wiki/xacro", "http://wiki.ros.org/xacro")

Source = str | os.PathLike[str]


class LinkPoint(NamedTuple):
    """A sphere fixed to a link: its center ``offset`` [m] in the link's frame, and ``radius``."""

    link: str
    offset: tuple[float, float, float]
    radius: float


def read(source: Source) -> ET.Element:
    """The ``<robot>`` element of a URDF: a path, or the text itself."""
    text = str(source)
    if not text.lstrip().startswith("<"):
        text = Path(source).read_text(encoding="utf-8")
    try:
        root = ET.fromstring(text.encode())
    except ET.ParseError as error:
        raise ValueError(f"this is not an XML file: {error}") from None
    if any(str(e.tag).startswith(tuple(f"{{{ns}}}" for ns in XACRO)) for e in root.iter()):
        raise ValueError(
            "this is a xacro file, which has to be expanded first: in a terminal with ROS, "
            "`xacro robot.urdf.xacro > robot.urdf`"
        )
    if root.tag != "robot":
        raise ValueError(f"a URDF starts with <robot>, this file with <{root.tag}>")
    return root


def text(root: ET.Element) -> str:
    """The URDF as text, for another program."""
    return ET.tostring(root, encoding="unicode")


def _floats(element: Any, key: str, default: str) -> np.ndarray:
    return np.array([float(x) for x in (element.get(key, default)).split()])


def _rpy(angles: Any) -> np.ndarray:
    """The rotation Rz(yaw) Ry(pitch) Rx(roll)."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(angles), np.sin(angles)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])  # fmt: skip


def _pose(element: Any) -> np.ndarray:
    """The 4x4 pose of an element's ``<origin>``."""
    T, origin = np.eye(4), None if element is None else element.find("origin")
    if origin is not None:
        T[:3, :3], T[:3, 3] = (
            _rpy(_floats(origin, "rpy", "0 0 0")),
            _floats(origin, "xyz", "0 0 0"),
        )
    return T


def _axis(joint: Any) -> np.ndarray:
    axis = joint.find("axis")
    a = _floats(axis, "xyz", "1 0 0") if axis is not None else np.array([1.0, 0.0, 0.0])
    if np.linalg.norm(a) == 0.0:
        raise ValueError(f"the axis of the joint {joint.get('name')!r} is zero")
    return a / np.linalg.norm(a)


def _moved(joint: Any, value: float) -> np.ndarray:
    """The pose of a joint's child in its parent, with the joint at ``value`` [rad, or m]."""
    from scipy.spatial.transform import Rotation

    move = np.eye(4)
    if value:
        if joint.get("type") == "prismatic":
            move[:3, 3] = value * _axis(joint)
        else:
            move[:3, :3] = Rotation.from_rotvec(value * _axis(joint)).as_matrix()
    return _pose(joint) @ move


def _end(joint: Any, end: str) -> str:
    element = joint.find(end)
    if element is None or not element.get("link"):
        raise ValueError(f"the joint {joint.get('name')!r} names no {end} link")
    return str(element.get("link"))


def _tree(root: ET.Element) -> tuple[str, list[ET.Element]]:
    """The base link, and the joints from it outwards: each branch to its end, in the order of
    the file."""
    links = [str(link.get("name")) for link in root.findall("link")]
    joints = root.findall("joint")
    children: dict[str, list[ET.Element]] = {name: [] for name in links}
    carried: set[str] = set()
    for joint in joints:
        parent, child = _end(joint, "parent"), _end(joint, "child")
        for link in (parent, child):
            if link not in children:
                raise ValueError(f"the joint {joint.get('name')!r} names no link {link!r}")
        if child in carried:
            raise ValueError(f"the link {child!r} hangs from two joints: a URDF is a tree")
        carried.add(child)
        children[parent].append(joint)
    bases = [name for name in links if name not in carried]
    if len(bases) != 1:
        raise ValueError(f"a robot has one base link, this file has {bases}")
    order: list[ET.Element] = []
    stack = children[bases[0]][::-1]
    while stack:
        joint = stack.pop()
        order.append(joint)
        stack.extend(children[_end(joint, "child")][::-1])
    if len(order) != len(joints):
        raise ValueError("some links are not connected to the base")
    return bases[0], order


def _followed(joints: Mapping[str, Any], name: str) -> tuple[str, float, float]:
    """The joint that ``name`` follows (itself if it moves on its own), with the multiplier and
    the offset."""
    source, k, b = name, 1.0, 0.0
    for _ in range(len(joints) + 1):
        mimic = joints[source].find("mimic")
        if mimic is None:
            return source, k, b
        b += k * float(mimic.get("offset", 0.0))
        k *= float(mimic.get("multiplier", 1.0))
        source = str(mimic.get("joint"))
        if source not in joints:
            raise ValueError(f"the joint {name!r} follows {source!r}, which is not in the file")
    raise ValueError(f"the joint {name!r} follows itself")


def lock(source: Source | ET.Element, joints: Mapping[str, float]) -> ET.Element:
    """The URDF with some ``joints`` held: joint name → where [rad, or m]. They become fixed, and
    so do the joints that follow them (``mimic``). Its ``text`` can go to another program too."""
    root = copy.deepcopy(source) if isinstance(source, ET.Element) else read(source)
    by_name = {str(j.get("name")): j for j in root.findall("joint")}
    for name in joints:
        if name not in by_name or by_name[name].get("type") not in (
            "revolute",
            "continuous",
            "prismatic",
        ):
            movable = [n for n, j in by_name.items() if j.get("type") in KINDS]
            raise ValueError(f"no joint {name!r} to lock; joints that move: {movable}")
    followed = {name: _followed(by_name, name) for name in by_name}
    for name in joints:
        if followed[name][0] != name:
            raise ValueError(f"{name!r} follows {followed[name][0]!r}: lock that one")
    for name, joint in by_name.items():
        leader, k, b = followed[name]
        if leader not in joints:
            continue
        T = _moved(joint, k * float(joints[leader]) + b)
        for tag in ("origin", "axis", "limit", "dynamics", "mimic"):
            for element in joint.findall(tag):
                joint.remove(element)
        joint.set("type", "fixed")
        pitch = math.atan2(-T[2, 0], math.hypot(T[0, 0], T[1, 0]))
        if math.cos(pitch) > 1e-9:
            roll, yaw = math.atan2(T[2, 1], T[2, 2]), math.atan2(T[1, 0], T[0, 0])
        else:  # straight up or down: the roll and the yaw turn about the same axis
            roll, yaw = 0.0, math.atan2(-T[0, 1], T[1, 1])
        joint.insert(
            0,
            ET.Element(
                "origin",
                xyz=" ".join(repr(float(x)) for x in T[:3, 3]),
                rpy=" ".join(repr(x) for x in (roll, pitch, yaw)),
            ),
        )
    return root


def _limits(joint: Any, count: int) -> tuple[list[float], list[float], float, float]:
    """Lower and upper bounds of a joint's ``count`` coordinates, its largest speed and force."""
    limit = joint.find("limit")
    speed, force = math.inf, math.inf
    lower, upper = [-math.inf] * count, [math.inf] * count
    if limit is not None:
        speed = float(limit.get("velocity", math.inf))
        force = float(limit.get("effort", math.inf))
        if joint.get("type") in ("revolute", "prismatic"):
            lower, upper = [float(limit.get("lower", 0.0))], [float(limit.get("upper", 0.0))]
    return lower, upper, speed, force


@register("robot", "urdf")
def load(
    path: Source | ET.Element,
    name: str | None = None,
    *,
    gravity: Any = GRAVITY,
    lock: Mapping[str, float] | None = None,
    sites: Mapping[str, Any] | None = None,
) -> Mechanism:
    """The robot of a URDF, with everything the file says about its motion.

    ``path`` is a file, or the text of one. Every link is a site, at the link's frame. ``sites``
    adds named points: name → link, or (link, position [m]), or (link, position, rotation vector
    [rad]), in the link's frame. ``lock`` holds joints still, as ``lock`` of this module. q has one
    entry per joint that moves on its own, from the base outwards (``robot.model.joint_names``); a
    joint that follows another (``mimic``) has none.

    The robot has, per moving link with a mass, ``mass_<link>`` (a ``PointMass`` at its center of
    mass) and ``inertia_<link>`` (a ``RotationalInertia``), the ``damping`` of the joints and the
    ``weight``. ``gravity`` [m/s²], in the base frame, is a Param; with ``None`` it is zero and
    there is no weight, for an arm that compensates it by itself. The Params ``limits.lower`` and
    ``limits.upper`` [rad, or m], ``limits.velocity`` and ``limits.torque`` hold the file's limits
    (inf where it has none) and ``friction`` the joints' dry friction [N·m]. Nothing applies them
    by itself: ``vmc.safety`` keeps the limits, and the library does not simulate dry friction.
    """
    from scipy.spatial.transform import Rotation

    root = path if isinstance(path, ET.Element) else read(path)
    if lock:
        root = _lock(root, lock)
    base, order = _tree(root)
    by_name = {str(j.get("name")): j for j in order}
    links = {str(link.get("name")): link for link in root.findall("link")}
    kinds: list[str] = []
    names: list[str] = []
    axes: list[Any] = []
    points: list[Any] = []
    parents: list[int] = []
    place = {base: (0, np.eye(4))}  # each link: the last joint that moves it, its pose at q = 0
    for joint in order:
        after, T = place[_end(joint, "parent")]
        kind = str(joint.get("type"))
        if kind == "fixed":
            place[_end(joint, "child")] = (after, T @ _pose(joint))
            continue
        if kind not in KINDS:
            raise ValueError(
                f"the joint {joint.get('name')!r} is {kind!r}, which the library does not have: "
                f"it takes {['fixed', *KINDS]}"
            )
        at = T @ _pose(joint)
        kinds.append(KINDS[kind])
        names.append(str(joint.get("name")))
        axes.append(None if kind == "floating" else at[:3, :3] @ _axis(joint))
        points.append(at[:3, 3])
        parents.append(after)
        # a joint that follows another with an offset starts at the offset
        start = _followed(by_name, names[-1])[2]
        place[_end(joint, "child")] = (len(kinds), T @ _moved(joint, start))
    if not kinds:
        raise ValueError("no joint of this robot moves")

    where: dict[str, tuple[Any, ...]] = {}
    for link, (after, T) in place.items():
        where[link] = (after, T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec())
    for site, spec in (sites or {}).items():
        on, position, turn = (*((spec,) if isinstance(spec, str) else spec), None, None)[:3]
        if on not in place:
            raise ValueError(f"the site {site!r} is on {on!r}, which is no link: {list(place)}")
        if site in where:
            raise ValueError(f"the site {site!r} has the name of a link")
        after, T = place[on]
        R = T[:3, :3] @ Rotation.from_rotvec(np.zeros(3) if turn is None else turn).as_matrix()
        p = T[:3, 3] + T[:3, :3] @ np.asarray((0, 0, 0) if position is None else position, float)
        where[site] = (after, p, Rotation.from_matrix(R).as_rotvec())
    tree = RigidTree(kinds, axes, points, where, parents, names)

    model, free = _coupled(tree, by_name)
    robot = Mechanism(name or root.get("name") or "robot", model=model)
    for link, element in links.items():
        inertial = element.find("inertial")
        if inertial is None or place[link][0] == 0:
            continue
        T = _pose(inertial)
        mass = inertial.find("mass")
        m = 0.0 if mass is None else float(mass.get("value", 0.0))
        if m > 0.0:
            robot.add(f"mass_{link}", PointMass(robot.point(link, offset=T[:3, 3]), m))
        inertia = inertial.find("inertia")
        if inertia is not None:
            xx, xy, xz, yy, yz, zz = (
                float(inertia.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
            )
            I = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])  # noqa: E741
            I = T[:3, :3] @ I @ T[:3, :3].T  # noqa: E741
            if np.any(I):
                robot.add(f"inertia_{link}", RotationalInertia(FrameRotation(model, link), I))
    _joint_params(robot, [by_name[n] for n in free])
    robot.add_param(
        Param(
            "gravity",
            (0.0, 0.0, 0.0) if gravity is None else gravity,
            unit=M_S2,
            scope="design",
            bounds=(-np.inf, np.inf),
        )
    )
    if gravity is not None and any(isinstance(c, PointMass) for c in robot.components.values()):
        robot.add("weight", Gravity(robot))
    return robot


_lock = lock  # ``load`` has an argument of the same name


def _coupled(tree: RigidTree, by_name: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """The tree, or its joints driven together when some follow others, and the names of the
    joints that move on their own."""
    names = list(tree.joint_names or ())
    follows = [_followed(by_name, name) for name in names]
    free = [name for name, (leader, _, _) in zip(names, follows, strict=True) if leader == name]
    if len(free) == len(names):
        return tree, free
    if "floating" in tree.joints:
        raise ValueError("a robot with a floating joint cannot also have joints that follow others")
    coupling = np.zeros((len(names), len(free)))
    for i, (leader, k, _) in enumerate(follows):
        coupling[i, free.index(leader)] = k
    return LinearCoupling(tree, coupling, joint_names=free), free


def _joint_params(robot: Mechanism, joints: list[Any]) -> None:
    """The limits, the dry friction and the damping of the joints that move on their own."""
    lower: list[float] = []
    upper: list[float] = []
    speed: list[float] = []
    force: list[float] = []
    damping: list[float] = []
    friction: list[float] = []
    flat = all(j.get("type") != "floating" for j in joints)
    for joint in joints:
        kind = KINDS[str(joint.get("type"))]
        nq, nv = COORDINATES[kind], 6 if kind == "floating" else COORDINATES[kind]
        low, high, v, f = _limits(joint, nq)
        lower, upper = lower + low, upper + high
        speed, force = speed + [v] * nv, force + [f] * nv
        dynamics = joint.find("dynamics")
        d, c = (0.0, 0.0) if dynamics is None else (
            float(dynamics.get("damping", 0.0)),
            float(dynamics.get("friction", 0.0)),
        )  # fmt: skip
        damping, friction = damping + [d] * nv, friction + [c] * nv
    unit = robot.model.q_unit
    for name, value, u in (
        ("limits.lower", lower, unit),
        ("limits.upper", upper, unit),
        ("limits.velocity", speed, f"{unit}/s"),
        ("limits.torque", force, NM),
        ("friction", friction, NM),
    ):
        robot.add_param(Param(name, value, unit=u, scope="design"))
    if any(damping):
        if not flat:
            raise ValueError("a robot with a floating joint cannot have joint damping yet")
        robot.add("damping", LinearDamper(robot.joint(slice(None)), damping))


def link_points(source: Source | ET.Element, spacing: float = 0.1) -> list[LinkPoint]:
    """Spheres that cover the collision shapes of the links that move, for distances to obstacles.

    A sphere stays as it is. A cylinder of radius r is cut along its axis into pieces of at most
    ``spacing`` s [m], each inside a sphere of radius √(r² + s²/4); a box likewise, along its
    longest side, with r half the diagonal of its section. Meshes are not read: a link that has
    only meshes has no spheres.
    """
    root = source if isinstance(source, ET.Element) else read(source)
    base, order = _tree(root)
    still = {base}
    for joint in order:
        if joint.get("type") == "fixed" and _end(joint, "parent") in still:
            still.add(_end(joint, "child"))
    out: list[LinkPoint] = []
    for link in root.findall("link"):
        name = str(link.get("name"))
        if name in still:
            continue
        for collision in link.findall("collision"):
            T = _pose(collision)
            for shape in [e for g in collision.findall("geometry") for e in g]:
                if shape.tag == "sphere":
                    balls = [(np.zeros(3), float(shape.get("radius", 0.0)))]
                elif shape.tag == "cylinder":
                    length = float(shape.get("length", 0.0))
                    balls = _along(2, length, float(shape.get("radius", 0.0)), spacing)
                elif shape.tag == "box":
                    size = _floats(shape, "size", "0 0 0")
                    k = int(np.argmax(size))
                    section = float(np.linalg.norm(np.delete(size, k)))
                    balls = _along(k, float(size[k]), section / 2, spacing)
                else:
                    continue
                for at, radius in balls:
                    x, y, z = (float(c) for c in T[:3, 3] + T[:3, :3] @ at)
                    out.append(LinkPoint(name, (x, y, z), radius))
    return out


def _along(axis: int, length: float, radius: float, spacing: float) -> list[Any]:
    """The spheres (center, radius) that hold a rod along ``axis``, centered at the origin."""
    n = max(1, math.ceil(length / spacing - 1e-9))
    at = (np.arange(n) + 0.5) / n * length - length / 2
    return [(s * np.eye(3)[axis], math.hypot(radius, length / n / 2)) for s in at]
