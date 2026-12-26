"""What a hand can grasp: thumb reach, and the spheres and cylinders each family can hold.

Each digit's joints are sampled on a grid within their ranges, through the hand map's coupling
(a motor that drives several joints moves them together; a motor shared by several digits, such
as a spread motor, stays at HOME or takes a few values for the whole hand). The pressing sites lie
on the bone axis, and each pad's normal is the hand map's (``Site.normal``), on the palm side.

A sphere of diameter D is held by a pad family with fingers VF2 when there is a center that the
thumb's tip and every VF2 finger's pressing sites all touch (each D/2 plus the skin from it, its
pad facing the center within ``CONE``), with the sphere clear of the palm and the thumb opposing
the fingers: half the angle between the thumb's push and minus the fingers' resultant is at most
atan(μ). With one finger, that is the line joining the two contacts lying within both friction
cones. A cylinder is held by a palm family when, lying across the palm and tangent to it, every
VF2 digit reaches it with its tip (the thumb too when the family's thumb presses), its pad facing
the axis within ``CONE`` and its push pointing into the palm.

Self-collisions are not checked, so the upper bounds are optimistic.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import casadi as ca
import numpy as np

from ..core.params import Param, constants, named
from ..models import Assembly, LinearCoupling, RigidTree, SerialChain
from .allocation import MU, vf2_digits
from .data import family as load_family

CONE = Param("cone", np.radians(30.0), unit="rad", bounds=(0.0, np.pi / 2))
"""The largest angle between a pad's normal and the surface's normal at the contact."""
TOLERANCE = Param("tolerance", 0.0025, unit="m", bounds=(0.0, 0.05))
"""How far from the surface a pressing site still counts as touching it."""
GRAZE = Param("graze", 0.001, unit="m", bounds=(0.0, 0.05))
"""How far the skin around a digit's bone may reach into the object it holds."""
STEP = Param("step", 0.010, unit="m", bounds=(0.001, 0.1))
"""The step of the diameters checked."""
LARGEST = Param("largest", 0.250, unit="m", bounds=(0.01, 1.0))
"""The largest diameter checked."""
SAMPLES = Param("samples", 11, unit="", bounds=(3, 60))
"""Grid points per motor of a digit (four times as many for a digit with fewer than three motors
of its own, such as a finger)."""

_DIRECTIONS = 8  # directions per ring of the cone around a pad's normal
_MISSES = 3  # diameters in a row that fail, past one that holds, end the search


@dataclass
class DigitSamples:
    """Samples of one digit: the q of each (n, nq), and the position (n, 3) and pad normal
    (n, 3) of each of its sites, by abstract site name."""

    digit: str
    q: np.ndarray
    positions: dict[str, np.ndarray]
    normals: dict[str, np.ndarray]


def _geometry(hand: Any) -> tuple:
    """What a hand's samples depend on, as a key: what is kept on the hand map for reuse is made
    anew when one of these changes."""
    model = hand.robot.model
    arrays = (hand.coupling, *hand.limits, *(p.value for p in named(model.params).values()))
    return (repr(hand.sites), *(np.asarray(a, dtype=float).tobytes() for a in arrays))


def _motor_ranges(hand: Any, motors: Sequence[int], rows: Sequence[int]) -> list[tuple]:
    """For each motor, the range of its angle that keeps the rows it drives within their
    limits."""
    C, (lo, hi) = hand.coupling, hand.limits
    out = []
    for m in motors:
        a, b = -np.inf, np.inf
        for r in rows:
            c = C[r, m]
            if abs(c) < 1e-12:
                continue
            x, y = sorted((lo[r] / c, hi[r] / c))
            a, b = max(a, x), min(b, y)
        out.append((a, b))
    return out


def shared_values(hand: Any, spread: bool) -> list[np.ndarray]:
    """The values of the shared motors: HOME (0) only, or with ``spread`` four values across the
    range that keeps every digit within its limits."""
    if not hand.shared or not spread:
        return [np.zeros(len(hand.shared))]
    rows = [r for d in hand.digits.values() for r in d["joints"]]
    grids = [np.linspace(a, b, 4) for a, b in _motor_ranges(hand, hand.shared, rows)]
    return [np.array(v) for v in itertools.product(*grids)]


def _site_function(hand: Any, names: Sequence[str]) -> ca.Function:
    model = hand.robot.model
    pm = constants(model.params)
    q = ca.SX.sym("q", hand.n_q)
    outputs = []
    for name in names:
        site = hand.sites[name]
        R, p = model.frame(q, site.site, pm)
        outputs += [p + ca.mtimes(R, ca.DM(site.offset)), ca.mtimes(R, ca.DM(site.normal))]
    return ca.Function("sites", [q], outputs)


def _chain_points(model: Any, q: Any, site: str) -> list[Any]:
    """The joint points of the chain that holds ``site``, symbolic in q, in the model's
    base frame (through a linear coupling and an assembly's mounts); none for other models."""
    if isinstance(model, LinearCoupling):
        coupling = ca.DM(np.asarray(model.coupling.value, dtype=float))
        return _chain_points(model.model, ca.mtimes(coupling, q), site)
    if isinstance(model, Assembly):
        name, _, rest = site.partition("/")
        if name not in model.parts:
            return []
        R, t = model.mount(q, name, constants(model.params))
        part = model.parts[name]
        return [ca.mtimes(R, x) + t for x in _chain_points(part, q[model._slices[name]], rest)]
    if isinstance(model, RigidTree):
        points = model.joint_points(q, constants(model.params))
        return [points[joint - 1] for joint in model.path(model.site_joint[site])]
    if isinstance(model, SerialChain):
        return list(model.joint_points(q, constants(model.params)))
    return []


def _bone_points(hand: Any, digit: str, q: Any, spacing: float | None = None) -> np.ndarray:
    """Points [m] along ``digit``'s bone axis at q (nq,) or at each row of q (n, nq): its
    joints, where the robot's model tells them, then its tip site, and with ``spacing`` [m]
    points in between no further apart. Shape (k, 3), or (n, k, 3) for several q."""
    cache = hand.__dict__.setdefault("_bone_functions", {})
    key = (digit, *_geometry(hand))
    if key not in cache:
        model = hand.robot.model
        x = ca.SX.sym("q", hand.n_q)
        tip = hand.sites[f"{digit}.tip"]
        R, p = model.frame(x, tip.site, constants(model.params))
        points = [*_chain_points(model, x, tip.site), p + ca.mtimes(R, ca.DM(tip.offset))]
        cache[key] = ca.Function("bone", [x], [ca.horzcat(*points)])
    f = cache[key]
    Q = np.atleast_2d(np.asarray(q, dtype=float))
    k = f.size2_out(0)
    raw = np.array(f.map(len(Q))(Q.T)).reshape(3, len(Q), k).transpose(1, 2, 0)
    steps = np.linalg.norm(np.diff(raw[0], axis=0), axis=1)
    keep = [0, *(j + 1 for j, s in enumerate(steps) if s > 1e-6)]  # joints at one point
    pts = raw[:, keep]
    if spacing is None:
        return pts if np.ndim(q) > 1 else pts[0]
    out = [pts[:, :1]]
    for j in range(1, len(keep)):
        m = max(1, int(np.ceil(np.linalg.norm(pts[0, j] - pts[0, j - 1]) / spacing)))
        s = (np.arange(1, m + 1) / m)[None, :, None]
        out.append(pts[:, j - 1 : j] + s * (pts[:, j : j + 1] - pts[:, j - 1 : j]))
    bones = np.concatenate(out, axis=1)
    return bones if np.ndim(q) > 1 else bones[0]


def sample_digit(hand: Any, digit: str, shared: np.ndarray, n: int | None = None) -> DigitSamples:
    """Samples of ``digit``'s joints on a grid within their ranges, the shared motors at
    ``shared``; ``n`` points per motor (``SAMPLES``; four times as many for a digit with fewer
    than three motors of its own)."""
    rows = hand.digits[digit]["joints"]
    C = hand.coupling
    drives = [m for m in range(hand.n_q) if np.any(np.abs(C[rows, m]) > 1e-12)]
    own = [m for m in drives if m not in hand.shared]
    n = int(SAMPLES.value) if n is None else n
    if len(own) < 3:
        n *= 4
    grids = [np.linspace(a, b, n) for a, b in _motor_ranges(hand, own, rows)]
    grid = np.array(list(itertools.product(*grids)))
    q = np.zeros((len(grid), hand.n_q))
    q[:, own] = grid
    q[:, list(hand.shared)] = shared
    joints = q @ C[rows].T
    lo, hi = hand.limits[0][rows], hand.limits[1][rows]
    q = q[np.all((joints >= lo - 1e-9) & (joints <= hi + 1e-9), axis=1)]
    names = [s for s in (f"{digit}.tip", f"{digit}.middle") if s in hand.sites]
    raw = _site_function(hand, names).map(len(q))(q.T)
    outs = [np.array(o).T for o in (raw if isinstance(raw, (list, tuple)) else [raw])]
    positions = {name: outs[2 * k] for k, name in enumerate(names)}
    normals = {name: outs[2 * k + 1] for k, name in enumerate(names)}
    return DigitSamples(digit, q, positions, normals)


def _cone(normals: np.ndarray, cone: float) -> np.ndarray:
    """Directions within ``cone`` of each normal: (n, k, 3)."""
    n = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    helper = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    a = np.cross(n, helper)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(n, a)
    dirs = [n]
    for angle in (0.5 * cone, cone):
        for phi in np.linspace(0, 2 * np.pi, _DIRECTIONS, endpoint=False):
            dirs.append(np.cos(angle) * n + np.sin(angle) * (np.cos(phi) * a + np.sin(phi) * b))
    return np.stack(dirs, axis=1)


_BITS = 10  # bits per axis of a voxel index: 1024 voxels a side


def _keys(points: np.ndarray, h: float) -> np.ndarray:
    """Integer keys of the voxels of side ``h`` [m] that hold ``points``."""
    half = 1 << (_BITS - 1)
    cells = np.clip(np.floor(points / h).astype(np.int64) + half, 0, (1 << _BITS) - 1)
    return (cells[..., 0] << (2 * _BITS)) | (cells[..., 1] << _BITS) | cells[..., 2]


def _centers(key: np.ndarray, h: float) -> np.ndarray:
    """The centers [m] of the voxels of side ``h`` with keys ``key``."""
    mask, half = (1 << _BITS) - 1, 1 << (_BITS - 1)
    cells = np.stack([(key >> (2 * _BITS)) & mask, (key >> _BITS) & mask, key & mask], -1)
    return (cells - half + 0.5) * h


def _candidates(samples: DigitSamples, radii: Mapping[str, float]) -> np.ndarray:
    """Centers of spheres that the sites in ``radii`` (one or two of a digit) touch, each at its
    radius from the center and its pad facing it within ``CONE``, per sample: (n, k, 3), NaN where
    there is none. One site: directions over its cone. Two: points of the circle at its radius
    from each."""
    cone = float(CONE.value)
    sites, (r, *more) = list(radii), list(radii.values())
    p, n = samples.positions[sites[0]], samples.normals[sites[0]]
    if not more:
        return p[:, None, :] + r * _cone(n, cone)
    p2, n2, r2 = samples.positions[sites[1]], samples.normals[sites[1]], more[0]
    v = p2 - p
    length = np.linalg.norm(v, axis=1)
    e = v / length[:, None]
    to = (length**2 + r**2 - r2**2) / (2 * length)  # from p to the circle's plane
    rho = np.sqrt(np.maximum(r**2 - to**2, 0.0))
    a = np.cross(e, np.where(np.abs(e[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(e, a)
    phi = np.linspace(0, 2 * np.pi, 4 * _DIRECTIONS, endpoint=False)[None, :, None]
    centers = (p + to[:, None] * e)[:, None, :] + rho[:, None, None] * (
        np.cos(phi) * a[:, None, :] + np.sin(phi) * b[:, None, :]
    )
    ok = ((length < r + r2) & (length > abs(r - r2)))[:, None]
    for q, m in ((p, n), (p2, n2)):
        u = centers - q[:, None, :]
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        m = m / np.linalg.norm(m, axis=1, keepdims=True)
        ok = ok & (np.einsum("ijk,ik->ij", u, m) >= np.cos(cone))
    return np.where(ok[..., None], centers, np.nan)


def _admissible(samples: DigitSamples, radii: Mapping[str, float], h: float) -> set:
    """Voxels of side ``h`` holding the center of a sphere that every site in ``radii`` (see
    ``_candidates``) touches in one sample."""
    centers = _candidates(samples, radii)
    ok = np.all(np.isfinite(centers), axis=2)
    return set(np.unique(_keys(centers[ok], h)).tolist())


@dataclass
class _Palm:
    """The palm's rectangle on the bone side: its ``origin`` [m], ``normal`` (to the palm's
    side), ``across`` (the knuckle line) and ``along`` (toward the fingers) axes, ``half`` sizes
    [m] along those two, and ``skin`` [m]."""

    origin: np.ndarray
    normal: np.ndarray
    across: np.ndarray
    along: np.ndarray
    half: np.ndarray
    skin: float

    def offsets(self) -> np.ndarray:
        """Places [m] along the palm, ``TOLERANCE`` apart."""
        return np.arange(-self.half[1], self.half[1] + 1e-9, float(TOLERANCE.value))


def _palm(hand: Any) -> _Palm:
    """``hand``'s palm, refused when the hand map gives none."""
    if not hand.palm:
        raise ValueError(f"the hand map {hand.name!r} has no palm, and this needs one")
    p = hand.palm
    origin, normal, half = (np.asarray(p[k], float) for k in ("origin", "normal", "half_sizes"))
    across, along = (np.asarray(axis, float) for axis in p["axes"])
    return _Palm(origin, normal, across, along, half, float(p["skin"]))


def _palm_clear(hand: Any, centers: np.ndarray, radius: float) -> np.ndarray:
    """Which spheres of ``radius`` around ``centers`` are in front of the palm and off it."""
    if not hand.palm:
        return np.ones(len(centers), dtype=bool)
    palm = _palm(hand)
    rel = centers - palm.origin
    u, w = np.stack([rel @ palm.across, rel @ palm.along], 1), rel @ palm.normal
    beside = u - np.clip(u, -palm.half, palm.half)
    out = np.linalg.norm(np.concatenate([beside, w[:, None]], 1), axis=1)
    return (w > 0) & (out >= radius + palm.skin)


def _directions(
    samples: DigitSamples, radii: Mapping[str, float], center: np.ndarray, h: float
) -> np.ndarray:
    """The directions of a digit's push on a sphere around ``center`` (known within a voxel of
    side ``h``), over the samples whose every site in ``radii`` (see ``_candidates``) touches it:
    the resultant of equal pushes of the sites, toward the center; (k, 3)."""
    slack = 0.87 * h  # half the voxel's diagonal
    ok = np.ones(len(samples.q), dtype=bool)
    total = np.zeros((len(samples.q), 3))
    for site, radius in radii.items():
        cos = np.cos(min(float(CONE.value) + np.arctan(slack / radius), np.pi / 2))
        rel = center - samples.positions[site]
        dist = np.linalg.norm(rel, axis=1)
        u = rel / dist[:, None]
        n = samples.normals[site]
        facing = np.sum(u * n, axis=1) / np.linalg.norm(n, axis=1)
        ok &= (np.abs(dist - radius) <= slack) & (facing >= cos)
        total += u
    total = total[ok]
    return total / np.linalg.norm(total, axis=1, keepdims=True)


def _opposed(thumb: np.ndarray, fingers: list[np.ndarray]) -> tuple[float, np.ndarray]:
    """The smallest opposition angle [rad] over the thumb's push directions, and that push.

    Each finger takes its push most opposed to the thumb's; the angle is half the one between
    the thumb's push and minus the fingers' resultant. With one finger on a sphere it is the
    angle between either push and the line joining the two contacts, so the grasp holds by
    friction when it is at most atan(μ) (the line lies within both friction cones)."""
    T = thumb[:: max(1, len(thumb) // 40)]  # (k, 3)
    total = np.zeros_like(T)
    for f in fingers:
        total += f[np.argmax(f @ -T.T, axis=0)]
    total /= np.linalg.norm(total, axis=1, keepdims=True) + 1e-18
    angles = 0.5 * np.arccos(np.clip(np.sum(T * -total, axis=1), -1.0, 1.0))
    k = int(np.argmin(angles))
    return float(angles[k]), T[k]


@dataclass
class SphereCheck:
    """Feasible sphere centers [m] in the hand's base frame, the opposition angle [rad] of each
    (see ``_opposed``) and the thumb's push there (unit vectors), for one family, VF2 and
    diameter."""

    centers: np.ndarray
    angles: np.ndarray
    axes: np.ndarray


def _sphere(
    hand: Any,
    fam: Any,
    vf2: Sequence[str],
    diameter: float,
    samples: dict[str, DigitSamples],
    mu: float,
    voxels: dict | None = None,
    first: bool = False,
) -> SphereCheck:
    """The feasible centers (all, or with ``first`` the first one found, nearest the middle of
    the candidates first)."""
    h = float(TOLERANCE.value) * 2
    voxels = {} if voxels is None else voxels
    groups = [  # each digit, and the distance from the center to each of its sites
        (digit, {s: diameter / 2 + hand.sites[s].skin for s in hand.pressing(digit, which)})
        for digit, which in (("thumb", "tips"), *((d, fam.sites) for d in vf2))
    ]
    common: set | None = None
    for digit, radii in groups:
        key = (digit, *((s, round(r, 6)) for s, r in radii.items()))
        if key not in voxels:
            voxels[key] = _admissible(samples[digit], radii, h)
        common = voxels[key] if common is None else common & voxels[key]
        if not common:
            return SphereCheck(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)))
    assert common is not None
    centers = _centers(np.array(sorted(common), dtype=np.int64), h)
    centers = centers[_palm_clear(hand, centers, diameter / 2)]
    limit = np.arctan(mu)
    found, angles, axes = [], [], []
    if first and len(centers):
        centers = centers[np.argsort(np.linalg.norm(centers - centers.mean(axis=0), axis=1))]
    for c in centers:
        dirs = [_directions(samples[d], radii, c, h) for d, radii in groups]
        if any(len(x) == 0 for x in dirs):
            continue
        angle, axis = _opposed(dirs[0], dirs[1:])
        if angle <= limit:
            found.append(c)
            angles.append(angle)
            axes.append(axis)
            if first:
                break
    return SphereCheck(
        np.array(found).reshape(-1, 3), np.array(angles), np.array(axes).reshape(-1, 3)
    )


def _cylinder(
    hand: Any, fam: Any, vf2: Sequence[str], diameter: float, samples: dict[str, DigitSamples]
) -> np.ndarray:
    """The offsets [m] along the palm (from its origin, along its second axis) at which the axis
    of a cylinder of ``diameter``, across the palm and tangent to it, is held: every digit of
    VF2 (the thumb too in a family whose thumb presses) reaches it with its tip, its pad facing
    the axis within ``CONE`` and its push pointing into the palm."""
    palm = _palm(hand)
    origin, normal, along = palm.origin, palm.normal, palm.along
    tol, cos = float(TOLERANCE.value), np.cos(float(CONE.value))
    height = diameter / 2 + palm.skin  # of the axis over the palm's bones
    offsets = palm.offsets()
    held = np.ones(len(offsets), dtype=bool)
    for digit in vf2_digits(fam, vf2):
        s = samples[digit]
        radius = diameter / 2 + hand.sites[f"{digit}.tip"].skin  # from the axis to the bone side
        rel = s.positions[f"{digit}.tip"] - origin
        v, w = rel @ along, rel @ normal
        dv = offsets[None, :] - v[:, None]  # from the tip to the axis, along the palm
        dw = height - w[:, None]  # and along the palm's normal
        dist = np.hypot(dv, dw)
        n = s.normals[f"{digit}.tip"]
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        facing = (dv * (n @ along)[:, None] + dw * (n @ normal)[:, None]) / dist
        good = (np.abs(dist - radius) <= tol) & (facing >= cos) & (dw < 0)
        held &= good.any(axis=0)
        if not held.any():
            break
    return offsets[held]


@dataclass
class Feasibility:
    """What a hand can grasp.

    ``reach``: the thumb tip's closest approach [m] to each finger's tip (``tip``) and middle
    phalanx (``middle``); ``straight``: its closest approach to the pads of the straight fingers;
    ``spheres``: per pad family, VF2 (a tuple of fingers) and spread (``False``: at HOME,
    ``True``: free), the diameters [m] held; ``cylinders``: the same per palm family;
    ``diameters``: those checked. ``range`` gives the smallest and largest held.
    """

    reach: dict[str, dict[str, float]]
    straight: float
    spheres: dict[str, dict[tuple[str, ...], dict[bool, list[float]]]]
    cylinders: dict[str, dict[tuple[str, ...], dict[bool, list[float]]]]
    diameters: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def range(self, family: str, vf2: Sequence[str], spread: bool = False) -> tuple | None:
        """The smallest and largest diameter [m] ``family`` holds with ``vf2``, or None."""
        table = self.spheres if family in self.spheres else self.cylinders
        held = table[family][tuple(vf2)][spread]
        return (min(held), max(held)) if held else None


def _closest(hand: Any, a: str, b: str, sa: DigitSamples, sb: DigitSamples) -> float:
    """The closest approach [m] of site ``a`` (of samples ``sa``) to site ``b`` (of ``sb``),
    from the closest sampled pairs, refined within the joint ranges."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree

    tree = cKDTree(sb.positions[b])
    dist, idx = tree.query(sa.positions[a])
    starts = np.argsort(dist)[:5]
    q = ca.SX.sym("q", hand.n_q)
    model, pm = hand.robot.model, constants(hand.robot.model.params)
    points = []
    for name in (a, b):
        site = hand.sites[name]
        R, p = model.frame(q, site.site, pm)
        points.append(p + ca.mtimes(R, ca.DM(site.offset)))
    da, db = (n.split(".")[0] for n in (a, b))
    own = [m for m in range(hand.n_q) if m not in hand.shared]
    rows = hand.digits[da]["joints"] + hand.digits[db]["joints"]
    free = [m for m in own if np.any(np.abs(hand.coupling[rows, m]) > 1e-12)]
    x = ca.SX.sym("x", len(free))
    base = ca.SX.sym("base", hand.n_q)
    qx = ca.vertcat(*[x[free.index(m)] if m in free else base[m] for m in range(hand.n_q)])
    gap = ca.substitute(ca.sumsqr(points[0] - points[1]), q, qx)
    fn = ca.Function("gap", [x, base], [gap, ca.gradient(gap, x)])
    bounds = _motor_ranges(hand, free, rows)
    best = float(dist.min())
    for i in starts:
        start = sa.q[i] + sb.q[idx[i]]
        start[list(hand.shared)] = sa.q[i][list(hand.shared)]
        x0 = start[free]
        result = minimize(
            lambda v, s=start: tuple(np.array(o).ravel() for o in fn(v, s)),
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
        best = min(best, float(np.sqrt(max(result.fun, 0.0))))
    return best


def feasibility(
    hand: Any, *, mu: Any = None, diameters: Any = None, families: Sequence[str] | None = None
) -> Feasibility:
    """What ``hand`` (a hand map) can grasp: see ``Feasibility``. ``diameters`` [m] defaults to
    ``STEP`` up to ``LARGEST``; ``mu`` to ``MU``; ``families`` to the four shipped ones (those
    that hold against the palm only if the hand map has one). Only VF2 options whose digits the
    hand has are checked. For each one the search ends after three diameters in a row that fail,
    once one has held."""
    from scipy.spatial import cKDTree

    mu = float(MU.value if mu is None else np.asarray(getattr(mu, "value", mu)))
    if diameters is None:
        step = float(STEP.value)
        diameters = np.arange(step, float(LARGEST.value) + 1e-9, step)
    diameters = np.asarray(diameters, dtype=float)
    names = list(
        families or ("precision_pad", "power_pad", "power_palm_abducted", "power_palm_adducted")
    )
    fams = {n: load_family(n) for n in names}
    if families is None and not hand.palm:
        fams = {n: f for n, f in fams.items() if not f.palm}
    spheres: dict = {}
    cylinders: dict = {}
    home = shared_values(hand, False)[0]
    base = {d: sample_digit(hand, d, home) for d in hand.digits}
    reach: dict[str, dict[str, float]] = {"tip": {}, "middle": {}}
    for finger in (d for d in hand.digits if d != "thumb"):
        for where in ("tip", "middle"):
            site = f"{finger}.{where}"
            if site in hand.sites:
                reach[where][finger] = _closest(
                    hand, "thumb.tip", site, base["thumb"], base[finger]
                )
    straight_points = []
    model, pm = hand.robot.model, constants(hand.robot.model.params)
    q0 = ca.DM.zeros(hand.n_q)
    for finger in (d for d in hand.digits if d != "thumb"):
        for where in ("tip", "middle"):
            site = hand.sites.get(f"{finger}.{where}")
            if site is not None:
                R, p = model.frame(q0, site.site, pm)
                straight_points.append(np.array(ca.evalf(p + R @ ca.DM(site.offset))).ravel())
    straight = float(
        cKDTree(np.array(straight_points)).query(base["thumb"].positions["thumb.tip"])[0].min()
    )
    for spread in (False, True):
        for shared in shared_values(hand, spread):
            samples = (
                base if not spread else {d: sample_digit(hand, d, shared) for d in hand.digits}
            )
            voxels: dict = {}
            for name, fam in fams.items():
                table = spheres if not fam.palm else cylinders
                for vf2 in _vf2_options(hand, fam):
                    entry = table.setdefault(name, {}).setdefault(tuple(vf2), {})
                    held = entry.setdefault(spread, [])
                    misses = 0
                    for D in diameters:
                        if held and misses >= _MISSES:
                            break  # past the largest diameter held
                        if any(abs(D - x) < 1e-9 for x in held):
                            misses = 0
                            continue
                        if fam.palm:
                            ok = len(_cylinder(hand, fam, vf2, D, samples)) > 0
                        else:
                            check = _sphere(hand, fam, vf2, D, samples, mu, voxels, True)
                            ok = len(check.centers) > 0
                        if ok:
                            held.append(float(D))
                        misses = 0 if ok else misses + 1
                    held.sort()
    for table in (spheres, cylinders):  # free spread holds what HOME holds and more
        for entry in table.values():
            for held in entry.values():
                held[True] = sorted(set(held[True]) | set(held[False]))
    return Feasibility(reach, straight, spheres, cylinders, diameters)


def _vf2_options(hand: Any, fam: Any) -> list[tuple[str, ...]]:
    """The family's VF2 options whose digits ``hand`` has; none for a pad family on a hand
    without a thumb."""
    if not fam.palm and "thumb" not in hand.digits:
        return []
    return [o for o in fam.vf2_options if set(vf2_digits(fam, o)) <= set(hand.digits)]


def _home_samples(hand: Any, digits: Sequence[str]) -> dict[str, DigitSamples]:
    """Samples of ``digits`` with the shared motors at HOME, kept on the hand map for reuse."""
    cache = hand.__dict__.setdefault("_feasibility_samples", {})
    key = (int(SAMPLES.value), *_geometry(hand))
    home = shared_values(hand, False)[0]
    for digit in digits:
        if (digit, key) not in cache:
            cache[(digit, key)] = sample_digit(hand, digit, home)
    return {digit: cache[(digit, key)] for digit in digits}


def _home_bones(hand: Any, digit: str) -> np.ndarray:
    """The bone points (n, k, 3) of each of ``digit``'s samples at HOME, kept on the hand map."""
    cache = hand.__dict__.setdefault("_feasibility_bones", {})
    key = (digit, int(SAMPLES.value), *_geometry(hand))
    if key not in cache:
        q = _home_samples(hand, [digit])[digit].q
        cache[key] = _bone_points(hand, digit, q, max(hand.sites[f"{digit}.tip"].skin, 1e-3))
    return cache[key]


def sphere_centers(
    hand: Any, family: Any, vf2: Sequence[str], diameter: float, *, mu: Any = None
) -> SphereCheck:
    """The feasible centers [m] of a sphere of ``diameter`` [m] held by a pad ``family`` with
    fingers ``vf2`` (spread at HOME), with their opposition angles [rad] and the thumb's push."""
    mu = float(MU.value if mu is None else np.asarray(getattr(mu, "value", mu)))
    fam = load_family(family)
    if fam.palm:
        raise ValueError(f"{fam.name} holds against the palm: see cylinder_offsets")
    return _sphere(hand, fam, vf2, diameter, _home_samples(hand, ["thumb", *vf2]), mu)


def cylinder_offsets(hand: Any, family: Any, vf2: Sequence[str], diameter: float) -> np.ndarray:
    """The offsets [m] along the palm (from its origin, along its second axis) of the axis of a
    cylinder of ``diameter`` [m] held by a palm ``family`` with fingers ``vf2`` (spread at HOME)."""
    fam = load_family(family)
    if not fam.palm:
        raise ValueError(f"{fam.name} holds against the thumb: see sphere_centers")
    return _cylinder(hand, fam, vf2, diameter, _home_samples(hand, vf2_digits(fam, vf2)))
