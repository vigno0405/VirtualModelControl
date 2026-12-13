"""Drawings of grasp templates and of the GRASP taxonomy.

``grasp_scene`` gives a template holding its object as a 3D scene: a model of the hand, the
object's coarse shape, the contact springs from each pad to its rest inside the object, and
rings on the joints that posture springs hold. In a notebook or a documentation page the scene
shows as a view that turns with the mouse. ``taxonomy_layout`` and ``draw_taxonomy`` draw the
taxonomy's matrix with matplotlib. The documentation's grasp explorer draws the same scenes and
layouts in the browser.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np

from ..grasp import taxonomy
from ..grasp.data import _outward, _sized
from ..grasp.feasible import _bone_points, _site_function
from ..grasp.template import _digits
from .style import PALETTE

ROLES = {"vf1": PALETTE[1], "vf2": PALETTE[3], "idle": "#B9B4AC"}
"""The color of a digit by its role in the grasp: the first virtual finger (VF1), the second
(VF2), or idle (pressing nothing). The palm takes VF1's color, lightened, when it is VF1."""
CONTACT = PALETTE[2]
"""The color of contact springs."""
POSTURE = PALETTE[4]
"""The color of posture springs."""
OBJECT = PALETTE[0]
"""The color of the object."""
HAND = "#CFC9BF"
"""The color of the palm and the wrist."""

_IDS = itertools.count()


@dataclass
class Scene:
    """A 3D scene of a grasp: ``data``, plain numbers (lengths in mm) that the viewer draws,
    and the viewer's ``height`` [px]. Shown in a notebook or a documentation page it is a view
    to turn by dragging, to zoom with the wheel once clicked, and to save as a PNG."""

    data: dict[str, Any]
    height: int = 360

    def __repr__(self) -> str:
        return f"Scene({self.data.get('title', '')!r}, {len(self.data['frames'])} frame(s))"

    def _repr_html_(self) -> str:
        viewer = resources.files(__package__).joinpath("scene.js").read_text("utf-8")
        key = f"vmc-scene-{next(_IDS)}"
        data = json.dumps(self.data, separators=(",", ":")).replace("</", "<\\/")
        return (
            f'<div id="{key}" class="vmc-scene" style="height:{int(self.height)}px"></div>'
            f"<script>{viewer}\nVMCScene.mount(document.getElementById('{key}'), {data});</script>"
        )


def _mm(x: Any) -> list[Any]:
    return np.round(1000 * np.asarray(x, dtype=float), 1).tolist()


def _mesh(prim: Any) -> tuple[np.ndarray, np.ndarray]:
    """A coarse mesh of ``prim`` in its own frame: vertices (v, 3) [m] and faces (f, 3), each
    face counterclockwise seen from outside."""
    s, half = prim.size, prim.half_extents
    if prim.type in ("sphere", "superquadric"):
        rows, cols = 17, 32
        verts = prim.surface(cols)
        quads = [
            (
                i * cols + j,
                (i + 1) * cols + j,
                (i + 1) * cols + (j + 1) % cols,
                i * cols + (j + 1) % cols,
            )
            for i in range(rows - 1)
            for j in range(cols)
        ]
    elif prim.type == "cylinder":
        n = 36
        a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([s[0] * np.cos(a), s[0] * np.sin(a), np.zeros(n)], 1)
        up = np.array([0.0, 0.0, s[1]])
        bottom, top = ring - up, ring + up
        verts = np.vstack([bottom, top, bottom, top, [[0, 0, -s[1]], [0, 0, s[1]]]])
        quads = [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)]
        quads += [(4 * n, 2 * n + (j + 1) % n, 2 * n + j, 4 * n) for j in range(n)]
        quads += [(4 * n + 1, 3 * n + j, 3 * n + (j + 1) % n, 4 * n + 1) for j in range(n)]
    else:  # a box
        verts, quads = [], []
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for sign in (-1.0, 1.0):
                start = len(verts)
                for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.zeros(3)
                    p[axis], p[u], p[v] = sign * half[axis], su * half[u], sv * half[v]
                    verts.append(p)
                quads.append((start, start + 1, start + 2, start + 3))
        verts = np.array(verts)
    q = np.asarray(quads, dtype=int)
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    p0, p1, p2 = (np.asarray(verts)[tris[:, k]] for k in range(3))
    normals = np.cross(p1 - p0, p2 - p0)
    whole = np.linalg.norm(normals, axis=1) > 1e-14  # not a pole nor a cap's center twice
    tris, normals = tris[whole], normals[whole]
    outward = np.einsum("ij,ij->i", normals, (np.asarray(verts)[tris].sum(axis=1))) >= 0
    return np.asarray(verts), np.where(outward[:, None], tris, tris[:, ::-1])


def _roles(template: Any) -> dict[str, str]:
    fam = template.family
    vf1 = [] if fam.palm else list(fam.vf1)
    roles = {}
    for digit in template.hand.digits:
        if digit in vf1:
            roles[digit] = "vf1"
        elif digit in template.vf2 or any(s.startswith(f"{digit}.") for s in template.sites):
            roles[digit] = "vf2"
        else:
            roles[digit] = "idle"
    return roles


def _mix(a: str, b: str, s: float) -> str:
    """The color ``s`` of the way from ``a`` to ``b`` (hex)."""
    ca, cb = (np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)]) for c in (a, b))
    return "#" + "".join(f"{round(float(v)):02X}" for v in (1 - s) * ca + s * cb)


def grasp_scene(
    template: Any,
    q: Any = None,
    *,
    t: Any = None,
    gates: Mapping[str, Any] | None = None,
    title: str | None = None,
    height: int = 360,
) -> Scene:
    """``template`` holding its object, as a 3D scene to turn with the mouse.

    The hand is a capsule of the skin's radius around each bone, from joint to joint to the tip
    site, on a slab for the palm whose face is the palm's plane plus the skin: the geometry the
    template assumes, so a pad touches the object where its contact spring presses. Digits are
    colored by role (``ROLES``); each contact spring runs from its pad to its rest inside the
    object, d_ref below the surface; rings mark the joints that posture springs hold.

    ``q`` is the hand's configuration, by default ``template.grasped()``, or one per row (T, nq)
    for an animation at times ``t`` [s]. ``gates`` (group to a value, or to one per row) fades
    each group's springs; by default those of the hold, z = 1.
    """
    hand, fam, ps = template.hand, template.family, template.params
    if not hand.palm:
        raise ValueError(f"grasp_scene draws a hand around its palm, and {hand.name!r} has none")
    prim = _sized(template.object.primitive, ps)
    R, center = np.asarray(ps["pose.rotation"].value), np.ravel(ps["pose.position"].value)
    Q = np.atleast_2d(template.grasped() if q is None else np.asarray(q, dtype=float))
    T = len(Q)
    roles = _roles(template)
    bones = {d: _bone_points(hand, d, Q) for d in hand.digits}  # (T, k, 3)
    skins = {d: float(hand.sites[f"{d}.tip"].skin) for d in hand.digits}
    skin = max(skins.values())

    # the contact springs: from the pad, toward the object, to the rest below its surface
    sites = list(template.sites)
    rests, forces = template.rests(), template.forces()
    springs, ends = [], []
    if sites:
        cache = hand.__dict__.setdefault("_scene_functions", {})
        if tuple(sites) not in cache:
            cache[tuple(sites)] = _site_function(hand, sites)
        outs = cache[tuple(sites)].map(T)(Q.T)
        outs = [np.array(o).T for o in (outs if isinstance(outs, (list, tuple)) else [outs])]
        for k, site in enumerate(sites):
            bone = outs[2 * k]  # (T, 3)
            x = (bone - center) @ R
            n = _outward(prim, x) @ R.T
            surface = bone - prim.gap(x)[:, None] * n
            pad = bone - hand.sites[site].skin * n
            rest = surface - rests[site] * n  # d_ref inside the surface
            ends.append(np.concatenate([pad, rest], axis=1))  # (T, 6)
            springs.append(
                {
                    "site": site,
                    "digit": site.split(".")[0],
                    "group": template._groups[site],
                    "force": round(forces[site], 3),
                    "rest": round(1000 * rests[site], 1),
                }
            )

    rings = []
    for group, spec in fam.elements.items():
        if spec.get("coordinate") == "joints":
            for digit in _digits(spec.get("on", "all"), fam, template.vf2, hand):
                rings.append({"digit": digit, "group": group})
    if gates is None:
        gates = {k[5:]: v for k, v in template.targets(1.0).items() if k.startswith("gate.")}
    gate_rows = {}
    for group, value in gates.items():
        v = np.ravel(np.asarray(value, dtype=float))
        if group not in fam.groups or len(v) not in (1, T):
            raise ValueError(
                f"gates gives one of the groups {fam.groups} a value, or one per row of q ({T}); "
                f"got {len(v)} for {group!r}"
            )
        gate_rows[group] = np.round(v, 3).tolist()

    frames = []
    for i in range(T):
        frames.append(
            {
                "digits": [_mm(bones[d][i]) for d in hand.digits],
                "springs": [_mm(e[i].reshape(2, 3)) for e in ends],
            }
        )

    # the palm: a slab from the back of the digits' bases to the palm's skin
    palm = hand.palm
    normal, across, along = (np.asarray(a) for a in (palm["normal"], *palm["axes"]))
    origin = np.asarray(palm["origin"], dtype=float)
    behind = max(float(-(b[0, 0] - origin) @ normal) for b in bones.values())
    back = max(behind, 0.0) + skin
    front = float(palm.get("skin", skin))
    half = np.array([*palm["half_sizes"], 0.5 * (front + back)])
    slab = origin + 0.5 * (front - back) * normal
    wrist_top = slab - half[1] * along
    verts, faces = _mesh(prim)
    data = {
        "v": 1,
        "title": title or f"{fam.name}: {', '.join(template.vf2) or 'no fingers'}",
        "radius": round(1000 * skin, 1),
        "digits": [
            {
                "name": d,
                "role": roles[d],
                "color": ROLES[roles[d]],
                "radius": round(1000 * skins[d], 1),
            }
            for d in hand.digits
        ],
        "palm": {
            "center": _mm(slab),
            "axes": np.round([across, along, normal], 4).tolist(),
            "half": _mm(half),
            "round": round(1000 * min(skin, half[2]), 1),
            "color": _mix(HAND, ROLES["vf1"], 0.4) if fam.palm else HAND,
        },
        "wrist": {
            "from": _mm(wrist_top + 0.5 * skin * along),
            "to": _mm(wrist_top - 3 * skin * along),
            "radius": round(1000 * min(0.6 * half[0], 1.1 * half[2]), 1),
            "color": HAND,
        },
        "object": {
            "vertices": np.ravel(_mm(verts @ R.T + center)).tolist(),
            "faces": faces.ravel().tolist(),
            "color": OBJECT,
            "type": prim.type,
        },
        "springs": springs,
        "rings": rings,
        "gates": gate_rows,
        "frames": frames,
        "colors": {"contact": CONTACT, "posture": POSTURE},
        "camera": {
            "target": _mm(center),
            "front": np.round(normal, 4).tolist(),
            "side": np.round(across, 4).tolist(),
            "up": np.round(along, 4).tolist(),
            "azimuth": -70.0 if fam.palm else -30.0,
            "elevation": 15.0 if fam.palm else 12.0,
        },
        "legend": [
            *(
                [
                    {
                        "kind": "digit",
                        "label": "VF1",
                        "color": _mix(HAND, ROLES["vf1"], 0.4) if fam.palm else ROLES["vf1"],
                    }
                ]
                if fam.palm or "vf1" in roles.values()
                else []
            ),
            *(
                {"kind": "digit", "label": r.upper() if r == "vf2" else r, "color": ROLES[r]}
                for r in ("vf2", "idle")
                if r in roles.values()
            ),
            {"kind": "spring", "label": "contact", "color": CONTACT},
            *([{"kind": "ring", "label": "posture", "color": POSTURE}] if rings else []),
            {"kind": "object", "label": "object", "color": OBJECT},
        ],
    }
    if t is not None:
        times = np.ravel(np.asarray(t, dtype=float))
        if len(times) != T:
            raise ValueError(f"t has {len(times)} times for the {T} rows of q")
        data["t"] = np.round(times, 4).tolist()
    return Scene(data, height)


def taxonomy_layout() -> dict[str, Any]:
    """The GRASP taxonomy's matrix (Fig. 4 of Feix et al. 2016) as numbers: ``columns`` (type,
    opposition, VF2, left to right), ``rows`` (thumb abducted, adducted) and ``cells`` (each
    with ``column``, ``row``, ``types``, ``prototype``, ``family`` and ``frequency`` [%])."""
    columns = [list(c) for c in taxonomy.COLUMNS]
    cells = []
    for cell in taxonomy.CELLS:
        families = {taxonomy.family_of(n) for n in cell.types} - {None}
        cells.append(
            {
                "column": taxonomy.COLUMNS.index((cell.type, cell.opposition, cell.column)),
                "row": taxonomy.THUMBS.index(cell.thumb),
                "types": list(cell.types),
                "names": [taxonomy.TYPES[n].name for n in cell.types],
                "prototype": cell.prototype,
                "family": families.pop() if families else None,
                "frequency": round(cell.frequency, 1),
            }
        )
    return {"columns": columns, "rows": list(taxonomy.THUMBS), "cells": cells}


FAMILY_COLORS = {
    "power_palm_abducted": PALETTE[0],
    "power_palm_adducted": PALETTE[2],
    "power_pad": PALETTE[4],
    "precision_pad": PALETTE[5],
}
"""The color of each family in drawings of the taxonomy."""


def draw_taxonomy(
    ax: Any,
    family: str | None = None,
    grasp_type: int | None = None,
    *,
    unavailable: Sequence[int] = (),
) -> dict[str, Any]:
    """Draw the taxonomy's 17 cells: each family's cells in its color (only ``family``'s, if
    given), the cells of no family in grey, ``grasp_type`` circled, and the types in
    ``unavailable`` (that the hand cannot do) faded. Returns the layout."""
    import matplotlib.patches as patches
    from matplotlib.font_manager import FontProperties

    layout = taxonomy_layout()
    for cell in layout["cells"]:
        x, y = cell["column"], 1 - cell["row"]
        fam = cell["family"]
        color = FAMILY_COLORS.get(fam, "0.85") if fam and family in (None, fam) else "0.92"
        ax.add_patch(
            patches.FancyBboxPatch(
                (x + 0.05, y + 0.05),
                0.9,
                0.9,
                boxstyle="round,pad=0,rounding_size=0.08",
                fc=color,
                ec="white",
                alpha=0.9,
            )
        )
        n = len(cell["types"])
        rows = (n + 1) // 2 if n > 3 else n
        for k, number in enumerate(cell["types"]):
            col, line = (k // rows, k % rows) if n > 3 else (0, k)
            xx = x + 0.5 + ((col - 0.5) * 0.36 if n > 3 else 0.0)
            yy = y + 0.5 + (rows - 1 - 2 * line) * 0.14
            circled = number == grasp_type  # a circle around the number's own box
            text = ax.text(
                xx,
                yy,
                str(number),
                ha="center",
                va="center",
                fontsize="small",
                bbox={"boxstyle": "circle,pad=0.05", "fc": "none", "ec": "k", "lw": 1.2}
                if circled
                else None,
            )
            if number in unavailable:
                text.set_alpha(0.35)
    groups: dict[tuple[str, str], list[int]] = {}
    for k, (kind, opposition, _) in enumerate(layout["columns"]):
        groups.setdefault((kind, opposition), []).append(k)

    def above(x: float, lift: float, text: str, **style: Any) -> None:
        """``text`` over the cells, ``lift`` [pt] up, so that it clears what is below it."""
        ax.annotate(text, (x, 2.0), (0, lift), textcoords="offset points", ha="center", **style)

    clear = 4 + 1.3 * FontProperties(size="x-small").get_size_in_points()
    for k, (_, _, vf2) in enumerate(layout["columns"]):
        above(k + 0.5, 2, vf2, va="bottom", fontsize="x-small", color="0.4")
    for (kind, opposition), cols in groups.items():
        middle = (cols[0] + cols[-1] + 1) / 2
        above(middle, clear, f"{kind}\n{opposition}", va="bottom", fontsize="small")
    for row, thumb in enumerate(layout["rows"]):
        ax.text(-0.1, 1 - row + 0.5, thumb, ha="right", va="center", fontsize="small")
    ax.set_xlim(-1.6, len(layout["columns"]) + 0.1)
    ax.set_ylim(-0.1, 2.9)
    ax.set_aspect("equal")
    ax.axis("off")
    return layout
