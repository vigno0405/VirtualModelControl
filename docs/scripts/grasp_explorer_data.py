"""The data of the grasp explorer (docs/grasp-explorer.md) and of the taxonomy's board
(docs/grasp-taxonomy.md), computed by the library.

For each family, VF2 option, object and size the explorer offers, the template that
``vmc.grasp.compile`` builds on the ADAPT hand (or why it refuses), drawn by
``vmc.viz.grasp_scene``; for each mass, the forces and the rests of the contact springs; the
gates along the phase z; the grasp type and the taxonomy's matrix. For the board, one template
for each grasp type that a family covers. The browser only picks and draws these numbers. Run as
a script to write both files: ``python grasp_explorer_data.py folder``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.grasp import taxonomy
from virtualmodelcontrol.robots import adapt
from virtualmodelcontrol.viz.grasp import HAND, OBJECT, ROLES, _mesh, _mix

FAMILIES = ("precision_pad", "power_pad", "power_palm_abducted", "power_palm_adducted")
OBJECTS = ("sphere", "cylinder", "box")
SIZES = tuple(range(10, 210, 10))  # [mm], the size the hand spans
MASSES = tuple(range(10, 210, 10))  # [g]
STEPS = 101  # values of z from 0 to 1
REFERENCE = 0.05  # [kg], the mass the geometry is compiled with


def primitive(kind: str, size: float) -> dict[str, Any]:
    """The object of ``kind`` whose size across the grasp is ``size`` [mm]: a ball of that
    diameter, a can of that diameter (at least 100 mm long, twice its diameter), or a box of that
    thickness (its other sides at least 60 and 80 mm, 1.3 and 1.6 times its thickness)."""
    d = size / 1000
    if kind == "sphere":
        return {"type": "sphere", "size": [d / 2]}
    if kind == "cylinder":
        return {"type": "cylinder", "size": [d / 2, max(d, 0.05)]}
    return {"type": "box", "size": [d / 2, max(0.65 * d, 0.03), max(0.8 * d, 0.04)]}


def _round(x: Any, digits: int = 1) -> Any:
    return np.round(np.asarray(x, dtype=float), digits).tolist()


def _transform(template: Any) -> list[float]:
    """The object's unit mesh to the hand's frame [mm], row-major 3x4: rotation times sizes,
    then the position."""
    prim = template.object.primitive
    R = np.asarray(template.params["pose.rotation"].value, dtype=float)
    t = 1000 * np.ravel(template.params["pose.position"].value)
    M = R @ np.diag(1000 * prim.half_extents)
    return [
        *_round(M[0], 3),
        round(t[0], 1),
        *_round(M[1], 3),
        round(t[1], 1),
        *_round(M[2], 3),
        round(t[2], 1),
    ]


def _unit_meshes() -> dict[str, Any]:
    out = {}
    for kind, size in (("sphere", (1.0,)), ("cylinder", (1.0, 1.0)), ("box", (1.0, 1.0, 1.0))):
        verts, faces = _mesh(vmc.grasp.Primitive(kind, size))
        out[kind] = {"vertices": _round(verts.ravel(), 4), "faces": faces.ravel().tolist()}
    return out


def _allocation(template: Any) -> dict[str, Any]:
    """The forces [N] and rests [mm] of the contact springs, and λ [N], for each mass."""
    lam0 = float(np.ravel(template.params["lambda"].value)[0])
    out: dict[str, Any] = {
        "lambda": [],
        "forces": {s: [] for s in template.sites},
        "rests": {s: [] for s in template.sites},
        "errors": [],
    }
    for grams in MASSES:
        lam = lam0 * grams / (1000 * REFERENCE)
        forces = template.forces({"lambda": lam})
        out["lambda"].append(round(lam, 3))
        try:
            rests = template.rests({"lambda": lam})
            out["errors"].append(None)
        except ValueError:
            rests = None
            worst = max(forces, key=forces.get)
            F = float(np.ravel(template.params["contact.max_force"].value)[0])
            out["errors"].append(f"{worst} would press {forces[worst]:.2f} N, F is {F:g} N")
        for site in template.sites:
            out["forces"][site].append(round(forces[site], 3))
            out["rests"][site].append(None if rests is None else round(1000 * rests[site], 2))
    out["rest0"] = {s: round(1000 * r, 2) for s, r in template.rests().items()}
    return out


def _shared(data: dict[str, Any]) -> dict[str, Any]:
    """What every scene of the hand has in common, from one of them."""
    return {
        **{k: data[k] for k in ("radius", "palm", "wrist", "colors")},
        "camera": {k: data["camera"][k] for k in ("front", "side", "up")},
        "digits": [d["name"] for d in data["digits"]],
        "roles": ROLES,
        "color": HAND,
        "palmVF1": _mix(HAND, ROLES["vf1"], 0.4),
        "object": OBJECT,
    }


def build() -> dict[str, Any]:
    """Every number the explorer shows."""
    hand = adapt.hand_map()
    families: dict[str, Any] = {}
    options: dict[str, Any] = {}
    states: dict[str, Any] = {}
    shared: dict[str, Any] = {}
    z = np.linspace(0.0, 1.0, STEPS)
    for name in FAMILIES:
        fam = vmc.grasp.family(name)
        gates: dict[str, list[float]] = {}
        for vf2 in fam.vf2_options:
            key = f"{name}/{'-'.join(vf2)}"
            entry: dict[str, Any] = {"range": {}}
            for kind in OBJECTS:
                held = []
                for size in SIZES:
                    obj = {"primitive": primitive(kind, size), "mass": REFERENCE}
                    try:
                        template = vmc.grasp.compile(name, hand, obj, vf2=list(vf2))
                    except ValueError as error:
                        states[f"{key}/{kind}/{size}"] = {"x": str(error).split(" (see")[0]}
                        continue
                    held.append(size)
                    data = viz.grasp_scene(template).data
                    kind_of = taxonomy.type_of(name, template.vf2, template.object.primitive)
                    states[f"{key}/{kind}/{size}"] = {
                        "d": data["frames"][0]["digits"],
                        "s": data["frames"][0]["springs"],
                        "o": _transform(template),
                        "t": kind_of.number,
                    }
                    if "roles" not in entry:
                        entry.update(
                            roles=[d["role"] for d in data["digits"]],
                            sites=[s["site"] for s in data["springs"]],
                            rings=data["rings"],
                            legend=data["legend"],
                            allocation=_allocation(template),
                        )
                        gates = {
                            g: _round([template.targets(x)[f"gate.{g}"] for x in z], 3)
                            for g in fam.groups
                        }
                    shared = shared or _shared(data)
                entry["range"][kind] = held
            options[key] = entry
        families[name] = {
            "vf2": [list(v) for v in fam.vf2_options],
            "palm": fam.palm,
            "thumb": fam.taxonomy["thumb"],
            "kind": fam.taxonomy["type"],
            "opposition": fam.taxonomy["opposition"],
            "phases": [{"name": p.name, "z": list(p.z)} for p in fam.phases],
            "gates": gates,
            "color": viz.grasp.FAMILY_COLORS[name],
            "camera": [-70.0, 15.0] if fam.palm else [-30.0, 12.0],
        }
    layout = viz.taxonomy_layout()
    names = {n: t.name for n, t in taxonomy.TYPES.items()}
    return {
        "sizes": list(SIZES),
        "masses": list(MASSES),
        "steps": STEPS,
        "objects": list(OBJECTS),
        "families": families,
        "options": options,
        "states": states,
        "hand": shared,
        "meshes": _unit_meshes(),
        "taxonomy": {**layout, "names": names},
        "mu": float(vmc.grasp.MU.value),
        "forceLimit": float(hand.force_limit.value),
    }


# ---------------------------------------------------------------------------------------------
# The taxonomy's board: a template for each grasp type that a family covers
# ---------------------------------------------------------------------------------------------

THREE = ("index", "middle", "ring")
FOUR = (*THREE, "pinky")
EXAMPLES: dict[int, tuple[tuple[str, ...], str, int]] = {
    # type: the fingers of VF2, the object (the explorer's, or a disk facing the palm) and its
    # size [mm]
    1: (FOUR, "cylinder", 60),
    2: (FOUR, "cylinder", 20),
    3: (FOUR, "cylinder", 40),
    10: (FOUR, "disk", 80),
    11: (FOUR, "sphere", 70),
    4: (FOUR, "cylinder", 40),
    5: (FOUR, "cylinder", 20),
    15: (FOUR, "cylinder", 30),
    30: (FOUR, "box", 30),
    17: (("middle", "ring", "pinky"), "cylinder", 30),
    31: (("index",), "cylinder", 50),
    28: (("index", "middle"), "sphere", 70),
    26: (THREE, "sphere", 90),
    18: (FOUR, "box", 100),
    9: (("index",), "box", 10),
    24: (("index",), "sphere", 5),
    33: (("index",), "sphere", 20),
    8: (("index", "middle"), "cylinder", 20),
    14: (("index", "middle"), "sphere", 40),
    7: (THREE, "cylinder", 30),
    27: (THREE, "sphere", 50),
    6: (FOUR, "cylinder", 50),
    12: (FOUR, "disk", 60),
    13: (FOUR, "sphere", 60),
}


DISKS = {10: 30, 12: 20}  # [mm], how thick


def _facing(hand: Any, number: int, diameter: float) -> np.ndarray:
    """The pose (4x4) of a disk that faces the palm, as the taxonomy draws the power disk (10)
    and the precision disk (12). The power disk lies on the palm; the precision disk is where the
    same fingers hold a ball of its diameter, a radius along the line from the thumb to them."""
    normal, along = np.array(hand.palm["normal"]), np.array(hand.palm["axes"][1])
    if number == 10:
        x = along
        center = np.array(hand.palm["origin"]) - 0.01 * along
        center = center + (hand.palm["skin"] + DISKS[10] / 2000) * normal
    else:
        ball = {"primitive": {"type": "sphere", "size": [diameter / 2]}, "mass": REFERENCE}
        held = vmc.grasp.compile("precision_pad", hand, ball, vf2=list(FOUR)).params
        x, center = held["pose.rotation"].value[:, 0], np.ravel(held["pose.position"].value)
    axis = normal - (normal @ x) * x
    axis /= np.linalg.norm(axis)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, np.cross(axis, x), axis])
    pose[:3, 3] = center
    return pose


def board() -> dict[str, Any]:
    """Every number of the taxonomy's board: its layout, and for each type its place in the
    taxonomy and, where a family covers it, a template that stands for it."""
    hand = adapt.hand_map()
    shared: dict[str, Any] = {}
    types: dict[int, Any] = {}
    for number, kind in taxonomy.TYPES.items():
        entry: dict[str, Any] = {
            "name": kind.name,
            "place": [kind.type, kind.opposition, kind.thumb, kind.vf2],
            "share": kind.frequency,
            "family": taxonomy.family_of(number),
        }
        types[number] = entry
        if entry["family"] is None:
            continue
        vf2, shape, size = EXAMPLES[number]
        pose = None
        if shape == "disk":
            prim: dict[str, Any] = {
                "type": "cylinder",
                "size": [size / 2000, DISKS[number] / 2000],
            }
            pose = _facing(hand, number, size / 1000)
        else:
            prim = primitive(shape, size)
        obj = {"primitive": prim, "mass": REFERENCE}
        template = vmc.grasp.compile(entry["family"], hand, obj, vf2=list(vf2), pose=pose)
        data = viz.grasp_scene(template).data
        shared = shared or _shared(data)
        entry.update(
            vf2=list(vf2),
            object=[shape, size, DISKS.get(number)],
            mesh=prim["type"],
            o=_transform(template),
            d=data["frames"][0]["digits"],
            s=data["frames"][0]["springs"],
            roles=[d["role"] for d in data["digits"]],
            sites=[x["site"] for x in data["springs"]],
            rings=data["rings"],
            gates={g: v[0] for g, v in data["gates"].items()},
            legend=data["legend"],
            camera=[data["camera"]["azimuth"], data["camera"]["elevation"]],
            palm=template.family.palm,
            named=taxonomy.type_of(entry["family"], vf2, template.object.primitive).number,
            explorer=shape in OBJECTS and size in SIZES,
        )
    return {
        "types": types,
        "layout": viz.taxonomy_layout(),
        "colors": viz.grasp.FAMILY_COLORS,
        "hand": shared,
        "meshes": _unit_meshes(),
        "mass": round(1000 * REFERENCE),
    }


FILES = {
    "grasp-explorer-data.js": ("GRASP_EXPLORER", build),
    "grasp-taxonomy-data.js": ("GRASP_TAXONOMY", board),
}
"""The files written, the variable each one sets, and what computes it."""


def write(folder: str | Path) -> None:
    """Write the data as scripts that set ``window.GRASP_EXPLORER`` and
    ``window.GRASP_TAXONOMY``."""
    for file, (name, compute) in FILES.items():
        text = json.dumps(compute(), separators=(",", ":"))
        (Path(folder) / file).write_text(f"window.{name} = {text};\n", encoding="utf-8")


if __name__ == "__main__":
    write(sys.argv[1] if len(sys.argv) > 1 else ".")
