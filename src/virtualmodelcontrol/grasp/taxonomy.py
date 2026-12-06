"""The GRASP taxonomy of human grasp types (Feix et al., IEEE THMS 46(1):66-77, 2016) as data.

Thirty-three grasp types, arranged in 17 cells by type (power, intermediate, precision),
opposition (palm, pad, side), the position of the thumb (abducted, adducted) and the fingers of
the second virtual finger, VF2 (2 is the index, 3 the middle, 4 the ring, 5 the pinky finger).
Each type keeps its VF2 as in the paper's table of properties (Fig. 5) and its column in the
taxonomy (Fig. 4): the two differ for the extension type (18, VF2 2-5, in the 2-4 column) and
the writing tripod (20, VF2 2, in the side 3 column). Frequency and duration [%] are those of
Table I, from two housekeepers and two machinists at work.

Four families group the cells that one template covers. The side types (16, 20, 21, 23, 25,
29, 32), the parallel extension (22) and the distal type (19) are in no family. ``type_of``
names the type of a template, and ``classify`` the family and VF2 of a grasp from what touches
the object.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.params import Param


@dataclass(frozen=True)
class GraspType:
    """One grasp type: ``number`` and ``name``; ``type`` (power, intermediate, precision);
    ``opposition`` (palm, pad, side); ``thumb`` (abducted, adducted); ``vf2`` and ``vf3`` as in
    Fig. 5; ``column``, its VF2 column in Fig. 4; ``frequency`` and ``duration`` [%], Table I."""

    number: int
    name: str
    type: str
    opposition: str
    thumb: str
    vf2: str
    vf3: str | None
    column: str
    frequency: float
    duration: float

    @property
    def cell(self) -> tuple[str, str, str, str]:
        """The cell of the taxonomy: (type, opposition, thumb, column)."""
        return (self.type, self.opposition, self.thumb, self.column)


_P, _I, _R = "power", "intermediate", "precision"
_AB, _AD = "abducted", "adducted"

# number, name, type, opposition, thumb, VF2, VF3, column (Fig. 4), frequency, duration (Table I)
_TABLE: tuple[tuple[Any, ...], ...] = (
    (1, "Large Diameter", _P, "palm", _AB, "2-5", None, "2-5", 1.7, 1.5),
    (2, "Small Diameter", _P, "palm", _AB, "2-5", None, "2-5", 0.7, 0.3),
    (3, "Medium Wrap", _P, "palm", _AB, "2-5", None, "2-5", 12.7, 23.8),
    (4, "Adducted Thumb", _P, "palm", _AD, "2-5", "1", "2-5", 1.0, 0.9),
    (5, "Light Tool", _P, "palm", _AD, "2-5", "(1)", "2-5", 4.8, 3.6),
    (6, "Prismatic 4 Finger", _R, "pad", _AB, "2-5", None, "2-5", 4.0, 2.0),
    (7, "Prismatic 3 Finger", _R, "pad", _AB, "2-4", None, "2-4", 4.2, 3.5),
    (8, "Prismatic 2 Finger", _R, "pad", _AB, "2-3", None, "2-3", 6.4, 4.3),
    (9, "Palmar Pinch", _R, "pad", _AB, "2", None, "2", 3.9, 2.3),
    (10, "Power Disk", _P, "palm", _AB, "2-5", None, "2-5", 0.2, 0.1),
    (11, "Power Sphere", _P, "palm", _AB, "2-5", None, "2-5", 6.3, 4.8),
    (12, "Precision Disk", _R, "pad", _AB, "2-5", None, "2-5", 7.1, 18.8),
    (13, "Precision Sphere", _R, "pad", _AB, "2-5", None, "2-5", 0.2, 0.2),
    (14, "Tripod", _R, "pad", _AB, "2-3", None, "2-3", 8.4, 6.1),
    (15, "Fixed Hook", _P, "palm", _AD, "2-5", None, "2-5", 0.4, 0.4),
    (16, "Lateral", _I, "side", _AD, "2", None, "2", 8.9, 5.9),
    (17, "Index Finger Extension", _P, "palm", _AD, "3-5", "2", "3-5", 3.4, 5.6),
    (18, "Extension Type", _P, "pad", _AB, "2-5", None, "2-4", 3.6, 1.8),
    (19, "Distal Type", _P, "pad", _AB, "2-5", None, "2-5", 0.0, 0.0),
    (20, "Writing Tripod", _R, "side", _AB, "2", None, "3", 0.7, 1.0),
    (21, "Tripod Variation", _I, "side", _AB, "3-4", None, "3-4", 0.0, 0.0),
    (22, "Parallel Extension", _R, "pad", _AD, "2-5", None, "2-5", 2.0, 2.3),
    (23, "Adduction Grip", _I, "side", _AB, "2", None, "2", 2.2, 0.9),
    (24, "Tip Pinch", _R, "pad", _AB, "2", None, "2", 0.3, 0.1),
    (25, "Lateral Tripod", _I, "side", _AD, "3", None, "3", 10.4, 5.1),
    (26, "Sphere 4 Finger", _P, "pad", _AB, "2-4", None, "2-4", 0.2, 0.2),
    (27, "Quadpod", _R, "pad", _AB, "2-4", None, "2-4", 0.3, 0.2),
    (28, "Sphere 3 Finger", _P, "pad", _AB, "2-3", None, "2-3", 1.5, 0.7),
    (29, "Stick", _I, "side", _AD, "2", None, "2", 1.2, 0.8),
    (30, "Palmar", _P, "palm", _AD, "2-5", None, "2-5", 0.6, 0.2),
    (31, "Ring", _P, "pad", _AB, "2", None, "2", 2.0, 2.0),
    (32, "Ventral", _I, "side", _AD, "2", None, "2", 0.4, 0.2),
    (33, "Inferior Pincer", _R, "pad", _AB, "2", None, "2", 0.6, 0.3),
)

TYPES: dict[int, GraspType] = {row[0]: GraspType(*row) for row in _TABLE}
"""The 33 grasp types, by number."""

COLUMNS: tuple[tuple[str, str, str], ...] = (
    (_P, "palm", "3-5"),
    (_P, "palm", "2-5"),
    (_P, "pad", "2"),
    (_P, "pad", "2-3"),
    (_P, "pad", "2-4"),
    (_P, "pad", "2-5"),
    (_I, "side", "2"),
    (_I, "side", "3"),
    (_I, "side", "3-4"),
    (_R, "pad", "2"),
    (_R, "pad", "2-3"),
    (_R, "pad", "2-4"),
    (_R, "pad", "2-5"),
    (_R, "side", "3"),
)
"""The 14 columns of the taxonomy (Fig. 4), left to right: (type, opposition, VF2)."""

THUMBS: tuple[str, str] = (_AB, _AD)
"""The two rows of the taxonomy, top to bottom."""


@dataclass(frozen=True)
class Cell:
    """A populated cell of the taxonomy: (type, opposition, thumb, column) and its grasp types
    in the order of Fig. 4."""

    type: str
    opposition: str
    thumb: str
    column: str
    types: tuple[int, ...]

    @property
    def key(self) -> tuple[str, str, str, str]:
        """(type, opposition, thumb, column)."""
        return (self.type, self.opposition, self.thumb, self.column)

    @property
    def frequency(self) -> float:
        """The cell's share of the grasps [%] (Table I)."""
        return float(sum(TYPES[n].frequency for n in self.types))

    @property
    def prototype(self) -> int:
        """The most frequent type of the cell, which stands for it when the cells are merged."""
        return max(self.types, key=lambda n: (TYPES[n].frequency, -n))


_ORDER: tuple[int, ...] = (1, 2, 3, 10, 11, 4, 5, 15, 30, 17, 31, 28, 18, 26, 19, 23, 16, 29, 32)
_ORDER += (25, 21)
_ORDER += (9, 24, 33, 8, 14, 7, 27, 6, 12, 13, 22, 20)


def _cells() -> tuple[Cell, ...]:
    members: dict[tuple[str, str, str, str], list[int]] = {}
    for number in _ORDER:
        members.setdefault(TYPES[number].cell, []).append(number)
    cells = []
    for kind, opposition, column in COLUMNS:
        for thumb in THUMBS:
            types = members.get((kind, opposition, thumb, column))
            if types:
                cells.append(Cell(kind, opposition, thumb, column, tuple(types)))
    return tuple(cells)


CELLS: tuple[Cell, ...] = _cells()
"""The 17 populated cells, column by column (abducted row first)."""

FAMILIES: dict[str, tuple[int, ...]] = {
    "power_palm_abducted": (1, 2, 3, 10, 11),
    "power_palm_adducted": (4, 5, 15, 30, 17),
    "power_pad": (31, 28, 26, 18),
    "precision_pad": (9, 24, 33, 8, 14, 7, 27, 6, 12, 13),
}
"""The grasp types each template family covers: opposition x thumb x power or precision."""

DIGIT_NUMBERS = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5}
"""The taxonomy's numbers of the digits."""


def family_of(number: int) -> str | None:
    """The family that covers grasp type ``number``, or None."""
    return next((name for name, types in FAMILIES.items() if number in types), None)


def column_of(fingers: Sequence[str] | str) -> str:
    """The VF2 column of a list of fingers: ``["index", "middle"]`` is ``"2-3"``; a column
    string is returned as it is."""
    if isinstance(fingers, str):
        return fingers
    numbers = sorted(DIGIT_NUMBERS[f] for f in fingers)
    if not numbers or numbers != list(range(numbers[0], numbers[-1] + 1)):
        raise ValueError(f"VF2 must be adjacent fingers, got {list(fingers)}")
    return str(numbers[0]) if len(numbers) == 1 else f"{numbers[0]}-{numbers[-1]}"


# Thresholds that split the types of a cell by the object, between the medians of the object
# sizes in Fig. 5 (small diameter about 1 cm, medium wrap 4 cm, large diameter 6.5 cm; tip pinch
# 0.5 cm, palmar pinch 1 cm).
SMALL_DIAMETER = Param("small_diameter", 0.025, unit="m", bounds=(0.0, np.inf))
"""Below this, a prism in a power palm grasp is a small diameter (2) or a light tool (5)."""
LARGE_DIAMETER = Param("large_diameter", 0.05, unit="m", bounds=(0.0, np.inf))
"""Above this, a prism in a power palm abducted grasp is a large diameter (1)."""
TIP_PINCH = Param("tip_pinch", 0.008, unit="m", bounds=(0.0, np.inf))
"""Below this, a one-finger precision pad grasp is a tip pinch (24)."""
ROUND = Param("round", 1.25, unit="", bounds=(1.0, np.inf))
"""A superquadric whose largest size is at most this many times its smallest is round."""
FLAT = Param("flat", 0.5, unit="", bounds=(0.0, 1.0))
"""A box whose smallest side is at most this fraction of the middle one is flat."""

SHAPES = ("round", "disk", "flat", "prism")


def shape_of(primitive: Any) -> tuple[str, float | None]:
    """The class of a primitive, one of ``SHAPES``, and the size that sets the hand's opening
    [m] (None for a name alone).

    ``primitive`` is a name (``"sphere"``, ``"cylinder"``, ``"box"``, ``"superquadric"``) or a
    primitive with sizes (``vmc.grasp.Primitive``). A sphere is round; a cylinder no longer than
    its diameter is a disk, a longer one a prism; a box whose smallest side is at most ``FLAT``
    times the middle one is flat, else a prism; a superquadric is round when its sizes are within
    ``ROUND`` of each other and both exponents at least 0.5, else a box of its sizes. The size is
    the sphere's or the cylinder's diameter, or the box's smallest side.
    """
    kind = primitive if isinstance(primitive, str) else primitive.type
    if isinstance(primitive, str):
        return {"sphere": "round", "cylinder": "prism"}.get(kind, "prism"), None
    s = np.asarray(primitive.size, dtype=float)
    if kind == "sphere":
        return "round", float(2 * s[0])
    if kind == "cylinder":  # size: radius, half height
        return ("disk" if s[1] <= s[0] else "prism"), float(2 * s[0])
    if kind == "superquadric":  # size: half sizes a, b, c, then exponents e1, e2
        half, exps = s[:3], s[3:5]
        if half.max() <= float(ROUND.value) * half.min() and exps.min() >= 0.5:
            return "round", float(2 * half.min())
        s = half
    sides = np.sort(2 * s[:3])
    return ("flat" if sides[0] <= float(FLAT.value) * sides[1] else "prism"), float(sides[0])


def type_of(
    family: Any, vf2: Sequence[str] | str, primitive: Any, size: float | None = None
) -> GraspType:
    """The grasp type of the taxonomy that a template of ``family`` with fingers ``vf2`` on
    ``primitive`` corresponds to.

    The family and VF2 give the cell; within a cell, where the types differ only by the object,
    the primitive's shape (``shape_of``) and its ``size`` [m] (the opening of the hand; read from
    the primitive when it has sizes) decide. A cell whose types the object does not tell apart
    gives its most frequent type: the fixed hook (15), told by the task rather than the object,
    is never chosen. Precision pad, two fingers (index and middle), on a sphere: the tripod (14).
    """
    name = family if isinstance(family, str) else family.name
    if name not in FAMILIES:
        raise KeyError(f"no family named {name!r}; known: {sorted(FAMILIES)}")
    column = column_of(vf2)
    shape, measured = shape_of(primitive)
    size = measured if size is None else float(size)
    small, large = float(SMALL_DIAMETER.value), float(LARGE_DIAMETER.value)
    pick: int | None = None
    round_ = shape == "round"
    if name == "precision_pad":
        tiny = size is not None and size < float(TIP_PINCH.value)
        pick = {
            "2": 24 if tiny else 33 if round_ else 9,
            "2-3": 14 if round_ else 8,
            "2-4": 27 if round_ else 7,
            "2-5": 13 if round_ else 12 if shape == "disk" else 6,
        }.get(column)
    elif name == "power_pad":
        pick = {"2": 31, "2-3": 28, "2-4": 26 if shape == "round" else 18, "2-5": 18}.get(column)
    elif name == "power_palm_abducted" and column == "2-5":
        if shape == "round":
            pick = 11
        elif shape == "disk":
            pick = 10
        elif size is None:
            pick = 3
        else:
            pick = 2 if size < small else 1 if size > large else 3
    elif name == "power_palm_adducted":
        if column == "3-5":
            pick = 17
        elif column == "2-5":
            if shape in ("flat", "disk"):
                pick = 30
            else:
                pick = 5 if size is None or size < small else 4
    if pick is None:
        raise ValueError(f"the family {name!r} has no grasp type with VF2 {column}")
    return TYPES[pick]


@dataclass(frozen=True)
class Classification:
    """What ``classify`` found: the ``family`` (None when the contacts match none), the fingers
    of ``vf2`` (empty then) and the ``reason``, the criteria that decided."""

    family: str | None
    vf2: tuple[str, ...]
    reason: str


def classify(contacts: Iterable[str], palm: bool = False, thumb: str = _AB) -> Classification:
    """The family and VF2 of a grasp from what touches the object, by the taxonomy's criteria.

    ``contacts`` are the abstract sites that touch it: a digit and a part, such as
    ``"thumb.tip"``, ``"index.tip"`` or ``"index.middle"`` (``tip`` is the distal pad, any other
    part a phalanx); ``palm`` tells whether the palm touches it, ``thumb`` whether the thumb is
    ``"abducted"`` or ``"adducted"``.

    The criteria, in order. VF2 is the fingers that touch; with none, nothing opposes. When the
    palm touches, the grasp is palm opposition, a power grasp. Otherwise the thumb must touch,
    and with the thumb abducted its pad opposes the fingers': pad opposition, a precision grasp
    when only the tips touch and a power grasp when the phalanges touch too. With the thumb
    adducted and the palm free, the thumb presses the side of the index (side opposition, as in
    the lateral grasp, 16) or the pads of extended fingers (the parallel extension, 22), which
    no family covers. Last, the taxonomy must have a type of that kind with this VF2.

    Site names cannot tell a pad from the side of a finger: the side grasps with the thumb
    abducted (20, 21, 23) classify as pad opposition.
    """
    if thumb not in THUMBS:
        raise ValueError(f"thumb is 'abducted' or 'adducted', got {thumb!r}")
    parts: dict[str, set[str]] = {}
    for site in contacts:
        digit, dot, part = str(site).partition(".")
        if digit not in DIGIT_NUMBERS or not dot or not part:
            raise ValueError(f"a contact is a digit and a part, such as 'index.tip', got {site!r}")
        parts.setdefault(digit, set()).add(part)
    fingers = tuple(d for d in DIGIT_NUMBERS if d != "thumb" and d in parts)

    def none(reason: str) -> Classification:
        return Classification(None, (), reason)

    if not fingers:
        return none("no finger touches the object, so nothing opposes the palm or the thumb")
    if palm:
        kind, opposition = _P, "palm"
        why = "palm opposition (the palm touches the object), a power grasp"
    elif "thumb" not in parts:
        return none(
            "neither the palm nor the thumb touches the object, so nothing opposes the fingers"
        )
    elif thumb == _AD:
        return none(
            "the thumb is adducted and the palm does not touch: the thumb presses the side of the "
            "index (side opposition: lateral 16, lateral tripod 25, stick 29, ventral 32) or the "
            "pads of extended fingers (parallel extension 22), which no family covers"
        )
    elif any(part != "tip" for found in parts.values() for part in found):
        kind, opposition = _P, "pad"
        why = "pad opposition (the thumb's pad against the fingers'), phalanges too: a power grasp"
    else:
        kind, opposition = _R, "pad"
        why = "pad opposition (the thumb's pad against the fingers'), tips only: a precision grasp"
    try:
        column = column_of(fingers)
    except ValueError:
        return none(f"VF2 must be adjacent fingers, and {', '.join(fingers)} are not")
    for name, numbers in FAMILIES.items():
        for n in numbers:
            t = TYPES[n]
            if (t.type, t.opposition, t.thumb) == (kind, opposition, thumb) and column in (
                t.vf2,
                t.column,
            ):
                return Classification(name, fingers, f"{why}, the thumb {thumb}, VF2 {column}")
    return none(f"{why}, the thumb {thumb}, but the taxonomy has no such grasp with VF2 {column}")
