"""The GRASP taxonomy as data: Table I, the cells, the families and type_of."""

import pytest

from virtualmodelcontrol.grasp import Primitive, taxonomy


def test_thirty_three_types_and_seventeen_cells():
    assert sorted(taxonomy.TYPES) == list(range(1, 34))
    assert len(taxonomy.CELLS) == 17
    in_cells = sorted(n for cell in taxonomy.CELLS for n in cell.types)
    assert in_cells == list(range(1, 34))


def test_table_one_sums_to_a_hundred_percent():
    frequency = sum(t.frequency for t in taxonomy.TYPES.values())
    duration = sum(t.duration for t in taxonomy.TYPES.values())
    assert frequency == pytest.approx(100.0, abs=0.5)
    assert duration == pytest.approx(100.0, abs=0.5)


def test_the_four_families_cover_three_quarters_of_the_grasps():
    share = {
        name: sum(taxonomy.TYPES[n].frequency for n in types)
        for name, types in taxonomy.FAMILIES.items()
    }
    assert sum(share.values()) == pytest.approx(74.5, abs=0.05)
    assert taxonomy.family_of(14) == "precision_pad"
    assert taxonomy.family_of(20) is None  # the writing tripod is a side type


def test_column_of_names_the_fingers_of_vf2():
    assert taxonomy.column_of(["index"]) == "2"
    assert taxonomy.column_of(["index", "middle"]) == "2-3"
    assert taxonomy.column_of(["middle", "ring", "pinky"]) == "3-5"


def test_type_of_tells_the_types_of_a_cell_apart_by_the_object():
    sphere = Primitive("sphere", (0.02,))
    two = ["index", "middle"]
    assert taxonomy.type_of("precision_pad", two, "sphere").name == "Tripod"
    assert taxonomy.type_of("precision_pad", two, sphere).number == 14
    assert taxonomy.type_of("precision_pad", ["index"], sphere).number == 33
    tiny = Primitive("box", (0.002, 0.01, 0.01))
    assert taxonomy.type_of("precision_pad", ["index"], tiny).number == 24
    four = ["index", "middle", "ring", "pinky"]
    thin = Primitive("cylinder", (0.01, 0.1))
    thick = Primitive("cylinder", (0.04, 0.1))
    assert taxonomy.type_of("power_palm_abducted", four, thin).number == 2
    assert taxonomy.type_of("power_palm_abducted", four, thick).number == 1
    with pytest.raises(ValueError, match="no grasp type"):
        taxonomy.type_of("power_palm_abducted", ["index"], sphere)


@pytest.mark.parametrize(
    ("contacts", "palm", "thumb", "family", "vf2"),
    [
        (
            ["thumb.tip", "index.tip", "middle.tip"],
            False,
            "abducted",
            "precision_pad",
            ("index", "middle"),
        ),
        (
            ["thumb.tip", "index.tip", "index.middle", "middle.tip", "ring.middle"],
            False,
            "abducted",
            "power_pad",
            ("index", "middle", "ring"),
        ),
        (
            ["index.tip", "index.middle", "middle.tip", "ring.tip", "pinky.tip", "thumb.tip"],
            True,
            "abducted",
            "power_palm_abducted",
            ("index", "middle", "ring", "pinky"),
        ),
        (
            ["middle.tip", "ring.middle", "pinky.tip"],
            True,
            "adducted",
            "power_palm_adducted",
            ("middle", "ring", "pinky"),
        ),
    ],
)
def test_classify_names_the_family_and_vf2(contacts, palm, thumb, family, vf2):
    found = taxonomy.classify(contacts, palm, thumb)
    assert (found.family, found.vf2) == (family, vf2)
    assert thumb in found.reason


@pytest.mark.parametrize(
    ("contacts", "palm", "thumb", "words"),
    [
        (["thumb.tip", "index.middle"], False, "adducted", "side opposition"),
        (["index.tip", "middle.tip"], False, "abducted", "nothing opposes the fingers"),
        (["thumb.tip", "thumb.middle"], False, "abducted", "no finger"),
        (["thumb.tip", "index.tip", "ring.tip"], False, "abducted", "adjacent"),
        (["index.tip", "middle.tip", "ring.tip"], True, "abducted", "no such grasp with VF2 2-4"),
    ],
)
def test_classify_says_why_contacts_match_no_family(contacts, palm, thumb, words):
    found = taxonomy.classify(contacts, palm, thumb)
    assert found.family is None and found.vf2 == ()
    assert words in found.reason


def test_classify_refuses_unknown_sites_and_thumbs():
    with pytest.raises(ValueError, match="a digit and a part"):
        taxonomy.classify(["wrist.tip"])
    with pytest.raises(ValueError, match="a digit and a part"):
        taxonomy.classify(["index"])
    with pytest.raises(ValueError, match="abducted"):
        taxonomy.classify(["thumb.tip", "index.tip"], thumb="open")
