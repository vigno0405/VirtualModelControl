"""Where ``compile`` puts the object in the hand, and what it refuses to place."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from virtualmodelcontrol import grasp
from virtualmodelcontrol.grasp.feasible import TOLERANCE, _home_samples
from virtualmodelcontrol.models import Kinematics
from virtualmodelcontrol.robots import adapt

FOUR = ["index", "middle", "ring", "pinky"]


@pytest.fixture(scope="module")
def hand():
    return adapt.hand_map()


def entry(kind, *size, **more):
    return {"primitive": {"type": kind, "size": size}, "mass": 0.05, **more}


def disk(across, thick):
    return entry("cylinder", across / 2, thick / 2)


def pose_of(template):
    ps = template.params
    return np.asarray(ps["pose.rotation"].value), np.ravel(ps["pose.position"].value)


def palm_depth(template):
    """How deep the palm is in the object, beyond its skin [m]."""
    palm = template.hand.palm
    u, v = (np.linspace(-h, h, 25) for h in palm["half_sizes"])
    across, along = (np.asarray(a) for a in palm["axes"])
    points = u[:, None, None] * across + v[None, :, None] * along + np.asarray(palm["origin"])
    R, t = pose_of(template)
    return palm["skin"] - template.object.primitive.gap((points.reshape(-1, 3) - t) @ R).min()


@pytest.mark.parametrize(
    ("number", "family", "obj"),
    [
        (10, "power_palm_abducted", disk(0.08, 0.03)),
        (30, "power_palm_adducted", disk(0.08, 0.03)),
        (12, "precision_pad", disk(0.06, 0.02)),
    ],
)
def test_a_disk_faces_the_palm_where_the_taxonomy_draws_it_so(hand, number, family, obj):
    template = grasp.compile(family, hand, obj, vf2=FOUR)
    kind = grasp.taxonomy.type_of(family, template.vf2, template.object.primitive)
    assert kind.number == number
    R, t = pose_of(template)
    normal = np.asarray(hand.palm["normal"])
    assert R[:, 2] == pytest.approx(normal, abs=1e-9)
    height = (t - hand.palm["origin"]) @ normal
    if template.family.palm:  # lying on it
        assert height == pytest.approx(0.015 + hand.palm["skin"])
    else:
        assert height > 0.01 + hand.palm["skin"]


def test_fewer_fingers_pinch_a_disk_by_its_faces(hand):
    R, _ = pose_of(grasp.compile("precision_pad", hand, disk(0.06, 0.03), vf2=FOUR[:2]))
    assert abs(R[:, 2] @ hand.palm["normal"]) < 0.6  # more than 50 degrees off the normal


@pytest.mark.parametrize(
    ("family", "vf2", "obj"),
    [
        ("precision_pad", FOUR[:1], entry("box", 0.005, 0.03, 0.04)),
        ("precision_pad", FOUR[:3], entry("cylinder", 0.015, 0.05)),
        ("precision_pad", FOUR, disk(0.06, 0.03)),
        ("precision_pad", FOUR, entry("superquadric", 0.02, 0.03, 0.04, 0.5, 0.5)),
        ("power_pad", FOUR[:2], entry("box", 0.04, 0.052, 0.064)),
        ("power_pad", FOUR, entry("cylinder", 0.05, 0.1)),
        ("power_palm_abducted", FOUR, disk(0.08, 0.03)),
        ("power_palm_adducted", FOUR, entry("box", 0.015, 0.03, 0.04)),
    ],
)
def test_the_fingers_touch_what_they_hold_and_the_palm_stays_out_of_it(hand, family, vf2, obj):
    template = grasp.compile(family, hand, obj, vf2=vf2)
    assert palm_depth(template) <= float(TOLERANCE.value) + 1e-3
    R, t = pose_of(template)
    q, kin = template.grasped(), Kinematics(hand.robot)
    for name in template.sites:
        if template.family.palm and name.endswith(".middle"):
            continue  # on the palm, the check is on the tips
        site = hand.sites[name]
        x = (kin.position(q, site.site, offset=site.offset) - t) @ R
        gap = template.object.primitive.gap(x)[0] - site.skin
        assert abs(gap) < float(TOLERANCE.value) + 1e-3, name


def test_a_can_lies_across_the_palm_in_the_middle_of_where_it_is_held(hand):
    for family in ("power_palm_abducted", "power_palm_adducted"):
        R, t = pose_of(grasp.compile(family, hand, entry("cylinder", 0.02, 0.05), vf2=FOUR))
        across, along = (np.asarray(a) for a in hand.palm["axes"])
        assert R[:, 2] == pytest.approx(across, abs=1e-9)
        offsets = grasp.cylinder_offsets(hand, family, FOUR, 0.04)
        assert (t - hand.palm["origin"]) @ along == pytest.approx(offsets[len(offsets) // 2])


def test_the_thinnest_axis_lies_along_the_push_and_the_longest_near_the_knuckles(hand):
    normal, across = np.asarray(hand.palm["normal"]), np.asarray(hand.palm["axes"][0])
    sides = entry("box", 0.04, 0.015, 0.03)  # thin along y, long along x
    R, _ = pose_of(grasp.compile("power_palm_adducted", hand, sides))
    assert R[:, 1] == pytest.approx(normal) and R[:, 0] == pytest.approx(across)
    assert np.linalg.det(R) == pytest.approx(1.0)
    R, _ = pose_of(grasp.compile("precision_pad", hand, sides, vf2=FOUR[:2]))
    push = R[:, 1]
    near = across - (across @ push) * push
    assert R[:, 0] == pytest.approx(near / np.linalg.norm(near))


@pytest.mark.parametrize("obj", [entry("cylinder", 0.02, 0.05), disk(0.08, 0.03)])
def test_the_approach_pose_is_the_inverse_of_the_objects(hand, obj):
    template = grasp.compile("power_palm_abducted", hand, obj)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = pose_of(template)
    assert np.allclose(template.approach.pose @ T, np.eye(4), atol=1e-12)


@pytest.mark.parametrize(
    ("family", "obj", "words"),
    [
        ("power_palm_abducted", disk(0.08, 0.01), "a disk 80 mm across and 10 mm thick"),
        ("precision_pad", entry("cylinder", 0.15, 0.2), "a cylinder 300 mm across and 400 mm long"),
        ("power_pad", entry("box", 0.1, 0.13, 0.16), "a box of 200 by 260 by 320 mm"),
    ],
)
def test_an_object_that_finds_no_place_is_refused(hand, family, obj, words):
    with pytest.raises(ValueError, match=words):
        grasp.compile(family, hand, obj)
    # told where, compile puts it there
    pose = {"position": [0.0, 0.3, 0.0]}
    _, t = pose_of(grasp.compile(family, hand, obj, pose=pose))
    assert t == pytest.approx([0.0, 0.3, 0.0])


def test_a_pose_must_be_one(hand):
    with pytest.raises(ValueError, match="must be a rotation"):
        grasp.compile("precision_pad", hand, entry("sphere", 0.02), pose=np.diag([1, 1, 2.0, 1]))


def test_vf2_comes_from_the_call_the_object_or_the_family(hand):
    ball = entry("sphere", 0.02, family="precision_pad", vf2=FOUR[:2])
    assert grasp.compile(None, hand, ball).vf2 == tuple(FOUR[:2])
    assert grasp.compile(None, hand, ball).family.name == "precision_pad"
    assert grasp.compile(None, hand, ball, vf2=FOUR[:1]).vf2 == ("index",)
    large = entry("sphere", 0.045, family="precision_pad", vf2=FOUR[:2])
    assert len(grasp.compile("power_pad", hand, large).vf2) == 3  # its vf2 is for its own family
    with pytest.raises(ValueError, match="give a family"):
        grasp.compile(None, hand, entry("sphere", 0.02))
    spec = grasp.family("precision_pad").to_dict()
    spec["vf2"]["default"] = FOUR[:2]
    assert grasp.compile(spec, hand, entry("sphere", 0.02)).vf2 == tuple(FOUR[:2])


def test_a_hand_holds_with_the_digits_and_the_palm_it_has(hand):
    three = copy.copy(hand)
    three.digits = {d: v for d, v in hand.digits.items() if d != "pinky"}
    assert grasp.compile("precision_pad", three, entry("sphere", 0.025)).vf2 == tuple(FOUR[:3])
    with pytest.raises(ValueError, match="has no pinky"):
        grasp.compile("precision_pad", three, entry("sphere", 0.025), vf2=FOUR)
    with pytest.raises(ValueError, match="no palm"):
        grasp.compile("power_palm_adducted", replace(hand, palm={}), entry("sphere", 0.025))
    assert grasp.compile("precision_pad", replace(hand, palm={}), disk(0.06, 0.03)).vf2


def test_the_samples_follow_the_hand_map():
    hand = adapt.hand_map()
    before = _home_samples(hand, ["index"])["index"]
    assert _home_samples(hand, ["index"])["index"] is before
    lo, hi = hand.limits
    hand.limits = (lo, np.minimum(hi, 0.5))
    after = _home_samples(hand, ["index"])["index"]
    assert (after.q @ hand.coupling.T).max() <= 0.5 + 1e-9
    hand.sites["index.tip"] = replace(hand.sites["index.tip"], offset=(-0.01, 0.0, 0.0))
    moved = _home_samples(hand, ["index"])["index"]
    assert not np.allclose(moved.positions["index.tip"], after.positions["index.tip"])


def test_each_site_stands_off_by_its_own_skin():
    hand = adapt.hand_map()
    hand.sites["thumb.tip"] = replace(hand.sites["thumb.tip"], skin=0.002)
    for template in (
        grasp.compile("precision_pad", hand, entry("sphere", 0.02), vf2=FOUR[:2]),
        grasp.compile("power_palm_abducted", hand, entry("cylinder", 0.02, 0.05)),
    ):
        R, t = pose_of(template)
        x = _home_samples(hand, ["thumb"])["thumb"].positions["thumb.tip"]
        gaps = template.object.primitive.gap((x - t) @ R)
        assert np.abs(gaps - 0.002).min() < float(TOLERANCE.value)
