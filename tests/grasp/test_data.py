"""Families, hand maps, objects and environments, from files and mappings."""

from importlib import resources

import numpy as np
import pytest
import yaml

from virtualmodelcontrol import grasp
from virtualmodelcontrol.robots import adapt

TIPS = {"on": ["vf1", "vf2"], "coordinate": "surface_distance"}
PHASES = [{"name": "hold", "z": [0, 1]}]


@pytest.mark.parametrize("name", grasp.data.FAMILY_NAMES)
def test_the_shipped_families_load_and_round_trip(name):
    fam = grasp.family(name)
    assert fam.name == name
    assert fam.phases[0].z[0] == 0.0 and fam.phases[-1].z[1] == 1.0
    again = grasp.family(fam.to_dict())
    assert again.to_dict() == fam.to_dict()


def test_a_family_file_is_checked():
    spec = grasp.family("precision_pad").to_dict()
    with pytest.raises(ValueError, match="unknown keys"):
        grasp.family({**spec, "colour": "red"})
    bad = {**spec, "phases": [{"name": "all", "z": [0.0, 0.5]}]}
    with pytest.raises(ValueError, match="cover z from 0 to 1"):
        grasp.family(bad)
    elements = {**spec["elements"], "extra": {"on": "vf2", "spring": "tanh", "damper": "linear"}}
    with pytest.raises(ValueError, match="one of spring, damper or source"):
        grasp.family({**spec, "elements": elements})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"vf1": "thumb"}, r"vf1: \[thumb\] or \[palm\]"),
        ({"vf2": {"options": ["index"]}}, r"vf2.options\[0\]: VF2 lists digits among"),
        ({"vf2": {"options": [["index", "index"]]}}, "each once"),
        ({"vf2": {"options": [["index", "thumb"]]}}, "VF2 lists digits among"),  # it is VF1
        ({"elements": {"contact": {**TIPS, "spring": "tanh", "stiffness": 60, "F": 2}}}, "unknown"),
        ({"elements": {"contact": {**TIPS, "spring": "tanh", "k": 60}}}, "elements.contact: miss"),
        ({"elements": {"contact": {**TIPS, "damper": "linear", "c": -2}}}, "contact.c: must be"),
        ({"elements": {"shape": {"damper": "linear", "c": 2}}}, "no linear damper on joints"),
        ({"phases": []}, "cover z from 0 to 1"),
        ({"phases": [{"name": "a", "z": [0, 2]}, {"name": "b", "z": [2, 1]}]}, "cover z from 0"),
        ({"allocation": {"friction": 0.5}}, "allocation: unknown keys"),
        ({"allocation": {"split": "by_length"}}, "allocation.split: unknown 'by_length'"),
        ({"schedules": [{"name": "squeeze", "points": [[0, 1]]}]}, "schedules.0: unknown keys"),
    ],
)
def test_a_wrong_entry_of_a_family_is_refused_by_its_path(change, message):
    with pytest.raises(ValueError, match=message):
        grasp.family({**grasp.family("precision_pad").to_dict(), "phases": PHASES, **change})


def test_a_bare_on_key_in_yaml_reads_as_on(tmp_path):
    text = resources.files("virtualmodelcontrol.grasp") / "families/power_pad.yaml"
    path = tmp_path / "family.yaml"
    path.write_text(text.read_text("utf-8").replace("on: [vf1, vf2]", "on: vf2"))
    fam = grasp.family(path)
    assert fam.elements["contact"]["on"] == "vf2"


def test_the_adapt_hand_map():
    hand = adapt.hand_map()
    assert (hand.n_joints, hand.n_q) == (20, 13)
    assert hand.actuation == "full"
    assert hand.shared == (4,)  # the spread motor moves four fingers
    assert np.allclose(hand.breakaway.value, 0.045) and hand.breakaway.value.size == 13
    assert float(hand.force_limit.value) == 3.0
    lo, hi = hand.limits
    for posture in hand.postures:
        for digit, angles in hand.postures[posture].items():
            rows = hand.digits[digit]["joints"]
            assert np.all(angles >= lo[rows] - 1e-9) and np.all(angles <= hi[rows] + 1e-9)
    joints = hand.joints_of("pregrasp")
    assert np.allclose(hand.coupling @ hand.q_of(joints), joints, atol=1e-9)


def test_the_adapt_hand_maps_tips_are_the_robots():
    longer = adapt.hand(tip_offsets={"thumb": (-0.030, 0.0, 0.0)})
    for robot in (adapt.hand(), longer):
        hand = adapt.hand_map(robot)
        for digit in adapt.HAND_DIGITS:
            site = hand.sites[f"{digit}.tip"]
            assert (site.site, site.offset) == (f"{digit}/tip", (0.0, 0.0, 0.0))


def test_a_site_says_where_its_pad_faces():
    text = resources.files("virtualmodelcontrol.robots") / "adapt_hand.yaml"
    spec, robot = yaml.safe_load(text.read_text("utf-8")), adapt.hand()

    def site(**entry):
        sites = {**spec["sites"], "index.tip": {"site": "index/tip", **entry}}
        return grasp.hand_map({**spec, "sites": sites}, robot).sites["index.tip"]

    assert site().normal == (0.0, 1.0, 0.0)
    assert site(normal=[0, 3, 4]).normal == pytest.approx((0.0, 0.6, 0.8))
    for wrong in ([0, 0, 0], [1, 0]):
        with pytest.raises(ValueError, match=r"index\.tip\.normal: three numbers"):
            site(normal=wrong)


def test_the_palm_of_a_hand_map_is_orthonormal():
    text = resources.files("virtualmodelcontrol.robots") / "adapt_hand.yaml"
    spec, robot = yaml.safe_load(text.read_text("utf-8")), adapt.hand()

    def palm(**change):
        return grasp.hand_map({**spec, "palm": {**spec["palm"], **change}}, robot).palm

    found = palm(normal=[0.0, 3.0, 0.003])  # any length, and rounded to 3 decimals
    frame = np.array([found["normal"], *found["axes"]])
    assert np.allclose(frame @ frame.T, np.eye(3), atol=1e-14)
    assert np.allclose(frame, [[0, 1, 0], *spec["palm"]["axes"]], atol=2e-3)
    for normal in ([0.2, 1.0, 0.0], [0.0, 0.0, 0.0]):
        with pytest.raises(ValueError, match="at right angles, and none zero"):
            palm(normal=normal)
    with pytest.raises(ValueError, match="palm: unknown keys"):
        palm(offset=[0, 0, 0])
    spec.pop("palm")
    assert not grasp.hand_map(spec, robot).palm


def test_a_pose_holds_a_rotation():
    pose = grasp.data._pose
    a, b = 0.3, -1.1
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    turn = turn @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.round(turn, 3), (0.1, 0.2, 0.3)
    found = pose(T)  # rounded, as in a file: cleaned
    assert np.allclose(found[:3, :3].T @ found[:3, :3], np.eye(3), atol=1e-14)
    assert np.allclose(found[:3, :3], turn, atol=1e-3)
    assert np.array_equal(found[:, 3], (0.1, 0.2, 0.3, 1.0))
    assert np.array_equal(pose({"rotation": T[:3, :3], "position": T[:3, 3]}), found)
    assert np.array_equal(pose({"position": T[:3, 3]})[:3, :3], np.eye(3))
    for wrong in (T[:3], T[:3, 3], np.eye(3), np.diag([1, 1, 1, 2])):
        with pytest.raises(ValueError, match="a pose is a 4x4 transform"):
            pose(wrong)
    for wrong in (1.1 * turn, turn @ np.diag([1, 1, -1]), turn + 0.02):
        with pytest.raises(ValueError, match="must be a rotation"):
            pose({"rotation": wrong})


def test_the_gap_of_points_to_each_primitive():
    far = [0.04, 0.06, 0.0]
    assert grasp.Primitive("sphere", (0.02,)).gap([[0, 0, 0.05], [0, 0, 0]]) == pytest.approx(
        [0.03, -0.02]
    )
    cylinder = grasp.Primitive("cylinder", (0.02, 0.05))
    points = [[0.03, 0, 0], [0, 0, 0.06], [0, 0.05, 0.09], [0.015, 0, 0]]
    assert cylinder.gap(points) == pytest.approx([0.01, 0.01, 0.05, -0.005], abs=1e-8)
    box = grasp.Primitive("box", (0.01, 0.02, 0.03))
    assert box.gap([far, [0, 0, 0]]) == pytest.approx([0.05, -0.01], abs=1e-8)
    ball = grasp.Primitive("superquadric", (0.02, 0.02, 0.02, 1.0, 1.0))
    assert ball.gap(far) == pytest.approx([np.hypot(0.04, 0.06) - 0.02])


def test_objects_and_environments():
    obj = grasp.object_entry(
        {"primitive": {"type": "box", "size": [0.01, 0.02, 0.03]}, "mass": 0.1, "marker": 3}
    )
    assert obj.primitive.opening == pytest.approx(0.02)
    assert grasp.object_entry(obj.to_dict()).to_dict() == obj.to_dict()
    for size in ((0.01,), (0.01, 0.0), (0.01, -0.02), (0.01, np.nan)):
        with pytest.raises(ValueError, match="the size"):
            grasp.Primitive("cylinder", size)
    with pytest.raises(ValueError, match="VF2 lists digits"):
        grasp.object_entry({**obj.to_dict(), "vf2": "index"})
    env = grasp.environment({"planes": {"table": {"normal": [0, 0, 1], "origin": [0, 0, -0.05]}}})
    assert env.planes["table"].k == 300.0
    with pytest.raises(ValueError, match=r"planes\.table: the normal must not be zero"):
        grasp.environment({"planes": {"table": {"normal": [0, 0, 0]}}})
