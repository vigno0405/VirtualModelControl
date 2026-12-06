"""Families, hand maps, objects and environments, from files and mappings."""

import numpy as np
import pytest

from virtualmodelcontrol import grasp
from virtualmodelcontrol.robots import adapt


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


def test_a_bare_on_key_in_yaml_reads_as_on(tmp_path):
    text = grasp.data.resources.files("virtualmodelcontrol.grasp") / "families/power_pad.yaml"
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


def test_objects_and_environments():
    obj = grasp.object_entry(
        {"primitive": {"type": "box", "size": [0.01, 0.02, 0.03]}, "mass": 0.1, "marker": 3}
    )
    assert obj.primitive.opening == pytest.approx(0.02)
    assert grasp.object_entry(obj.to_dict()).to_dict() == obj.to_dict()
    with pytest.raises(ValueError, match="the size"):
        grasp.Primitive("cylinder", (0.01,))
    env = grasp.environment({"planes": {"table": {"normal": [0, 0, 1], "origin": [0, 0, -0.05]}}})
    assert env.planes["table"].k == 300.0
