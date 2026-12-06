"""The 3D scene of a grasp template: plain numbers that put each pad on the object."""

import json

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol import viz
from virtualmodelcontrol.robots import adapt


@pytest.fixture(scope="module")
def tripod():
    hand = adapt.hand_map()
    ball = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}
    return vmc.grasp.compile("precision_pad", hand, ball, vf2=["index", "middle"])


def test_the_scene_is_plain_numbers_in_mm(tripod):
    data = viz.grasp_scene(tripod).data
    json.dumps(data)  # nothing but lists, numbers and text
    assert [d["name"] for d in data["digits"]] == list(tripod.hand.digits)
    assert {d["role"] for d in data["digits"]} == {"vf1", "vf2", "idle"}
    assert data["radius"] == pytest.approx(8.0)  # the skin, 8 mm
    assert len(data["object"]["vertices"]) % 3 == 0 and len(data["object"]["faces"]) % 3 == 0
    assert [s["site"] for s in data["springs"]] == list(tripod.sites)
    assert data["gates"]["contact"] == [1.0]  # the hold, z = 1
    assert len(data["frames"]) == 1
    assert [x["label"] for x in data["legend"]] == [
        "VF1",
        "VF2",
        "idle",
        "contact",
        "posture",
        "object",
    ]


def test_each_pad_touches_the_ball_and_its_rest_lies_d_ref_inside(tripod):
    data = viz.grasp_scene(tripod).data
    center = 1000 * np.ravel(tripod.params["pose.position"].value)
    rests = tripod.rests()
    for spring, (pad, rest) in zip(data["springs"], data["frames"][0]["springs"], strict=True):
        assert np.linalg.norm(np.array(pad) - center) == pytest.approx(20.0, abs=2.6)
        depth = 20.0 - np.linalg.norm(np.array(rest) - center)
        assert depth == pytest.approx(-1000 * rests[spring["site"]], abs=0.2)


def test_a_trajectory_gives_one_frame_per_row_and_gates_over_time(tripod):
    q = np.tile(tripod.grasped(), (4, 1))
    scene = viz.grasp_scene(tripod, q, t=[0.0, 0.1, 0.2, 0.3], gates={"contact": [0, 0.5, 1, 1]})
    assert len(scene.data["frames"]) == 4 and scene.data["t"] == [0.0, 0.1, 0.2, 0.3]
    assert scene.data["gates"]["contact"] == [0.0, 0.5, 1.0, 1.0]


def test_the_scene_shows_itself_as_a_viewer(tripod):
    html = viz.grasp_scene(tripod)._repr_html_()
    assert html.count("<script>") == 1 and "VMCScene.mount" in html
    assert "</script>" not in html[html.index("<script>") + 8 : html.rindex("</script>")]
