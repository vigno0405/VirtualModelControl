"""Every family's template, compiled and at rest, classifies back to itself."""

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol.grasp import taxonomy
from virtualmodelcontrol.models.kinematic import evaluate_frame
from virtualmodelcontrol.robots import adapt

TOUCH = 0.003  # [m] a site this close to the surface touches it
PALM = 0.001  # [m] the palm's skin this close to the object touches it


def thing(kind, size, mass=0.05):
    return {"primitive": {"type": kind, "size": size}, "mass": mass}


CASES = [
    ("precision_pad", thing("sphere", [0.03]), ["index"]),
    ("precision_pad", thing("sphere", [0.02]), ["index", "middle"]),
    ("precision_pad", thing("box", [0.025, 0.04, 0.04]), ["index", "middle", "ring", "pinky"]),
    ("power_pad", thing("sphere", [0.04]), None),
    ("power_pad", thing("sphere", [0.05]), ["index", "middle", "ring", "pinky"]),
    ("power_palm_abducted", thing("cylinder", [0.03, 0.08], 0.1), None),
    ("power_palm_adducted", thing("box", [0.02, 0.06, 0.02], 0.1), None),
    ("power_palm_adducted", thing("cylinder", [0.02, 0.06], 0.1), ["middle", "ring", "pinky"]),
]


@pytest.fixture(scope="module")
def hand():
    return adapt.hand_map()


def touching(template, q):
    """The sites, and whether the palm, touch the object at q."""
    hand, prim = template.hand, template.object.primitive
    R = template.params["pose.rotation"].value
    t = np.ravel(template.params["pose.position"].value)
    sites = []
    for name, spec in hand.sites.items():
        Rs, p = evaluate_frame(hand.robot.model, q, spec.site)
        x = (p + Rs @ np.asarray(spec.offset) - t) @ R
        if prim.gap(x)[0] - spec.skin <= TOUCH:
            sites.append(name)
    normal, origin = np.asarray(hand.palm["normal"]), np.asarray(hand.palm["origin"])
    nearest = np.min((prim.surface(64) @ R.T + t - origin) @ normal)
    return sites, bool(nearest - hand.palm["skin"] <= PALM)


@pytest.mark.parametrize(("name", "obj", "vf2"), CASES)
def test_a_template_at_rest_classifies_back_to_its_family(hand, name, obj, vf2):
    template = vmc.grasp.compile(name, hand, obj, vf2=vf2)
    sites, palm = touching(template, template.grasped())
    assert sorted(sites) == sorted(template.sites)  # the pressing sites touch, no others
    found = taxonomy.classify(sites, palm, template.family.taxonomy["thumb"])
    assert (found.family, list(found.vf2)) == (name, list(template.vf2)), found.reason
