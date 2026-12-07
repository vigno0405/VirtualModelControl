"""What the ADAPT hand can grasp, against a grid check of the hand: within a step, or explained
in docs/examples/grasp-families.md."""

import numpy as np
import pytest

from virtualmodelcontrol import grasp
from virtualmodelcontrol.grasp import feasible as feas
from virtualmodelcontrol.robots import adapt


@pytest.fixture(scope="module")
def hand():
    return adapt.hand_map()


@pytest.fixture(scope="module")
def samples(hand):
    return feas._home_samples(hand, list(hand.digits))


def test_samples_stay_within_the_joint_ranges(hand, samples):
    lo, hi = hand.limits
    for digit, s in samples.items():
        rows = hand.digits[digit]["joints"]
        joints = s.q @ hand.coupling[rows].T
        assert np.all(joints >= lo[rows] - 1e-9) and np.all(joints <= hi[rows] + 1e-9)
        assert np.all(s.q[:, list(hand.shared)] == 0.0)  # the spread at HOME


def test_the_thumb_reaches_every_fingertip(hand):
    grid = {"index": 0.8e-3, "middle": 2.0e-3, "ring": 0.8e-3, "pinky": 5.1e-3}  # [m]
    now = {"index": 0.5e-3, "middle": 0.5e-3, "ring": 0.5e-3, "pinky": 10.5e-3}  # [m]
    up = dict.fromkeys(adapt.FINGERS, (0.0, 0.0, 0.0175))  # [m] the grid check's fingertips
    for the_hand, gaps in ((adapt.hand_map(tip_offsets=up), grid), (hand, now)):
        samples = feas._home_samples(the_hand, list(the_hand.digits))
        for finger, gap in gaps.items():
            closest = feas._closest(
                the_hand, "thumb.tip", f"{finger}.tip", samples["thumb"], samples[finger]
            )
            assert closest <= gap + 1e-4  # refined below the grid's own closest pair


@pytest.mark.parametrize(
    ("vf2", "inside", "outside"),
    [(["index"], 0.05, None), (["index", "middle", "ring", "pinky"], 0.08, 0.03)],
)
def test_pad_spheres(hand, vf2, inside, outside):
    assert len(grasp.sphere_centers(hand, "precision_pad", vf2, inside).centers)
    if outside is not None:
        assert not len(grasp.sphere_centers(hand, "precision_pad", vf2, outside).centers)


def test_a_feasible_sphere_is_clear_of_the_palm_and_opposed(hand):
    check = grasp.sphere_centers(hand, "precision_pad", ["index", "middle"], 0.06)
    assert np.all(check.angles <= np.arctan(0.5))
    assert np.allclose(np.linalg.norm(check.axes, axis=1), 1.0)
    palm = hand.palm
    w = (check.centers - palm["origin"]) @ np.asarray(palm["normal"])
    assert np.all(w > 0.03 + palm["skin"] - 1e-9)


def test_palm_cylinders(hand):
    four = ["index", "middle", "ring", "pinky"]
    for D in (0.02, 0.06, 0.11):
        assert len(grasp.cylinder_offsets(hand, "power_palm_adducted", four, D)), D
    assert not len(grasp.cylinder_offsets(hand, "power_palm_adducted", four, 0.13))
    assert len(grasp.cylinder_offsets(hand, "power_palm_abducted", four, 0.10))
    assert not len(grasp.cylinder_offsets(hand, "power_palm_abducted", four, 0.11))
