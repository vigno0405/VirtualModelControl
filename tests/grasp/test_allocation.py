"""The squeeze from an object's weight, its split among the digits, and the springs' rests."""

import numpy as np
import pytest

from virtualmodelcontrol import grasp


def test_lambda_is_margin_times_weight_over_mu():
    a = grasp.allocate("precision_pad", 0.05, mu=0.5, g=9.81, margin=1.0, vf2=["index"])
    assert a.lam == pytest.approx(0.05 * 9.81 / 0.5)
    assert a.forces == pytest.approx({"thumb.tip": a.lam, "index.tip": a.lam})
    b = grasp.allocate("precision_pad", 0.05, mu=0.25, margin=2.0, vf2=["index"])
    assert b.lam == pytest.approx(4 * a.lam)


def test_vf2_shares_lambda_equally_or_by_split():
    four = ["index", "middle", "ring", "pinky"]
    a = grasp.allocate("precision_pad", 0.1, vf2=four)
    assert sum(a.forces[f"{d}.tip"] for d in four) == pytest.approx(a.lam)
    assert a.digit("thumb") == pytest.approx(a.lam)
    b = grasp.allocate("precision_pad", 0.1, vf2=four, split=[2, 1, 1, 0])
    assert b.digit("index") == pytest.approx(a.lam / 2)
    assert b.digit("pinky") == 0.0
    with pytest.raises(ValueError, match="split needs 4 weights"):
        grasp.allocate("precision_pad", 0.1, vf2=four, split=[1, 1])


def test_the_abducted_palm_family_counts_the_thumb_in_vf2():
    a = grasp.allocate("power_palm_abducted", 0.2)
    assert a.vf1 == ()
    assert a.split.size == 5
    assert a.digit("thumb") == pytest.approx(a.lam / 5)
    assert a.forces["index.middle"] == pytest.approx(a.lam / 10)  # tip and middle share


@pytest.mark.parametrize("vf2", ["index", [], ["indx"], ["index", "index"], ["index", "thumb"]])
def test_a_wrong_vf2_is_refused(vf2):
    with pytest.raises(ValueError, match="VF2 lists digits among"):
        grasp.allocate("precision_pad", 0.1, vf2=vf2)


def test_contact_force_of_a_penetration():
    k, F = 60.0, 8.0
    assert grasp.contact_force(0.01, k, F) == pytest.approx(F * np.tanh(k * 0.01 / F))
    assert grasp.contact_force(0.05, k, F) == pytest.approx(2.87, abs=0.01)  # 3 N asked, 4.5 % low
