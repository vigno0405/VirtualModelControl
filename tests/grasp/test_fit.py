"""The inverse fit of a template to a recording, and primitives fitted to surface points."""

import numpy as np
import pytest

from virtualmodelcontrol import grasp
from virtualmodelcontrol.models import Kinematics
from virtualmodelcontrol.robots import adapt

BALL = {"primitive": {"type": "sphere", "size": [0.02]}, "mass": 0.05}


@pytest.fixture(scope="module")
def recording():
    """A tripod holding the ball, and the torques its contact springs apply at contact."""
    hand = adapt.hand_map()
    template = grasp.compile("precision_pad", hand, BALL, vf2=["index", "middle"])
    q = template.grasped()
    center = template.params["pose.position"].value
    kin = Kinematics(hand.robot)
    normals, torque = {}, np.zeros(hand.n_q)
    for name, force in template.forces().items():
        site = hand.sites[name]
        offset = site.offset if any(site.offset) else None
        p = kin.position(q, site.site, offset=offset)
        normals[name] = (p - center) / np.linalg.norm(p - center)
        torque -= kin.jacobian(q, site.site, offset=offset).T @ normals[name] * force
    return hand, template, q, torque, normals


def test_the_fit_recovers_the_forces_without_friction(recording):
    hand, template, q, torque, normals = recording
    hand.breakaway.value = np.full(13, 1e-6)
    try:
        result = grasp.fit(hand, q, torque, list(template.sites), normals)
    finally:
        hand.breakaway.value = np.full(13, 0.045)
    for site, force in template.forces().items():
        assert result.forces[site] == pytest.approx(force, rel=1e-3)
    angles = hand.coupling @ q
    for digit, target in result.targets.items():  # no posture correction needed
        assert target == pytest.approx(angles[hand.digits[digit]["joints"]], abs=1e-6)
    assert result.family["vf2"]["default"] == ["index", "middle"]
    assert result.family["allocation"]["split"] == pytest.approx([0.4905, 0.4905], rel=1e-3)
    assert result.table["lambda"] == pytest.approx(template.allocation.lam, rel=1e-3)
    again = grasp.family(result.family)  # the family file loads
    assert again.name == "precision_pad_fitted"


def test_noise_within_the_band_keeps_the_contact_set(recording):
    hand, template, q, torque, normals = recording
    rng = np.random.default_rng(0)
    noisy = torque + rng.uniform(-0.03, 0.03, torque.shape)  # within F_b = 0.045 N·m
    result = grasp.fit(hand, q, noisy, {s: True for s in template.sites}, normals)
    assert set(result.forces) == set(template.sites)
    assert all(f >= 0.01 - 1e-9 for f in result.forces.values())
    assert np.all(np.abs(result.residual) <= 0.045 + 1e-6)


def test_a_recording_no_template_explains_is_refused(recording):
    hand, _, q, torque, normals = recording
    with pytest.raises(ValueError, match="no template explains"):
        grasp.fit(hand, q, torque + 1.0, ["thumb.tip"], normals, stiffness=0.0)


def test_fit_primitive_finds_sphere_cylinder_and_box():
    rng = np.random.default_rng(1)
    true = {
        "sphere": grasp.Primitive("sphere", (0.03,)),
        "cylinder": grasp.Primitive("cylinder", (0.02, 0.05)),
        "box": grasp.Primitive("box", (0.01, 0.02, 0.04)),
    }
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([0.1, -0.05, 0.2])
    for kind, prim in true.items():
        local = prim.surface(24)
        points = local @ R.T + t + rng.normal(0, 2e-4, local.shape)
        fitted, pose = grasp.fit_primitive(points, type=kind)
        assert sorted(fitted.size) == pytest.approx(sorted(prim.size), abs=2e-3), kind
        assert pose[:3, 3] == pytest.approx(t, abs=2e-3), kind
        gap = fitted.gap((points - pose[:3, 3]) @ pose[:3, :3])
        assert np.sqrt(np.mean(gap**2)) < 1e-3, kind
