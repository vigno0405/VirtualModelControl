"""Distances for grasp primitives: a box with rounded edges, a torus, and a superquadric."""

import itertools

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from helpers import component_function

P = vmc.Joint(slice(0, 3), unit="m")
rng = np.random.default_rng(23)


def distance(coord):
    """The coordinate's value at a point, and its gradient (automatic differentiation)."""
    fn = component_function(vmc.ContactSpring(coord, 1.0), 3)
    q = ca.SX.sym("q", 3)
    y = fn(q, ca.DM.zeros(3))[2]
    grad = ca.Function("g", [q], [y, ca.gradient(y, q)])
    return lambda x: (float(grad(x)[0]), np.array(grad(x)[1]).ravel())


def finite_difference(d, x, h=1e-6):
    return np.array([(d(x + h * e)[0] - d(x - h * e)[0]) / (2 * h) for e in np.eye(3)])


def test_a_box_without_a_width_is_the_sharp_box_and_has_no_width_param():
    sharp = vmc.BoxDistance(P, [0, 0, 0], [1, 2, 3])
    assert set(sharp.params()) == {"center", "half_sizes"}
    zero = vmc.BoxDistance(P, [0, 0, 0], [1, 2, 3], width=0.0)
    assert set(zero.params()) == {"center", "half_sizes", "width"}
    d0, d1 = distance(sharp), distance(zero)
    for x in rng.uniform(-4, 4, (40, 3)):
        assert d1(x)[0] == pytest.approx(d0(x)[0], abs=1e-12)


def test_a_rounded_box_keeps_its_faces_and_rounds_its_edges_and_corners():
    w = 0.2
    d = distance(vmc.BoxDistance(P, [0, 0, 0], [1, 2, 3], width=w))
    assert d([2.0, 0.0, 0.0])[0] == pytest.approx(1.0)  # in front of a face: as before
    assert d([1.0, 0.0, 0.0])[0] == pytest.approx(0.0, abs=1e-8)  # the face has not moved
    assert d([0.0, 0.0, 0.0])[0] == pytest.approx(-1.0)  # inside
    # beside an edge: the distance to the rounded edge, a circle of radius w
    edge = np.array([1.0 - w, 2.0 - w, 0.0])
    x = np.array([2.0, 3.0, 0.0])
    assert d(x)[0] == pytest.approx(np.linalg.norm(x - edge) - w)
    corner = np.array([1.0 - w, 2.0 - w, 3.0 - w])
    x = np.array([2.0, 3.0, 4.0])
    assert d(x)[0] == pytest.approx(np.linalg.norm(x - corner) - w)


def test_the_normal_of_a_rounded_box_turns_smoothly_around_an_edge():
    w = 0.1
    d = distance(vmc.BoxDistance(P, [0, 0, 0], [1, 1, 1], width=w))
    normals = []
    for angle in np.linspace(0.0, np.pi / 2, 50):  # along the rounded edge, on the surface
        x = np.array([1 - w + w * np.cos(angle), 1 - w + w * np.sin(angle), 0.0])
        value, gradient = d(x)
        assert value == pytest.approx(0.0, abs=1e-8)
        normals.append(gradient / np.linalg.norm(gradient))
    steps = [np.arccos(np.clip(a @ b, -1, 1)) for a, b in itertools.pairwise(normals)]
    assert max(steps) < 0.05  # [rad]: no jump of the normal


def test_a_rounded_box_refuses_a_width_larger_than_its_smallest_half_side():
    with pytest.raises(ValueError, match="smallest half side"):
        vmc.BoxDistance(P, [0, 0, 0], [0.1, 0.2, 0.3], width=0.15)


def test_the_distance_to_a_torus_is_exact():
    R, r = 0.5, 0.1
    d = distance(vmc.TorusDistance(P, [0.1, 0.0, 0.0], [0, 0, 2.0], R, r))
    assert d([0.1 + 0.5, 0.0, 0.0])[0] == pytest.approx(-0.1)  # the tube's center line
    assert d([0.1 + 0.6, 0.0, 0.0])[0] == pytest.approx(0.0, abs=1e-8)  # outer equator
    assert d([0.1 + 0.4, 0.0, 0.0])[0] == pytest.approx(0.0, abs=1e-8)  # inner equator
    assert d([0.1, 0.0, 0.0])[0] == pytest.approx(R - r)  # the center: a hole
    assert d([0.1, 0.0, 1.0])[0] == pytest.approx(np.hypot(R, 1.0) - r)  # above the hole
    assert d([0.1, 0.5, 0.3])[0] == pytest.approx(0.3 - r)  # above the tube


def test_the_radial_distance_to_a_superquadric_with_unit_exponents_is_an_ellipsoid_and_a_sphere():
    sphere = distance(vmc.SphereDistance(P, [0.1, -0.2, 0.3], 0.4))
    quadric = distance(vmc.SuperquadricDistance(P, [0.4] * 3, [1.0, 1.0], [0.1, -0.2, 0.3]))
    for x in rng.uniform(-2, 2, (60, 3)):
        assert quadric(x)[0] == pytest.approx(sphere(x)[0], abs=1e-9)
        np.testing.assert_allclose(quadric(x)[1], sphere(x)[1], atol=1e-7)


@pytest.mark.parametrize("exponents", [(0.05, 0.05), (1.0, 0.05), (0.05, 1.0), (4.0, 0.3)])
def test_a_superquadric_is_finite_at_its_center_and_on_its_axes(exponents):
    sizes = np.array([0.02, 0.03, 0.04])
    d = distance(vmc.SuperquadricDistance(P, sizes, exponents))
    for x in (np.zeros(3), np.full(3, 1e-12), [0.0, 0.0, 1e-6], *(3 * np.diag(sizes))):
        value, gradient = d(x)
        assert -np.linalg.norm(sizes) <= value <= 0.08 + 1e-4  # no further in than a corner
        assert np.all(np.isfinite(gradient))
    sphere = distance(vmc.SuperquadricDistance(P, [0.02] * 3, (1.0, 1.0)))
    assert sphere(np.zeros(3))[0] == pytest.approx(-0.02)


def test_a_superquadric_is_zero_on_its_surface_negative_inside_and_positive_outside():
    sizes, exponents = np.array([0.3, 0.2, 0.1]), np.array([0.4, 0.6])
    angle = 0.7
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    center = np.array([0.05, -0.02, 0.1])
    d = distance(vmc.SuperquadricDistance(P, sizes, exponents, center, rotation))
    e1, e2 = exponents
    for eta, omega in rng.uniform([-1.5, -3.1], [1.5, 3.1], (40, 2)):

        def power(c, e):
            return np.sign(c) * np.abs(c) ** e

        local = sizes * np.array([
            power(np.cos(eta), e1) * power(np.cos(omega), e2),
            power(np.cos(eta), e1) * power(np.sin(omega), e2),
            power(np.sin(eta), e1),
        ])  # fmt: skip
        on = center + rotation @ local
        assert d(on)[0] == pytest.approx(0.0, abs=1e-7)
        assert d(center + rotation @ (0.5 * local))[0] < 0.0
        assert d(center + rotation @ (1.5 * local))[0] > 0.0


@pytest.mark.parametrize(
    "coord",
    [
        lambda: vmc.BoxDistance(P, [0.1, -0.2, 0.3], [0.3, 0.4, 0.5], width=0.1),
        lambda: vmc.TorusDistance(P, [0.1, 0.0, -0.1], [0.3, -0.2, 1.0], 0.6, 0.15),
        lambda: vmc.SuperquadricDistance(P, [0.3, 0.2, 0.25], [0.5, 0.8], [0.0, 0.1, 0.0]),
    ],
)
def test_the_gradients_agree_with_finite_differences(coord):
    d = distance(coord())
    for x in rng.uniform(-1.5, 1.5, (40, 3)):
        np.testing.assert_allclose(d(x)[1], finite_difference(d, x), atol=1e-5)


def test_the_radial_distance_to_a_box_like_superquadric_is_never_shorter_than_the_exact_one():
    half = np.array([0.3, 0.2, 0.1])
    box = distance(vmc.BoxDistance(P, [0, 0, 0], half))
    quadric = distance(vmc.SuperquadricDistance(P, half, [0.1, 0.1]))
    outside = [x for x in rng.uniform(-0.6, 0.6, (400, 3)) if box(x)[0] > 0.01]
    errors = np.array([quadric(x)[0] - box(x)[0] for x in outside])
    assert errors.min() > -0.01  # the rounded corners of e = 0.1 lie a little inside the box
    assert errors.max() < 0.25
