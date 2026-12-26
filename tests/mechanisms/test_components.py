"""Physical properties of every component: f = −∂V/∂y, V ≥ 0, dampers dissipate, saturation."""

import casadi as ca
import numpy as np
import pytest
from scipy.integrate import quad as scipy_quad

import virtualmodelcontrol as vmc
from helpers import Rod, component_function, component_params, evaluate, make_context
from virtualmodelcontrol.core import Param
from virtualmodelcontrol.mechanisms import (
    ConstrainedLinearSpring,
    ConstrainedTanhDamper,
    GaussianSpring,
    GravityCompensation,
    Inertance,
    Joint,
    LimitSpring,
    LinearDamper,
    LinearSpring,
    Mechanism,
    PointMass,
    PolynomialSpring,
    Projection,
    SigmoidSpring,
    SurfaceGaussianSpring,
    TanhDamper,
    TanhSpring,
)

rng = np.random.default_rng(3)
Y3 = Joint(slice(0, 3), unit="m")
K_MATRIX = np.array([[30.0, 5.0, 0.0], [5.0, 20.0, -3.0], [0.0, -3.0, 10.0]])

STORAGE = {
    "linear_scalar": LinearSpring(Y3, 30.0),
    "linear_axes": LinearSpring(Y3, [10.0, 20.0, 30.0]),
    "linear_matrix": LinearSpring(Y3, K_MATRIX),
    "tanh_scalar": TanhSpring(Y3, 65.0, 0.5),
    "tanh_zero_axis": TanhSpring(Y3, [15.0, 0.0, 35.0], 1.5),
    "gaussian": GaussianSpring(Y3, 50.0, 0.06),
    "sigmoid_axes": SigmoidSpring(Y3, 5.0, 50.0, 0.05, 100.0),
    "sigmoid_norm": SigmoidSpring(Y3, 5.0, 50.0, 0.05, 100.0, element_wise=False),
    "polynomial_axes": PolynomialSpring(Y3, 40.0, 2, 0.05),
    "polynomial_norm": PolynomialSpring(Y3, 40.0, 2, 0.05, element_wise=False),
    "limit": LimitSpring(Y3, 2.0, -0.05, 0.05),
}


@pytest.mark.parametrize("name", STORAGE)
def test_storage_force_is_minus_energy_gradient(name):
    fn = component_function(STORAGE[name], 3)
    h = 1e-6
    for y in rng.uniform(-0.2, 0.2, (20, 3)):
        f = np.array(fn(y, np.zeros(3))[1]).ravel()
        V = lambda x: float(fn(x, np.zeros(3))[4])  # noqa: E731
        grad = np.array([(V(y + h * e) - V(y - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(f, -grad, rtol=1e-6, atol=1e-8)
        assert V(y) >= 0.0


def test_a_tanh_spring_along_y_pulls_back_along_y_at_most_its_largest_force():
    k, F, h = 65.0, 0.5, 1e-6
    fn = component_function(TanhSpring(Y3, k, F, element_wise=False), 3)
    V = lambda x: float(fn(x, np.zeros(3))[4])  # noqa: E731
    for y in np.random.default_rng(11).uniform(-0.2, 0.2, (20, 3)):
        f = np.array(fn(y, np.zeros(3))[1]).ravel()
        d = np.linalg.norm(y)
        np.testing.assert_allclose(f, -F * np.tanh(k * d / F) * y / d, rtol=1e-9)
        grad = np.array([(V(y + h * e) - V(y - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(f, -grad, rtol=1e-6, atol=1e-8)  # f = −∂V/∂y, V ≥ 0
        assert V(y) >= 0.0 and np.linalg.norm(f) <= F
    with pytest.raises(ValueError, match="one stiffness"):
        TanhSpring(Y3, [1.0, 2.0, 3.0], F, element_wise=False)
    P = 0.1  # with max_power: only the power it gives is cut, to at most P
    limited = component_function(TanhSpring(Y3, k, F, element_wise=False, max_power=P), 3)
    y = np.array([0.03, 0.0, 0.0])
    for v in (np.array([-1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])):  # giving, then absorbing
        f0, f = (np.array(g(y, v)[1]).ravel() for g in (fn, limited))
        np.testing.assert_allclose(f, f0 * P / (P + max(float(f0 @ v), 0.0)), rtol=1e-12)
        assert float(f @ v) <= P


def test_a_surface_gaussian_peaks_at_the_surface_and_on_a_sphere_of_radius_sigma_is_a_gaussian():
    A, s, h = 50.0, 0.06, 1e-6
    fn = component_function(SurfaceGaussianSpring(Joint(slice(0, 1), unit="m"), A, s), 1)
    push = lambda d: float(fn([d], [0.0])[1])  # noqa: E731
    V = lambda d: float(fn([d], [0.0])[4])  # noqa: E731
    for d in np.linspace(-0.1, 0.2, 31):  # f = −∂V/∂d, V ≥ 0
        assert push(d) == pytest.approx(-(V(d + h) - V(d - h)) / (2 * h), rel=1e-6, abs=1e-8)
        assert V(d) >= 0.0
    d = np.linspace(-0.05, 0.1, 1501)
    assert d[np.argmax([push(x) for x in d])] == pytest.approx(0.0, abs=1e-4)
    assert push(0.0) == pytest.approx(A * s * np.exp(-0.5))
    center = [0.1, -0.2, 0.3]
    sphere = component_function(SurfaceGaussianSpring(vmc.SphereDistance(Y3, center, s), A, s), 3)
    gaussian = component_function(GaussianSpring(Y3 - center, A, s), 3)
    Q = np.random.default_rng(5).uniform(-0.3, 0.5, (10, 3))
    for output in (0, 4):  # the generalized force and the energy
        np.testing.assert_allclose(
            evaluate(sphere, Q, output=output), evaluate(gaussian, Q, output=output), atol=1e-9
        )
    with pytest.raises(ValueError, match="one entry"):
        SurfaceGaussianSpring(Y3, A, s)


def test_a_surface_gaussian_spring_on_several_distances_is_one_repulsor_each():
    A, widths = np.array([100.0, 0.0, 40.0]), np.array([0.05, 0.1, 0.02])
    Q = np.random.default_rng(6).uniform(-0.05, 0.1, (10, 3))
    for sigma in (0.05, widths):
        whole = component_function(SurfaceGaussianSpring(Y3, A, sigma), 3)
        one = [
            component_function(SurfaceGaussianSpring(Y3[i], A[i], np.broadcast_to(sigma, 3)[i]), 3)
            for i in range(3)
        ]
        for output in (0, 4):  # the generalized force and the energy
            alone = sum(evaluate(fn, Q, output=output) for fn in one)
            np.testing.assert_allclose(evaluate(whole, Q, output=output), alone, atol=1e-12)
    with pytest.raises(ValueError, match="one strength each: got 3 entries, 2 strengths"):
        SurfaceGaussianSpring(Y3, A[:2], 0.05)


def test_a_rounded_limit_spring_is_the_sharp_one_but_near_the_limits_where_it_is_smooth():
    k, w = 2.0, 0.002
    sharp = component_function(LimitSpring(Y3, k, -0.05, 0.05), 3)
    rounded = component_function(LimitSpring(Y3, k, -0.05, 0.05, width=w), 3)
    away = np.array([[-0.2, 0.0, 0.2], [0.0, 0.01, -0.03]])  # 75 widths past, 10 or more inside
    np.testing.assert_allclose(evaluate(rounded, away), evaluate(sharp, away), atol=1e-10)
    at = evaluate(rounded, [[0.05, -0.05, 0.0]])[0]
    np.testing.assert_allclose(at[:2], [-0.5 * k * w * np.log(2), 0.5 * k * w * np.log(2)])

    def stiffness(fn, y, h=1e-7):
        force = [evaluate(fn, [[x, 0.0, 0.0]])[0, 0] for x in (y - h, y + h)]
        return (force[1] - force[0]) / (2 * h)

    jump = [abs(stiffness(fn, 0.05 + 1e-5) - stiffness(fn, 0.05 - 1e-5)) for fn in (sharp, rounded)]
    assert jump[0] == pytest.approx(k, rel=1e-6) and jump[1] < 0.01 * k  # no corner
    h, wide = 1e-6, component_function(LimitSpring(Y3, k, -0.05, 0.05, width=0.01), 3)
    for y in np.random.default_rng(7).uniform(-0.2, 0.2, (20, 3)):  # f = −∂V/∂y, V ≥ 0
        V = lambda x: float(wide(x, np.zeros(3))[4])  # noqa: E731
        grad = np.array([(V(y + h * e) - V(y - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(
            np.array(wide(y, np.zeros(3))[1]).ravel(), -grad, rtol=1e-6, atol=1e-8
        )
        assert V(y) >= 0.0
    with pytest.raises(ValueError, match="width must be zero or positive"):
        LimitSpring(Y3, k, -0.05, 0.05, width=-1.0)


def test_tanh_spring_with_zero_stiffness_is_inert():
    fn = component_function(TanhSpring(Y3, 0.0, 1.0), 3)
    tau, _, _, _, V = fn([0.1, -0.2, 0.3], np.zeros(3))
    assert float(V) == 0.0 and np.all(np.array(tau) == 0.0)


def test_tanh_on_a_projection_never_exceeds_max_force():
    # The force along any direction stays below F_max, also for oblique directions.
    for _ in range(20):
        n = rng.normal(size=3)
        fn = component_function(TanhSpring(Projection(Y3, n), 500.0, 1.5), 3)
        forces = evaluate(fn, rng.uniform(-10.0, 10.0, (20, 3)))
        assert np.all(np.linalg.norm(forces, axis=1) <= 1.5 * (1 + 1e-12))


def test_sigmoid_energy_matches_numerical_integral():
    spring = SigmoidSpring(Y3, 5.0, 50.0, 0.05, 100.0, element_wise=False)
    fn = component_function(spring, 3)

    def k(r):
        return 5.0 + 45.0 / (1.0 + np.exp(-100.0 * (r - 0.05)))

    for y in rng.uniform(-0.2, 0.2, (10, 3)):
        r = np.linalg.norm(y)
        exact = scipy_quad(lambda rho: k(rho) * rho, 0.0, r, epsabs=1e-14)[0]
        assert abs(float(fn(y, np.zeros(3))[4]) - exact) < 1e-9 * max(exact, 1e-3)


DAMPERS = {
    "linear_scalar": LinearDamper(Y3, 1.5),
    "linear_axes": LinearDamper(Y3, [1.0, 2.0, 3.0]),
    "linear_matrix": LinearDamper(Y3, K_MATRIX / 10.0),
    "tanh_scalar": TanhDamper(Y3, 0.33, 0.5),
    "tanh_axes": TanhDamper(Y3, [0.3, 1.0, 2.0], 0.5),
}


@pytest.mark.parametrize("name", DAMPERS)
def test_dampers_dissipate(name):
    fn = component_function(DAMPERS[name], 3)
    for v in rng.uniform(-2.0, 2.0, (50, 3)):
        _, f, _, yd, _ = fn(np.zeros(3), v)
        assert float(ca.dot(f, yd)) <= 0.0


@pytest.mark.parametrize(
    ("component", "expected"),
    [
        (PointMass(Y3, 0.04), 0.04 * np.eye(3)),
        (Inertance(Y3, [1.0, 2.0, 3.0]), np.diag([1.0, 2.0, 3.0])),
        (Inertance(Joint(0), 0.1), [[0.1]]),
    ],
)
def test_inertances(component, expected):
    ctx = make_context(component_params(component), 3)
    M = component.inertance(ctx, ctx.value(component.coord))
    np.testing.assert_array_equal(np.array(ca.DM(M)), expected)


def test_gravity_compensation_cancels_gravity_on_each_mass():
    robot = Mechanism("arm", model=Rod(0.5))
    gravity = robot.add_param(Param("gravity", [0.0, 0.0, -9.81], unit="m/s^2"))
    robot.add("m1", PointMass(robot.point(s=0.5), 0.1))
    robot.add("m2", PointMass(robot.point(s=1.0), 0.2))
    comp = GravityCompensation(robot)
    assert comp.gravity is gravity  # shared with the robot
    f = np.array(ca.DM(comp.force(make_context(robot.params, 3), None, None))).ravel()
    np.testing.assert_allclose(f, [0, 0, 0.981, 0, 0, 1.962])


def test_gravity_compensation_needs_masses_and_gravity():
    robot = Mechanism("arm", model=Rod())
    with pytest.raises(ValueError, match="no PointMass"):
        GravityCompensation(robot)
    robot.add("m1", PointMass(robot.point(s=1.0), 0.1))
    with pytest.raises(ValueError, match="gravity"):
        GravityCompensation(robot)
    assert GravityCompensation(robot, gravity=[0, 0, -9.81]).gravity.unit == "m/s^2"


def test_constrained_elements_name_their_direction_normal():
    bar = Mechanism("bar", model=vmc.models.JointSpace(3, unit="m"))
    ctrl = Mechanism("ctrl")
    ctrl.add("line", ConstrainedLinearSpring(Y3, 100.0, normal=[0.0, 0.0, 1.0]))
    ctrl.add("drag", ConstrainedTanhDamper(Y3, 1.0, 0.5, normal=[1.0, 0.0, 0.0]))
    names = ["line.stiffness", "line.normal", "drag.damping", "drag.max_force", "drag.normal"]
    assert list(ctrl.params) == names
    assert ctrl.params["line.normal"].scope == "episode"
    system = vmc.VirtualMechanismSystem(bar, ctrl)
    assert "ctrl.line.normal" in vmc.compile(system, runtime=["ctrl.*.normal"]).live
