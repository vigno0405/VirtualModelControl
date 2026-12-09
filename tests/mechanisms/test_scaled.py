"""A gain coordinate scales an element and keeps it passive; the efficiency seen along a
coordinate."""

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from helpers import component_function, evaluate
from virtualmodelcontrol.mechanisms import Custom, Joint, LinearDamper, Scaled, TanhSpring
from virtualmodelcontrol.mechanisms.coordinates import projected_efficiency
from virtualmodelcontrol.models import Direct, JointSpace

Q = Joint(slice(0, 2), unit="m")
Y = Custom(lambda q: q[0] + 2.0 * q[1] - 0.1, [Q], dim=1, unit="m")
GAIN = Custom(lambda q: 1.5 + 0.4 * ca.sin(3.0 * q[0]) + q[1] ** 2, [Q], dim=1)  # g > 0
rng = np.random.default_rng(7)


def test_a_scaled_spring_is_the_gradient_of_the_gain_times_its_energy():
    plain, scaled = TanhSpring(Y, 40.0, 0.8), Scaled(TanhSpring(Y, 40.0, 0.8), GAIN)
    assert scaled.kind == "storage"
    fn, inner = component_function(scaled, 2), component_function(plain, 2)
    h = 1e-6
    for q in rng.uniform(-0.3, 0.3, (10, 2)):
        g = 1.5 + 0.4 * np.sin(3.0 * q[0]) + q[1] ** 2
        V = lambda x: float(fn(x, np.zeros(2))[4])  # noqa: E731
        assert V(q) == pytest.approx(g * float(inner(q, np.zeros(2))[4]))
        torque = np.array(fn(q, np.zeros(2))[0]).ravel()
        grad = np.array([(V(q + h * e) - V(q - h * e)) / (2 * h) for e in np.eye(2)])
        np.testing.assert_allclose(torque, -grad, rtol=1e-6, atol=1e-9)


def test_a_scaled_damper_only_dissipates_and_a_unit_gain_changes_nothing():
    damper = Scaled(LinearDamper(Y, 2.0), GAIN)
    fn = component_function(damper, 2)
    q, v = rng.uniform(-0.3, 0.3, (20, 2)), rng.uniform(-1.0, 1.0, (20, 2))
    power = np.einsum("ij,ij->i", evaluate(fn, q, v, 0), v)
    assert np.all(power <= 1e-14)
    one = Custom(lambda q: 1.0 + 0.0 * q[0], [Q], dim=1)
    for element in (TanhSpring(Y, 40.0, 0.8), LinearDamper(Y, 2.0)):
        expected = evaluate(component_function(element, 2), q, v, 0)
        scaled = evaluate(component_function(Scaled(element, one), 2), q, v, 0)
        np.testing.assert_allclose(scaled, expected, atol=1e-14)


def test_only_springs_and_dampers_with_a_scalar_gain_are_scaled():
    with pytest.raises(TypeError, match="spring or a damper"):
        Scaled(vmc.Inertance(Y, 1.0), GAIN)
    with pytest.raises(ValueError, match="scalar"):
        Scaled(LinearDamper(Y, 2.0), Q)


def _efficiency(efficiency, coefficients, q=(0.1, -0.2)):
    """The value of the efficiency seen along y = c · q on a two-motor robot, which pushes y with
    the generalized force c."""
    actuation = None if efficiency is None else Direct(efficiency)
    robot = vmc.Mechanism("robot", model=JointSpace(2, unit="m"), actuation=actuation)
    for i in range(2):
        robot.add(f"m{i}", vmc.Inertance(robot.joint(i), 1.0))
    joints = robot.joint(slice(0, 2))
    y = Custom(lambda q, c: ca.dot(c, q), [joints], dim=1, params={"c": coefficients})
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("probe", vmc.LinearSpring(vmc.ProjectedEfficiency(robot, y), 1.0))  # V = η²/2
    compiled = vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))
    V = compiled.energy(np.array(q), np.zeros(2), compiled.z0, compiled.live_values(), 0.0)[0]
    eta = float(np.sqrt(2.0 * float(V)))
    assert projected_efficiency(robot, q, coefficients) == pytest.approx(eta)  # as a number
    return eta


def test_the_efficiency_seen_along_a_coordinate_weighs_each_motor_by_its_push():
    assert _efficiency([0.5, 0.9], [3.0, 4.0]) == pytest.approx((0.5 * 9 + 0.9 * 16) / 25)
    assert _efficiency([0.5, 0.9], [1.0, 0.0]) == pytest.approx(0.5)  # one motor alone
    assert _efficiency([0.5, 0.9], [0.0, 0.0]) == pytest.approx(1.0)  # no motor moves y
    assert _efficiency(1.0, [3.0, 4.0]) == pytest.approx(1.0)
    assert _efficiency(None, [3.0, 4.0]) == pytest.approx(1.0)  # no actuation
    with pytest.raises(ValueError, match="scalar"):
        vmc.ProjectedEfficiency(vmc.Mechanism("r", model=JointSpace(2)), Q)
