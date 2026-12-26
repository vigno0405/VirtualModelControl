"""Neural components: for any weights a spring returns its energy, a damper takes it, an inertia is
positive, and a controller made of them is passive."""

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from helpers import component_function, component_params, make_context
from virtualmodelcontrol.mechanisms.components.neural import Neural
from virtualmodelcontrol.models import SerialChain


def shuffle(component, seed, size=2.0):
    """The component with large random weights: nothing below may depend on a good start."""
    rng = np.random.default_rng(seed)
    for name, param in component.params().items():
        if name[0] in "Wb":
            param.value = rng.normal(size=param.shape) * size
    return component


def two_links():
    model = SerialChain(
        ["revolute"] * 2,
        axes=[[0, 1, 0]] * 2,
        points=[[0, 0, 0], [0, 0, -0.4]],
        sites={"elbow": (1, [0, 0, -0.4]), "tip": (2, [0, 0, -0.75])},
    )
    robot = vmc.Mechanism("arm", model=model)
    robot.add("m1", vmc.PointMass(robot.point("elbow"), 1.0))
    robot.add("m2", vmc.PointMass(robot.point("tip"), 0.6))
    return robot


@pytest.mark.parametrize("seed", range(3))
def test_a_neural_spring_has_its_least_energy_at_the_goal(seed):
    joints = vmc.Joint([0, 1, 2], "rad")
    spring = shuffle(vmc.NeuralSpring(joints, [1.0, 2.0, 3.0], energy=4.0, scale=0.5), seed)
    f = component_function(spring, 3)
    _, force, _, _, energy = f(np.zeros(3), np.zeros(3))
    assert float(energy) == 0.0
    np.testing.assert_allclose(np.array(force).ravel(), 0.0, atol=1e-12)
    rng = np.random.default_rng(seed)
    for y in rng.normal(size=(50, 3)) * 2.0:
        _, force, _, _, energy = f(y, np.zeros(3))
        assert float(energy) >= 0.5 * y @ (np.array([1.0, 2.0, 3.0]) * y) - 1e-9
        h = 1e-6
        slope = [float(f(y + h * e, y)[4] - f(y - h * e, y)[4]) / (2 * h) for e in np.eye(3)]
        np.testing.assert_allclose(np.array(force).ravel(), -np.array(slope), rtol=1e-5, atol=1e-5)


def test_a_potential_is_bounded():
    potential = shuffle(vmc.NeuralPotential(vmc.Joint([0], "rad"), 3.0, hidden=(8,)), 1)
    f = component_function(potential, 1)
    most = 3.0 * np.abs(potential.params()["W2"].value).sum()
    energies = [float(f([y], [0.0])[4]) for y in np.linspace(-100, 100, 41)]
    assert max(map(abs, energies)) <= most
    assert np.ptp(energies) > 0.1


@pytest.mark.parametrize("seed", range(3))
def test_a_damper_takes_energy_and_an_inertia_is_positive(seed):
    y, x = vmc.Joint([0, 1], "rad"), vmc.Joint([2], "rad")
    damper = shuffle(vmc.NeuralDamper(y, 0.5, 0.1, on=x), seed)
    f = component_function(damper, 3)
    inertia = shuffle(vmc.NeuralInertance(y, 0.2, 0.01, on=x), seed)
    ctx = make_context(component_params(inertia), 3)
    M = ca.Function("M", [ctx.q], [inertia.inertance(ctx, ctx.value(y))])
    rng = np.random.default_rng(seed)
    for q, v in zip(rng.normal(size=(50, 3)), rng.normal(size=(50, 3)), strict=True):
        _, force, _, rate, _ = f(q, v)
        power = float(ca.dot(force, rate))
        assert power <= -0.1 * float(ca.dot(rate, rate)) + 1e-12
        mass = np.array(M(q))
        np.testing.assert_allclose(mass, mass.T, atol=1e-14)
        assert np.linalg.eigvalsh(mass).min() >= 0.01 - 1e-12


def test_a_robot_with_a_learned_inertia_keeps_its_energy():
    robot = two_links()
    joints = robot.joint(slice(None))
    robot.add("more", shuffle(vmc.NeuralInertance(joints, 0.1), 4, 1.0))
    robot.add("field", shuffle(vmc.NeuralPotential(joints, 1.0), 5, 1.0))
    plant = vmc.sim.ModelPlant(robot, q0=[0.3, -0.4], v0=[1.0, 0.5], max_step=1e-5)
    before, kinetic = plant.energy(), []
    for _ in range(20):
        plant.advance(0.01)
        kinetic.append(0.5 * plant.v @ np.array(plant.dynamics.mass(plant.q, plant.p)) @ plant.v)
    assert np.ptp(kinetic) > 0.01  # energy goes back and forth
    assert plant.energy() == pytest.approx(before, abs=2e-3)


@pytest.mark.parametrize("seed", range(3))
def test_an_untrained_controller_is_passive(seed):
    robot = two_links()
    ctrl = vmc.Mechanism("ctrl")
    error = robot.point("tip") - [0.3, 0.0, -0.4]
    ctrl.add("pull", shuffle(vmc.NeuralSpring(error, 5.0, 2.0, scale=0.3), seed, 1.0))
    ctrl.add("brake", shuffle(vmc.NeuralDamper(error, 3.0, scale=0.3), seed, 1.0))
    system = vmc.VirtualMechanismSystem(robot, ctrl)
    log = vmc.sim.run(
        vmc.sim.ModelPlant(robot, q0=[0.5, -1.0], v0=[2.0, -1.0], max_step=1e-4),
        vmc.VMCController(vmc.compile(system)),
        vmc.sim.SimClock(5e-4),
        1.0,
    ).arrays()
    dynamics, compiled = vmc.compile_dynamics(robot), vmc.compile(system)
    p, pc = dynamics.live_values(), compiled.live_values()
    total = [
        float(dynamics.energy(q, v, p, 0.0)[0]) + float(compiled.energy(q, v, [], pc, 0.0)[0])
        for q, v in zip(log["q"][::50], log["v"][::50], strict=True)
    ]
    assert np.diff(total).max() < 1e-3 * total[0]
    assert total[-1] < 0.9 * total[0]


def test_the_same_seed_gives_the_same_weights():
    joint = vmc.Joint([0], "rad")
    a, b, c = (vmc.NeuralSpring(joint, 1.0, seed=s).params()["W1"].value for s in (0, 0, 1))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_every_neural_component_can_be_named_in_a_configuration():
    from virtualmodelcontrol.core.registry import get

    for name in ("spring", "potential", "damper", "inertance"):
        assert issubclass(get("component", f"neural_{name}"), Neural)
