"""Learned robots and controllers: gradients, a robot recovered from its motion, a better reach."""

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol import learning
from virtualmodelcontrol.models import SerialChain

torch = pytest.importorskip("torch")
GRAVITY = vmc.Param("gravity", (0, 0, -9.81), unit="m/s^2", scope="design")


def pendulum(friction=0.0, spring=0.0):
    """A pendulum of 1 kg on a rod of 0.5 m, with a bearing and a cable that its model may miss."""
    model = SerialChain(
        ["revolute"], axes=[[0, 1, 0]], points=[[0, 0, 0]], sites={"tip": (1, [0, 0, -0.5])}
    )
    robot = vmc.Mechanism("pendulum", model=model)
    robot.add_param(GRAVITY)
    robot.add("bob", vmc.PointMass(robot.point("tip"), 1.0))
    robot.add("weight", vmc.Gravity(robot))
    if friction:
        robot.add("bearing", vmc.LinearDamper(robot.joint(0), friction))
    if spring:
        bent = vmc.Custom(lambda q: ca.sin(q - 0.5), [robot.joint(0)], dim=1)
        robot.add("cable", vmc.LinearSpring(bent, spring))
    return robot


def record(robot, seed, T=3.0, dt=0.01):
    """A run under a random sum of sines."""
    rng = np.random.default_rng(seed)
    size, rate, phase = rng.uniform(1, 3, 3), rng.uniform(1, 8, 3), rng.uniform(0, 6, 3)
    plant = vmc.sim.ModelPlant(robot, q0=rng.uniform(-1, 1, 1), max_step=1e-3)
    log = vmc.sim.RunLog()
    for k in range(round(T / dt)):
        state, u = plant.read(), [float(size @ np.sin(rate * k * dt + phase))]
        log.append(t=k * dt, q=state["q"], v=state["v"], motor_torque=u)
        plant.write(vmc.Signals(k * dt, motor_torque=u))
        plant.advance(dt)
    return log


def test_a_casadi_function_in_torch_has_its_values_and_gradients():
    x, A, s = ca.SX.sym("x", 3), ca.SX.sym("A", 2, 3), ca.SX.sym("s")
    f = ca.Function(
        "f", [x, A, s], [ca.mtimes(A, ca.sin(x)) * s, ca.dot(x, x) * s, ca.mtimes(A, A.T) * s]
    )
    torch.manual_seed(0)
    for threads, batches in ((1, (0, 0, 0)), (1, (5, 0, 5)), (2, (4, 4, 0)), (1, (0, 1, 0))):
        inputs = [
            torch.randn((*([n] if n else []), *core), dtype=torch.float64, requires_grad=True)
            for n, core in zip(batches, ((3,), (2, 3), ()), strict=True)
        ]
        g = learning.TorchFunction(f, threads)
        X, B, k = inputs
        wide = k.reshape(-1, 1) if batches[2] else k
        first, second, third = g(*inputs)
        by_hand = (
            (B @ torch.sin(X)[..., None])[..., 0] * wide,
            (X * X).sum(-1) * k,
            B @ B.transpose(-1, -2) * (wide[..., None] if batches[2] else k),
        )
        for mine, hand in zip((first, second, third), by_hand, strict=True):
            assert mine.shape[: 1 if any(batches) else 0] == tuple({n for n in batches if n})
            torch.testing.assert_close(mine, hand.expand(mine.shape))
        assert torch.autograd.gradcheck(g, inputs)


def test_wrong_shapes_say_what_is_expected():
    g = learning.TorchFunction(ca.Function("f", [ca.SX.sym("x", 3)], [ca.SX(1)], ["x"], ["y"]))
    with pytest.raises(ValueError, match=r"input 'x' has the shape \(3,\)"):
        g(torch.zeros(4))
    with pytest.raises(ValueError, match="takes 1 inputs, got 2"):
        g(torch.zeros(3), torch.zeros(3))
    two = learning.TorchFunction(ca.Function("f", [ca.SX.sym("x", 3), ca.SX.sym("y")], [ca.SX(1)]))
    with pytest.raises(ValueError, match="different sizes"):
        two(torch.zeros(2, 3), torch.zeros(4))


def test_a_model_is_corrected_from_runs_and_predicts_a_new_one():
    truth, guess = pendulum(friction=0.3, spring=4.0), pendulum()
    robot = learning.hamiltonian_robot(
        guess, inertance=None, damping=0.3, energy=2.0, hidden=(8, 8)
    )
    fit = learning.fit_dynamics(
        robot,
        [record(truth, seed) for seed in range(4)],
        held_out=[record(truth, 50)],
        epochs=60,
        batch=16,
        rate=2e-2,
    )
    assert fit.loss[-1] < 0.05 * fit.loss[0]
    assert fit.held_out.min() < 2e-3
    np.testing.assert_array_equal(  # the robot is as it was until it is told
        robot.params["learned_potential.W1"].value,
        learning.hamiltonian_robot(guess, inertance=None, damping=0.3, energy=2.0, hidden=(8, 8))
        .params["learned_potential.W1"]
        .value,
    )
    robot.params.update(fit.values)
    run = record(truth, 99).arrays()
    worst = {}
    for name, model in (("learned", robot), ("guess", guess)):
        plant = vmc.sim.ModelPlant(model, q0=run["q"][0], v0=run["v"][0])
        gaps = []
        for q, u in zip(run["q"][:150], run["motor_torque"], strict=False):
            gaps.append(abs(plant.q - q).max())
            plant.write(vmc.Signals(0.0, motor_torque=u))
            plant.advance(0.01)
        worst[name] = max(gaps)
    assert worst["learned"] < 0.15 * worst["guess"], worst


def test_physical_numbers_are_trained_along_within_their_bounds():
    truth, guess = pendulum(friction=0.3), pendulum(friction=0.1)
    guess.params["bob.mass"].value = 1.5
    fit = learning.fit_dynamics(
        guess,
        [record(truth, seed) for seed in range(3)],
        ["bob.mass", "bearing.damping"],
        epochs=40,
        batch=16,
        rate=5e-2,
    )
    assert fit.values["bob.mass"] == pytest.approx(1.0, abs=0.01)
    assert fit.values["bearing.damping"] == pytest.approx(0.3, abs=0.02)
    assert fit.held_out.size == 0


def test_the_loss_is_one_for_who_predicts_no_change():
    """A robot that is nearly immovable predicts that nothing changes."""
    heavy = pendulum()
    heavy.params["bob.mass"].value = 1e9
    heavy.params["gravity"].value = (0.0, 0.0, 0.0)
    fit = learning.fit_dynamics(
        heavy, [record(pendulum(0.3), 0)], ["bob.mass"], epochs=1, rate=0.0, batch=1000
    )
    # not quite one for q: it moves on with its first velocity, which the loss counts as a change
    assert 0.5 < fit.loss[0] < 1.5
    heavy.params["gravity"].value = GRAVITY.value


def reach(robot, goal):
    ctrl = vmc.Mechanism("ctrl")
    error = robot.point("tip") - goal
    ctrl.add("pull", vmc.NeuralSpring(error, 10.0, energy=2.0, scale=0.3, hidden=(8, 8)))
    ctrl.add("brake", vmc.NeuralDamper(error, 5.0, 1.0, scale=0.3, hidden=(8, 8)))
    ctrl.add("gravity", vmc.GravityCompensation(robot))
    return vmc.VirtualMechanismSystem(robot, ctrl)


def test_a_controller_learns_to_reach_faster_and_its_gradient_is_right():
    robot = pendulum(friction=0.05)
    goal = [0.3, 0.0, -0.4]
    system, tip = reach(robot, goal), vmc.Kinematics(robot).functions("tip")

    def cost(q, v, u, t):
        return 100 * ca.sumsqr(tip(q)[0] - ca.DM(goal)) + 1e-3 * ca.sumsqr(u)

    starts = [np.array([q]) for q in np.linspace(-1.5, 1.5, 8)]
    how = {"T": 0.8, "dt": 0.01, "max_step": 0.01}
    fit = learning.fit_controller(system, cost, starts, epochs=25, batch=8, rate=2e-2, **how)
    assert fit.loss[-1] < 0.8 * fit.loss[0]
    assert set(fit.values) == {n for n in system.params if n.split(".")[-1][0] in "Wb"}

    def loss(values):
        system.params.update(values)
        total = 0.0
        for q0 in starts:
            run = vmc.sim.rollout(system, q0, **how)
            rows = zip(run["q"], run["v"], run["u"], strict=True)
            total += np.mean([float(cost(q, v, u, 0.0)) for q, v, u in rows]) / len(starts)
        return total

    start = {name: system.params[name].value.copy() for name in fit.values}
    assert loss(start) == pytest.approx(fit.loss[0], rel=1e-9)
    assert loss(fit.values) < 0.8 * loss(start)

    # one step of plain descent moves the loss by its slope
    system.params.update(start)
    small = 1e-4
    step = learning.fit_controller(
        system,
        cost,
        starts,
        epochs=1,
        batch=8,
        **how,
        optimizer=lambda x: torch.optim.SGD(x, lr=small),
    )
    moved = {name: step.values[name] - start[name] for name in start}
    slope = sum(float(np.sum(d**2)) for d in moved.values()) / small
    h = 0.5
    ahead = loss({n: start[n] + h * moved[n] for n in start})
    behind = loss({n: start[n] - h * moved[n] for n in start})
    assert ahead - behind == pytest.approx(-slope, rel=1e-3)


def test_a_controller_learns_its_virtual_mechanism_and_the_robot_only_when_named():
    robot = pendulum()
    robot.add("bearing_spring", vmc.LinearSpring(robot.joint(0), 2.0))
    robot.params["bearing_spring.stiffness"].bounds = (0.0, 50.0)
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("pull", vmc.LinearSpring(robot.joint(0) - 0.5, 4.0))
    ctrl.add("brake", vmc.LinearDamper(robot.joint(0), 0.5))
    ctrl.add("gravity", vmc.GravityCompensation(robot))  # it reads the robot's masses
    system = vmc.VirtualMechanismSystem(robot, ctrl)
    before = {name: param.value.copy() for name, param in system.params.items()}

    def train(params):
        how = {"T": 0.3, "dt": 0.01, "epochs": 2, "max_step": 0.01}
        fit = learning.fit_controller(
            system, lambda q, v, u, t: (q[0] - 0.5) ** 2, [[0.0]], params=params, **how
        )
        return fit.values

    values = train("*.stiffness")
    assert list(values) == ["ctrl.pull.stiffness"] and values["ctrl.pull.stiffness"] != 4.0
    assert list(train(["*.stiffness", "ctrl.brake.damping"])) == [
        "ctrl.pull.stiffness",
        "ctrl.brake.damping",
    ]
    robots = f"{robot.name}.bearing_spring.stiffness"
    assert set(train([f"{robot.name}.*.stiffness", "ctrl.*.stiffness"])) == {
        robots,
        "ctrl.pull.stiffness",
    }
    for name, value in before.items():  # the training itself leaves everything as it was
        np.testing.assert_array_equal(system.params[name].value, value)
    with pytest.raises(ValueError, match="need a pattern that starts with 'pendulum"):
        train("*.mass")


def test_a_param_is_trained_in_units_of_its_scale():
    robot = pendulum()

    def move(scale):
        ctrl = vmc.Mechanism("ctrl")
        stiffness = vmc.Param("stiffness", 4.0, scale=scale, bounds=(0.0, np.inf), scope="stage")
        ctrl.add("pull", vmc.LinearSpring(robot.joint(0) - 0.5, stiffness))
        fit = learning.fit_controller(
            vmc.VirtualMechanismSystem(robot, ctrl),
            lambda q, v, u, t: (q[0] - 0.5) ** 2,
            [[0.0]],
            0.3,
            0.01,
            params="ctrl.*",
            epochs=1,
            rate=0.01,
        )
        return float(fit.values["ctrl.pull.stiffness"]) - 4.0

    # the first step of Adam is as long as its rate, whatever the slope
    assert abs(move(1.0)) == pytest.approx(0.01, rel=1e-3)
    assert abs(move(100.0)) == pytest.approx(1.0, rel=1e-3)


def test_what_cannot_be_trained_says_why():
    robot = pendulum()
    with pytest.raises(ValueError, match="no Param of 'pendulum' matches"):
        learning.fit_dynamics(robot, [])
    learned = learning.hamiltonian_robot(robot)
    with pytest.raises(ValueError, match="no run is longer than a piece of 500 steps"):
        learning.fit_dynamics(learned, [record(robot, 0)], window=500)
    with pytest.raises(ValueError, match="needs a learned inertance"):
        learning.hamiltonian_robot(robot, known=False, inertance=None)
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("pull", vmc.LinearSpring(robot.joint(0), 1.0))
    system = vmc.VirtualMechanismSystem(robot, ctrl)
    with pytest.raises(ValueError, match="no Param of the virtual mechanism matches"):
        learning.fit_controller(system, lambda q, v, u, t: q[0] ** 2, [[0.0]], 0.1, 0.01)
