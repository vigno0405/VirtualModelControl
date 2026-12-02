"""Retuner: the goal of a running spring tuned again at every step, on a quasi-static path."""

import threading

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt
from virtualmodelcontrol.models import JointSpace

GOAL, H, PERIOD = "ctrl.spring.goal", 0.01, 10  # a control step [s], control steps per tune


def held():
    """A mass held by its own spring and pulled by a TanH spring (cap 3 N) to a goal Param."""
    robot = vmc.Mechanism("robot", model=JointSpace(1, unit="m"))
    x = robot.joint(0)
    robot.add("mass", vmc.Inertance(x, 0.2))
    robot.add("friction", vmc.LinearDamper(x, 1.0))
    robot.add("stiff", vmc.LinearSpring(x, 2.0))
    ref = vmc.Ref("goal", 1, vmc.Param("goal", [0.0], bounds=(-1.0, 3.0), scope="stage"))
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("spring", vmc.TanhSpring(x - ref, 4.0, 3.0))
    ctrl.add("damper", vmc.LinearDamper(x, 1.0))
    return vmc.VirtualMechanismSystem(robot, ctrl), x


def program(level=None):
    """The goal tuned so that the mass rests at ``target``; ``level`` is the tank that pays."""
    system, x = held()
    problem = opt.Problem(system, solver="ipopt-exact")
    path = problem.add(opt.QuasiStatic([0.0], 2.0, 11, steps=[GOAL]))
    problem.add(opt.Cost(x - vmc.Ref("target", 1, [0.5]), 1.0, t_from=path.rest_time, name="reach"))
    problem.add(opt.Change(1e-4))
    if level is not None:
        problem.add(opt.TankBudget(level))
    problem.parameter("reach.target")
    return system, problem, opt.Retuner(problem)


def ready(system, level=None):
    controller = vmc.VMCController(vmc.compile(system))
    ctrl = controller if level is None else vmc.control.Tank(controller, level, level)
    plant = vmc.sim.ModelPlant(system.robot, q0=[0.0], max_step=H)
    ctrl.reset(0.0, plant.read())
    return ctrl, plant


def loop(system, tuner, seconds, level=None, target=lambda t: 0.5):
    ctrl, plant = ready(system, level)
    log = []
    for i in range(round(seconds / H)):
        command = ctrl.step(plant.t, plant.read())
        if i % PERIOD == 0:
            jump = tuner.step(ctrl, plant.q, {"reach.target": [target(plant.t)]})
            log.append((plant.t, plant.q[0], jump, tuner.result.iterations, tuner.applied))
        plant.write(command)
        plant.advance(H)
    return ctrl, plant, np.array(log, dtype=float)


def test_the_mass_follows_a_target_that_moves_and_the_program_is_built_once():
    system, problem, tuner = program()
    nlp = tuner.nlp
    target = lambda t: 0.5 if t < 3.0 else -0.3  # noqa: E731
    _, plant, log = loop(system, tuner, 6.0, target=target)
    assert tuner.nlp is nlp is problem.build() and tuner.names == [GOAL]
    assert (log[:, 4] == 1.0).all()  # every answer converged and was applied
    assert abs(log[round(3.0 / (PERIOD * H)) - 1, 1] - 0.5) < 1e-2  # it had arrived
    assert abs(plant.q[0] + 0.3) < 1e-2  # and it follows the new target


def test_a_warm_start_from_the_last_answer_needs_fewer_iterations():
    system, _, tuner = program()
    _, _, log = loop(system, tuner, 2.0)
    assert log[1:, 3].mean() < log[0, 3]


def test_a_tank_pays_for_the_tuning_and_the_dampers_refill_it_while_the_mass_moves():
    system, _, tuner = program(level=0.2)
    ctrl, plant, log = loop(system, tuner, 0.1, level=0.2)
    first = tuner.result.q[-1, 0]  # where the first answer, all 0.2 J buys, would rest
    assert first < 0.45 and ctrl.fraction == pytest.approx(1.0)  # paid whole
    system, _, tuner = program(level=0.2)
    ctrl, plant, log = loop(system, tuner, 8.0, level=0.2)
    assert ctrl.level >= -1e-9 and log[:, 2].max() <= 0.2 + 1e-6
    # the dampers refill it while the mass moves, and later answers take it farther; at rest
    # nothing refills it, so it stops short of the target: the tank keeps the loop passive
    assert first + 0.03 < plant.q[0] < 0.5


def test_it_needs_a_quasistatic_path():
    system, _ = held()
    problem = opt.Problem(system)
    problem.add(opt.Shooting([0.0], 1.0, 11, steps=[GOAL]))
    with pytest.raises(ValueError, match="QuasiStatic"):
        opt.Retuner(problem)


def test_an_answer_made_in_a_thread_is_applied_when_it_is_polled(monkeypatch):
    system, problem, tuner = program()
    controller, plant = ready(system)
    gate, solve = threading.Event(), problem.solve

    def held_back(*args, **kwargs):
        gate.wait(5.0)
        return solve(*args, **kwargs)

    monkeypatch.setattr(problem, "solve", held_back)
    assert tuner.poll(controller) is None  # nothing started
    assert tuner.start(controller, plant.q) is True
    assert tuner.busy and tuner.start(controller, plant.q) is False  # one at a time
    assert tuner.poll(controller) is None and controller.live_params()[GOAL] == 0.0
    gate.set()
    tuner._thread.join()
    jump = tuner.poll(controller)
    assert isinstance(jump, float) and tuner.applied
    np.testing.assert_allclose(controller.live_params()[GOAL], tuner.result.steps[GOAL][0])
    assert tuner.poll(controller) is None  # applied once
    assert tuner.start(controller, plant.q) is True  # and the next can start
    tuner._thread.join()


def test_the_solver_is_created_with_the_retuner_not_in_the_thread():
    system, problem, tuner = program()
    kept = problem._solver
    assert kept is not None  # CasADi is not safe to build a solver in a second thread
    controller, plant = ready(system)
    tuner.start(controller, plant.q)
    tuner._thread.join()
    assert problem._solver is kept


def test_a_solve_that_fails_in_the_thread_fails_in_the_control_loop(monkeypatch):
    system, problem, tuner = program()
    controller, plant = ready(system)

    def broken(*args, **kwargs):
        raise RuntimeError("no answer")

    monkeypatch.setattr(problem, "solve", broken)
    tuner.start(controller, plant.q)
    tuner._thread.join()
    with pytest.raises(RuntimeError, match="no answer"):
        tuner.poll(controller)
    assert tuner.poll(controller) is None and not tuner.busy


def test_a_reset_drops_the_answer_that_is_being_made(monkeypatch):
    system, problem, tuner = program()
    controller, plant = ready(system)
    gate, solve = threading.Event(), problem.solve

    def held_back(*args, **kwargs):
        gate.wait(5.0)
        return solve(*args, **kwargs)

    monkeypatch.setattr(problem, "solve", held_back)
    assert tuner.start(controller, plant.q)
    tuner.reset()
    gate.set()
    tuner._thread.join()
    assert tuner._warm is None and tuner.result is None  # the answer of the past is dropped
    assert tuner.poll(controller) is None and controller.live_params()[GOAL] == 0.0


def test_an_answer_that_did_not_converge_is_not_applied_and_the_last_good_one_stays_the_start():
    system, problem, tuner = program()
    controller, plant = ready(system)
    tuner.step(controller, plant.q)
    assert tuner.applied and tuner._warm is not None
    good = tuner._warm
    calls = []
    controller.set = lambda *args, **kwargs: calls.append(args) or 0.0
    problem.options["ipopt.max_iter"] = 1  # a solve that stops far from a solution
    assert tuner.step(controller, [0.3], {"reach.target": [-0.5]}) == 0.0
    assert not tuner.applied and not tuner.result.converged and not calls
    assert tuner._warm is good  # the next solve starts from the last answer that converged


def test_a_solver_that_leaves_no_status_is_a_failed_solve_not_applied(monkeypatch):
    system, problem, tuner = program()
    controller, plant = ready(system)
    solver = problem._solver

    class Silent:  # CasADi's sqpmethod after some failed QPs: a solution, but no status
        def __call__(self, **kwargs):
            return solver(**kwargs)

        def stats(self):
            raise RuntimeError("basic_string: construction from null is not valid")

    monkeypatch.setattr(problem, "_solver_for", lambda *args: Silent())
    assert tuner.step(controller, plant.q) == 0.0
    assert tuner.result.status == "Solver_Error" and not tuner.applied
