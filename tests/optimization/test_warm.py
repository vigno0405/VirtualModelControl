"""Where a quasi-static solve starts: the rolled-out path, the references of the tuned Params, and
the Retuner's seed and warm start."""

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol import optimization as opt
from virtualmodelcontrol.models import JointSpace

GOAL = "ctrl.spring.goal"


def held(bump=0.0):
    """A mass held by its own spring, pulled by a TanH spring to a goal Param; ``bump`` [N/m] is
    a Gaussian hill at 0.3 m on the way."""
    robot = vmc.Mechanism("robot", model=JointSpace(1, unit="m"))
    x = robot.joint(0)
    robot.add("mass", vmc.Inertance(x, 0.2))
    robot.add("friction", vmc.LinearDamper(x, 1.0))
    robot.add("stiff", vmc.LinearSpring(x, 2.0))
    if bump:
        robot.add("bump", vmc.GaussianSpring(x - 0.3, bump, 0.1))
    ref = vmc.Ref("goal", 1, vmc.Param("goal", [0.0], bounds=(-1.0, 3.0), scope="stage"))
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("spring", vmc.TanhSpring(x - ref, 4.0, 3.0))
    ctrl.add("damper", vmc.LinearDamper(x, 1.0))
    return vmc.VirtualMechanismSystem(robot, ctrl), x


def program(guess="rollout", bump=0.0):
    system, x = held(bump)
    problem = opt.Problem(system, solver="ipopt-exact")
    path = problem.add(opt.QuasiStatic([0.0], 2.0, 11, steps=[GOAL], guess=guess))
    problem.add(opt.Cost(x - vmc.Ref("target", 1, [0.5]), 1.0, t_from=path.horizon, name="reach"))
    problem.add(opt.Change(1e-4))
    problem.parameter("reach.target", "quasistatic.q0", GOAL)
    return system, problem


def violation(problem, x0, references):
    """The largest violation of each constraint of the program at ``x0``."""
    nlp = problem.build()
    _, p = problem._references(nlp, references)
    g = np.array(ca.Function("g", [nlp.x, nlp.p], [nlp.g])(x0, p)).ravel()
    out = np.maximum(nlp.lbg - g, g - nlp.ubg)
    return {name: float(out[where].max()) for name, where in nlp.constraints.items()}


def test_a_cold_solve_starts_from_a_path_that_balances_the_forces():
    refs = {"quasistatic.q0": [0.2], GOAL: [1.5]}
    _, rolled = program(bump=8.0)
    found = violation(rolled, rolled.initial_guess(None, refs), refs)
    assert max(found["start"], found["path"], found["balance"]) < 1e-8
    _, still = program("rest", bump=8.0)
    assert violation(still, still.initial_guess(None, refs), refs)["balance"] > 0.1
    q = still.build().variables.value(still.initial_guess(None, refs), "q")
    np.testing.assert_allclose(q, 0.2)  # every node where the robot is now


def test_a_tuned_param_starts_at_its_reference_unless_the_warm_start_gives_it():
    _, problem = program()
    nlp = problem.build()

    def goal(x0):
        return nlp.variables.value(x0, f"step:{GOAL}")

    assert goal(problem.initial_guess(None, {GOAL: [0.7]})) == pytest.approx(0.7)
    assert goal(problem.initial_guess()) == pytest.approx(0.0)  # its value when it was built
    warm = {"steps": {GOAL: np.array([[0.9]])}}
    assert goal(problem.initial_guess(warm, {GOAL: [0.7]})) == pytest.approx(0.9)


def test_a_seeded_retuner_gives_the_seed_at_its_first_step():
    system, problem = program()
    refs = {"reach.target": [0.5], "quasistatic.q0": [0.0], GOAL: [0.0]}
    best = problem.solve(refs)
    assert best.converged
    tuner = opt.Retuner(problem)
    controller = vmc.VMCController(vmc.compile(system))
    tuner.reset(warm=best)
    tuner.step(controller, [0.0], {"reach.target": [0.5]})
    np.testing.assert_allclose(tuner.result.steps[GOAL], best.steps[GOAL], atol=1e-6)
    with pytest.raises(ValueError, match="nodes"):
        tuner.reset(warm={"q": np.zeros((5, 1))})


def test_the_retuners_warm_start_starts_where_the_robot_is():
    system, problem = program()
    seen = []
    solve = problem.solve

    def watched(references, warm_start=None, **kwargs):
        seen.append((dict(references), warm_start))
        return solve(references, warm_start, **kwargs)

    problem.solve = watched
    controller = vmc.VMCController(vmc.compile(system))
    for warm in ("rollout", "last"):
        tuner = opt.Retuner(problem, warm=warm)
        tuner.step(controller, [0.0], {"reach.target": [0.5]})
        tuner.step(controller, [0.25], {"reach.target": [0.5]})  # the robot is not where predicted
        refs, start = seen[-1]
        found = violation(problem, problem.initial_guess(start, refs), refs)
        if warm == "rollout":
            assert max(found["start"], found["balance"]) < 1e-8
        else:
            assert found["start"] > 0.2
    with pytest.raises(ValueError, match="rollout"):
        opt.Retuner(program("rest")[1])
