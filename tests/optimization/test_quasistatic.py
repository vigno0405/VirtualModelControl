"""QuasiStatic: the closed loop without inertia, a path of balanced forces from q0 to rest."""

import numpy as np
import pytest

import virtualmodelcontrol as vmc
from small_plan import DAMPING, FRICTION, STIFFNESS, mass_spring
from virtualmodelcontrol import optimization as opt
from virtualmodelcontrol.models import JointSpace
from virtualmodelcontrol.robots import planar

GOAL = "ctrl.spring.goal"


def held(stiffness=2.0, mass=1.0, friction=1.0, damper=1.0, goal=0.0, bump=0.0):
    """A mass on a line held by its own spring, pulled by a TanH spring (cap 3 N) to a goal that
    is a Param; ``bump`` [N/m] adds a Gaussian hill at 0, which makes two rest poses."""
    robot = vmc.Mechanism("robot", model=JointSpace(1, unit="m"))
    x = robot.joint(0)
    robot.add("mass", vmc.Inertance(x, mass))
    robot.add("friction", vmc.LinearDamper(x, friction))
    robot.add("stiff", vmc.LinearSpring(x, stiffness))
    if bump:
        robot.add("bump", vmc.GaussianSpring(x, bump, 0.3))
    ref = vmc.Ref("goal", 1, vmc.Param("goal", [goal], bounds=(-1.0, 3.0), scope="stage"))
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("spring", vmc.TanhSpring(x - ref, 4.0, 3.0))
    if damper:
        ctrl.add("damper", vmc.LinearDamper(x, damper))
    return vmc.VirtualMechanismSystem(robot, ctrl), x


def path_of(system, q0, horizon=2.0, nodes=11, **kwargs):
    problem = opt.Problem(system, solver="ipopt-exact")
    path = problem.add(opt.QuasiStatic(q0, horizon, nodes, **kwargs))
    return problem, path, problem.solve()


def test_the_path_of_a_damped_spring_is_backward_euler_then_one_long_step_to_rest():
    system, _, _ = mass_spring(goal=1.0)
    _, path, result = path_of(system, [0.0])
    assert result.converged and path.rest_time == pytest.approx(22.0)
    np.testing.assert_allclose(result.t, [*np.arange(11) * 0.2, 22.0])
    assert result.horizon == pytest.approx(2.0)
    damping, x = FRICTION + DAMPING, [0.0]
    for step in np.diff(result.t):  # d (x_k - x_(k-1)) / h = K (1 - x_k)
        x.append((damping / step * x[-1] + STIFFNESS) / (damping / step + STIFFNESS))
    np.testing.assert_allclose(result.q.ravel(), x, atol=1e-10)
    assert result.v[0, 0] == pytest.approx(STIFFNESS / damping)  # the start balances too
    assert not result.a.any() and result.u.shape == (12, 1)
    _, _, short = path_of(system, [0.0], rest=None)
    assert short.q.shape == (11, 1) and short.t[-1] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="no rest node"):
        _ = opt.QuasiStatic([0.0], 2.0, 11, rest=None).rest_time


def test_the_rest_node_comes_to_the_equilibrium_as_its_step_grows():
    system, _ = held(goal=1.0)
    problem = opt.Problem(system, solver="ipopt-exact")
    problem.add(opt.Equilibrium([0.0]))
    rest = problem.solve().q[0, 0]
    gaps = [abs(path_of(system, [0.0], rest=r)[2].q[-1, 0] - rest) for r in (1.0, 10.0, 1e4)]
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-6


@pytest.mark.parametrize("start", [0.2, -0.2])
def test_the_rest_node_lands_in_the_well_the_path_is_in(start):
    system, _ = held(bump=10.0)  # a hill at 0 between two wells
    _, _, result = path_of(system, [start])
    problem = opt.Problem(system, solver="ipopt-exact")
    problem.add(opt.Equilibrium([np.sign(start) * 0.5]))
    well = problem.solve().q[0, 0]
    assert abs(well) > 0.3 and result.q[-1, 0] == pytest.approx(well, abs=1e-4)
    assert np.all(np.diff(result.q[:, 0]) * np.sign(start) > 0)  # it slides down, one way


def test_the_path_is_the_motion_when_damping_rules_and_less_so_when_inertia_does():
    def gap(mass, friction):
        system, _ = held(goal=1.0, mass=mass, friction=friction, damper=0.0)
        _, _, result = path_of(system, [0.0], horizon=1.0, nodes=21, rest=None)
        plant = vmc.sim.ModelPlant(system.robot, q0=[0.0])
        controller = vmc.VMCController(vmc.compile(system))
        controller.reset(0.0, plant.read())
        moved = [plant.q[0]]
        for t in result.t[1:]:
            while plant.t < t - 1e-9:
                plant.write(controller.step(plant.t, plant.read()))
                plant.advance(1e-3)
            moved.append(plant.q[0])
        return np.max(np.abs(result.q[:, 0] - moved))

    slow, quick = gap(mass=0.01, friction=20.0), gap(mass=1.0, friction=1.0)
    assert slow < 0.01 < quick


def test_a_coordinate_without_damping_is_refused_and_a_virtual_damper_is_enough():
    system, _ = held(friction=0.0, damper=0.0)
    with pytest.raises(ValueError, match="damping on every coordinate"):
        path_of(system, [0.0])
    system, _ = held(friction=0.0, damper=1.0)  # the controller's damper damps it
    assert path_of(system, [0.0])[2].converged


def test_a_controller_with_virtual_states_is_refused():
    system, x, _ = mass_spring()
    ctrl = vmc.Mechanism("ctrl")
    z = ctrl.add_state("z", 1, unit="m")
    ctrl.add("mass", vmc.Inertance(z, 0.5))
    ctrl.add("link", vmc.LinearSpring(x - z, 5.0))
    ctrl.add("damper", vmc.LinearDamper(z, 1.0))
    with pytest.raises(ValueError, match="virtual states"):
        path_of(vmc.VirtualMechanismSystem(system.robot, ctrl), [0.0])


def test_a_goal_is_tuned_so_the_robot_rests_at_the_target_within_the_bounds_on_the_path():
    system, x = held()
    problem = opt.Problem(system, solver="ipopt-exact")
    path = problem.add(opt.QuasiStatic([0.0], 2.0, 11, steps=[GOAL]))
    problem.add(opt.Cost(x - 0.5, 1.0, t_from=path.rest_time, name="reach"))
    result = problem.solve()
    assert result.converged and result.steps[GOAL].shape == (1, 1)
    assert result.q[-1, 0] == pytest.approx(0.5, abs=1e-6)
    # 2 x = 3 tanh(4 (g - x) / 3) at rest, up to the damping of the long last step
    assert result.steps[GOAL][0, 0] == pytest.approx(0.5 + 0.75 * np.arctanh(1.0 / 3.0), abs=1e-3)
    problem.add(opt.Bound(x, upper=0.4, name="wall"))
    walled = problem.solve()
    assert walled.converged and walled.q[1:, 0].max() <= 0.4 + 1e-7
    assert walled.q[-1, 0] == pytest.approx(0.4, abs=1e-5)


def test_change_picks_of_the_goals_that_rest_at_the_target_the_ones_closest_to_now():
    robot = vmc.Mechanism("robot", model=JointSpace(1, unit="m"))
    x = robot.joint(0)
    robot.add("mass", vmc.Inertance(x, 1.0))
    robot.add("friction", vmc.LinearDamper(x, 1.0))
    ctrl = vmc.Mechanism("ctrl")
    for name, now in (("a", 0.2), ("b", -0.6)):
        goal = vmc.Param("goal", [now], bounds=(-2.0, 2.0), scope="stage")
        ctrl.add(name, vmc.LinearSpring(x - vmc.Ref("goal", 1, goal), 3.0))
    system = vmc.VirtualMechanismSystem(robot, ctrl)
    problem = opt.Problem(system, solver="ipopt-exact")
    path = problem.add(opt.QuasiStatic([0.0], 1.0, 6, steps=["ctrl.*.goal"]))
    problem.add(opt.Cost(x - 0.5, 100.0, t_from=path.rest_time, name="reach"))
    problem.add(opt.Change(1e-4))
    result = problem.solve()
    # the rest is the mean of the goals: both move by the same 0.7 to make it 0.5
    assert result.steps["ctrl.a.goal"][0, 0] == pytest.approx(0.9, abs=1e-3)
    assert result.steps["ctrl.b.goal"][0, 0] == pytest.approx(0.1, abs=1e-3)
    assert result.costs["change"] == pytest.approx(1e-4 * 2 * 0.7**2, rel=1e-2)
    with pytest.raises(ValueError, match="no Param that steps"):
        problem.add(opt.Change(1.0, "ctrl.*.stiffness", name="other"))
        problem.solve()


def test_change_needs_params_that_step():
    system, _ = held()
    problem = opt.Problem(system)
    problem.add(opt.QuasiStatic([0.0], 1.0, 6))
    problem.add(opt.Change(1.0))
    with pytest.raises(ValueError, match="needs Params that step"):
        problem.solve()


def test_the_tank_budget_of_a_path_is_the_jump_that_the_tank_pays():
    def tuned(level):
        system, x = held()
        problem = opt.Problem(system, solver="ipopt-exact")
        path = problem.add(opt.QuasiStatic([0.0], 2.0, 11, steps=[GOAL]))
        problem.add(opt.Cost(x - 0.5, 1.0, t_from=path.rest_time, name="reach"))
        problem.add(opt.TankBudget(level))
        result = problem.solve()
        tank = vmc.control.Tank(vmc.VMCController(vmc.compile(system)), level, level)
        tank.reset(0.0, vmc.Signals(0.0, motor_position=[0.0], motor_velocity=[0.0]))
        jump = result.apply(tank, 0)
        return result, tank, jump

    rich, tank, jump = tuned(10.0)
    assert tank.fraction == 1.0 and tank.level == pytest.approx(10.0 - jump)
    assert rich.q[-1, 0] == pytest.approx(0.5, abs=1e-5)  # enough to reach
    poor, tank, jump = tuned(0.05)
    assert tank.fraction == pytest.approx(1.0) and tank.level == pytest.approx(0.0, abs=1e-5)
    assert jump == pytest.approx(0.05, rel=1e-4) and poor.q[-1, 0] < 0.4  # all it could buy


def test_the_forces_are_the_residual_without_inertia_and_velocity_squared_terms():
    arm = planar.arm()  # joints 1 and 3 driven, joint 2 passive
    dynamics = vmc.compile_dynamics(arm)
    rng = np.random.default_rng(3)
    q, v, u = rng.normal(size=3), rng.normal(size=3), rng.normal(size=2)
    p, zero = dynamics.live_values(), np.zeros(3)

    def gap(rate):
        forces = np.array(dynamics.forces(q, rate, u, p, 0.0)).ravel()
        return forces + np.array(dynamics.residual(q, rate, zero, u, p, 0.0)).ravel()

    np.testing.assert_allclose(gap(zero), 0.0, atol=1e-12)
    assert np.abs(gap(v)).max() > 1e-3  # a moving arm's velocity terms are left out
    np.testing.assert_allclose(gap(2.0 * v), 4.0 * gap(v), rtol=1e-9, atol=1e-12)


def test_the_mpc_of_versions_before_2_1_0_is_gone():
    assert not hasattr(opt, "MPC")
