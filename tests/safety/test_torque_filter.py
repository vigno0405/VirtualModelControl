"""The torque filter: optimality of its small program, closed forms on one joint, whole robots."""

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety
from virtualmodelcontrol.robots import franka, helyx, planar
from virtualmodelcontrol.safety.nearest import nearest

INERTIA = 0.5  # of the one joint below [kg m²]


def joint(damping=0.0):
    """One turning joint with an inertia, and no weight."""
    chain = vmc.models.SerialChain(
        ["revolute"], axes=[[0, 0, 1.0]], points=[[0, 0, 0.0]], sites={"tip": (1, [1.0, 0, 0])}
    )
    robot = vmc.Mechanism("joint", model=chain)
    robot.add("inertia", vmc.Inertance(robot.joint(0), INERTIA))
    if damping:
        robot.add("friction", vmc.LinearDamper(robot.joint(0), damping))
    return robot


def state(q, v, t=0.0):
    q, v = np.atleast_1d(np.asarray(q, float)), np.atleast_1d(np.asarray(v, float))
    return vmc.Signals(t, motor_position=q, motor_velocity=v, q=q, v=v)


@pytest.mark.parametrize("m", [1, 5, 40])
def test_the_program_is_solved_to_its_optimality_conditions(m):
    rng, n, penalty = np.random.default_rng(m), 6, 1e6
    for _ in range(100):
        root = rng.normal(size=(n, n))
        metric = root @ root.T + 0.01 * np.eye(n)
        A = rng.normal(size=(m, n)) * 10 ** rng.uniform(-1, 1, (m, 1))
        limit = np.where(rng.random(n) < 0.7, 1.0, np.inf)
        x0 = rng.normal(size=n)
        b = A @ rng.uniform(-1.0, 1.0, n) + rng.normal(size=m) - 1.0
        x, force, held, solved = nearest(x0, A, b, metric, -limit, limit, 1 / penalty)
        assert solved
        slack = force / penalty
        assert np.all(np.abs(x) <= limit)
        assert np.all(force >= 0.0)
        assert np.all(A @ x + slack >= b - 1e-6 * (1 + slack.max()))
        assert np.abs(force * (A @ x + slack - b)).max() < 1e-5 * (1 + force.max()) ** 2
        pull = np.linalg.solve(metric, x - x0) - A.T @ force  # what only the limits explain
        size = 1.0 + np.abs(A.T @ force).max()
        assert np.abs(pull[np.abs(x) < limit]).max(initial=0.0) < 1e-6 * size
        assert np.all(pull[x == limit] < 1e-6 * size)
        assert np.all(pull[x == -limit] > -1e-6 * size)
        again = nearest(x0, A, b, metric, -limit, limit, 1 / penalty, start=held)
        np.testing.assert_allclose(again.x, x, atol=1e-6 * size)


def test_one_joint_brakes_as_the_formula_says():
    decay, top = 8.0, 1.0
    barrier = safety.Barrier(joint().joint(0), maximum=top, decay=decay)
    stage = safety.TorqueFilter(joint(), {"top": barrier})
    for q, v, u in ((0.5, 2.0, 3.0), (0.9, 0.1, 5.0), (0.99, 1.5, -1.0), (1.1, 0.0, 0.0)):
        most = INERTIA * (decay**2 * (top - q) - 2 * decay * v)
        out = stage(np.array([u]), state(q, v))
        assert out[0] == pytest.approx(min(u, most), abs=1e-4)
        if u > most:
            assert stage.status.force["top"] == pytest.approx(u - most, rel=1e-4)
            assert stage.status.power == pytest.approx((most - u) * v, abs=1e-3)


def test_torques_that_keep_the_barriers_pass_unchanged():
    robot = joint()
    stage = safety.TorqueFilter(robot, {"top": safety.Barrier(robot.joint(0), maximum=1.0)})
    u = np.array([0.1234567])
    assert stage(u, state(0.0, 0.0)) is u
    assert stage.status == safety.TorqueFilterStatus()


def test_a_rate_is_kept_and_reached_smoothly():
    robot = joint(damping=0.2)
    stage = safety.TorqueFilter(
        robot, {"speed": safety.SpeedBarrier(robot.joint(0), -1.0, 1.0, decay=5.0)}
    )
    push = np.array([4.0])
    for v in (0.0, 0.5, 0.99):
        out = stage(push, state(0.0, v))
        assert out[0] == pytest.approx(min(4.0, INERTIA * 5.0 * (1.0 - v) + 0.2 * v), abs=1e-4)
    assert stage(-push, state(0.0, -1.0))[0] == pytest.approx(-0.2, abs=1e-4)


def test_a_moving_bound_is_met_with_its_speed_and_time_starts_at_the_reset():
    robot = joint()
    wall = vmc.Custom(lambda q, t: 1.0 - 0.3 * t - q, [robot.joint(0), vmc.Time()], dim=1)
    stage = safety.TorqueFilter(robot, {"wall": safety.Barrier(wall, 0.0, decay=6.0)})
    push = np.array([10.0])
    for start in (0.0, 7.0):
        stage.reset()
        for t in (0.0, 0.5):
            q, v = 0.6, 0.2
            most = INERTIA * (36.0 * (1.0 - 0.3 * t - q) + 12.0 * (-0.3 - v))
            assert stage(push, state(q, v, start + t))[0] == pytest.approx(most, abs=1e-4)


def test_limits_hold_and_the_status_tells_what_they_cost():
    robot = joint()
    barrier = safety.Barrier(robot.joint(0), maximum=1.0, decay=10.0)
    stage = safety.TorqueFilter(robot, {"top": barrier}, torque_limit=2.0)
    out = stage(np.array([1.0]), state(0.95, 3.0))  # stopping needs 27.5 N m
    np.testing.assert_array_equal(out, [-2.0])
    assert stage.status.limited
    missed = 2 * 10 * 3.0 - 100 * 0.05 - 2.0 / INERTIA
    assert stage.status.slack["top"] == pytest.approx(missed, rel=1e-6)
    # without a barrier in the way, a command above the limit is clipped
    np.testing.assert_array_equal(stage(np.array([5.0]), state(-3.0, 0.0)), [2.0])


class StopBarrier(safety.Barrier):
    """Keeps the speed low enough to stop before ``maximum`` at a rate of ``slowing``."""

    def __init__(self, coord, maximum, slowing, *, decay=safety.barriers.DECAY):
        super().__init__(coord, maximum=maximum, decay=decay)
        self.slowing = self._param("slowing", slowing, unit="rad/s²", scope="episode")

    def margin(self, ctx, y, yd):
        room = ca.fmax(self.bounded(ctx, y), 0.0)
        return ca.sqrt(2 * ctx.param(self.slowing) * room + 1e-9) - yd


def test_a_new_kind_of_barrier_is_one_method():
    robot = joint()
    stage = safety.TorqueFilter(robot, {"stop": StopBarrier(robot.joint(0), 1.0, 4.0)})
    plant = vmc.sim.ModelPlant(robot)
    top, brake = 0.0, 0.0
    for _ in range(2000):
        before = plant.v[0]
        meas = plant.read()
        plant.write(vmc.Signals(plant.t, motor_torque=stage(np.array([3.0]), meas)))
        plant.advance(1e-3)
        top, brake = max(top, plant.q[0]), min(brake, (plant.v[0] - before) / 1e-3)
    assert 0.9 < top < 1.0 + 1e-3
    assert -4.5 < brake < -3.5


def reach(robot, goal):
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.TanhSpring(robot.point("flange") - goal, 600.0, 60.0))
    damping = [8, 8, 8, 8, 1, 0.5, 0.02]
    ctrl.add("damp", vmc.LinearDamper(robot.joint(slice(None)), damping))
    ctrl.add("gravity", vmc.GravityCompensation(robot))
    return vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))


def test_the_arm_keeps_every_limit_where_the_controller_alone_breaks_them():
    robot, center = franka.arm(), [0.45, 0.0, 0.45]
    ball = safety.clearance(
        robot, franka.link_points(), lambda p: vmc.SphereDistance(p, center, 0.12)
    )
    stage = safety.TorqueFilter(
        robot,
        {
            "joints": safety.joint_limits(robot),
            "speeds": safety.speed_limits(robot),
            "ball": safety.Barrier(ball, minimum=0.0),
        },
    )
    goal = vmc.Ref("goal", value=[0.5, 0.0, 0.5])
    compiled = reach(robot, goal)
    rng = np.random.default_rng(1)
    goals = np.c_[rng.uniform(-0.8, 0.8, (8, 2)), rng.uniform(-0.2, 1.1, 8)]
    lowest = {}
    for name, output in (("alone", []), ("filtered", [stage])):
        controller = vmc.VMCController(compiled, output)
        plant = vmc.sim.ModelPlant(robot, q0=franka.HOME)
        worst = dict.fromkeys(stage.barriers, np.inf)
        for i in range(3000):
            if i % 500 == 0:
                controller.set({"ctrl.reach.goal": goals[i // 500]})
            u = controller.step(plant.t, plant.read())["motor_torque"]
            if output:
                assert np.all(np.abs(u) <= robot.params["limits.torque"].value)
                assert stage.status.solved
            plant.write(vmc.Signals(plant.t, motor_torque=u))
            plant.advance(1e-3)
            for key, h in stage.margins(plant.q, plant.v).items():
                worst[key] = min(worst[key], h.min())
        lowest[name] = worst
    assert lowest["alone"]["joints"] < -0.1
    assert lowest["alone"]["speeds"] < -1.0
    assert lowest["alone"]["ball"] < -0.02
    assert lowest["filtered"]["joints"] > -5e-3
    assert lowest["filtered"]["speeds"] > -0.1
    assert lowest["filtered"]["ball"] > -5e-4


def test_a_barrier_only_takes_energy_from_a_robot_that_approaches_it():
    robot = franka.arm()
    height = safety.Barrier(robot.point("flange")[2], minimum=0.55)
    stage = safety.TorqueFilter(robot, {"floor": height})
    rng = np.random.default_rng(2)
    seen = 0
    for _ in range(200):
        q = np.array(franka.HOME) + rng.normal(size=7) * 0.1
        v = rng.normal(size=7) * 0.3
        stage(rng.normal(size=7), state(q, v))
        if stage.status.force and not stage.status.limited:
            seen += 1
            down = vmc.Kinematics(robot).jacobian(q, "flange")[2] @ v
            force = stage.status.force["floor"]
            assert stage.status.power == pytest.approx(force * down, rel=1e-6, abs=1e-9)
        if seen > 20:
            break
    assert seen > 20


def test_a_robot_driven_by_tendons():
    robot = helyx.add_dynamics(helyx.arm("145-145-145"))
    tip = robot.point(s=1.0)
    wall = safety.Barrier(tip[0], maximum=0.05, decay=10.0)
    stage = safety.TorqueFilter(robot, {"wall": wall}, step=1 / 330)
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.TanhSpring(tip - [0.15, 0.0, 0.40], 100.0, 1.0))
    ctrl.add("damp", vmc.LinearDamper(tip, 5.0))
    ctrl.add("gravity", vmc.GravityCompensation(robot))
    compiled = vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))
    kin, last = vmc.Kinematics(robot), {}
    for name, output in (("alone", []), ("filtered", [stage])):
        log = vmc.sim.run(
            vmc.sim.ModelPlant(robot),
            vmc.VMCController(compiled, output),
            vmc.sim.SimClock(1 / 330),
            1.0,
        )
        last[name] = max(kin.position(q, 1.0)[0] for q in log.arrays()["q"][::5])
    assert last["alone"] > 0.06
    assert 0.045 < last["filtered"] < 0.0505


def test_a_robot_with_fewer_motors_reads_the_state():
    robot = planar.add_dynamics(planar.arm())
    n = robot.space.nv
    stage = safety.TorqueFilter(
        robot, {"first": safety.SpeedBarrier(robot.joint(0), -1.0, 1.0, decay=5.0)}
    )
    q, v = np.zeros(n), np.zeros(n)
    v[0] = 2.0  # too fast: only a push back is right
    n_u = robot.actuation.motor_sizes(robot.space)[1]
    out = stage(np.zeros(n_u), vmc.Signals(0.0, q=q, v=v))
    A, b = stage.rows(q, v)
    assert out.shape == (n_u,)
    assert np.all(A @ out >= b - 1e-3)


def test_live_numbers_change_while_it_runs():
    robot = joint()
    barriers = {"top": safety.Barrier(robot.joint(0), maximum=1.0)}
    stage = safety.TorqueFilter(robot, barriers, runtime=["safety.top.maximum"])
    push, here = np.array([50.0]), state(0.5, 0.0)
    before = stage(push, here)[0]
    stage.set({"safety.top.maximum": 0.7})
    assert stage(push, here)[0] == pytest.approx(before * 0.2 / 0.5, rel=1e-4)
    with pytest.raises(KeyError, match="not a live Param"):
        stage.set({"safety.top.decay": 3.0})
    with pytest.raises(ValueError, match="1 entries"):
        stage.set({"safety.top.maximum": [1.0, 2.0]})


def test_what_a_filter_cannot_use_says_why():
    robot = joint()
    floor = safety.Barrier(robot.joint(0), minimum=0.0)
    with pytest.raises(ValueError, match="at least one barrier"):
        safety.TorqueFilter(robot, {})
    with pytest.raises(TypeError, match="'reach' is not a barrier"):
        safety.TorqueFilter(robot, {"reach": vmc.LinearSpring(robot.joint(0), 1.0)})
    with pytest.raises(ValueError, match="needs a finite minimum or maximum"):
        safety.TorqueFilter(robot, {"none": safety.Barrier(robot.joint(0), maximum=np.inf)})
    with pytest.raises(ValueError, match="entries, got 2"):
        safety.Barrier(robot.joint(0), minimum=[0.0, 1.0])
    with pytest.raises(ValueError, match="torque limits are positive"):
        safety.TorqueFilter(robot, {"floor": floor}, torque_limit=-1.0)
    with pytest.raises(ValueError, match="no Param 'limits"):
        safety.joint_limits(robot)
    massless = vmc.Mechanism("massless", model=robot.model)
    with pytest.raises(ValueError, match="move no mass"):
        safety.TorqueFilter(massless, {"floor": floor})
    stage = safety.TorqueFilter(robot, {"floor": floor})
    with pytest.raises(ValueError, match="state holds NaN"):
        stage(np.zeros(1), state(np.nan, 0.0))
    with pytest.raises(ValueError, match="command holds NaN"):
        stage(np.array([np.nan]), state(0.0, 0.0))


def test_a_barrier_in_a_controller_is_refused():
    robot = joint()
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("floor", safety.Barrier(robot.joint(0), minimum=0.0))
    with pytest.raises(NotImplementedError, match="Barrier defines no force"):
        vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))
