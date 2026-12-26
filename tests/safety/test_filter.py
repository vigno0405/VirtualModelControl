"""The safety filter: closed forms on one joint, what it may change, and whole robots."""

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from virtualmodelcontrol import safety
from virtualmodelcontrol.control import Schedule, ScheduledController, StateController, Tank
from virtualmodelcontrol.robots import franka, helyx, planar

INERTIA, STIFFNESS, DAMPING = 0.5, 3.0, 0.4  # of the one joint below [kg m², N m/rad, N m s/rad]
STRENGTH = "ctrl.push.strength"


def joint():
    """One turning joint with an inertia, and no weight."""
    chain = vmc.models.SerialChain(
        ["revolute"], axes=[[0, 0, 1.0]], points=[[0, 0, 0.0]], sites={"tip": (1, [1.0, 0, 0])}
    )
    robot = vmc.Mechanism("joint", model=chain)
    robot.add("inertia", vmc.Inertance(robot.joint(0), INERTIA))
    return robot


def spring(goal=2.0):
    """The joint pulled to its goal by a spring, with a gate on the spring, a damper and a push
    that starts at zero: every one of their Params is live."""
    robot = joint()
    q, gate = robot.joint(0), vmc.Param("gate", 1.0, bounds=(0.0, 1.0), scope="stage")
    ctrl = vmc.Mechanism("ctrl")
    pull = vmc.LinearSpring(q - vmc.Ref("goal", value=[goal], unit="rad"), STIFFNESS)
    ctrl.add("pull", vmc.Gated(pull, gate))
    ctrl.add("damp", vmc.LinearDamper(q, DAMPING))
    ctrl.add("motor", vmc.ForceSource(q, vmc.Param("force", [0.0], unit="N*m", scope="stage")))
    return robot, vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl), runtime=["ctrl.*"])


def state(q, v, t=0.0):
    q, v = np.atleast_1d(np.asarray(q, float)), np.atleast_1d(np.asarray(v, float))
    return vmc.Signals(t, motor_position=q, motor_velocity=v, q=q, v=v)


def sent(controller, q, v):
    controller.reset(0.0)
    return float(controller.step(0.0, state(q, v))["motor_torque"][0])


def nominal(q, v):
    return STIFFNESS * (2.0 - q) - DAMPING * v


@pytest.mark.parametrize(
    "tune", ["ctrl.pull.goal", "ctrl.motor.force", "ctrl.pull.stiffness", "ctrl.damp.damping"]
)
def test_one_joint_brakes_as_the_formula_says_whatever_the_filter_may_change(tune):
    robot, law = spring()
    decay = 8.0
    top = safety.Barrier(robot.joint(0), maximum=1.0, decay=decay)
    controller = safety.SafetyFilter(vmc.VMCController(law), {"top": top}, [tune])
    for q, v in ((0.0, 0.0), (0.7, 0.3), (0.8, 0.5)):
        most = INERTIA * (decay**2 * (1.0 - q) - 2 * decay * v)
        assert sent(controller, q, v) == pytest.approx(min(nominal(q, v), most), abs=1e-5)
        assert controller.status.holding == (["top"] if nominal(q, v) > most else [])
        assert not controller.status.missed and controller.status.solved


def test_nothing_changes_when_no_barrier_is_at_risk():
    robot, law = spring()
    top = safety.Barrier(robot.joint(0), maximum=1.0)
    alone = vmc.VMCController(law)
    controller = safety.SafetyFilter(vmc.VMCController(law), {"top": top}, "ctrl.pull.goal")
    assert sent(controller, 0.1, 0.0) == sent(alone, 0.1, 0.0)
    assert controller.status == safety.FilterStatus()
    np.testing.assert_array_equal(controller.params, alone.params)


def test_a_speed_the_kinetic_energy_and_a_torque_are_kept():
    robot, law = spring()
    q, tune = robot.joint(0), ["ctrl.motor.force"]
    v, decay = 0.9, 5.0

    def kept(barrier):
        controller = safety.SafetyFilter(vmc.VMCController(law), {"it": barrier}, tune)
        return sent(controller, 0.0, v), controller

    speed, _ = kept(safety.SpeedBarrier(q, maximum=1.0, decay=decay))
    assert speed == pytest.approx(INERTIA * decay * (1.0 - v), abs=1e-5)
    rate, _ = kept(safety.Barrier(lambda s: s.rate(q), maximum=1.0, decay=decay))
    assert rate == pytest.approx(speed, abs=1e-9)
    most = 0.25  # [J]
    energy, controller = kept(safety.Barrier(lambda s: s.kinetic, maximum=most, decay=decay))
    assert energy == pytest.approx(decay * (most - 0.5 * INERTIA * v**2) / v, abs=1e-5)
    margin = controller.margins([0.0], [v])["it"]
    assert margin == pytest.approx([most - 0.5 * INERTIA * v**2])
    torque, controller = kept(safety.Barrier(lambda s: s.torque, -2.0, 2.0))
    assert torque == pytest.approx(2.0, abs=1e-5)
    np.testing.assert_allclose(controller.margins([0.0], [v])["it"], [4.0, 0.0], atol=1e-5)


def test_the_power_that_the_changes_add_is_kept_and_reported():
    robot, law = spring()
    q, step, most = robot.joint(0), 1e-3, 40.0
    barriers = {
        "bottom": safety.Barrier(q, minimum=1.5, decay=10.0),
        "power": safety.Barrier(lambda s: s.power, maximum=most, weight=1e6),
    }
    controller = safety.SafetyFilter(
        vmc.VMCController(law), barriers, ["ctrl.pull.stiffness"], step=step
    )
    controller.reset(0.0)
    here, energies = state(1.45, 0.0), []
    for k in range(3):  # the push that is asked for costs more: the stiffness grows at full power
        controller.step(k * step, here)
        energies.append(controller.energy())
        assert controller.status.power == pytest.approx(most, rel=1e-4)
        assert controller.status.holding == ["bottom", "power"]
        assert list(controller.status.missed) == ["bottom"]
    np.testing.assert_allclose(np.diff(energies), most * step, rtol=1e-3)


def test_the_weights_decide_a_conflict():
    robot, law = spring()
    q = robot.joint(0)
    for weights in ((1.0, 1.0), (4.0, 1.0), (1.0, 9.0)):
        low, high = (  # both ask for a rate that the other forbids: 1 rad/s apart
            safety.SpeedBarrier(q, minimum=1.0, decay=5.0, weight=weights[0]),
            safety.SpeedBarrier(q, maximum=0.0, decay=5.0, weight=weights[1]),
        )
        controller = safety.SafetyFilter(
            vmc.VMCController(law), {"low": low, "high": high}, ["ctrl.motor.force"]
        )
        up, down = INERTIA * 5.0 * 1.0, 0.0
        middle = (weights[0] * up + weights[1] * down) / sum(weights)
        assert sent(controller, 0.0, 0.0) == pytest.approx(middle, rel=1e-5)
        assert controller.status.missed == pytest.approx(
            {"low": (up - middle) / INERTIA, "high": (middle - down) / INERTIA}, rel=1e-4
        )


def test_bounds_hold_and_the_status_tells_what_they_cost():
    robot, law = spring()
    top = safety.Barrier(robot.joint(0), maximum=1.0, decay=8.0)
    controller = safety.SafetyFilter(vmc.VMCController(law), {"top": top}, ["ctrl.pull.gate"])
    assert sent(controller, 0.99, 0.5) == pytest.approx(-DAMPING * 0.5, abs=1e-3)
    assert 0.0 <= controller.tuned["ctrl.pull.gate"] < 2e-4  # hardly any spring is left
    missed = 16 * 0.5 - 64 * 0.01 - DAMPING * 0.5 / INERTIA
    assert controller.status.missed["top"] == pytest.approx(missed, rel=1e-3)
    # where the tuned element has no effect at all, the filter says so and changes nothing
    law = spring()[1]
    controller = safety.SafetyFilter(vmc.VMCController(law), {"top": top}, ["ctrl.pull.stiffness"])
    controller.set({"ctrl.pull.goal": [0.99]})
    assert sent(controller, 0.99, 0.5) == pytest.approx(-DAMPING * 0.5)
    assert controller.status.holding == [] and list(controller.status.missed) == ["top"]


def test_typical_sizes_share_a_change_between_params_of_different_units():
    robot, law = spring()
    top = safety.Barrier(robot.joint(0), maximum=1.0, decay=8.0)
    moved = []
    for size in (1e-3, 1.0):
        tune = {"ctrl.motor.force": size, "ctrl.damp.damping": 1.0}
        controller = safety.SafetyFilter(vmc.VMCController(law), {"top": top}, tune)
        assert sent(controller, 0.8, 0.5) == pytest.approx(INERTIA * (64 * 0.2 - 16 * 0.5))
        moved.append(abs(float(controller.tuned["ctrl.motor.force"][0])))
    shift = nominal(0.8, 0.5) - INERTIA * (64 * 0.2 - 16 * 0.5)
    np.testing.assert_allclose(moved, [shift * 1e-6 / (1e-6 + 0.25), shift / 1.25], rtol=1e-4)


def test_an_energy_condition_stops_the_joint_and_holds_it_without_chatter():
    robot, law = spring()
    q, force = robot.joint(0), 5.0
    top = safety.Barrier(q, maximum=1.0, brake=force)
    controller = safety.SafetyFilter(vmc.VMCController(law), {"top": top}, ["ctrl.motor.force"])
    plant, path, pushes = vmc.sim.ModelPlant(robot), [], []
    controller.reset(0.0, plant.read())
    for _ in range(3000):
        plant.write(controller.step(plant.t, plant.read()))
        plant.advance(1e-3)
        path.append([plant.q[0], plant.v[0]])
        pushes.append(float(controller.tuned["ctrl.motor.force"][0]))
        assert controller.margins(plant.q, plant.v)["top"][0] > -1e-4
    q, v = np.array(path).T
    assert np.all(0.5 * INERTIA * v**2 <= force * (1.0 - q) + 1e-4)
    assert 0.999 < q[-1] < 1.0 + 1e-6 and v.max() > 1.0
    assert pushes[-1] == pytest.approx(-STIFFNESS, rel=1e-2)  # it holds the spring, at rest
    assert np.abs(np.diff(pushes)).max() < 0.2
    assert np.abs(np.diff(pushes[-1000:])).max() < 1e-3


def test_a_moving_bound_is_met_with_its_speed_and_time_starts_with_the_controller():
    robot, law = spring()
    wall = vmc.Custom(lambda q, t: 1.0 - 0.3 * t - q, [robot.joint(0), vmc.Time()], dim=1)
    barriers = {"wall": safety.Barrier(wall, 0.0, decay=6.0)}
    controller = safety.SafetyFilter(vmc.VMCController(law), barriers, ["ctrl.motor.force"])
    controller.set({"ctrl.motor.force": [10.0]})
    for start in (0.0, 7.0):
        controller.reset(start)
        for t in (0.0, 0.5):
            q, v = 0.6, 0.2
            most = INERTIA * (36.0 * (1.0 - 0.3 * t - q) + 12.0 * (-0.3 - v))
            out = controller.step(start + t, state(q, v))["motor_torque"][0]
            assert out == pytest.approx(most, abs=1e-5)


def test_the_goal_of_a_saturating_spring_takes_a_few_passes():
    robot = joint()
    q, ctrl = robot.joint(0), vmc.Mechanism("ctrl")
    ctrl.add("pull", vmc.TanhSpring(q - vmc.Ref("goal", value=[2.0], unit="rad"), 8.0, 3.0))
    law = vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))
    top = safety.Barrier(q, maximum=1.0, decay=8.0)
    controller = safety.SafetyFilter(vmc.VMCController(law), {"top": top}, ["ctrl.pull.goal"])
    plant, highest = vmc.sim.ModelPlant(robot), 0.0
    controller.reset(0.0, plant.read())
    for _ in range(2000):
        out = controller.step(plant.t, plant.read())
        most = INERTIA * (64 * (1.0 - plant.q[0]) - 16 * plant.v[0])
        assert out["motor_torque"][0] <= max(most, -3.0) + 0.05
        plant.write(out)
        plant.advance(1e-3)
        highest = max(highest, plant.q[0])
    assert 0.99 < highest < 1.0 + 1e-3
    assert controller.tuned["ctrl.pull.goal"][0] == pytest.approx(1.0, abs=0.01)


def reach(robot, gaps, sigma=0.10, **runtime):
    """A spring to a goal, joint dampers, and a repulsor that starts without strength."""
    goal = vmc.Ref("goal", value=[0.5, 0.0, 0.5])
    strength = vmc.Param(
        "strength", np.zeros(gaps.dim), unit="N/m", bounds=(0.0, 3000.0), scope="stage"
    )
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.TanhSpring(robot.point("flange") - goal, 600.0, 60.0))
    damping = [8, 8, 8, 8, 1, 0.5, 0.02]
    ctrl.add("damp", vmc.LinearDamper(robot.joint(slice(None)), damping))
    ctrl.add("gravity", vmc.GravityCompensation(robot))
    ctrl.add("push", vmc.SurfaceGaussianSpring(gaps, strength, sigma))
    return vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl), **runtime)


def ball(robot, points, radius=0.12):
    center = vmc.Param("center", [0.45, 0.0, 0.45], unit="m", scope="stage")
    return safety.clearance(robot, points, lambda p: vmc.SphereDistance(p, center, radius))


@pytest.mark.parametrize("brake", [None, 60.0])
def test_the_torque_is_always_that_of_the_elements_and_the_arm_keeps_clear(brake):
    robot = franka.arm()
    gaps = ball(robot, franka.link_points())
    law = reach(robot, gaps)
    barriers = {"ball": safety.Barrier(gaps, minimum=0.0, brake=brake)}
    controller = safety.SafetyFilter(vmc.VMCController(law), barriers, [STRENGTH])
    alone, lowest = vmc.VMCController(law), {}
    probe = safety.TorqueFilter(robot, {"ball": safety.Barrier(gaps, minimum=0.0)})
    kin = vmc.Kinematics(robot)
    right, left = [0.35, -0.45, 0.5], [0.35, 0.45, 0.45]
    for name, one in (("alone", alone), ("kept", controller)):
        plant, low = vmc.sim.ModelPlant(robot, q0=franka.HOME), np.inf
        one.set({"ctrl.reach.goal": right})
        one.reset(0.0, plant.read())
        for i in range(3500):
            if i == 1200:
                one.set({"ctrl.reach.goal": left})
            out = one.step(plant.t, plant.read())
            if i % 5 == 0:
                parts = [e["torque"] for e in one.elements().values()]
                np.testing.assert_allclose(sum(parts), out["motor_torque"], atol=1e-9)
                low = min(low, probe.margins(plant.q, plant.v)["ball"].min())
            plant.write(out)
            plant.advance(1e-3)
        lowest[name] = low
        assert np.linalg.norm(kin.position(plant.q, "flange") - left) < 5e-3
    assert lowest["alone"] < -0.05
    assert lowest["kept"] > 0.0


def test_one_set_moves_the_obstacle_of_the_repulsor_and_of_the_barrier():
    robot = franka.arm()
    gaps = ball(robot, [("flange", [0, 0, 0], 0.0)])
    law = reach(robot, gaps)
    barriers = {"ball": safety.Barrier(gaps, minimum=0.02)}
    controller = safety.SafetyFilter(vmc.VMCController(law), barriers, ["ctrl.push.*"])
    # a pattern leaves the obstacle alone: the filter must not move it to feel safe
    assert list(controller.tuned) == [STRENGTH, "ctrl.push.sigma"]
    controller = safety.SafetyFilter(vmc.VMCController(law), barriers, [STRENGTH])
    q, v = np.array(franka.HOME), np.zeros(7)
    tip = vmc.Kinematics(robot).position(q, "flange")
    for x in (0.0, 0.05):
        center = tip - [0.2 - x, 0.0, 0.0]
        controller.set({"ctrl.push.center": center})
        assert controller.margins(q, v)["ball"] == pytest.approx([0.2 - x - 0.12 - 0.02])
    # the ball comes at 0.3 m/s to an arm that waits, and pushes it away
    plant = vmc.sim.ModelPlant(robot, q0=q)
    controller.set({"ctrl.reach.goal": tip})
    controller.reset(0.0, plant.read())
    low, away = np.inf, np.array([0.0, 1.0, 0.0])
    for i in range(1500):
        controller.set({"ctrl.push.center": tip + away * (0.35 - 0.3e-3 * i)})
        plant.write(controller.step(plant.t, plant.read()))
        plant.advance(1e-3)
        low = min(low, controller.margins(plant.q, plant.v)["ball"].min())
    # the filter does not know the ball's speed: it stays behind by 2 v / decay
    assert low == pytest.approx(-2 * 0.3 / 10.0, abs=3e-3)
    assert np.linalg.norm(vmc.Kinematics(robot).position(plant.q, "flange") - tip) > 0.03


def test_limits_of_the_joints_their_rates_and_the_torques_through_the_goal():
    robot = franka.arm()
    q = robot.joint(slice(None))
    goal = vmc.Ref("goal", value=np.array(franka.HOME), unit="rad")
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("reach", vmc.LinearSpring(q - goal, [120.0] * 4 + [10.0, 5.0, 1.0]))
    ctrl.add("damp", vmc.LinearDamper(q, [20.0] * 4 + [1.0, 0.5, 0.05]))
    ctrl.add("gravity", vmc.GravityCompensation(robot))
    law = vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))
    barriers = {
        "joints": safety.joint_limits(robot, margin=0.05),
        "speeds": safety.speed_limits(robot, fraction=0.3, decay=30.0),
        "torques": safety.torque_limits(robot),
    }
    controller = safety.SafetyFilter(vmc.VMCController(law), barriers, ["ctrl.reach.goal"])
    upper = robot.params["limits.upper"].value
    plant = vmc.sim.ModelPlant(robot, q0=upper - 0.5)
    controller.reset(0.0, plant.read())
    controller.set({"ctrl.reach.goal": upper + 0.5})
    low = dict.fromkeys(barriers, np.inf)
    for _ in range(2500):
        out = controller.step(plant.t, plant.read())
        assert np.all(np.abs(out["motor_torque"]) <= robot.params["limits.torque"].value + 1e-3)
        plant.write(out)
        plant.advance(1e-3)
        for name, h in controller.margins(plant.q, plant.v).items():
            low[name] = min(low[name], h.min())
    assert min(low.values()) > -1e-2
    close = upper - 0.05 - plant.q
    assert np.all(close > -1e-3) and close.max() < 0.05  # every joint waits at its limit


def test_a_robot_driven_by_tendons():
    robot = helyx.add_dynamics(helyx.arm("145-145-145"))
    tip, dt = robot.point(s=1.0), 1 / 330
    ctrl = vmc.Mechanism("ctrl")
    goal = vmc.Ref("goal", value=[0.15, 0.0, 0.40], unit="m")
    ctrl.add("reach", vmc.TanhSpring(tip - goal, 100.0, 1.0))
    ctrl.add("damp", vmc.LinearDamper(tip, 5.0))
    ctrl.add("gravity", vmc.GravityCompensation(robot))
    law = vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl))
    wall = {"wall": safety.Barrier(tip[0], maximum=0.05, decay=10.0)}
    tune = {"ctrl.reach.goal": 0.01}
    controller = safety.SafetyFilter(vmc.VMCController(law), wall, tune, step=dt)
    kin, last = vmc.Kinematics(robot), {}
    for name, one in (("alone", vmc.VMCController(law)), ("kept", controller)):
        log = vmc.sim.run(vmc.sim.ModelPlant(robot), one, vmc.sim.SimClock(dt), 1.0)
        last[name] = max(kin.position(q, 1.0)[0] for q in log.arrays()["q"][::5])
    assert last["alone"] > 0.06
    assert 0.044 < last["kept"] < 0.0505


@pytest.mark.parametrize("kind", [vmc.VMCController, StateController])
def test_a_robot_with_fewer_motors_reads_the_state(kind):
    robot = planar.add_dynamics(planar.arm())
    first, ctrl = robot.joint(0), vmc.Mechanism("ctrl")
    ctrl.add("pull", vmc.LinearSpring(first - vmc.Ref("goal", value=[0.5], unit="rad"), 1.0))
    ctrl.add("push", vmc.ForceSource(first, vmc.Param("force", [0.0], scope="stage")))
    law = vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl), runtime=["ctrl.push.force"])
    fast = {"first": safety.SpeedBarrier(first, -1.0, 1.0, decay=5.0)}
    controller = safety.SafetyFilter(kind(law), fast, ["ctrl.push.force"])
    n = robot.space.nv
    n_angles, n_rates = robot.actuation.motor_sizes(robot.space)
    q, v = np.zeros(n), np.zeros(n)
    v[0] = 2.0  # too fast: only a push back is right
    meas = vmc.Signals(
        0.0, q=q, v=v, motor_position=np.zeros(n_angles), motor_velocity=np.zeros(n_rates)
    )
    out = controller.step(0.0, meas)["motor_torque"]
    A, b = safety.TorqueFilter(robot, fast, step=1e-3).rows(q, v)
    assert controller.status.holding == ["first"] and not controller.status.missed
    assert np.all(A @ out >= b - 1e-3)


def test_a_set_changes_the_nominal_values_and_the_barriers():
    robot, law = spring()
    q = robot.joint(0)
    barriers = {"top": safety.Barrier(q, maximum=1.0, decay=8.0)}
    controller = safety.SafetyFilter(
        vmc.VMCController(law), barriers, ["ctrl.pull.goal"], runtime=["safety.top.maximum"]
    )
    alone, here = vmc.VMCController(law), state(0.9, 0.0)
    held = INERTIA * 64 * 0.1
    for one in (controller, alone):
        one.reset(0.0, here)
    assert controller.step(0.0, here)["motor_torque"][0] == pytest.approx(held)
    alone.step(0.0, here)
    # nominal again, at the filter's next step only if the barrier allows it
    in_use = controller.energy()
    jump = controller.jump({"ctrl.pull.goal": [2.5]})
    assert controller.energy() == in_use
    assert controller.set({"ctrl.pull.goal": [2.5]}) == pytest.approx(jump)
    assert controller.energy() == pytest.approx(in_use + jump)
    assert controller.step(1e-3, here)["motor_torque"][0] == pytest.approx(held)
    controller.set({"safety.top.maximum": 5.0})
    assert controller.step(2e-3, here)["motor_torque"][0] == pytest.approx(STIFFNESS * 1.6)
    assert controller.live_params()["ctrl.pull.goal"] == pytest.approx([2.5])
    assert controller.live_params()["safety.top.maximum"] == 5.0
    assert controller.compiled is law  # everything else is the controller's
    with pytest.raises(KeyError, match="not a live Param here: make the filter with runtime"):
        controller.set({"safety.top.decay": 3.0})
    with pytest.raises(KeyError, match="compile with runtime"):
        controller.set({"ctrl.nothing": 3.0})
    with pytest.raises(ValueError, match="1 entries"):
        controller.set({"safety.top.maximum": [1.0, 2.0]})


def test_tanks_and_schedules_go_around_it():
    robot, law = spring()
    top = {"top": safety.Barrier(robot.joint(0), maximum=1.0, decay=8.0)}

    def controller():
        return safety.SafetyFilter(vmc.VMCController(law), top, ["ctrl.pull.goal"])

    here, held = state(0.9, 0.0), INERTIA * 64 * 0.1
    tank = Tank(controller(), level=1.0)
    tank.reset(0.0, here)
    tank.step(0.0, here)
    before = tank.energy()
    tank.set({"ctrl.pull.stiffness": 30000.0})
    assert 0.0 < tank.fraction < 1.0
    assert tank.energy() - before == pytest.approx(1.0, rel=1e-6)
    assert tank.step(1e-3, here)["motor_torque"][0] == pytest.approx(held, rel=1e-4)
    goals = Schedule("ctrl.pull.goal", [(0.0, [0.0]), (0.01, [0.0]), (0.011, [3.0])])
    scheduled = ScheduledController(controller(), [goals])
    scheduled.reset(0.0, here)
    assert scheduled.step(0.0, here)["motor_torque"][0] == pytest.approx(-0.9 * STIFFNESS)
    assert scheduled.step(0.02, here)["motor_torque"][0] == pytest.approx(held)


def test_the_model_that_predicts_can_be_another_one():
    """An arm that carries its own weight: its commands are without it."""
    robot, bare = franka.arm(), franka.arm(gravity=None)
    height = robot.point("flange")[2]
    q = np.array(franka.HOME)
    J, z = (
        f(q, "flange")[2] for f in (vmc.Kinematics(robot).jacobian, vmc.Kinematics(robot).position)
    )
    v = -0.5 * J / (J @ J)
    strength = vmc.Param("force", [0.0], unit="N", scope="stage")
    up = {}
    for name, model in (("weight", robot), ("bare", bare)):
        ctrl = vmc.Mechanism("ctrl")
        ctrl.add("push", vmc.ForceSource(height, strength))
        if model is robot:
            ctrl.add("gravity", vmc.GravityCompensation(robot))
        law = vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl), runtime=["*.force"])
        controller = safety.SafetyFilter(
            vmc.VMCController(law),
            {"floor": safety.Barrier(height, minimum=z - 0.02)},
            ["ctrl.push.force"],
            robot=None if model is robot else bare,
        )
        controller.reset(0.0)
        controller.step(0.0, state(q, v))
        up[name] = float(controller.tuned["ctrl.push.force"][0])
    assert up["weight"] > 10.0
    assert up["bare"] == pytest.approx(up["weight"], rel=1e-4)


def test_a_barrier_is_any_function_of_the_state():
    robot = franka.arm()
    flange = robot.point("flange")
    seen = {}

    def tilt(s):
        seen["sizes"] = [x.numel() for x in (s.q, s.v, s.t, s(flange), s.torque, s.power)]
        return ca.vertcat(ca.norm_2(s(flange)[:2]), s.stored)

    law = reach(robot, ball(robot, franka.link_points()))
    controller = safety.SafetyFilter(
        vmc.VMCController(law),
        {"box": safety.Barrier(tilt, maximum=[0.8, 1e3])},
        [STRENGTH],
    )
    assert seen["sizes"] == [7, 7, 1, 3, 7, 1]
    q = np.array(franka.HOME)
    controller.step(0.0, state(q, np.zeros(7)))
    margins = controller.margins(q, np.zeros(7))["box"]
    p = vmc.Kinematics(robot).position(q, "flange")
    np.testing.assert_allclose(margins, [0.8 - np.hypot(*p[:2]), 1e3 - controller.energy()])


def test_what_a_filter_cannot_use_says_why():
    robot, law = spring()
    q, controller = robot.joint(0), vmc.VMCController(law)
    top, goal = {"top": safety.Barrier(q, maximum=1.0)}, ["ctrl.pull.goal"]
    with pytest.raises(TypeError, match="use TorqueFilter"):
        safety.SafetyFilter(robot, top, goal)
    with pytest.raises(TypeError, match="got Tank: schedules, swaps and tanks go around"):
        safety.SafetyFilter(Tank(controller), top, goal)
    with pytest.raises(ValueError, match="at least one barrier"):
        safety.SafetyFilter(controller, {}, goal)
    with pytest.raises(TypeError, match="'top' is not a barrier"):
        safety.SafetyFilter(controller, {"top": vmc.LinearSpring(q, 1.0)}, goal)
    with pytest.raises(ValueError, match=r"'joint\..*' finds no Param of the virtual mechanism"):
        safety.SafetyFilter(controller, top, ["joint.*"])
    with pytest.raises(ValueError, match="name at least one Param"):
        safety.SafetyFilter(controller, top, [])
    with pytest.raises(ValueError, match="typical size"):
        safety.SafetyFilter(controller, top, {"ctrl.pull.goal": 0.0})
    with pytest.raises(ValueError, match="how long a command is held"):
        safety.SafetyFilter(controller, top, goal, step=0.0)
    ctrl = vmc.Mechanism("ctrl")
    ctrl.add("pull", vmc.LinearSpring(q, vmc.Param("stiffness", 1.0, scope="design")))
    fixed = vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl)))
    with pytest.raises(ValueError, match="cannot change while running: compile with runtime"):
        safety.SafetyFilter(fixed, top, ["ctrl.pull.stiffness"])
    moving = vmc.Custom(lambda q, t: q - t, [q, vmc.Time()], dim=1)
    for quantity in (moving, lambda s: s.v, lambda s: s.torque):
        with pytest.raises(ValueError, match="'top': brake is for a bound"):
            safety.SafetyFilter(
                controller, {"top": safety.Barrier(quantity, maximum=1.0, brake=3.0)}, goal
            )
    with pytest.raises(TypeError, match="on a coordinate or on a function"):
        safety.Barrier(3.0, maximum=1.0)
    with pytest.raises(ValueError, match="maximum: 1 or 1 entries, got 2"):
        safety.SafetyFilter(
            controller, {"top": safety.Barrier(lambda s: s.kinetic, maximum=[1, 2])}, goal
        )
    with pytest.raises(TypeError, match="takes a coordinate"):
        safety.SafetyFilter(controller, {"top": safety.Barrier(lambda s: s("q"), 0.0)}, goal)
    for quantity in (lambda s: s.power, lambda s: s.torque):
        with pytest.raises(ValueError, match="'top': a TorqueFilter keeps barriers on the motion"):
            safety.TorqueFilter(robot, {"top": safety.Barrier(quantity, maximum=1.0)})
    kept = safety.SafetyFilter(controller, top, goal)
    with pytest.raises(ValueError, match="holds NaN"):
        kept.step(0.0, state(np.nan, 0.0))
