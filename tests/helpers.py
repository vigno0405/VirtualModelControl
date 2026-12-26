"""Shared test helpers: a tiny model and numeric evaluation of components."""

import casadi as ca
import numpy as np

import virtualmodelcontrol as vmc
from virtualmodelcontrol.core import Binding, Euclidean, Param, ParamSet
from virtualmodelcontrol.mechanisms import Context, walk
from virtualmodelcontrol.models import evaluate_frame


class Rod:
    """Straight rod of length L along z, translated by q: frame(q, s) = (I, q + [0, 0, s L])."""

    q_unit = "m"

    def __init__(self, length=1.0):
        self.space = Euclidean(3)
        self.params = ParamSet([Param("L", length, unit="m", scope="design")])

    def frame(self, q, at, p):
        s = 1.0 if at == "tip" else at
        return ca.DM.eye(3), q[0:3] + ca.vertcat(0, 0, s * p["L"])


def component_params(component):
    ps = ParamSet()
    for name, param in component.params().items():
        ps.add(param, f"c.{name}", rename=True)
    for root in component.reads():
        for coord in walk(root):
            for name, param in coord.params().items():
                ps.add(param, f"c.{name}", rename=True)
    return ps


def make_context(params, nq):
    """Context over symbols q (nq) with every Param of ``params`` frozen."""
    return Context(ca.SX.sym("q", nq), Binding(params))


def component_function(component, nq):
    """Function (q, v) -> (Jᵀf, f, y, ẏ, V) with every Param frozen; V is 0 if not storage."""
    q, v = ca.SX.sym("q", nq), ca.SX.sym("v", nq)
    ctx = Context(q, Binding(component_params(component)))
    y = ctx.value(component.coord)
    J = ca.jacobian(y, q)
    yd = ca.mtimes(J, v)
    f = component.force(ctx, y, yd)
    V = component.energy(ctx, y) if component.kind == "storage" else ca.SX(0)
    return ca.Function("component", [q, v], [ca.mtimes(J.T, f), f, y, yd, V])


def evaluate(fn, Q, V=None, output=0):
    """Evaluate ``fn`` row by row over samples Q (and V); returns an (N, ...) array."""
    Q = np.atleast_2d(Q)
    V = np.zeros_like(Q) if V is None else np.atleast_2d(V)
    return np.array([np.array(fn(q, v)[output]).ravel() for q, v in zip(Q, V, strict=True)])


def flywheel(robot, K, C, Jv, bv, speed, delta, ramp=0.0, spring=vmc.PhaseSpring, **args):
    """The virtual flywheel of the paper with a ``PhaseSpring`` between it and each crank."""
    ctrl = vmc.Mechanism("ctrl")
    phi = ctrl.add_state("flywheel", unit="rad")
    ctrl.add("flywheel", vmc.Inertance(phi, Jv))
    offset = vmc.Ref("phase", 1, value=delta, unit="rad")
    for i, (name, own, side) in enumerate((("left", phi, 1.0), ("right", phi - offset, -1.0))):
        e = robot.joint(i) - own
        ctrl.add(f"spring_{name}", spring(vmc.Stack(e, own), K, side=side, **args))
        ctrl.add(f"damper_{name}", vmc.LinearDamper(e, C))
    ctrl.add("drive", vmc.SpeedRegulator(phi, bv, speed, ramp))
    return ctrl


def controller_of(robot, ctrl):
    return vmc.VMCController(vmc.compile(vmc.VirtualMechanismSystem(robot, ctrl)))


def compare_with_mujoco(robot, plant, links, samples=10):
    """The robot's positions of ``links``, mass matrix and bias (Coriolis, weight, damping) against
    those of a ``MujocoPlant``, at random states."""
    import mujoco

    dynamics = vmc.compile_dynamics(robot)
    p, n = dynamics.live_values(), robot.model.space.nq
    rng = np.random.default_rng(1)
    for _ in range(samples):
        q, v = rng.uniform(-1.0, 1.0, n), rng.normal(size=n)
        plant.reset((q, v))
        for link in links:
            np.testing.assert_allclose(
                evaluate_frame(robot.model, q, link)[1],
                plant.data.body(link).xpos,
                atol=1e-12,
            )
        full = np.zeros((plant.model.nv, plant.model.nv))
        try:
            mujoco.mj_fullM(plant.model, plant.data, full)
        except TypeError:  # MuJoCo 3
            mujoco.mj_fullM(plant.model, full, plant.data.qM)
        mass = np.array(dynamics.mass(q, p))
        np.testing.assert_allclose(mass, full[np.ix_(plant._v, plant._v)], atol=1e-7)
        bias = np.array(dynamics.residual(q, v, 0 * q, 0 * q, p, 0.0)).ravel()
        reference = (plant.data.qfrc_bias - plant.data.qfrc_passive)[plant._v]
        np.testing.assert_allclose(bias, reference, atol=1e-6)
