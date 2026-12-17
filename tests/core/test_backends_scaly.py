"""The models as scaly functions: the same values and derivatives as CasADi, and C that CasADi
loads. scaly needs Python 3.12 or newer; elsewhere these tests are skipped."""

import shutil
import subprocess

import casadi as ca
import numpy as np
import pytest

import virtualmodelcontrol as vmc
from backend_helpers import arm, check, flywheel, operations, rng, same
from virtualmodelcontrol.core import backends
from virtualmodelcontrol.robots import planar

sc = pytest.importorskip("scaly")


def jacobian(function, x):
    """CasADi's Jacobian of the first output of a one-input ``function`` at ``x``."""
    s = ca.SX.sym("x", function.size1_in(0))
    return np.array(ca.Function("J", [s], [ca.jacobian(function(s), s)])(x))


def reach(stiffness=150.0):
    """The arm of the export tutorial, held at a goal; a TanhSpring of ``stiffness`` pulls too."""
    link = planar.add_dynamics(planar.arm("three-link"))
    ctrl = vmc.Mechanism("ctrl")
    end = link.point("tip")
    ctrl.add("reach", vmc.LinearSpring(end - [0.45, 0.15, 0.0], 150.0))
    ctrl.add("pull", vmc.TanhSpring(end - [0.4, 0.2, 0.0], stiffness, 5.0))
    ctrl.add("damp", vmc.LinearDamper(end, 25.0))
    ctrl.add("gravity", vmc.GravityCompensation(link))
    return vmc.compile(vmc.VirtualMechanismSystem(link, ctrl))


def test_every_operation_and_its_derivative_agree_with_casadi():
    function, _ = operations()
    run = backends.translate(function, "scaly")
    for x in (rng.uniform(0.2, 0.9, 4), np.full(4, 0.5), np.array([0.3, 0.3, 0.7, 0.7])):
        same(run(x), function(x))  # the last two are ties: <= is not <, == is not !=
        same(sc.jacobian(run, "o0", "i0")(x), jacobian(function, x))
    # At the kinks: fmax and fmin split the derivative at a tie, fabs has none at zero.
    y = ca.SX.sym("y", 2)
    kinks = ca.Function("kinks", [y], [ca.vertcat(ca.fmax(y[0], y[1]), ca.fmin(y[0], y[1]),
                                                  ca.fabs(y[0]), ca.sign(y[1]))])  # fmt: skip
    run = check(kinks, [np.zeros(2)], "scaly")
    same(sc.jacobian(run, "o0", "i0")(np.zeros(2)), jacobian(kinks, np.zeros(2)))
    with pytest.raises(ValueError, match="translate"):
        backends.source(function, "scaly")


def test_shapes_names_and_empty_inputs():
    a, M = ca.SX.sym("a"), ca.SX.sym("M", 2, 3)
    z = ca.SX.sym("z", 0)
    sparse = ca.SX(3, 2)
    sparse[0, 1], sparse[2, 0] = a * M[1, 2], M[0, 0] ** 2
    function = ca.Function(
        "shapes", [a, M, z], [M.T * a, sparse, ca.sum2(M), a**2], ["a", "M", "z"],
        ["Mt", "sparse", "rows", "square"],
    )  # fmt: skip
    run = check(function, [0.7, rng.normal(size=(2, 3)), np.zeros(0)], "scaly")
    assert run.instantiate().input_names == ("a", "M", "z")
    assert run.instantiate().output_names == ("Mt", "sparse", "rows", "square")
    slope = sc.jacobian(run, "square", "a")(0.7, np.ones((2, 3)), np.zeros(0))
    assert np.asarray(slope).item() == 1.4
    constant = ca.Function("constant", [], [ca.DM([3.0, 6.0])])
    np.testing.assert_allclose(backends.translate(constant, "scaly")(), [3.0, 6.0])


def test_if_else_keeps_only_the_branch_taken():
    """A TanhSpring without stiffness stores nothing: its energy is F²/k log cosh(k y/F) only
    where k > 0, and 0/0 in the branch not taken must not reach the value or the derivative."""
    compiled = reach(stiffness=0.0)
    energy = compiled.export("scaly").fast_energy
    x = np.concatenate([[0.3, 0.5], [0.1, -0.2], compiled.live_values(), [0.0]])
    assert np.isfinite(float(compiled.fast_energy(x)))
    same(energy(x), compiled.fast_energy(x))
    same(sc.jacobian(energy, "E", "x")(x), jacobian(compiled.fast_energy, x))


def test_controllers_dynamics_and_kinematics_agree_with_casadi():
    compiled = reach()
    out = compiled.export("scaly")
    q, v = np.array([0.3, 0.5, -0.2]), np.array([0.1, -0.2, 0.3])
    args = [q, v, np.zeros(0), compiled.live_values(), 0.2]
    for name in ("law", "tau", "energy", "power", "forces"):  # forces: 16 outputs
        check(getattr(compiled, name), args, "scaly")
    x = np.concatenate([q[:2], v[:2], compiled.live_values(), [0.2]])
    same(out.fast(x), compiled.fast(x))
    same(sc.jacobian(out.fast, "out", "x")(x), jacobian(compiled.fast, x))
    # Virtual states and their inertance: the flywheel of the turtle.
    turtle = vmc.compile(flywheel())
    x = np.concatenate([[0.2, -0.4], [0.5, 0.1], turtle.z0 + 0.1, turtle.live_values(), [0.0]])
    same(turtle.export("scaly").fast(x), turtle.fast(x))
    # The soft arm's dynamics, whose mass matrix (condition number of a few million) turns
    # rounding into a few parts in 1e11, as with PyTorch.
    dynamics = vmc.compile_dynamics(arm())
    nq, nv = dynamics.forward.size1_in(0), dynamics.forward.size1_in(1)
    args = [0.05 * rng.normal(size=nq), 0.1 * rng.normal(size=nv), 0.1 * rng.normal(size=nv)]
    args += [dynamics.live_values(), 0.0]
    same(dynamics.export("scaly").forward(*args), dynamics.forward(*args), 1e-9)
    kin = vmc.Kinematics(planar.arm("three-link"))
    check(kin.functions("tip"), [q], "scaly")
    assert kin.functions("tip", backend="scaly") is kin.functions("tip", backend="scaly")


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_generated_c_loads_in_casadi(tmp_path):
    """The controller written as C by scaly, with CasADi's calling convention, runs in CasADi
    (on Python 3.10 too, where scaly is not installed)."""
    from scaly.codegen import write_module

    compiled = reach()
    module = write_module(compiled.export("scaly").fast, tmp_path, casadi=True)
    library = tmp_path / "libfast.so"
    command = ["cc", "-O2", "-fPIC", "-shared", str(tmp_path / module.source_name)]
    subprocess.run([*command, "-lm", "-o", str(library)], check=True)
    loaded = ca.external("fast", str(library))
    x = np.concatenate([[0.3, 0.5], [0.1, -0.2], compiled.live_values(), [0.2]])
    same(np.array(loaded(x)).ravel(), np.array(compiled.fast(x)).ravel())
