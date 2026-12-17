"""A CasADi function as a scaly function: the same operations, compiled to C by scaly.

scaly (https://github.com/PREDICT-EPFL/scaly) traces expression graphs, differentiates them and
compiles them to C, with solvers around them. ``function`` rebuilds a CasADi function in scaly,
one operation of its scalar graph at a time, as ``backends.source`` writes it for numpy. It needs
scaly 0.1, which runs on Python 3.12 or newer, and a C compiler for numerical calls.

scaly 0.1 has no comparisons and no choice between two values, its min, max, floor and ceil have
no derivatives, and its abs has none at zero. They are written here so that the values are the
ones of C, as in CasADi, and the derivatives are CasADi's: a comparison is exactly 0 or 1 and has
no derivative; ``fmax`` and ``fmin`` share the derivative at a tie; ``fabs`` has the derivative
``sign``. The choice of ``if_else`` keeps only the branch taken, also where the other is infinite
or NaN, and so does its derivative in forward mode (``scaly.jacobian``). In reverse mode
(``scaly.gradient``, the Hessians) scaly still differentiates the branch not taken: where that
branch is singular, such as the energy of a ``TanhSpring`` with no stiffness, the derivative is
NaN where CasADi's is zero. A NaN in the branch taken comes out as −∞, and a comparison with a NaN
is true where it is false in C; neither happens with finite values.
"""

from __future__ import annotations

import inspect
from functools import cache
from types import SimpleNamespace
from typing import Any

import casadi as ca
import numpy as np

from .backends import dense_index, expanded

MISSING = (
    "backend='scaly' needs scaly 0.1, which needs Python 3.12 or newer: "
    "pip install 'virtualmodelcontrol[scaly]'"
)

DIRECT = {"EXP", "LOG", "SQRT", "SIN", "COS", "TAN", "ASIN", "ACOS", "ATAN", "SINH", "COSH", "TANH",
          "ERF"}  # fmt: skip
"""Operations of one argument that scaly has, with the same name in lower case."""

ORDER = 3
"""Derivatives of ``if_else`` that scaly can take: up to the third."""


def load() -> Any:
    """The scaly module, or an ImportError that says how to install it."""
    try:
        import scaly
    except ImportError as error:
        raise ImportError(MISSING) from error
    return scaly


@cache
def helpers() -> SimpleNamespace:
    """The operations scaly 0.1 lacks, built once: comparisons as exact 0 and 1, and the
    functions whose derivatives scaly does not know, with CasADi's derivatives."""
    sc = load()

    def flag(d: Any) -> Any:
        """1 where d > 0, 0 elsewhere (also for NaN), without a derivative."""
        return sc.stop_gradient(sc.minimum(1.0, sc.maximum(0.0, d).ceil()))

    def lt(a: Any, b: Any) -> Any:
        return flag(b - a)

    def le(a: Any, b: Any) -> Any:
        return 1.0 - flag(a - b)

    def nonzero(x: Any) -> Any:
        return flag(sc.stop_gradient(x.abs()))

    def scalars(*names: str) -> list[Any]:
        return [sc.arg(name, ()) for name in names]

    def selector(order: int) -> Any:
        """The branch taken, or 0, with derivatives up to ``order``: −∞ and +∞ bound x where
        c = 1, and 0 and 0 where c = 0. The bounds are exact, so x passes unchanged, infinities
        included, and a NaN not taken is dropped. The derivative is the same choice of the
        derivative, one order lower."""

        @sc.function(*scalars("c", "x"), name=f"choose{order}")
        def choose(c: Any, x: Any) -> Any:
            low = (1.0 - c).log()
            return sc.minimum(sc.maximum(x, low), -low)

        if order == 0:
            return choose
        lower = selector(order - 1)

        @sc.function()
        def jvp(c: Any, x: Any, dc: Any, dx: Any) -> Any:
            return lower(c, dx)

        @sc.function()
        def fwd(c: Any, x: Any) -> Any:
            return choose(c, x), c

        @sc.function()
        def bwd(c: Any, w: Any) -> Any:
            return 0.0 * c, lower(c, w)

        return sc.custom_derivative(choose, jvp=jvp, fwd=fwd, bwd=bwd)

    select = selector(ORDER)

    def shares(a: Any, b: Any) -> tuple[Any, Any]:
        """How fmax(a, b) splits its derivative between a and b: half each at a tie."""
        on_a, on_b = le(b, a), le(a, b)
        return on_a / (on_a + on_b), on_b / (on_a + on_b)

    def extremum(name: str, value: Any, split: Any) -> Any:
        base = sc.function(*scalars("a", "b"), name=name)(value)

        @sc.function()
        def jvp(a: Any, b: Any, da: Any, db: Any) -> Any:
            wa, wb = split(a, b)
            return wa * da + wb * db

        @sc.function()
        def fwd(a: Any, b: Any) -> Any:
            return base(a, b), split(a, b)

        @sc.function()
        def bwd(weights: Any, w: Any) -> Any:
            return weights[0] * w, weights[1] * w

        return sc.custom_derivative(base, jvp=jvp, fwd=fwd, bwd=bwd)

    fmax = extremum("fmax", lambda a, b: sc.maximum(a, b), shares)
    fmin = extremum("fmin", lambda a, b: sc.minimum(a, b), lambda a, b: shares(b, a))

    def sign(x: Any) -> Any:
        return flag(x) - flag(-x)

    @sc.function(*scalars("x"))
    def magnitude(x: Any) -> Any:
        return x.abs()

    @sc.function()
    def abs_jvp(x: Any, dx: Any) -> Any:
        return sign(x) * dx

    @sc.function()
    def abs_fwd(x: Any) -> Any:
        return magnitude(x), sign(x)

    @sc.function()
    def abs_bwd(s: Any, w: Any) -> Any:
        return s * w

    fabs = sc.custom_derivative(magnitude, jvp=abs_jvp, fwd=abs_fwd, bwd=abs_bwd)

    def fmod(a: Any, b: Any) -> Any:
        """a − n b with n = a / b rounded toward zero, as C's fmod; n is set right where the
        rounding of a / b puts it one off, at a multiple of b."""
        q = a / b
        down = lt(q, 0.0)
        n = sc.stop_gradient((1.0 - down) * q.floor() + down * q.ceil())
        r = a - b * n
        past = flag(-r * sign(a))  # r turned against a: one b too many
        short = 1.0 - flag(sc.stop_gradient(b.abs() - r.abs()))  # |r| ≥ |b|: one too few
        return a - b * (n + (short - past) * sign(a) * sign(b))

    def asinh(x: Any) -> Any:
        s = 1.0 - 2.0 * lt(x, 0.0)  # 1 at 0, so the derivative there is 1
        return s * (s * x + (x * x + 1.0).sqrt()).log()

    return SimpleNamespace(
        LT=lt,
        LE=le,
        EQ=lambda a, b: le(a, b) * le(b, a),
        NE=lambda a, b: 1.0 - le(a, b) * le(b, a),
        AND=lambda a, b: nonzero(a) * nonzero(b),
        OR=lambda a, b: flag(sc.stop_gradient(a.abs() + b.abs())),
        NOT=lambda a: 1.0 - nonzero(a),
        IF_ELSE_ZERO=lambda c, x: select(nonzero(c), x),
        FMAX=fmax,
        FMIN=fmin,
        FABS=fabs,
        SIGN=sign,
        FLOOR=lambda x: sc.stop_gradient(x.floor()),
        CEIL=lambda x: sc.stop_gradient(x.ceil()),
        LOG1P=lambda x: (1.0 + x).log(),
        EXPM1=lambda x: x.exp() - 1.0,
        ASINH=asinh,
        ACOSH=lambda x: (x + ((x - 1.0) * (x + 1.0)).sqrt()).log(),
        ATANH=lambda x: 0.5 * ((1.0 + x) / (1.0 - x)).log(),
        HYPOT=lambda a, b: (a * a + b * b).sqrt(),
        FMOD=fmod,
        COPYSIGN=lambda a, b: (1.0 - 2.0 * lt(b, 0.0)) * fabs(a),
    )


def shape(rows: int, cols: int) -> tuple[int, ...]:
    """The scaly shape of a CasADi matrix, as the numpy code gives it: a scalar, a vector or a
    matrix."""
    if (rows, cols) == (1, 1):
        return ()
    if cols == 1:
        return (rows,)
    return (rows, cols)


def function(casadi_function: ca.Function, name: str | None = None) -> Any:
    """``casadi_function`` as a scaly ``Function``, operation by operation.

    It takes one argument per input and returns the outputs as the numpy code does: a scalar is a
    number, a vector an array of shape (n,) and a matrix one of shape (n, m), without leading
    batch dimensions (``scaly.vmap`` maps it over many). The inputs and, up to eight, the outputs
    keep their CasADi names, so ``scaly.jacobian(fn, "u", "q")`` names them as CasADi does.
    """
    sc = load()
    ops = helpers()
    f = expanded(casadi_function)
    name = name or f.name() or "f"
    n_in, n_out = f.n_in(), f.n_out()
    in_sizes = [f.size_in(i) for i in range(n_in)]
    codes = {getattr(ca, n): n[3:] for n in dir(ca) if n.startswith("OP_")}
    binary = {"ADD": lambda a, b: a + b, "SUB": lambda a, b: a - b, "MUL": lambda a, b: a * b,
              "DIV": lambda a, b: a / b, "POW": lambda a, b: a**b,
              "CONSTPOW": lambda a, b: a**b, "ATAN2": sc.atan2}  # fmt: skip
    unary = {"NEG": lambda a: -a, "SQ": lambda a: a * a, "TWICE": lambda a: 2.0 * a,
             "INV": lambda a: 1.0 / a}  # fmt: skip

    def body(*args: Any) -> Any:
        work: dict[int, Any] = {}
        found: dict[tuple[int, int], Any] = {}
        for k in range(f.n_instructions()):
            op = codes[f.instruction_id(k)]
            inputs, out = f.instruction_input(k), f.instruction_output(k)
            if op == "INPUT":
                (rows, cols), x, j = in_sizes[inputs[0]], args[inputs[0]], inputs[1]
                if (rows, cols) == (1, 1):
                    work[out[0]] = x
                elif cols == 1:
                    work[out[0]] = x[j]
                else:
                    work[out[0]] = x[j % rows, j // rows]
            elif op == "OUTPUT":  # a slot is reused later: the value is kept now
                found[out[0], out[1]] = work[inputs[0]]
            elif op == "CONST":
                work[out[0]] = sc.const(float(f.instruction_constant(k)))
            else:
                values = [work[i] for i in inputs]
                if op in DIRECT:
                    work[out[0]] = getattr(values[0], op.lower())()
                elif op in unary:
                    work[out[0]] = unary[op](values[0])
                elif op in binary:
                    work[out[0]] = binary[op](*values)
                elif hasattr(ops, op):
                    work[out[0]] = getattr(ops, op)(*values)
                else:
                    raise NotImplementedError(
                        f"{f.name()!r} uses {op}, which has no scaly translation"
                    )
        outputs = []
        for i in range(n_out):
            rows, cols = f.size_out(i)
            sparsity = f.sparsity_out(i)
            dense = [sc.const(0.0)] * (rows * cols)
            for j, at in enumerate(dense_index(sparsity)):
                dense[at] = found[i, j]
            if rows * cols == 0:
                outputs.append(sc.const(np.zeros(shape(rows, cols))))
            elif (rows, cols) == (1, 1):
                outputs.append(dense[0])
            elif cols == 1:
                outputs.append(sc.stack(dense))
            else:
                outputs.append(sc.stack(dense).reshape((cols, rows)).T)
        return outputs[0] if n_out == 1 else tuple(outputs)

    parameters = [
        inspect.Parameter(f"x{i}", inspect.Parameter.POSITIONAL_ONLY) for i in range(n_in)
    ]
    body.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    body.__name__ = name
    declared = [sc.arg(f.name_in(i), shape(*in_sizes[i])) for i in range(n_in)]
    out_names = [f.name_out(i) for i in range(n_out)]
    results = [sc.arg(out_names[i], shape(*f.size_out(i))) for i in range(n_out)]
    if n_out == 1:
        return sc.function(*declared, outputs=results[0], name=name)(body)
    if n_out <= 8 and len(set(out_names)) == n_out:
        return sc.function(*declared, outputs=sc.group(*results), name=name)(body)
    return sc.function(*declared, name=name)(body)


__all__ = ["function", "helpers", "load", "shape"]
