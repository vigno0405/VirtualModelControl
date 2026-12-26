"""A CasADi function as a differentiable PyTorch function, on batches.

CasADi computes the values and the gradients, PyTorch does the rest: a model of the library can sit
inside a network, a loss or an optimizer. PyTorch is imported when a function is made.
"""

from __future__ import annotations

from typing import Any

import casadi as ca
import numpy as np


def import_torch() -> Any:
    """PyTorch, or an ``ImportError`` that says how to install it."""
    try:
        import torch
    except ImportError:
        raise ImportError(
            "training needs PyTorch: pip install virtualmodelcontrol[torch]"
        ) from None
    return torch


class TorchFunction:
    """``function`` for PyTorch tensors, with gradients with respect to every input.

    An input has the shape that it has in CasADi (() for a number, (n,) for a column, (r, c) for a
    matrix), and then the whole batch shares it, or one more dimension in front, with one sample in
    each row. The outputs have that dimension when an input has it. One output is returned alone,
    several as a tuple. ``threads`` splits a batch over that many threads. The gradients come from
    CasADi's reverse mode, once: a gradient of a gradient is not available.
    """

    def __init__(self, function: ca.Function, threads: int = 1) -> None:
        self.function, self.threads = function, int(threads)
        self._maps: dict[Any, tuple[ca.Function, ca.Function]] = {}
        self._torch = torch = import_torch()
        outer = self

        class Call(torch.autograd.Function):  # type: ignore[name-defined]
            @staticmethod
            def forward(ctx: Any, *inputs: Any) -> Any:
                ctx.like = inputs
                ctx.columns = [outer._columns(i, x) for i, x in enumerate(inputs)]
                kind = next((x for x in inputs if x.is_floating_point()), torch.zeros(1))
                out = tuple(
                    torch.as_tensor(y.copy(), dtype=kind.dtype, device=kind.device)
                    for y in outer._values(ctx.columns)
                )
                return out if len(out) > 1 else out[0]

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx: Any, *seeds: Any) -> Any:
                grads = outer._pull_back(ctx.columns, [_numpy(s) for s in seeds])
                return tuple(
                    torch.as_tensor(g.copy(), dtype=x.dtype, device=x.device).reshape(x.shape)
                    for g, x in zip(grads, ctx.like, strict=True)
                )

        self._call = Call

    def __call__(self, *inputs: Any) -> Any:
        """The function at tensors (or at numbers and arrays, which get no gradient)."""
        n = self.function.n_in()
        if len(inputs) != n:
            raise ValueError(f"{self.function.name()} takes {n} inputs, got {len(inputs)}")
        torch = self._torch
        return self._call.apply(
            *[x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x, float)) for x in inputs]
        )

    def _columns(self, i: int, x: Any) -> tuple[np.ndarray, bool]:
        """Input ``i`` with one sample, flat, in each column, and whether the batch shares it."""
        core, array = _shape(self.function.size_in(i)), _numpy(x)
        if array.shape == core or (core == () and array.shape == (1,)):
            return _flat(array.reshape(1, *core), core), True
        if array.shape[1:] == core or (core == () and array.shape[1:] == (1,)):
            return _flat(array.reshape(array.shape[0], *core), core), False
        raise ValueError(
            f"input {self.function.name_in(i)!r} has the shape {core}, or one more dimension in "
            f"front for a batch; got {array.shape}"
        )

    def _values(self, columns: list[tuple[np.ndarray, bool]]) -> list[np.ndarray]:
        """The outputs, in the shapes that PyTorch gets."""
        shared, batch = self._batch(columns)
        value, _ = self._mapped(shared, max(batch, 1))
        out = value.call([ca.DM(x) for x, _ in columns])
        return [
            _unflat(np.array(y), _shape(self.function.size_out(j)), batch)
            for j, y in enumerate(out)
        ]

    def _pull_back(
        self, columns: list[tuple[np.ndarray, bool]], seeds: list[np.ndarray]
    ) -> list[np.ndarray]:
        """The gradients of Σ seed · output, in the shapes of the inputs."""
        shared, batch = self._batch(columns)
        _, pull = self._mapped(shared, max(batch, 1))
        flat = []
        for j, seed in enumerate(seeds):
            core = _shape(self.function.size_out(j))
            flat.append(_flat(seed.reshape(max(batch, 1), *core), core))
        out = pull.call([ca.DM(x) for x in [*(x for x, _ in columns), *flat]])
        return [
            _unflat(np.array(g), _shape(self.function.size_in(i)), 0 if columns[i][1] else batch)
            for i, g in enumerate(out)
        ]

    def _batch(self, columns: list[tuple[np.ndarray, bool]]) -> tuple[tuple[int, ...], int]:
        """Which inputs the batch shares, and its size (0 without a batch)."""
        sizes = {x.shape[1] for x, shared in columns if not shared}
        if len(sizes) > 1:
            raise ValueError(f"the inputs are batches of different sizes: {sorted(sizes)}")
        return tuple(i for i, (_, s) in enumerate(columns) if s), sizes.pop() if sizes else 0

    def _mapped(self, shared: tuple[int, ...], batch: int) -> tuple[ca.Function, ca.Function]:
        """The function and its reverse mode over a batch, with flat inputs and outputs; the
        gradients of the shared inputs are summed over the batch."""
        key = (shared, batch)
        if key not in self._maps:
            f = self.function
            x = [ca.MX.sym(f"x{i}", f.numel_in(i)) for i in range(f.n_in())]
            outputs = f.call([ca.reshape(xi, *f.size_in(i)) for i, xi in enumerate(x)])
            y = [ca.densify(ca.vec(o)) for o in outputs]
            seeds = [ca.MX.sym(f"s{j}", o.numel()) for j, o in enumerate(y)]
            total = ca.dot(ca.vertcat(*seeds), ca.vertcat(*y))
            pulled = [ca.densify(ca.gradient(total, xi)) for xi in x]
            mode = ("thread", batch) if self.threads > 1 else ("serial", batch)
            options = {"max_num_threads": self.threads} if self.threads > 1 else {}
            if len(self._maps) >= 8:  # batches of many sizes
                self._maps.clear()
            self._maps[key] = (
                ca.Function("value", x, y).map("values", *mode, list(shared), [], options),
                ca.Function("pull", [*x, *seeds], pulled).map(
                    "pulls", *mode, list(shared), list(shared), options
                ),
            )
        return self._maps[key]


def _numpy(x: Any) -> np.ndarray:
    return np.asarray(x.detach().cpu().double().numpy())


def _shape(size: tuple[int, int]) -> tuple[int, ...]:
    """The shape in PyTorch of a CasADi matrix of ``size``."""
    return () if tuple(size) == (1, 1) else (size[0],) if size[1] == 1 else tuple(size)


def _flat(samples: np.ndarray, core: tuple[int, ...]) -> np.ndarray:
    """Samples along the first axis to flat columns, as CasADi stores matrices."""
    if len(core) == 2:
        samples = samples.transpose(0, 2, 1)
    return samples.reshape(samples.shape[0], -1).T


def _unflat(columns: np.ndarray, core: tuple[int, ...], batch: int) -> np.ndarray:
    """The inverse of ``_flat``; without a batch (0) the only sample alone."""
    n = columns.shape[1]
    samples = columns.T.reshape(n, *core[::-1])
    if len(core) == 2:
        samples = samples.transpose(0, 2, 1)
    return samples if batch else samples[0]
