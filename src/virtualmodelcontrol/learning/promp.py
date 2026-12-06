"""Probabilistic movement primitives (Paraschos et al., 2013) over a phase z in [0, 1].

A demonstration is a trajectory y(z) of d values, sampled at phases z. Each is fitted with
weights w on n Gaussian basis functions per value, by ridge regression; the weights of the
demonstrations give a Gaussian, mean μ and covariance Σ. The trajectory's mean and covariance
at z follow, and conditioning the Gaussian on a value at some z (a via point) or on a context
(say, the object's size, when each demonstration has one) gives a new primitive.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..core.params import Param

BASIS = Param("promp.basis", 8, unit="", bounds=(2, 100))
"""Gaussian basis functions per value."""
WIDTH = Param("promp.width", 0.0, unit="", bounds=(0.0, 1.0))
"""Their width (standard deviation, in z); 0 picks the spacing of their centers."""
RIDGE = Param("promp.ridge", 1e-6, unit="", bounds=(0.0, np.inf))
"""The ridge of the regression of each demonstration."""
PRIOR = Param("promp.prior", 1e-6, unit="", bounds=(0.0, np.inf))
"""Added to the diagonal of the weights' covariance, which few demonstrations leave singular."""


class ProMP:
    """A primitive of ``dim`` values over z in [0, 1], with ``basis`` Gaussian basis functions
    per value (``BASIS``), of width ``width`` (``WIDTH``, 0: their spacing), fitted by ridge
    regression (``ridge``) and regularized by ``prior`` (``PRIOR``).

    ``fit`` takes the demonstrations; ``mean`` and ``cov`` give the trajectory's mean and
    covariance at z; ``condition`` and ``condition_on_context`` return new primitives.
    """

    def __init__(
        self,
        dim: int,
        basis: Any = BASIS,
        width: Any = WIDTH,
        ridge: Any = RIDGE,
        prior: Any = PRIOR,
    ) -> None:
        self.dim = int(dim)
        self.n = int(_value(basis))
        self.width = float(_value(width)) or 1.0 / (self.n - 1)
        self.ridge, self.prior = float(_value(ridge)), float(_value(prior))
        self.centers = np.linspace(0.0, 1.0, self.n)
        self.mu = np.zeros(self.n * self.dim)
        self.sigma = np.eye(self.n * self.dim)
        self.context: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def features(self, z: Any) -> np.ndarray:
        """The normalized basis at phases ``z``: (len(z), n)."""
        z = np.atleast_1d(np.asarray(z, dtype=float))[:, None]
        phi = np.exp(-0.5 * ((z - self.centers) / self.width) ** 2)
        return phi / phi.sum(axis=1, keepdims=True)

    def design(self, z: float) -> np.ndarray:
        """The matrix Ψ with y(z) = Ψ w, the weights stored value by value: (d, n d)."""
        return np.kron(np.eye(self.dim), self.features(z))

    def weights(self, z: Any, y: Any) -> np.ndarray:
        """The weights of one demonstration, values ``y`` (len(z), d) at phases ``z``: ridge
        regression, value by value."""
        y = np.asarray(y, dtype=float).reshape(len(np.atleast_1d(z)), self.dim)
        phi = self.features(z)
        A = phi.T @ phi + self.ridge * np.eye(self.n)
        return np.linalg.solve(A, phi.T @ y).T.ravel()

    def fit(self, demos: Sequence[tuple[Any, Any]], contexts: Sequence[Any] | None = None) -> ProMP:
        """Fit to ``demos``, a list of (z, y), and optionally one context (a vector) per
        demonstration, for ``condition_on_context``. Returns the primitive."""
        if len(demos) < 2:
            raise ValueError("a ProMP needs at least two demonstrations")
        W = np.array([self.weights(z, y) for z, y in demos])
        self.mu = W.mean(axis=0)
        self.sigma = np.cov(W, rowvar=False, bias=False) + self.prior * np.eye(W.shape[1])
        if contexts is not None:
            C = np.array([np.atleast_1d(np.asarray(c, dtype=float)) for c in contexts])
            if len(C) != len(W):
                raise ValueError(f"{len(W)} demonstrations but {len(C)} contexts")
            X = np.hstack([W, C])
            mean = X.mean(axis=0)
            cov = np.cov(X, rowvar=False) + self.prior * np.eye(X.shape[1])
            self.context = (mean, cov, np.arange(W.shape[1], X.shape[1]))
        return self

    def mean(self, z: Any) -> np.ndarray:
        """The mean trajectory at phases ``z``: (len(z), d)."""
        return self.features(z) @ self.mu.reshape(self.dim, self.n).T

    def cov(self, z: float) -> np.ndarray:
        """The covariance (d, d) of the values at phase ``z``."""
        Psi = self.design(z)
        return Psi @ self.sigma @ Psi.T

    def condition(self, z: float, y: Any, noise: Any = 1e-8) -> ProMP:
        """A new primitive that passes through ``y`` (d values) at phase ``z``, within the
        variance ``noise``."""
        Psi, S = self.design(z), self.sigma
        gain = S @ Psi.T @ np.linalg.inv(np.atleast_2d(noise) * np.eye(self.dim) + Psi @ S @ Psi.T)
        out = self._copy()
        out.mu = self.mu + gain @ (np.ravel(y) - Psi @ self.mu)
        out.sigma = S - gain @ Psi @ S
        return out

    def condition_on_context(self, context: Any) -> ProMP:
        """A new primitive for ``context``, from the joint Gaussian of the weights and the
        contexts of the demonstrations (``fit(..., contexts=)``)."""
        if self.context is None:
            raise ValueError("fit the ProMP with contexts= first")
        mean, cov, c = self.context
        w = np.setdiff1d(np.arange(len(mean)), c)
        Sww, Swc, Scc = cov[np.ix_(w, w)], cov[np.ix_(w, c)], cov[np.ix_(c, c)]
        gain = Swc @ np.linalg.inv(Scc)
        out = self._copy()
        out.mu = mean[w] + gain @ (np.atleast_1d(context) - mean[c])
        out.sigma = Sww - gain @ Swc.T
        return out

    def _copy(self) -> ProMP:
        out = ProMP(self.dim, self.n, self.width, self.ridge, self.prior)
        out.context = self.context
        return out


def _value(x: Any) -> Any:
    return np.ravel(getattr(x, "value", x))[0]
