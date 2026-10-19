from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import qr


class SpotProjector:
    """Group centering plus optional covariate residualisation, P = R C.

    ``blocks`` (a ``Groups`` of contiguous biological samples) residualises covariates
    within each sample separately, so every sample has its own covariate slopes and P is
    block-diagonal across samples. ``Q`` (n x q, orthonormal, orthogonal to the centring
    groups) spans the removed covariate space.
    """

    def __init__(self, n, groups=None, covariates=None, tol=1e-10, dtype=np.float64, blocks=None):
        self.n = int(n)
        self.groups = groups
        self.dtype = np.dtype(dtype)
        self.Q = None
        self._build_residual(covariates, tol, blocks)

    def _build_residual(self, covariates, tol, blocks):
        if covariates is None:
            return
        X = np.asarray(covariates, dtype=self.dtype)
        if X.ndim == 1:
            X = X[:, None]
        X = self._center(X)
        spans = [(0, self.n)] if blocks is None else [
            (int(o), int(o + n)) for o, n in zip(blocks.offsets, blocks.lengths)
        ]
        parts = []
        for start, stop in spans:
            Q = _orthonormal_columns(X[start:stop], tol)
            if Q is not None:
                full = np.zeros((self.n, Q.shape[1]), dtype=self.dtype)
                full[start:stop] = Q
                parts.append(full)
        self.Q = np.hstack(parts) if parts else None

    def _center(self, X):
        X = np.asarray(X, dtype=self.dtype)
        if self.groups is None:
            return X
        out = np.array(X, copy=True, dtype=self.dtype)
        for off, length in zip(self.groups.offsets, self.groups.lengths):
            sl = slice(int(off), int(off + length))
            out[sl] -= out[sl].mean(axis=0, keepdims=True)
        return out

    def apply(self, X, residualise=True):
        X = self._center(X)
        if residualise and self.Q is not None:
            X = X - self.Q @ (self.Q.T @ X)
        return X

    def adjoint(self, X, residualise=True):
        if residualise and self.Q is not None:
            X = X - self.Q @ (self.Q.T @ X)
        return self._center(X)

    def factors(self, W):
        """Low-rank form of the projected expression, ``P W = W - Z M - Q T``.

        ``Z`` is the sparse group-indicator matrix (or None), ``M`` the group means of W
        and ``T = Q^T W``. Lets callers build projected products and diagonals in gene
        blocks without materialising ``P W``.
        """
        return ProjectionFactors.from_projector(W, self)


class ProjectionFactors:
    """``P W = W - Z M - Q T`` for a sparse expression matrix W (cells x genes)."""

    def __init__(self, Z, M, Q, T):
        self.Z, self.M, self.Q, self.T = Z, M, Q, T

    @classmethod
    def from_projector(cls, W, projector):
        W = sp.csr_matrix(W)
        Z = M = T = None
        groups = projector.groups
        if groups is not None:
            lengths = np.asarray(groups.lengths, dtype=np.int64)
            rows = np.concatenate(
                [np.arange(o, o + n) for o, n in zip(np.asarray(groups.offsets), lengths)]
            )
            codes = np.repeat(np.arange(lengths.size), lengths)
            Z = sp.csr_matrix(
                (np.ones(rows.size), (rows, codes)), shape=(W.shape[0], lengths.size)
            )
            M = np.asarray((Z.T @ W).todense()) / np.maximum(lengths, 1)[:, None]
        if projector.Q is not None:
            T = np.asarray(W.T @ projector.Q).T
        return cls(Z, M, projector.Q, T)

    def correction(self, cols):
        """Dense ``Z M[:, cols] + Q T[:, cols]`` (the part removed from W[:, cols])."""
        out = 0.0
        if self.Z is not None:
            out = self.Z @ self.M[:, cols]
        if self.Q is not None:
            out = out + self.Q @ self.T[:, cols]
        return out

    def subtract_transpose_product(self, Y):
        """``M^T (Z^T Y) + T^T (Q^T Y)``: the factor part of ``(P W)^T Y``."""
        out = 0.0
        if self.Z is not None:
            out = self.M.T @ np.asarray(self.Z.T @ Y)
        if self.Q is not None:
            out = out + self.T.T @ (self.Q.T @ Y)
        return out

    def residual_sum_of_squares(self, W):
        """``diag((P W)^T (P W))`` from sparse column sums (no densification)."""
        W = sp.csr_matrix(W)
        ss = np.asarray(W.multiply(W).sum(axis=0)).ravel().astype(float)
        if self.Z is not None:
            lengths = np.asarray(self.Z.sum(axis=0)).ravel()
            ss -= np.sum(lengths[:, None] * self.M * self.M, axis=0)
        if self.T is not None:
            ss -= np.sum(self.T * self.T, axis=0)
        return np.maximum(ss, 0.0)


def _orthonormal_columns(X, tol):
    Q, R, _ = qr(X, mode="economic", pivoting=True)
    if not R.size:
        return None
    d = np.abs(np.diag(R))
    if d.size == 0 or d.max() == 0:
        return None
    keep = d > tol * max(X.shape) * d.max()
    return Q[:, keep] if np.any(keep) else None
