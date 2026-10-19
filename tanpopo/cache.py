"""Exact per-sample gene-space operators for refit-free contrasts.

For biological sample s with prepared expression ``W_s`` (cells x genes), a
block-diagonal projector ``P_s`` (centring and optional covariates) and the
geometry-normalised kernel ``K_s``, the cache stores

    M_s = (P_s W_s)^T K_s (P_s W_s)         genes x genes
    v_s = diag((P_s W_s)^T (P_s W_s))       residual expression sum of squares

and, for cross programs, ``M_s = (P_t W_t)^T K_s (P_u W_u)`` with one variance vector
per side. Any weighted contrast is then exact without touching cells:

    G(c) = D_left (sum_s c_s M_s) D_right

so each label permutation, held-out fold or deflation step costs one dense eigen or
singular solve. Genes that are zero in every sample (e.g. excluded as foreign) are left
out of the stored operators. The cache can be stored in the output AnnData (``uns``) and
reloaded by ``tanpopo infer`` to recompute inference.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from tanpopo.data import Groups
from tanpopo.operators import groups_for_operator, projected_gene_operator
from tanpopo.projection import SpotProjector


def sample_projector(sample, spot_operator, tol, dtype):
    """The block of the projector belonging to one prepared square sample."""
    groups = groups_for_operator(
        spot_operator,
        sample.n_spots,
        sample_groups=Groups.single(sample.n_spots),
        label_groups=sample.labels_groups,
    )
    return SpotProjector(sample.n_spots, groups=groups, covariates=sample.covariates, tol=tol, dtype=dtype)


def cross_sample_projectors(sample, tol, dtype):
    """Target and neighbour projector blocks (sample centring + covariates) of one sample."""
    target = SpotProjector(
        sample.n_target, Groups.single(sample.n_target), sample.covariates_target, tol, dtype
    )
    neighbour = SpotProjector(
        sample.n_neighbour, Groups.single(sample.n_neighbour), sample.covariates_neighbour, tol, dtype
    )
    return target, neighbour


def _active_genes(matrices):
    """Genes non-zero in some sample; all others have zero projected rows and columns."""
    active = np.zeros(matrices[0].shape[1], dtype=bool)
    for W in matrices:
        active |= sp.csr_matrix(W).getnnz(axis=0) > 0
    return np.flatnonzero(active)


@dataclass
class OperatorCache:
    """Per-sample operators restricted to the genes active in the analysed cells.

    ``left_genes`` / ``right_genes`` index the stored genes among ``n_genes`` (None: all);
    ``restrict`` and ``expand`` move gene vectors between the full and stored spaces.
    """

    kind: str  # "square" or "cross"
    operators: np.ndarray  # (n_samples, n_left_stored, n_right_stored)
    left_variance: np.ndarray  # (n_samples, n_left_stored)
    right_variance: np.ndarray | None = None  # cross only
    left_genes: np.ndarray | None = None
    right_genes: np.ndarray | None = None
    n_genes: int | None = None

    @property
    def n_samples(self):
        return self.operators.shape[0]

    @classmethod
    def build_square(cls, samples, spot_operator, tol=1e-10, block_size=256, dtype=np.float64):
        genes = _active_genes([sample.W for sample in samples])
        operators = np.empty((len(samples), genes.size, genes.size), dtype=dtype)
        variance = np.empty((len(samples), genes.size), dtype=float)
        for i, sample in enumerate(samples):
            W = sample.W[:, genes]
            P = sample_projector(sample, spot_operator, tol, dtype)
            operators[i] = projected_gene_operator(W, sample.K, P, block_size=block_size, dtype=dtype)
            variance[i] = P.factors(W).residual_sum_of_squares(W)
        return cls("square", operators, variance, left_genes=genes, n_genes=samples[0].n_genes)

    @classmethod
    def build_cross(cls, samples, tol=1e-10, block_size=256, dtype=np.float64):
        left_genes = _active_genes([sample.W_target for sample in samples])
        right_genes = _active_genes([sample.W_neighbour for sample in samples])
        operators = np.empty((len(samples), left_genes.size, right_genes.size), dtype=dtype)
        left = np.empty((len(samples), left_genes.size), dtype=float)
        right = np.empty((len(samples), right_genes.size), dtype=float)
        for i, sample in enumerate(samples):
            Wt = sample.W_target[:, left_genes]
            Wu = sample.W_neighbour[:, right_genes]
            Pt, Pu = cross_sample_projectors(sample, tol, dtype)
            operators[i] = projected_gene_operator(Wt, sample.K, Pt, Wu, Pu, block_size, dtype)
            left[i] = Pt.factors(Wt).residual_sum_of_squares(Wt)
            right[i] = Pu.factors(Wu).residual_sum_of_squares(Wu)
        return cls("cross", operators, left, right, left_genes, right_genes, samples[0].n_genes)

    def _genes(self, side):
        return self.right_genes if side == "right" and self.kind == "cross" else self.left_genes

    def restrict(self, x, side="left"):
        """Rows of a full-gene array that belong to the stored genes."""
        genes = self._genes(side)
        return x if x is None or genes is None else np.asarray(x)[genes]

    def expand(self, x, side="left"):
        """Full-gene array from stored-gene rows (zeros elsewhere)."""
        genes = self._genes(side)
        if genes is None:
            return x
        x = np.asarray(x)
        out = np.zeros((int(self.n_genes), *x.shape[1:]), dtype=x.dtype)
        out[genes] = x
        return out

    def combine(self, coefficients, left_scale=None, right_scale=None):
        """Dense ``D_left (sum_s c_s M_s) D_right`` over the stored genes."""
        c = np.asarray(coefficients, dtype=self.operators.dtype)
        G = np.tensordot(c, self.operators, axes=1)
        if left_scale is not None:
            G *= np.asarray(left_scale, dtype=G.dtype)[:, None]
        if right_scale is not None:
            G *= np.asarray(right_scale, dtype=G.dtype)[None, :]
        return G

    def diagonal(self, coefficients):
        """``diag(sum_s c_s M_s)`` without forming the combined matrix."""
        return np.asarray(coefficients, dtype=float) @ np.diagonal(self.operators, axis1=1, axis2=2)

    def variances(self, weights):
        """Weighted residual sums of squares (left, right) used for gene scaling."""
        weights = np.asarray(weights, dtype=float)
        right = None if self.right_variance is None else weights @ self.right_variance
        return weights @ self.left_variance, right

    def to_record(self):
        """Plain dict of arrays for ``uns`` (operators are stored as one array)."""
        fields = {
            "kind": self.kind,
            "operators": self.operators,
            "left_variance": self.left_variance,
            "right_variance": self.right_variance,
            "left_genes": self.left_genes,
            "right_genes": self.right_genes,
            "n_genes": None if self.n_genes is None else int(self.n_genes),
        }
        return {key: value for key, value in fields.items() if value is not None}

    @classmethod
    def from_record(cls, record):
        def get(key, dtype=None):
            value = record.get(key)
            return None if value is None else np.asarray(value, dtype=dtype)

        n_genes = record.get("n_genes")
        return cls(
            str(record["kind"]),
            np.asarray(record["operators"]),
            get("left_variance", float),
            get("right_variance", float),
            get("left_genes", int),
            get("right_genes", int),
            None if n_genes is None else int(n_genes),
        )
