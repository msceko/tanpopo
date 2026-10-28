"""Group contrasts over exchangeable units, and their permutation inference.

A unit is the level at which group labels are exchangeable: a patient (``blocks``) or,
by default, a single section. Labels are permuted over units, optionally within strata
(e.g. sequencing runs), and the contrast weights each unit equally:

    c_s = +1 / (n_A_units * n_sections(unit(s)))   for sections of group-A units
    c_s = -1 / (n_B_units * n_sections(unit(s)))   for sections of group-B units

All tests run on an :class:`~tanpopo.cache.OperatorCache`, so no permutation, fold or
deflation step refits the model on cells.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy.linalg import eigh, svd
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, svds

from tanpopo.cache import OperatorCache


class ContrastDesign:
    def __init__(self, n_samples, positive, negative, blocks=None, strata=None):
        n = int(n_samples)
        positive = np.asarray(list(positive), dtype=int)
        negative = np.asarray(list(negative), dtype=int)
        if positive.size == 0 or negative.size == 0:
            raise ValueError("Both differential groups must contain at least one sample")
        if np.any((positive < 0) | (positive >= n)) or np.any((negative < 0) | (negative >= n)):
            raise ValueError("Differential groups contain an out-of-range sample index")
        if len(np.unique(positive)) != positive.size or len(np.unique(negative)) != negative.size:
            raise ValueError("Sample indices must not be repeated within a differential group")
        if np.intersect1d(positive, negative).size:
            raise ValueError("Differential groups must be disjoint")
        sign = np.zeros(n, dtype=int)
        sign[positive] = 1
        sign[negative] = -1
        if np.any(sign == 0):
            raise ValueError("Every sample must be assigned to exactly one differential group")
        blocks = np.arange(n).astype(str) if blocks is None else np.asarray(blocks).astype(str)
        if blocks.shape != (n,):
            raise ValueError("blocks must contain one value per sample")
        units = pd.unique(blocks)
        self.unit_of = np.asarray([np.flatnonzero(units == b)[0] for b in blocks])
        self.units = units
        self.unit_sizes = np.bincount(self.unit_of, minlength=units.size)
        group = np.zeros(units.size, dtype=int)
        for s, u in enumerate(self.unit_of):
            if group[u] not in (0, sign[s]):
                raise ValueError(f"Block {units[u]!r} contains samples from both groups")
            group[u] = sign[s]
        self.observed = group > 0
        if self.observed.sum() == 0 or (~self.observed).sum() == 0:
            raise ValueError("Both differential groups must contain at least one unit")
        if strata is None:
            self.unit_strata = np.zeros(units.size, dtype=int)
        else:
            strata = np.asarray(strata).astype(str)
            if strata.shape != (n,):
                raise ValueError("strata must contain one value per sample")
            unit_strata = {}
            for s, u in enumerate(self.unit_of):
                if unit_strata.setdefault(u, strata[s]) != strata[s]:
                    raise ValueError(f"Block {units[u]!r} spans several strata")
            levels = pd.unique(np.asarray([unit_strata[u] for u in range(units.size)]))
            self.unit_strata = np.asarray([np.flatnonzero(levels == unit_strata[u])[0] for u in range(units.size)])
        self.n_samples = n
        self.positive, self.negative = positive, negative
        self.blocks, self.strata = blocks, strata

    @property
    def n_units(self):
        return self.units.size

    def coefficients(self, unit_a, include=None):
        """Per-sample contrast for a unit labelling; ``include`` restricts the units used."""
        unit_a = np.asarray(unit_a, dtype=bool)
        include = np.ones(self.n_units, dtype=bool) if include is None else np.asarray(include, dtype=bool)
        n_a = np.sum(include & unit_a)
        n_b = np.sum(include & ~unit_a)
        if n_a == 0 or n_b == 0:
            raise ValueError("Both groups need at least one included unit")
        per_unit = np.where(unit_a, 1.0 / n_a, -1.0 / n_b) * include / self.unit_sizes
        return per_unit[self.unit_of]

    def _strata(self):
        return [np.flatnonzero(self.unit_strata == h) for h in np.unique(self.unit_strata)]

    def labellings(self, n_permutations, rng):
        """Unit labellings respecting strata: ``(masks, exact, total)``.

        All labellings (the observed one included) are enumerated when there are no more
        than ``n_permutations``; otherwise labellings are drawn at random within strata.
        """
        strata = self._strata()
        counts = [int(self.observed[idx].sum()) for idx in strata]
        total = math.prod(math.comb(len(idx), a) for idx, a in zip(strata, counts))
        if int(n_permutations) >= total:
            masks = []
            for combo in itertools.product(*[itertools.combinations(idx, a) for idx, a in zip(strata, counts)]):
                mask = np.zeros(self.n_units, dtype=bool)
                for chosen in combo:
                    mask[list(chosen)] = True
                masks.append(mask)
            return masks, True, total
        masks = []
        for _ in range(int(n_permutations)):
            mask = np.zeros(self.n_units, dtype=bool)
            for idx, a in zip(strata, counts):
                mask[rng.choice(idx, size=a, replace=False)] = True
            masks.append(mask)
        return masks, False, total

    @property
    def balanced(self):
        """True when every labelling's complement is also a labelling (statistics tie)."""
        return all(2 * int(self.observed[idx].sum()) == len(idx) for idx in self._strata())

    def minimum_pvalue(self, exact, total, used):
        floor = (2.0 if self.balanced else 1.0) / float(total)
        return floor if exact else max(1.0 / (used + 1.0), floor)


def _tie(x):
    # Labellings tying with the observed statistic count despite solver round-off.
    return x - 1e-7 * np.abs(x)


def _permutation_pvalues(observed, null, exact):
    exceed = np.sum(null >= _tie(np.asarray(observed))[None, :], axis=0)
    return exceed / float(len(null)) if exact else (1.0 + exceed) / (len(null) + 1.0)


def _welch(a, b, eps=1e-300):
    va = a.var(axis=0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1])
    vb = b.var(axis=0, ddof=1) if len(b) > 1 else np.zeros(b.shape[1])
    return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(va / len(a) + vb / len(b) + eps)


def top_square_modes(G, k, signed=True):
    """Leading eigenpairs of a dense symmetric matrix, ordered by |value| (signed) or value."""
    n = G.shape[0]
    k = min(int(k), n - 1)
    vals = None
    if n > max(4 * k, 256):
        try:
            vals, vecs = eigsh(G, k=k, which="LM" if signed else "LA", tol=0)
        except ArpackNoConvergence:  # degenerate spectra (e.g. rare cell types): dense fallback
            vals = None
    if vals is None:
        vals, vecs = eigh(G)
    order = np.argsort(np.abs(vals) if signed else vals)[::-1][:k]
    return vals[order], vecs[:, order]


def top_cross_modes(G, k):
    """Leading singular triplets of a dense matrix: ``(U, s, V)``."""
    k = min(int(k), min(G.shape) - 1)
    if min(G.shape) > max(4 * k, 256):
        try:
            U, s, Vt = svds(G, k=k, tol=0)
            order = np.argsort(s)[::-1]
            return U[:, order], s[order], Vt[order].T
        except ArpackNoConvergence:  # dense fallback
            pass
    U, s, Vt = svd(G, full_matrices=False)
    return U[:, :k], s[:k], Vt[:k].T


def _deflated(G, left, right):
    """``(I - L L^T) G (I - R R^T)`` as a LinearOperator (L or R may have zero columns)."""

    def proj(B, x):
        return x if B.shape[1] == 0 else x - B @ (B.T @ x)

    def matvec(x):
        return proj(left, G @ proj(right, x))

    def rmatvec(x):
        return proj(right, G.T @ proj(left, x))

    return LinearOperator(G.shape, matvec=matvec, rmatvec=rmatvec, matmat=matvec, rmatmat=rmatvec, dtype=G.dtype)


def _top_value(op, square):
    if square:
        n = op.shape[0]
        if n <= 64:
            return float(np.max(np.abs(np.linalg.eigvalsh(op @ np.eye(n)))))
        return float(np.max(np.abs(eigsh(op, k=1, which="LM", tol=1e-10, return_eigenvectors=False))))
    if min(op.shape) <= 64:
        return float(np.linalg.svd(op @ np.eye(op.shape[1]), compute_uv=False)[0])
    return float(svds(op, k=1, tol=1e-10, return_singular_vectors=False)[0])


class ContrastInference:
    """Permutation, sequential and held-out inference for one cached contrast."""

    def __init__(self, cache, design, weights, left_scale=None, right_scale=None):
        self.cache = cache
        self.design = design
        self.weights = np.asarray(weights, dtype=float)
        self.left_scale = left_scale
        self.right_scale = right_scale
        self.square = cache.kind == "square"

    def to_record(self):
        """Cache plus everything needed to rebuild this object, as a dict for ``uns``."""
        record = self.cache.to_record()
        design = self.design
        record.update({"positive": design.positive, "negative": design.negative,
                       "blocks": design.blocks, "weights": self.weights})
        optional = {"strata": design.strata, "left_scale": self.left_scale, "right_scale": self.right_scale}
        record.update({key: np.asarray(value) for key, value in optional.items() if value is not None})
        return record

    @classmethod
    def from_record(cls, record):
        cache = OperatorCache.from_record(record)
        design = ContrastDesign(
            cache.n_samples, record["positive"], record["negative"], record["blocks"], record.get("strata")
        )
        scales = [None if record.get(key) is None else np.asarray(record[key], dtype=float)
                  for key in ("left_scale", "right_scale")]
        return cls(cache, design, record["weights"], *scales)

    def operator(self, unit_a, include=None):
        coefficients = self.design.coefficients(unit_a, include) * self.weights
        right = self.left_scale if self.square else self.right_scale
        return self.cache.combine(coefficients, self.left_scale, right)

    def solve(self, k):
        """Observed modes: square ``(values, V, V)``, cross ``(s, U, V)``."""
        G = self.operator(self.design.observed)
        if self.square:
            values, V = top_square_modes(G, k, signed=True)
            return values, V, V
        U, s, V = top_cross_modes(G, k)
        return s, U, V

    def permutation_test(self, n_permutations, seed=0):
        """Max-|eigenvalue| (or max singular value) null over unit labellings."""
        masks, exact, total = self.design.labellings(n_permutations, np.random.default_rng(seed))
        null = np.array([_top_value(self.operator(mask), self.square) for mask in masks])
        return null, exact, total

    def sequential_test(self, values, left, right, n_permutations, seed=0, alpha=None, chunk=4):
        """Deflation (step-down) permutation p-values, after Vitale et al. (2017).

        The null for mode j is the top |eigenvalue| (singular value) of each relabelled
        operator after projecting out the observed modes 0..j-1, so a subdominant mode is
        compared with what the relabelled data can produce beyond the modes already
        accepted. p-values are made non-decreasing. With ``alpha`` set, testing stops at
        the first mode with p > alpha and later modes are reported as NaN (untested);
        modes are then tested ``chunk`` at a time so each relabelled operator is formed
        once per chunk rather than once per mode.
        """
        masks, exact, total = self.design.labellings(n_permutations, np.random.default_rng(seed))
        observed = np.abs(np.asarray(values, dtype=float))
        n_modes = observed.size
        pvalues = np.full(n_modes, np.nan)
        previous = 0.0
        step = n_modes if alpha is None else max(1, int(chunk))
        for start in range(0, n_modes, step):
            stop = min(n_modes, start + step)
            null = np.empty((len(masks), stop - start))
            for b, mask in enumerate(masks):
                G = self.operator(mask)
                for j in range(start, stop):
                    null[b, j - start] = _top_value(_deflated(G, left[:, :j], right[:, :j]), self.square)
            for j, p in zip(range(start, stop), _permutation_pvalues(observed[start:stop], null, exact)):
                previous = max(previous, float(p))
                pvalues[j] = previous
                if alpha is not None and previous > alpha:
                    return pvalues, exact, total
        return pvalues, exact, total

    # -------------------------------------------------------------- held-out test
    def _bases(self, rank):
        """Label-free orthonormal bases from each sample's leading spatial directions."""
        right_scale = self.left_scale if self.square else self.right_scale
        lefts, rights = [], []
        for i in range(self.cache.n_samples):
            Mi = self.cache.operators[i].astype(float)
            if self.left_scale is not None:
                Mi = Mi * self.left_scale[:, None]
            if right_scale is not None:
                Mi = Mi * right_scale[None, :]
            if self.square:
                _, V = top_square_modes(Mi, rank, signed=False)
                lefts.append(V)
            else:
                U, _, V = top_cross_modes(Mi, rank)
                lefts.append(U)
                rights.append(V)

        def orth(blocks):
            Q, s, _ = svd(np.hstack(blocks), full_matrices=False)
            return Q[:, s > 1e-8 * s[0]]

        Ul = orth(lefts)
        Ur = Ul if self.square else orth(rights)
        return Ul, Ur

    def heldout_test(self, n_modes, n_permutations, seed=0, basis_rank=50, observed_left=None, observed_right=None):
        """Leave-one-unit-out test with permutation around the whole loop.

        For every labelling: fit the contrast on all units and, for each unit, on the
        other units; match each full-data mode to its best refit mode (|cos|), score the
        held-out unit's sections on that refit axis, and compare held-out scores between
        groups with a Welch t in the full-data mode's direction. Repeating the entire
        procedure for every relabelling calibrates the test exactly (or by Monte Carlo),
        including the use of the full-data axis for matching. Computation is in a
        label-free subspace spanned by each sample's leading ``basis_rank`` spatial
        directions; ``coverage`` reports how much of each observed mode lies in it.
        ``fold_cos`` (units x modes) is each observed mode's match to its refit counterpart
        with that unit left out, and ``null_statistic`` (labellings x modes) the permutation
        distribution of t, so corrections can be recomputed without rerunning.
        """
        design = self.design
        if min(design.observed.sum(), (~design.observed).sum()) < 2:
            raise ValueError("The held-out test needs at least two units in each group")
        Ul, Ur = self._bases(basis_rank)
        right_scale = self.left_scale if self.square else self.right_scale
        compressed = []
        for i in range(self.cache.n_samples):
            Mi = self.cache.operators[i].astype(float)
            left = Ul if self.left_scale is None else self.left_scale[:, None] * Ul
            right = Ur if right_scale is None else right_scale[:, None] * Ur
            compressed.append(left.T @ (Mi @ right))
        compressed = np.stack(compressed)
        sections = [np.flatnonzero(design.unit_of == u) for u in range(design.n_units)]
        m = min(int(n_modes) + 5, min(compressed.shape[1:]) - 1)

        def solve(c, k):
            G = np.tensordot(c, compressed, axes=1)
            if self.square:
                vals, V = top_square_modes(0.5 * (G + G.T), k, signed=True)
                return vals, V, V
            U, s, V = top_cross_modes(G, k)
            return s, U, V

        def run(mask):
            c = design.coefficients(mask) * self.weights
            vals, Lf, Rf = solve(c, n_modes)
            scores = np.empty((design.n_units, len(vals)))
            fold_cos = np.empty((design.n_units, len(vals)))
            for u in range(design.n_units):
                include = np.ones(design.n_units, dtype=bool)
                include[u] = False
                _, Lu, Ru = solve(design.coefficients(mask, include) * self.weights, m)
                cl = Lf.T @ Lu
                if self.square:
                    match = np.abs(cl)
                else:
                    cr = Rf.T @ Ru
                    match = np.sqrt(np.abs(cl * cr)) * (np.sign(cl) == np.sign(cr))
                best = np.argmax(match, axis=1)
                fold_cos[u] = match[np.arange(len(best)), best]
                lu, ru = Lu[:, best], Ru[:, best]
                stats = [self.weights[s] * np.sum(lu * (compressed[s] @ ru), axis=0) for s in sections[u]]
                scores[u] = np.mean(stats, axis=0)
            direction = np.sign(vals) if self.square else np.ones(len(vals))
            direction[direction == 0] = 1.0
            t = direction * _welch(scores[mask], scores[~mask])
            return t, scores, fold_cos

        observed, scores, fold_cos = run(design.observed)
        masks, exact, total = design.labellings(n_permutations, np.random.default_rng(seed))
        null = np.stack([run(mask)[0] for mask in masks])
        pvalues = _permutation_pvalues(observed, null, exact)
        adjusted = _permutation_pvalues(observed, np.max(null, axis=1)[:, None].repeat(observed.size, 1), exact)
        result = {
            "statistic": observed,
            "pvalues": pvalues,
            "adjusted_pvalues": adjusted,
            "unit_scores": scores,
            "fold_cos": fold_cos,
            "null_statistic": null,
            "units": design.units.astype(str),
            "exact": bool(exact),
            "n_labellings": int(total),
            "draws": int(len(masks)),
            "minimum_attainable_pvalue": design.minimum_pvalue(exact, total, len(masks)),
            "basis_rank": int(basis_rank),
            "subspace_dimension": int(Ul.shape[1]),
        }
        if observed_left is not None:
            cov = np.sum((Ul.T @ observed_left) ** 2, axis=0)
            if not self.square and observed_right is not None:
                cov = np.minimum(cov, np.sum((Ur.T @ observed_right) ** 2, axis=0))
            result["coverage"] = cov[: len(observed)]
        return result
