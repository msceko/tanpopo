from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh, svd
from scipy.sparse.linalg import eigsh, svds

from tanpopo.cache import OperatorCache, cross_sample_projectors, sample_projector
from tanpopo.contrast import ContrastDesign, ContrastInference, top_cross_modes, top_square_modes
from tanpopo.data import (
    Groups,
    concatenate_cross_samples,
    concatenate_samples,
    prepare_cross_samples,
    prepare_samples,
)
from tanpopo.geometry import VALID_GEOMETRY_NORMALISATIONS
from tanpopo.inference import max_statistic_pvalues, select_modes
from tanpopo.operators import (
    BetweenLabelTransform,
    BilinearGeneOperator,
    CrossGeneOperator,
    GeneKernel,
    ProjectorTransform,
    SpotOperatorSpec,
    WithinLabelTransform,
    expression_scale_from_variance,
    gene_expression_variance,
    gene_spatial_covariance_diag,
    projected_svd,
)
from tanpopo.projection import SpotProjector
from tanpopo.utils import column_normalize, timed

VALID_OBJECTIVES = {"covariance", "gene_standardized", "gain"}


def _record_label_permutation(model, design, exact, total, used):
    model.permutation_exact_ = bool(exact)
    model.permutation_labellings_ = int(total)
    model.permutation_draws_ = int(used)
    model.minimum_attainable_pvalue_ = design.minimum_pvalue(exact, total, used)


def _resolve_scale_exponent(objective, scale_exponent):
    """Gene-scaling exponent alpha: genes are scaled by residual variance ** (-alpha / 2).

    ``objective='covariance'`` defaults to alpha = 0 (no scaling) and accepts any alpha in
    [0, 1]; ``objective='gene_standardized'`` is the alpha = 1 special case.
    """
    if objective == "gene_standardized":
        if scale_exponent is not None and float(scale_exponent) != 1.0:
            raise ValueError(
                "objective='gene_standardized' fixes scale_exponent=1; use "
                "objective='covariance' with scale_exponent in [0, 1] for partial scaling"
            )
        return 1.0
    if scale_exponent is None:
        return 0.0
    value = float(scale_exponent)
    if not 0.0 <= value <= 1.0:
        raise ValueError("scale_exponent must lie in [0, 1]")
    if objective == "gain" and value != 0.0:
        raise ValueError("scale_exponent is not defined for objective='gain'")
    return value


def _depth_correlation(scores, W):
    """Pearson correlation of each score column with genes detected per cell."""
    detected = np.asarray((W != 0).sum(axis=1), dtype=float).ravel()
    scores = np.asarray(scores, dtype=float)
    if detected.size < 3 or np.std(detected) == 0:
        return np.full(scores.shape[1], np.nan)
    d = (detected - detected.mean()) / detected.std()
    sd = scores.std(axis=0)
    centred = scores - scores.mean(axis=0, keepdims=True)
    out = np.full(scores.shape[1], np.nan)
    ok = sd > 0
    out[ok] = (d @ centred[:, ok]) / (len(d) * sd[ok])
    return out


def _square_sample_statistics(phi, samples, weights, signs):
    """Per-sample decomposition of fitted square-mode statistics.

    ``phi`` holds concatenated mode scores in prepared cell order. For each sample s,
    ``covariance_s = phi_s^T K_s phi_s`` and ``statistic_s = weight_s * covariance_s``
    (unit pair mass under ``n_spots`` weighting), so that
    ``sum_s sign_s * statistic_s`` equals the fitted eigenvalue for the covariance
    objectives. Moran's I uses the sample's own kernel mass.
    """
    phi = np.asarray(phi, dtype=float)
    signs = np.ones(len(samples)) if signs is None else np.asarray(signs, dtype=float)
    cov, var, moran, depth = [], [], [], []
    start = 0
    for sample in samples:
        stop = start + sample.n_spots
        block = phi[start:stop]
        start = stop
        quad = np.sum(block * (sample.K @ block), axis=0)
        ss = np.sum(block * block, axis=0)
        mass = float(sample.K.sum())
        cov.append(quad)
        var.append(ss / max(sample.n_spots, 1))
        # Moran-type ratio on the operator kernel (degree- and geometry-normalised), kept
        # as ``sample_mode_moran``; the diagnostics report the textbook Moran's I instead
        # (``tanpopo.diagnostics.morans_i``).
        with np.errstate(divide="ignore", invalid="ignore"):
            moran.append(np.where(ss > 0, (sample.n_spots / mass) * quad / ss, np.nan))
        depth.append(_depth_correlation(block, sample.W))
    cov = np.vstack(cov)
    statistic = np.asarray(weights, dtype=float)[:, None] * cov
    return {
        "sample_mode_covariance_": cov,
        "sample_mode_statistic_": statistic,
        "sample_mode_variance_": np.vstack(var),
        "sample_mode_moran_": np.vstack(moran),
        "sample_mode_depth_correlation_": np.vstack(depth),
        "aggregate_mode_statistic_": signs @ statistic,
    }


SAMPLE_STATISTIC_MATRICES = (
    "sample_mode_covariance_",
    "sample_mode_statistic_",
    "sample_mode_variance_",
    "sample_mode_moran_",
    "sample_mode_depth_correlation_",
    "sample_target_depth_correlation_",
    "sample_neighbour_depth_correlation_",
)
SAMPLE_STATISTIC_VECTORS = (
    "aggregate_mode_statistic_",
    "contrast_mode_statistic_",
    "group_a_mode_statistic_",
    "group_b_mode_statistic_",
    "mode_mirror_cosine_",
    "permutation_pvalues_",
)


def _truncate_statistics(model, n_modes):
    for name in SAMPLE_STATISTIC_MATRICES:
        if hasattr(model, name):
            setattr(model, name, getattr(model, name)[:, :n_modes])
    for name in SAMPLE_STATISTIC_VECTORS:
        if hasattr(model, name):
            setattr(model, name, getattr(model, name)[:n_modes])


def _sample_weights(samples, mode):
    if mode == "none":
        return np.ones(len(samples), dtype=float)
    if mode == "n_spots":
        return 1.0 / np.asarray([s.n_spots for s in samples], dtype=float)
    raise ValueError("sample_weighting must be 'none' or 'n_spots'")


def _weighted_block_kernel(samples, weights, signs=None):
    signs = np.ones(len(samples)) if signs is None else np.asarray(signs, dtype=float)
    return sp.block_diag(
        [float(w * sign) * sample.K for sample, w, sign in zip(samples, weights, signs)],
        format="csr",
    )


def _row_scale(samples, weights):
    return np.concatenate(
        [np.full(s.n_spots, np.sqrt(float(w)), dtype=float) for s, w in zip(samples, weights)]
    )


def _cross_sample_weights(samples, mode):
    if mode == "none":
        return np.ones(len(samples), dtype=float)
    if mode == "n_spots":
        effective_n = np.sqrt(
            np.asarray([sample.n_target * sample.n_neighbour for sample in samples], dtype=float)
        )
        return 1.0 / effective_n
    raise ValueError("sample_weighting must be 'none' or 'n_spots'")


def _cross_row_scale(samples, weights, side):
    attr = "n_target" if side == "target" else "n_neighbour"
    return np.concatenate(
        [
            np.full(getattr(sample, attr), np.sqrt(float(weight)), dtype=float)
            for sample, weight in zip(samples, weights)
        ]
    )


def _orient_cross_pairs(target_loadings, neighbour_loadings):
    target_loadings = column_normalize(target_loadings)
    neighbour_loadings = column_normalize(neighbour_loadings)
    orient_idx = np.argmax(np.abs(target_loadings), axis=0)
    pair_sign = np.sign(target_loadings[orient_idx, np.arange(target_loadings.shape[1])])
    pair_sign[pair_sign == 0] = 1
    return (
        target_loadings * pair_sign[None, :],
        neighbour_loadings * pair_sign[None, :],
    )


def _orient_columns(V):
    V = np.asarray(V, dtype=float)
    if V.ndim == 1:
        V = V[:, None]
    idx = np.argmax(np.abs(V), axis=0)
    signs = np.sign(V[idx, np.arange(V.shape[1])])
    signs[signs == 0] = 1
    return V * signs[None, :]


def _split_spot_modes(phi, samples):
    output = []
    start = 0
    for sample in samples:
        stop = start + sample.n_spots
        output.append(np.asarray(phi[start:stop])[sample.inv_order])
        start = stop
    return output


def _random_label_permutation(sample, rng, within_labels=False):
    """Permutation of spatial identities for a prepared sample."""
    if not within_labels:
        return rng.permutation(sample.n_spots)
    permutation = np.arange(sample.n_spots)
    for offset, length in zip(sample.labels_groups.offsets, sample.labels_groups.lengths):
        indices = np.arange(int(offset), int(offset + length))
        permutation[indices] = rng.permutation(indices)
    return permutation


def _permuted_square_samples(samples, rng, within_labels=False):
    output = []
    for sample in samples:
        permutation = _random_label_permutation(sample, rng, within_labels=within_labels)
        K = sample.K[permutation][:, permutation].tocsr()
        output.append(replace(sample, K=K))
    return output


def _permuted_cross_samples(samples, rng):
    output = []
    for sample in samples:
        permutation = rng.permutation(sample.n_neighbour)
        K = sample.K[:, permutation].tocsr()
        output.append(replace(sample, K=K))
    return output


def _solve_gene_operator(op, n_components, signed=False, tol=0, maxiter=None):
    g = op.shape[0]
    k = min(int(n_components), g - 1)
    if k < 1:
        raise ValueError("At least two genes are required")
    which = "LM" if signed else "LA"
    vals, vecs = eigsh(op.as_scipy(), k=k, which=which, tol=tol, maxiter=maxiter)
    order = np.argsort(np.abs(vals))[::-1] if signed else np.argsort(vals)[::-1]
    return vals[order], _orient_columns(vecs[:, order])


def _solve_dense(H, n_components, signed=False):
    vals, vecs = eigh(np.asarray(H, dtype=float))
    order = np.argsort(np.abs(vals))[::-1] if signed else np.argsort(vals)[::-1]
    order = order[: min(int(n_components), len(order))]
    return vals[order], _orient_columns(vecs[:, order])


class SpatialProgramModel:
    """Geometry-standardised multigene spatial covariance programs.

    The core statistic is a zero-self-edge pair covariance ``Y.T @ A @ Y``.
    Geometry normalisation is applied to ``A`` before expression enters the
    gene-space eigensolver.

    Objectives
    ----------
    covariance
        Maximise the geometry-standardised cross-cell spatial covariance
        ``v.T @ Y.T @ A @ Y @ v``.
    gene_standardized
        The same numerator after scaling each gene by ordinary residual expression
        variance. The denominator is positive expression variance rather than spatial
        autocovariance.
    gain
        Solve the spatial-gain generalized problem on a truncated expression
        subspace: Y^T A Y v = lambda (Y^T Y + ridge I) v.
    """

    def __init__(
        self,
        radius,
        objective="covariance",
        spot_operator="sample",
        sample_weighting="none",
        expression_rank=50,
        gain_ridge=1e-8,
        graph_normalisation="symmetric",
        geometry_normalisation="distance",
        distance_bins=10,
        covariates_tol=1e-10,
        block_size=256,
        dtype=np.float64,
        verbose=False,
        scale_exponent=None,
    ):
        if objective not in VALID_OBJECTIVES:
            raise ValueError(f"objective must be one of {sorted(VALID_OBJECTIVES)}")
        if geometry_normalisation not in VALID_GEOMETRY_NORMALISATIONS:
            raise ValueError(
                "geometry_normalisation must be one of " f"{sorted(VALID_GEOMETRY_NORMALISATIONS)}"
            )
        if int(distance_bins) < 1:
            raise ValueError("distance_bins must be positive")
        self.radius = float(radius)
        self.objective = objective
        self.scale_exponent = _resolve_scale_exponent(objective, scale_exponent)
        self.spot_operator = spot_operator
        self.sample_weighting = sample_weighting
        self.expression_rank = int(expression_rank)
        self.gain_ridge = float(gain_ridge)
        self.graph_normalisation = graph_normalisation
        self.geometry_normalisation = geometry_normalisation
        self.distance_bins = int(distance_bins)
        self.covariates_tol = covariates_tol
        self.block_size = block_size
        self.dtype = np.dtype(dtype)
        self.verbose = verbose

    _use_operator_cache = False

    def fit(
        self,
        W,
        coords,
        n_components,
        labels=None,
        covariates=None,
        masks=None,
        tol=0,
        maxiter=None,
        signs=None,
    ):
        with timed("Preparing samples", self.verbose):
            self.samples = prepare_samples(
                W,
                coords,
                self.radius,
                labels=labels,
                covariates=covariates,
                masks=masks,
                dtype=self.dtype,
                graph_normalisation=self.graph_normalisation,
                geometry_normalisation=self.geometry_normalisation,
                distance_bins=self.distance_bins,
            )
        self.geometry_diagnostics_ = [sample.geometry_diagnostics for sample in self.samples]
        if signs is not None and len(signs) != len(self.samples):
            raise ValueError("signs must contain one value per sample")
        signed = signs is not None and np.any(np.asarray(signs) < 0)
        with timed("Building and solving spatial objective", self.verbose):
            if self.objective == "gain":
                self._fit_gain(n_components, signs=signs, signed=signed, tol=tol)
            elif self._use_operator_cache:
                self._fit_covariance_cached(n_components, signs=signs, signed=signed)
            else:
                self._fit_covariance(
                    n_components,
                    signs=signs,
                    signed=signed,
                    tol=tol,
                    maxiter=maxiter,
                )
        return self

    def operator_cache(self):
        """Per-sample exact gene-space operators (built once, reused by all contrasts)."""
        if getattr(self, "operator_cache_", None) is None:
            with timed("Building per-sample operator cache", self.verbose):
                self.operator_cache_ = OperatorCache.build_square(
                    self.samples, self.spot_operator, self.covariates_tol, self.block_size, self.dtype
                )
        return self.operator_cache_

    def _sample_scores(self, loadings):
        """Projected spot scores per sample (prepared cell order), concatenated."""
        return np.vstack(
            [
                sample_projector(sample, self.spot_operator, self.covariates_tol, self.dtype).apply(
                    np.asarray(sample.W @ loadings)
                )
                for sample in self.samples
            ]
        )

    def _set_square_solution(self, vals, solver_vectors, raw_loadings, weights, signs, spatial_diag):
        loadings = column_normalize(raw_loadings)
        phi = self._sample_scores(loadings)
        self.eigenvalues = vals
        self.eigenvectors = solver_vectors
        self.gene_loadings = loadings
        self.spot_modes = _split_spot_modes(phi, self.samples)
        self.gene_scores = loadings * np.sqrt(np.maximum(np.abs(vals), 1e-12))[None, :]
        self.gene_spatial_scores_ = spatial_diag
        self.sample_coefficients_ = weights * (
            np.ones(len(weights)) if signs is None else np.asarray(signs, dtype=float)
        )
        # Scores in the solver's (scaled) units so per-sample statistics sum to lambda.
        norms = np.linalg.norm(np.asarray(raw_loadings, dtype=float), axis=0)
        for name, value in _square_sample_statistics(
            np.asarray(phi) * norms[None, :], self.samples, weights, signs
        ).items():
            setattr(self, name, value)

    def _gene_scale(self, variance):
        if self.scale_exponent <= 0:
            self.gene_scale_ = None
            return None
        self.gene_expression_variance_ = variance
        self.gene_scale_ = expression_scale_from_variance(variance, exponent=self.scale_exponent)
        return self.gene_scale_

    def _fit_covariance_cached(self, n_components, signs, signed):
        cache = self.operator_cache()
        weights = _sample_weights(self.samples, self.sample_weighting)
        coefficients = weights * (np.ones(len(weights)) if signs is None else np.asarray(signs, dtype=float))
        scale = self._gene_scale(cache.expand(cache.variances(weights)[0]))
        G = cache.combine(coefficients, cache.restrict(scale), cache.restrict(scale))
        vals, V = top_square_modes(G, n_components, signed=signed)
        V = cache.expand(_orient_columns(V))
        raw = V if scale is None else scale[:, None] * V
        self._set_square_solution(vals, V, raw, weights, signs, cache.expand(cache.diagonal(coefficients)))

    def _concatenated_state(self, signs=None):
        Wc, _, sample_groups, label_groups, covc = concatenate_samples(self.samples)
        weights = _sample_weights(self.samples, self.sample_weighting)
        K = _weighted_block_kernel(self.samples, weights, signs=signs)
        spec = SpotOperatorSpec(self.spot_operator)
        S = spec.build(
            K,
            sample_groups=sample_groups,
            label_groups=label_groups,
            covariates=covc,
            tol=self.covariates_tol,
            dtype=self.dtype,
        )
        return Wc, S, sample_groups, label_groups, covc, weights

    def _fit_covariance(self, n_components, signs, signed, tol, maxiter):
        Wc, S, _, _, _, weights = self._concatenated_state(signs=signs)
        # Gene scaling uses positive ordinary residual variance (never spatial
        # autocovariance): scale_g = variance_g ** (-alpha / 2). Stored loadings are then
        # projection weights scale * v; the raw-space expression pattern is loadings / scale**2.
        scale = None
        if self.scale_exponent > 0:
            W_for_scale = sp.diags(_row_scale(self.samples, weights), format="csr") @ Wc
            scale = self._gene_scale(gene_expression_variance(W_for_scale, S.projector, eps=1e-12))
        else:
            self.gene_scale_ = None
        op = GeneKernel(Wc, S, gene_scale=scale, dtype=self.dtype)
        vals, solver_vectors = _solve_gene_operator(
            op, n_components, signed=signed, tol=tol, maxiter=maxiter
        )
        self._set_square_solution(
            vals,
            solver_vectors,
            op.loadings_from_solver_vectors(solver_vectors),
            weights,
            signs,
            gene_spatial_covariance_diag(Wc, S, block_size=self.block_size),
        )

    def _prepare_gain_basis(self, n_components, tol):
        """Cache the expression-side basis shared by all spatial permutations."""
        Wc, _, sample_groups, label_groups, covc = concatenate_samples(self.samples)
        weights = _sample_weights(self.samples, self.sample_weighting)
        base_K = sp.block_diag([sample.K for sample in self.samples], format="csr")
        spec = SpotOperatorSpec(self.spot_operator)
        S_base = spec.build(
            base_K,
            sample_groups=sample_groups,
            label_groups=label_groups,
            covariates=covc,
            tol=self.covariates_tol,
            dtype=self.dtype,
        )
        row_scale = _row_scale(self.samples, weights)
        rank = max(self.expression_rank, int(n_components) + 2)
        U, singular, Vt = projected_svd(
            Wc,
            S_base.projector,
            rank=rank,
            row_scale=row_scale,
            dtype=self.dtype,
            tol=tol,
        )
        denom = np.sqrt(np.square(singular) + self.gain_ridge)
        gain_scale = np.divide(singular, denom, out=np.zeros_like(singular), where=denom > 0)
        cache = {
            "Wc": Wc,
            "sample_groups": sample_groups,
            "label_groups": label_groups,
            "covariates": covc,
            "weights": weights,
            "spec": spec,
            "S_base": S_base,
            "U": U,
            "singular": singular,
            "Vt": Vt,
            "denom": denom,
            "gain_scale": gain_scale,
        }
        self._gain_basis_ = cache
        return cache

    def _gain_solve(self, cache, kernels, coefficients, n_components, signed):
        K_signed = sp.block_diag(
            [float(coefficient) * K for K, coefficient in zip(kernels, coefficients)],
            format="csr",
        )
        S_signed = cache["spec"].build(
            K_signed,
            sample_groups=cache["sample_groups"],
            label_groups=cache["label_groups"],
            covariates=cache["covariates"],
            tol=self.covariates_tol,
            dtype=self.dtype,
        )
        U = cache["U"]
        gain_scale = cache["gain_scale"]
        H0 = U.T @ S_signed.apply(U)
        H = gain_scale[:, None] * H0 * gain_scale[None, :]
        return _solve_dense(H, n_components, signed=signed)

    def _fit_gain(self, n_components, signs, signed, tol):
        cache = self._prepare_gain_basis(n_components, tol)
        coefficients = (
            np.ones(len(self.samples), dtype=float)
            if signs is None
            else np.asarray(signs, dtype=float)
        )
        vals, a = self._gain_solve(
            cache,
            [sample.K for sample in self.samples],
            coefficients,
            n_components,
            signed,
        )
        denom = cache["denom"]
        loadings = cache["Vt"].T @ ((1.0 / np.maximum(denom, 1e-12))[:, None] * a)
        loadings = column_normalize(loadings)
        phi = cache["S_base"].projector.apply(cache["Wc"] @ loadings)

        self.eigenvalues = vals
        self.eigenvectors = a
        self.gene_loadings = loadings
        self.spot_modes = _split_spot_modes(phi, self.samples)
        self.gene_scores = loadings * np.sqrt(np.maximum(np.abs(vals), 1e-12))[None, :]
        self.gene_spatial_scores_ = gene_spatial_covariance_diag(
            cache["Wc"], cache["S_base"], block_size=self.block_size
        )
        self.expression_singular_values_ = cache["singular"]
        self.sample_coefficients_ = cache["weights"] * coefficients
        for name, value in _square_sample_statistics(
            phi, self.samples, cache["weights"], coefficients
        ).items():
            setattr(self, name, value)

    def gene_spatial_scores(self):
        return self.gene_spatial_scores_.copy()

    def truncate_modes(self, n_modes):
        """Keep the first ``n_modes`` fitted programs, allowing zero."""
        n_modes = int(n_modes)
        if n_modes < 0 or n_modes > len(self.eigenvalues):
            raise ValueError("n_modes is outside the fitted mode range")
        self.eigenvalues = self.eigenvalues[:n_modes]
        self.gene_loadings = self.gene_loadings[:, :n_modes]
        self.gene_scores = self.gene_scores[:, :n_modes]
        self.eigenvectors = self.eigenvectors[:, :n_modes]
        self.spot_modes = [mode[:, :n_modes] for mode in self.spot_modes]
        _truncate_statistics(self, n_modes)
        self.selected_modes_ = n_modes
        return self

    def permutation_test(self, n_permutations=100, seed=0, tol=0, maxiter=None):
        """Random-label max-eigenvalue test for fitted spatial programs.

        Spatial identities are permuted independently within biological samples.
        For label-centred analyses the permutation is restricted within labels,
        testing residual spatial information beyond the label structure.
        """
        n_permutations = int(n_permutations)
        if n_permutations <= 0:
            self.permutation_pvalues_ = np.full(len(self.eigenvalues), np.nan)
            self.permutation_max_eigenvalues_ = np.empty(0)
            return self.permutation_pvalues_
        rng = np.random.default_rng(seed)
        k = len(self.eigenvalues)
        null = np.empty(n_permutations, dtype=float)
        within_labels = self.spot_operator == "label"
        for b in range(n_permutations):
            samples = _permuted_square_samples(self.samples, rng, within_labels=within_labels)
            if self.objective == "gain":
                values, _ = self._gain_solve(
                    self._gain_basis_,
                    [sample.K for sample in samples],
                    np.ones(len(samples), dtype=float),
                    k,
                    signed=False,
                )
                null[b] = float(values[0])
                continue
            tmp = SpatialProgramModel(
                self.radius,
                objective=self.objective,
                spot_operator=self.spot_operator,
                sample_weighting=self.sample_weighting,
                expression_rank=self.expression_rank,
                gain_ridge=self.gain_ridge,
                graph_normalisation=self.graph_normalisation,
                geometry_normalisation=self.geometry_normalisation,
                distance_bins=self.distance_bins,
                covariates_tol=self.covariates_tol,
                block_size=self.block_size,
                dtype=self.dtype,
                verbose=False,
                scale_exponent=self.scale_exponent if self.objective == "covariance" else None,
            )
            tmp.samples = samples
            tmp._fit_covariance(k, signs=None, signed=False, tol=tol, maxiter=maxiter)
            null[b] = float(tmp.eigenvalues[0])
        observed = np.asarray(self.eigenvalues, dtype=float)
        selection = select_modes(observed, null, alpha=0.05)
        self.permutation_max_eigenvalues_ = null
        self.permutation_pvalues_ = selection.pvalues
        return self.permutation_pvalues_

    def select_modes(self, alpha=0.05, sequential=False):
        """Max-statistic selection, or step-down selection after ``sequential_test``."""
        if not hasattr(self, "permutation_max_eigenvalues_"):
            raise RuntimeError("Run permutation_test before select_modes")
        observed = getattr(self, "_selection_observed_", self.eigenvalues)
        selection = select_modes(
            observed,
            self.permutation_max_eigenvalues_,
            alpha=alpha,
            exact=getattr(self, "permutation_exact_", False),
            pvalues=self.sequential_pvalues_ if sequential else None,
        )
        self.mode_selection_ = selection
        return selection


class SharedSpatialProgramModel(SpatialProgramModel):
    def __init__(self, *args, sample_weighting="n_spots", **kwargs):
        super().__init__(*args, sample_weighting=sample_weighting, **kwargs)


class DifferentialSpatialProgramModel(SpatialProgramModel):
    """Spatial programs whose covariance differs between two groups of samples.

    The operator is the difference of group means of per-sample operators. With
    ``blocks`` (e.g. patient ids, one per sample) labels are exchangeable at the block
    level and each block counts once; ``strata`` (e.g. runs) restrict permutations to
    within strata. Covariance objectives are solved from an exact per-sample operator
    cache, so permutation, sequential and held-out tests never refit on cells.
    """

    _use_operator_cache = True

    def __init__(
        self,
        radius,
        positive_samples,
        negative_samples,
        *args,
        sample_weighting="n_spots",
        blocks=None,
        strata=None,
        **kwargs,
    ):
        super().__init__(radius, *args, sample_weighting=sample_weighting, **kwargs)
        self.positive_samples = list(positive_samples)
        self.negative_samples = list(negative_samples)
        self.blocks = blocks
        self.strata = strata

    def fit(self, W, coords, n_components, labels=None, covariates=None, masks=None, **kwargs):
        n = len(W) if isinstance(W, (list, tuple)) else 1
        self.design_ = ContrastDesign(
            n, self.positive_samples, self.negative_samples, self.blocks, self.strata
        )
        contrast = self.design_.coefficients(self.design_.observed)
        result = super().fit(
            W,
            coords,
            n_components,
            labels=labels,
            covariates=covariates,
            masks=masks,
            signs=contrast,
            **kwargs,
        )
        _set_group_statistics(self, contrast)
        return result

    def contrast_inference(self):
        if self.objective == "gain":
            raise ValueError("cached contrast inference requires a covariance objective")
        weights = _sample_weights(self.samples, self.sample_weighting)
        cache = self.operator_cache()
        return ContrastInference(cache, self.design_, weights, cache.restrict(self.gene_scale_))

    def permutation_test(self, n_permutations=100, seed=0, tol=0, maxiter=None):
        """Two-sided label permutation test (over blocks) with max-|eigenvalue| FWER control."""
        n_permutations = int(n_permutations)
        if n_permutations <= 0:
            self.permutation_pvalues_ = np.full(len(self.eigenvalues), np.nan)
            self.permutation_max_abs_eigenvalues_ = np.empty(0)
            return self.permutation_pvalues_
        if self.objective == "gain":
            masks, exact, total = self.design_.labellings(n_permutations, np.random.default_rng(seed))
            kernels = [sample.K for sample in self.samples]
            null = np.array(
                [
                    np.max(np.abs(self._gain_solve(self._gain_basis_, kernels, self.design_.coefficients(mask), len(self.eigenvalues), signed=True)[0]))
                    for mask in masks
                ]
            )
        else:
            null, exact, total = self.contrast_inference().permutation_test(n_permutations, seed)
        observed = np.abs(self.eigenvalues)
        pvalues = max_statistic_pvalues(observed, null, exact=exact)
        _record_label_permutation(self, self.design_, exact, total, len(null))
        self.permutation_max_abs_eigenvalues_ = null
        self.permutation_max_eigenvalues_ = null
        self._selection_observed_ = observed
        self.permutation_pvalues_ = pvalues
        return pvalues

    def sequential_test(self, n_permutations=100, seed=0, alpha=None):
        """Deflation permutation p-values for successive modes (see ContrastInference)."""
        vectors = self.operator_cache().restrict(self.eigenvectors)
        p, exact, total = self.contrast_inference().sequential_test(
            self.eigenvalues, vectors, vectors, n_permutations, seed, alpha
        )
        self.sequential_pvalues_ = p
        return p

    def heldout_test(self, n_permutations=1000, seed=0, basis_rank=50):
        """Leave-one-block-out test permuted around the whole loop (see ContrastInference)."""
        self.heldout_ = self.contrast_inference().heldout_test(
            len(self.eigenvalues),
            n_permutations,
            seed,
            basis_rank,
            observed_left=self.operator_cache().restrict(self.eigenvectors),
        )
        return self.heldout_


def _set_group_statistics(model, contrast):
    """Contrast and per-group statistics weighted exactly as the contrast (blocks count once)."""
    contrast = np.asarray(contrast, dtype=float)
    model.contrast_coefficients_ = contrast
    model.contrast_mode_statistic_ = np.asarray(model.aggregate_mode_statistic_).copy()
    positive = contrast > 0
    model.group_a_mode_statistic_ = np.abs(contrast[positive]) @ model.sample_mode_statistic_[positive]
    model.group_b_mode_statistic_ = np.abs(contrast[~positive]) @ model.sample_mode_statistic_[~positive]


class _CrossSpatialProgramBase:
    """Shared implementation for single- and multi-sample cross programs."""

    def __init__(
        self,
        radius,
        objective="covariance",
        sample_weighting="none",
        expression_rank=50,
        gain_ridge=1e-8,
        graph_normalisation="symmetric",
        geometry_normalisation="distance",
        distance_bins=10,
        covariates_tol=1e-10,
        block_size=256,
        dtype=np.float64,
        verbose=False,
        scale_exponent=None,
    ):
        if objective not in VALID_OBJECTIVES:
            raise ValueError(f"objective must be one of {sorted(VALID_OBJECTIVES)}")
        if geometry_normalisation not in VALID_GEOMETRY_NORMALISATIONS:
            raise ValueError(
                "geometry_normalisation must be one of " f"{sorted(VALID_GEOMETRY_NORMALISATIONS)}"
            )
        if int(distance_bins) < 1:
            raise ValueError("distance_bins must be positive")
        self.radius = float(radius)
        self.objective = objective
        self.scale_exponent = _resolve_scale_exponent(objective, scale_exponent)
        self.sample_weighting = sample_weighting
        self.expression_rank = int(expression_rank)
        self.gain_ridge = float(gain_ridge)
        self.graph_normalisation = graph_normalisation
        self.geometry_normalisation = geometry_normalisation
        self.distance_bins = int(distance_bins)
        self.covariates_tol = covariates_tol
        self.block_size = block_size
        self.dtype = np.dtype(dtype)
        self.verbose = verbose

    _use_operator_cache = False

    def operator_cache(self):
        """Per-sample exact target x neighbour gene operators (built once)."""
        if getattr(self, "operator_cache_", None) is None:
            with timed("Building per-sample cross operator cache", self.verbose):
                self.operator_cache_ = OperatorCache.build_cross(
                    self.samples, self.covariates_tol, self.block_size, self.dtype
                )
        return self.operator_cache_

    def _fit_prepared(self, samples, n_components, tol=0, contrast=None):
        self.samples = samples
        self.operator_cache_ = None
        self.geometry_diagnostics_ = [sample.geometry_diagnostics for sample in samples]
        weights = _cross_sample_weights(samples, self.sample_weighting)
        if contrast is None:
            contrast = np.ones(len(samples), dtype=float)
        else:
            contrast = np.asarray(contrast, dtype=float)
            if contrast.shape != (len(samples),):
                raise ValueError("contrast must contain one coefficient per sample")

        self._statistic_scale_ = 1.0
        if self.objective != "gain" and self._use_operator_cache:
            self._fit_covariance_cached(weights, contrast, n_components)
        else:
            (
                W_target,
                W_neighbour,
                target_groups,
                neighbour_groups,
                cov_target,
                cov_neighbour,
            ) = concatenate_cross_samples(samples)
            # Covariates are residualised within each sample (block-diagonal projectors).
            Pt = SpotProjector(
                W_target.shape[0], target_groups, cov_target, self.covariates_tol,
                dtype=self.dtype, blocks=target_groups,
            )
            Pu = SpotProjector(
                W_neighbour.shape[0], neighbour_groups, cov_neighbour, self.covariates_tol,
                dtype=self.dtype, blocks=neighbour_groups,
            )
            fit = self._fit_gain if self.objective == "gain" else self._fit_covariance
            fit(W_target, W_neighbour, Pt, Pu, samples, weights, contrast, n_components, tol)

        self.target_modes, self.neighbour_modes = [], []
        for sample in samples:
            Pt_s, Pu_s = cross_sample_projectors(sample, self.covariates_tol, self.dtype)
            self.target_modes.append(np.asarray(Pt_s.apply(sample.W_target @ self.target_loadings)))
            self.neighbour_modes.append(
                np.asarray(Pu_s.apply(sample.W_neighbour @ self.neighbour_loadings))
            )
        self.base_sample_weights_ = weights
        self.contrast_coefficients_ = contrast
        self.sample_coefficients_ = weights * contrast
        self.sample_mode_covariance_ = self._sample_mode_covariance() * self._statistic_scale_
        self.sample_mode_statistic_ = weights[:, None] * self.sample_mode_covariance_
        self.aggregate_mode_statistic_ = contrast @ self.sample_mode_statistic_
        # Same genes on both sides of a pair (|cos| near 1) is the signature of
        # segmentation spillover or a shared tissue gradient rather than cross-talk. The
        # cosine is signed and taken over all genes (a gene excluded on one side counts as
        # zero there); gates compare its absolute value with a threshold.
        self.mode_mirror_cosine_ = np.sum(
            column_normalize(self.target_loadings) * column_normalize(self.neighbour_loadings),
            axis=0,
        )
        self.sample_target_depth_correlation_ = np.vstack(
            [
                _depth_correlation(modes, sample.W_target)
                for sample, modes in zip(samples, self.target_modes)
            ]
        )
        self.sample_neighbour_depth_correlation_ = np.vstack(
            [
                _depth_correlation(modes, sample.W_neighbour)
                for sample, modes in zip(samples, self.neighbour_modes)
            ]
        )
        return self

    def _fit_covariance(
        self,
        W_target,
        W_neighbour,
        Pt,
        Pu,
        samples,
        weights,
        contrast,
        n_components,
        tol,
    ):
        var_target = var_neighbour = None
        if self.scale_exponent > 0:
            target_scale = sp.diags(_cross_row_scale(samples, weights, "target"), format="csr")
            neighbour_scale = sp.diags(_cross_row_scale(samples, weights, "neighbour"), format="csr")
            var_target = gene_expression_variance(target_scale @ W_target, Pt, eps=1e-12)
            var_neighbour = gene_expression_variance(neighbour_scale @ W_neighbour, Pu, eps=1e-12)
        scale_target, scale_neighbour = self._gene_scales(var_target, var_neighbour)

        K_weighted = sp.block_diag(
            [
                float(weight * coefficient) * sample.K
                for sample, weight, coefficient in zip(samples, weights, contrast)
            ],
            format="csr",
        )
        operator = CrossGeneOperator(
            W_target,
            W_neighbour,
            K_weighted,
            Pt,
            Pu,
            scale_target,
            scale_neighbour,
            dtype=self.dtype,
        )
        k = min(int(n_components), min(operator.shape) - 1)
        if k < 1:
            raise ValueError("At least two genes are required for cross-program analysis")
        U, singular, Vt = svds(operator, k=k, which="LM", tol=tol)
        order = np.argsort(singular)[::-1]
        self._set_cross_solution(U[:, order], singular[order], Vt[order].T, scale_target, scale_neighbour)

    def _gene_scales(self, var_target, var_neighbour):
        """Expression-variance gene scales for both sides (None when unscaled)."""
        scale_target = scale_neighbour = None
        if self.scale_exponent > 0:
            scale_target = expression_scale_from_variance(var_target, exponent=self.scale_exponent)
            scale_neighbour = expression_scale_from_variance(var_neighbour, exponent=self.scale_exponent)
            self.target_gene_expression_variance_ = var_target
            self.neighbour_gene_expression_variance_ = var_neighbour
        self.target_gene_scale_ = scale_target
        self.neighbour_gene_scale_ = scale_neighbour
        return scale_target, scale_neighbour

    def _set_cross_solution(self, U, singular, V, scale_target, scale_neighbour):
        self.target_solver_vectors_, self.neighbour_solver_vectors_ = U, V
        target_loadings = U if scale_target is None else scale_target[:, None] * U
        neighbour_loadings = V if scale_neighbour is None else scale_neighbour[:, None] * V
        # Loadings are normalised below; this restores solver units for sample statistics.
        self._statistic_scale_ = np.linalg.norm(target_loadings, axis=0) * np.linalg.norm(
            neighbour_loadings, axis=0
        )
        self.singular_values = singular
        self.target_loadings, self.neighbour_loadings = _orient_cross_pairs(
            target_loadings, neighbour_loadings
        )

    def _fit_covariance_cached(self, weights, contrast, n_components):
        cache = self.operator_cache()
        var_target, var_neighbour = cache.variances(weights)
        scale_target, scale_neighbour = self._gene_scales(
            cache.expand(var_target, "left"), cache.expand(var_neighbour, "right")
        )
        G = cache.combine(
            weights * contrast,
            cache.restrict(scale_target, "left"),
            cache.restrict(scale_neighbour, "right"),
        )
        k = min(int(n_components), min(G.shape) - 1)
        if k < 1:
            raise ValueError("At least two genes are required for cross-program analysis")
        U, singular, V = top_cross_modes(G, k)
        self._set_cross_solution(
            cache.expand(U, "left"), singular, cache.expand(V, "right"), scale_target, scale_neighbour
        )

    def _prepare_cross_gain_basis(
        self,
        W_target,
        W_neighbour,
        Pt,
        Pu,
        samples,
        weights,
        n_components,
        tol,
    ):
        """Cache expression bases shared by cross-program spatial permutations."""
        target_row_scale = _cross_row_scale(samples, weights, "target")
        neighbour_row_scale = _cross_row_scale(samples, weights, "neighbour")
        rank_target = max(self.expression_rank, int(n_components) + 2)
        rank_neighbour = max(self.expression_rank, int(n_components) + 2)
        Ut, st, Vtt = projected_svd(
            W_target,
            Pt,
            rank_target,
            row_scale=target_row_scale,
            dtype=self.dtype,
            tol=tol,
        )
        Uu, su, Vtu = projected_svd(
            W_neighbour,
            Pu,
            rank_neighbour,
            row_scale=neighbour_row_scale,
            dtype=self.dtype,
            tol=tol,
        )
        denom_target = np.sqrt(np.square(st) + self.gain_ridge)
        denom_neighbour = np.sqrt(np.square(su) + self.gain_ridge)
        cache = {
            "Ut": Ut,
            "st": st,
            "Vtt": Vtt,
            "Uu": Uu,
            "su": su,
            "Vtu": Vtu,
            "dt": np.divide(st, denom_target, out=np.zeros_like(st), where=denom_target > 0),
            "du": np.divide(su, denom_neighbour, out=np.zeros_like(su), where=denom_neighbour > 0),
            "denom_target": denom_target,
            "denom_neighbour": denom_neighbour,
        }
        self._cross_gain_basis_ = cache
        return cache

    @staticmethod
    def _cross_gain_solve(cache, kernels, contrast, n_components):
        K_contrast = sp.block_diag(
            [float(coefficient) * K for K, coefficient in zip(kernels, contrast)],
            format="csr",
        )
        H = (
            cache["dt"][:, None]
            * (cache["Ut"].T @ (K_contrast @ cache["Uu"]))
            * cache["du"][None, :]
        )
        left, singular, right_t = svd(H, full_matrices=False)
        k = min(int(n_components), len(singular))
        return left[:, :k], singular[:k], right_t[:k]

    def _fit_gain(
        self,
        W_target,
        W_neighbour,
        Pt,
        Pu,
        samples,
        weights,
        contrast,
        n_components,
        tol,
    ):
        cache = self._prepare_cross_gain_basis(
            W_target,
            W_neighbour,
            Pt,
            Pu,
            samples,
            weights,
            n_components,
            tol,
        )
        left, singular, right_t = self._cross_gain_solve(
            cache,
            [sample.K for sample in samples],
            contrast,
            n_components,
        )
        target_loadings = cache["Vtt"].T @ (
            (1.0 / np.maximum(cache["denom_target"], 1e-12))[:, None] * left
        )
        neighbour_loadings = cache["Vtu"].T @ (
            (1.0 / np.maximum(cache["denom_neighbour"], 1e-12))[:, None] * right_t.T
        )
        self.singular_values = singular
        self.target_loadings, self.neighbour_loadings = _orient_cross_pairs(
            target_loadings, neighbour_loadings
        )
        self.target_expression_singular_values_ = cache["st"]
        self.neighbour_expression_singular_values_ = cache["su"]

    def _sample_mode_covariance(self):
        values = []
        for sample, target_modes, neighbour_modes in zip(
            self.samples, self.target_modes, self.neighbour_modes
        ):
            spatial_neighbour = sample.K @ neighbour_modes
            values.append(np.sum(target_modes * spatial_neighbour, axis=0))
        return np.vstack(values)

    def truncate_modes(self, n_modes):
        n_modes = int(n_modes)
        if n_modes < 0 or n_modes > len(self.singular_values):
            raise ValueError("n_modes is outside the fitted mode range")
        self.singular_values = self.singular_values[:n_modes]
        self.target_loadings = self.target_loadings[:, :n_modes]
        self.neighbour_loadings = self.neighbour_loadings[:, :n_modes]
        if hasattr(self, "target_solver_vectors_"):
            self.target_solver_vectors_ = self.target_solver_vectors_[:, :n_modes]
            self.neighbour_solver_vectors_ = self.neighbour_solver_vectors_[:, :n_modes]
        if isinstance(self.target_modes, list):
            self.target_modes = [mode[:, :n_modes] for mode in self.target_modes]
            self.neighbour_modes = [mode[:, :n_modes] for mode in self.neighbour_modes]
        else:
            self.target_modes = self.target_modes[:, :n_modes]
            self.neighbour_modes = self.neighbour_modes[:, :n_modes]
        _truncate_statistics(self, n_modes)
        self.selected_modes_ = n_modes
        return self

    def permutation_test(self, n_permutations=100, seed=0, tol=0):
        """Random-label max-singular-value test for non-differential cross programs."""
        n_permutations = int(n_permutations)
        if n_permutations <= 0:
            self.permutation_pvalues_ = np.full(len(self.singular_values), np.nan)
            self.permutation_max_singular_values_ = np.empty(0)
            return self.permutation_pvalues_
        rng = np.random.default_rng(seed)
        k = len(self.singular_values)
        null = np.empty(n_permutations, dtype=float)
        for b in range(n_permutations):
            samples = _permuted_cross_samples(self.samples, rng)
            if self.objective == "gain":
                _, singular, _ = self._cross_gain_solve(
                    self._cross_gain_basis_,
                    [sample.K for sample in samples],
                    np.ones(len(samples), dtype=float),
                    k,
                )
                null[b] = float(singular[0])
                continue
            tmp = _CrossSpatialProgramBase(
                self.radius,
                objective=self.objective,
                sample_weighting=self.sample_weighting,
                expression_rank=self.expression_rank,
                gain_ridge=self.gain_ridge,
                graph_normalisation=self.graph_normalisation,
                geometry_normalisation=self.geometry_normalisation,
                distance_bins=self.distance_bins,
                covariates_tol=self.covariates_tol,
                block_size=self.block_size,
                dtype=self.dtype,
                verbose=False,
                scale_exponent=self.scale_exponent if self.objective == "covariance" else None,
            )
            tmp._fit_prepared(samples, k, tol=tol)
            null[b] = float(tmp.singular_values[0])
        selection = select_modes(self.singular_values, null, alpha=0.05)
        self.permutation_max_singular_values_ = null
        self.permutation_pvalues_ = selection.pvalues
        return self.permutation_pvalues_

    def select_modes(self, alpha=0.05, sequential=False):
        """Max-statistic selection, or step-down selection after ``sequential_test``."""
        if not hasattr(self, "permutation_max_singular_values_"):
            raise RuntimeError("Run permutation_test before select_modes")
        selection = select_modes(
            self.singular_values,
            self.permutation_max_singular_values_,
            alpha=alpha,
            exact=getattr(self, "permutation_exact_", False),
            pvalues=self.sequential_pvalues_ if sequential else None,
        )
        self.mode_selection_ = selection
        return selection


class SharedCrossSpatialProgramModel(_CrossSpatialProgramBase):
    """Paired target-neighbour programs shared across biological samples.

    Each sample contributes its bipartite cross-covariance independently. Pair
    geometry can be standardised before expression enters the model. With the
    default ``geometry_normalisation='distance'``, all samples use one common
    target-neighbour distance profile and total pair mass
    ``sqrt(n_target_s * n_neighbour_s)``. The default ``sample_weighting='n_spots'``
    is its reciprocal, so every biological sample contributes unit total pair mass.
    """

    def __init__(self, *args, sample_weighting="n_spots", **kwargs):
        super().__init__(*args, sample_weighting=sample_weighting, **kwargs)

    def fit(
        self,
        W,
        coords,
        n_components,
        target_masks,
        neighbour_masks,
        covariates=None,
        tol=0,
        target_gene_mask=None,
        neighbour_gene_mask=None,
    ):
        with timed("Preparing cross samples", self.verbose):
            samples = prepare_cross_samples(
                W,
                coords,
                self.radius,
                target_masks,
                neighbour_masks,
                covariates=covariates,
                target_gene_mask=target_gene_mask,
                neighbour_gene_mask=neighbour_gene_mask,
                dtype=self.dtype,
                graph_normalisation=self.graph_normalisation,
                geometry_normalisation=self.geometry_normalisation,
                distance_bins=self.distance_bins,
            )
        with timed("Solving shared cross-program objective", self.verbose):
            return self._fit_prepared(samples, n_components, tol=tol)


class DifferentialCrossSpatialProgramModel(_CrossSpatialProgramBase):
    """Target-neighbour programs whose cross-covariance differs between sample groups.

    The contrast is a difference of group means over geometry-normalised biological
    sample statistics (each block counts once when ``blocks`` is given). Singular values
    are non-negative; the paired target/neighbour loading orientation is chosen so the
    fitted group-A minus group-B contrast is positive along each returned pair.
    Group-specific mode statistics are retained explicitly for interpretation.
    """

    _use_operator_cache = True

    def __init__(
        self,
        radius,
        positive_samples,
        negative_samples,
        *args,
        sample_weighting="n_spots",
        blocks=None,
        strata=None,
        **kwargs,
    ):
        super().__init__(radius, *args, sample_weighting=sample_weighting, **kwargs)
        self.positive_samples = list(positive_samples)
        self.negative_samples = list(negative_samples)
        self.blocks = blocks
        self.strata = strata

    def fit(
        self,
        W,
        coords,
        n_components,
        target_masks,
        neighbour_masks,
        covariates=None,
        tol=0,
        target_gene_mask=None,
        neighbour_gene_mask=None,
    ):
        with timed("Preparing differential cross samples", self.verbose):
            samples = prepare_cross_samples(
                W,
                coords,
                self.radius,
                target_masks,
                neighbour_masks,
                covariates=covariates,
                target_gene_mask=target_gene_mask,
                neighbour_gene_mask=neighbour_gene_mask,
                dtype=self.dtype,
                graph_normalisation=self.graph_normalisation,
                geometry_normalisation=self.geometry_normalisation,
                distance_bins=self.distance_bins,
            )
        self.design_ = ContrastDesign(
            len(samples), self.positive_samples, self.negative_samples, self.blocks, self.strata
        )
        contrast = self.design_.coefficients(self.design_.observed)
        with timed("Solving differential cross-program objective", self.verbose):
            self._fit_prepared(samples, n_components, tol=tol, contrast=contrast)
        _set_group_statistics(self, contrast)
        return self

    def contrast_inference(self):
        if self.objective == "gain":
            raise ValueError("cached contrast inference requires a covariance objective")
        cache = self.operator_cache()
        return ContrastInference(
            cache,
            self.design_,
            self.base_sample_weights_,
            cache.restrict(self.target_gene_scale_, "left"),
            cache.restrict(self.neighbour_gene_scale_, "right"),
        )

    def permutation_test(self, n_permutations=100, seed=0, tol=0):
        """Label permutation test (over blocks) with max-singular-value FWER control."""
        n_permutations = int(n_permutations)
        if n_permutations <= 0:
            self.permutation_pvalues_ = np.full(len(self.singular_values), np.nan)
            self.permutation_max_singular_values_ = np.empty(0)
            return self.permutation_pvalues_
        if self.objective == "gain":
            masks, exact, total = self.design_.labellings(n_permutations, np.random.default_rng(seed))
            kernels = [sample.K for sample in self.samples]
            k = len(self.singular_values)
            null = np.array(
                [
                    float(self._cross_gain_solve(self._cross_gain_basis_, kernels, self.design_.coefficients(mask), k)[1][0])
                    for mask in masks
                ]
            )
        else:
            null, exact, total = self.contrast_inference().permutation_test(n_permutations, seed)
        pvalues = max_statistic_pvalues(np.asarray(self.singular_values), null, exact=exact)
        _record_label_permutation(self, self.design_, exact, total, len(null))
        self.permutation_max_singular_values_ = null
        self.permutation_pvalues_ = pvalues
        return pvalues

    def sequential_test(self, n_permutations=100, seed=0, alpha=None):
        """Deflation permutation p-values for successive paired modes."""
        cache = self.operator_cache()
        p, exact, total = self.contrast_inference().sequential_test(
            self.singular_values,
            cache.restrict(self.target_solver_vectors_, "left"),
            cache.restrict(self.neighbour_solver_vectors_, "right"),
            n_permutations,
            seed,
            alpha,
        )
        self.sequential_pvalues_ = p
        return p

    def heldout_test(self, n_permutations=1000, seed=0, basis_rank=50):
        """Leave-one-block-out test permuted around the whole loop."""
        self.heldout_ = self.contrast_inference().heldout_test(
            len(self.singular_values),
            n_permutations,
            seed,
            basis_rank,
            observed_left=self.operator_cache().restrict(self.target_solver_vectors_, "left"),
            observed_right=self.operator_cache().restrict(self.neighbour_solver_vectors_, "right"),
        )
        return self.heldout_


class CrossSpatialProgramModel(_CrossSpatialProgramBase):
    """Paired target-neighbour gene programs from one biological sample."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("sample_weighting", None)
        super().__init__(*args, sample_weighting="none", **kwargs)

    def fit(
        self,
        W,
        coords,
        n_components,
        target_mask,
        neighbour_mask,
        covariates=None,
        tol=0,
        target_gene_mask=None,
        neighbour_gene_mask=None,
    ):
        with timed("Preparing cross sample", self.verbose):
            samples = prepare_cross_samples(
                [W],
                [coords],
                self.radius,
                [target_mask],
                [neighbour_mask],
                covariates=None if covariates is None else [covariates],
                target_gene_mask=target_gene_mask,
                neighbour_gene_mask=neighbour_gene_mask,
                dtype=self.dtype,
                graph_normalisation=self.graph_normalisation,
                geometry_normalisation=self.geometry_normalisation,
                distance_bins=self.distance_bins,
            )
        with timed("Solving cross-program objective", self.verbose):
            self._fit_prepared(samples, n_components, tol=tol)
        sample = self.samples[0]
        self.K_cross_ = sample.K
        self.target_idx = sample.target_idx
        self.neighbour_idx = sample.neighbour_idx
        self.target_modes = self.target_modes[0]
        self.neighbour_modes = self.neighbour_modes[0]
        return self


class LabelDecompositionModel:
    """Exact decomposition of sample-centred spatial covariance by label structure.

    Let Y be the commonly sample-centered/covariate-residualized expression,
    W the within-label residual, and B = Y - W the between-label mean component.
    Then

        Y^T A Y = B^T A B + W^T A W + B^T A W + W^T A B.

    The four returned operators are therefore exactly additive in the common
    projected expression space.
    """

    components = ("total", "between", "within", "coupling")

    def __init__(
        self,
        radius,
        graph_normalisation="symmetric",
        geometry_normalisation="distance",
        distance_bins=10,
        covariates_tol=1e-10,
        dtype=np.float64,
        verbose=False,
    ):
        if geometry_normalisation not in VALID_GEOMETRY_NORMALISATIONS:
            raise ValueError(
                "geometry_normalisation must be one of " f"{sorted(VALID_GEOMETRY_NORMALISATIONS)}"
            )
        if int(distance_bins) < 1:
            raise ValueError("distance_bins must be positive")
        self.radius = float(radius)
        self.graph_normalisation = graph_normalisation
        self.geometry_normalisation = geometry_normalisation
        self.distance_bins = int(distance_bins)
        self.covariates_tol = covariates_tol
        self.dtype = np.dtype(dtype)
        self.verbose = verbose

    def fit(self, W, coords, labels, n_components, covariates=None, tol=0, maxiter=None):
        samples = prepare_samples(
            W,
            coords,
            self.radius,
            labels=labels,
            covariates=covariates,
            dtype=self.dtype,
            graph_normalisation=self.graph_normalisation,
            geometry_normalisation=self.geometry_normalisation,
            distance_bins=self.distance_bins,
        )
        if len(samples) != 1:
            raise ValueError("LabelDecompositionModel currently operates on one sample")
        self.samples = samples
        sample = samples[0]
        self.geometry_diagnostics_ = [sample.geometry_diagnostics]
        K = sample.K
        base_projector = SpotProjector(
            sample.n_spots,
            groups=Groups.single(sample.n_spots),
            covariates=sample.covariates,
            tol=self.covariates_tol,
            dtype=self.dtype,
        )
        total_t = ProjectorTransform(base_projector)
        within_t = WithinLabelTransform(base_projector, sample.labels_groups, self.dtype)
        between_t = BetweenLabelTransform(base_projector, within_t)

        ops = {
            "total": BilinearGeneOperator(sample.W, K, total_t, dtype=self.dtype),
            "between": BilinearGeneOperator(sample.W, K, between_t, dtype=self.dtype),
            "within": BilinearGeneOperator(sample.W, K, within_t, dtype=self.dtype),
            "coupling": BilinearGeneOperator(
                sample.W,
                K,
                between_t,
                right_transform=within_t,
                symmetric_pair=True,
                dtype=self.dtype,
            ),
        }
        self.results_ = {}
        for name, op in ops.items():
            signed = name == "coupling"
            vals, vecs = _solve_gene_operator(
                op, n_components, signed=signed, tol=tol, maxiter=maxiter
            )
            if name == "between":
                # rank(B^T A B) <= n_labels - 1: modes beyond that are numerical null and
                # their loadings are arbitrary, so they are not reported.
                keep = min(len(vals), max(sample.labels_groups.n_groups - 1, 0))
                scale = np.max(np.abs(vals)) if len(vals) else 0.0
                keep = int(np.sum(np.abs(vals[:keep]) > 1e-10 * max(scale, 1e-300)))
                self.between_null_modes_dropped_ = int(len(vals) - keep)
                vals, vecs = vals[:keep], vecs[:, :keep]
            loadings = column_normalize(vecs)
            transform = {
                "total": total_t,
                "between": between_t,
                "within": within_t,
                "coupling": total_t,
            }[name]
            scores = transform.apply(sample.W @ loadings)
            self.results_[name] = {
                "eigenvalues": vals,
                "gene_loadings": loadings,
                "spot_modes": np.asarray(scores)[sample.inv_order],
            }
        return self

    def operator_additivity_error(self, vectors=None):
        """Numerically verify total = between + within + coupling."""
        sample = self.samples[0]
        K = sample.K
        base = SpotProjector(
            sample.n_spots,
            groups=Groups.single(sample.n_spots),
            covariates=sample.covariates,
            tol=self.covariates_tol,
            dtype=self.dtype,
        )
        within = WithinLabelTransform(base, sample.labels_groups, self.dtype)
        between = BetweenLabelTransform(base, within)
        total_op = BilinearGeneOperator(sample.W, K, ProjectorTransform(base), dtype=self.dtype)
        between_op = BilinearGeneOperator(sample.W, K, between, dtype=self.dtype)
        within_op = BilinearGeneOperator(sample.W, K, within, dtype=self.dtype)
        coupling_op = BilinearGeneOperator(
            sample.W, K, between, within, symmetric_pair=True, dtype=self.dtype
        )
        if vectors is None:
            rng = np.random.default_rng(0)
            vectors = rng.normal(size=(sample.n_genes, min(3, sample.n_genes)))
        residual = total_op.apply(vectors) - (
            between_op.apply(vectors) + within_op.apply(vectors) + coupling_op.apply(vectors)
        )
        denom = max(np.linalg.norm(total_op.apply(vectors)), 1e-12)
        return float(np.linalg.norm(residual) / denom)
