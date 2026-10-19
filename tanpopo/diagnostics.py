from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tanpopo.geometry import neighbour_spacing
from tanpopo.inference import effective_dimension, select_modes
from tanpopo.models import SpatialProgramModel


@dataclass(frozen=True)
class SpatialInformationResult:
    """Spatial-gain spectrum and permutation-derived information summaries."""

    radius: float
    eigenvalues: np.ndarray
    pvalues: np.ndarray
    null_maxima: np.ndarray
    alpha: float
    selected_modes: int
    effective_dimension: float
    spectral_gain: float
    maximum_gain: float
    threshold: float
    graph: dict

    def summary(self):
        scalar_graph = {
            key: value
            for key, value in self.graph.items()
            if np.isscalar(value) and not isinstance(value, (str, bytes))
        }
        return {
            "radius": float(self.radius),
            "maximum_gain": float(self.maximum_gain),
            "spectral_gain": float(self.spectral_gain),
            "effective_spatial_dimension": float(self.effective_dimension),
            "selected_modes": int(self.selected_modes),
            "mode_alpha": float(self.alpha),
            "null_threshold": float(self.threshold),
            "n_permutations": int(self.null_maxima.size),
            **scalar_graph,
        }


@dataclass(frozen=True)
class SpatialInformationCurveResult:
    results: tuple[SpatialInformationResult, ...]

    def best(self, metric="spectral_gain"):
        if not self.results:
            raise ValueError("No spatial-information results are available")
        values = np.asarray([getattr(result, metric) for result in self.results], dtype=float)
        if not np.any(np.isfinite(values)):
            raise ValueError(f"Metric {metric!r} is non-finite for every radius")
        return self.results[int(np.nanargmax(values))]

    def summary_frame(self):
        import pandas as pd

        return pd.DataFrame([result.summary() for result in self.results])


def spatial_information_from_arrays(
    X,
    coords,
    radius=None,
    *,
    labels=None,
    covariates=None,
    mask=None,
    max_components=30,
    expression_rank=100,
    gain_ridge=1e-6,
    graph_normalisation="symmetric",
    geometry_normalisation="distance",
    distance_bins=10,
    spot_operator="sample",
    permutations=200,
    alpha=0.05,
    seed=0,
    dtype=np.float64,
):
    """Quantify spatial information with Tanpopo's native gain objective.

    This intentionally reuses the same geometry, residualisation, gain operator and
    max-statistic permutation machinery as program fitting. The returned effective
    dimension is the participation ratio of gain above the FWER null threshold.
    """
    coords = np.asarray(coords, dtype=float)
    if not 0 < float(alpha) < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if radius is None:
        radius = 3.5 * neighbour_spacing(coords if mask is None else coords[np.asarray(mask)])
    model = SpatialProgramModel(
        radius,
        objective="gain",
        spot_operator=spot_operator,
        expression_rank=expression_rank,
        gain_ridge=gain_ridge,
        graph_normalisation=graph_normalisation,
        geometry_normalisation=geometry_normalisation,
        distance_bins=distance_bins,
        dtype=dtype,
    ).fit(
        X,
        coords,
        max_components,
        labels=labels,
        covariates=covariates,
        masks=mask,
    )
    if int(permutations) <= 0:
        raise ValueError("spatial information requires at least one permutation")
    if 1.0 / (int(permutations) + 1.0) > float(alpha):
        minimum = int(np.ceil(1.0 / float(alpha) - 1.0))
        raise ValueError(
            f"alpha={alpha:g} requires at least {minimum} permutations for "
            "sufficient p-value resolution"
        )
    model.permutation_test(permutations, seed=seed)
    selection = select_modes(model.eigenvalues, model.permutation_max_eigenvalues_, alpha=alpha)
    corrected = np.maximum(model.eigenvalues - selection.threshold, 0.0)
    return SpatialInformationResult(
        radius=float(radius),
        eigenvalues=np.asarray(model.eigenvalues),
        pvalues=np.asarray(selection.pvalues),
        null_maxima=np.asarray(selection.null_maxima),
        alpha=float(alpha),
        selected_modes=int(selection.selected_modes),
        effective_dimension=float(effective_dimension(corrected)),
        spectral_gain=float(corrected.sum()),
        maximum_gain=float(model.eigenvalues[0]) if len(model.eigenvalues) else float("nan"),
        threshold=float(selection.threshold),
        graph=dict(model.geometry_diagnostics_[0]),
    )


def spatial_information_curve_from_arrays(X, coords, radii, **kwargs):
    """Evaluate matched spatial-information summaries over candidate radii."""
    radii = tuple(float(radius) for radius in radii)
    if not radii or any(radius <= 0 for radius in radii):
        raise ValueError("radii must contain positive values")
    results = tuple(
        spatial_information_from_arrays(X, coords, radius=radius, **kwargs) for radius in radii
    )
    return SpatialInformationCurveResult(results)


def _metadata_array(metadata, key):
    value = metadata.get(key)
    return None if value is None else np.asarray(value, dtype=float)


def _padded(values, k):
    """First k entries of a per-mode array, NaN-padded when fewer modes were tested."""
    out = np.full(k, np.nan)
    values = np.asarray(values, dtype=float)[:k]
    out[: values.size] = values
    return out


def _names(metadata, key):
    value = metadata.get(key)
    if value is None:
        return None
    return [str(x) for x in np.asarray(value).tolist()]


def mode_diagnostics(adata, analysis_id, variant=None):
    """One row per fitted mode with the gates used to interpret it.

    Columns (present when the underlying statistics were stored):

    - ``value``, ``near_degenerate_next``: the mode's eigen/singular value and whether
      it is within 5% of the next one (modes then rotate into each other);
    - ``pvalue``, ``minimum_attainable_pvalue``, ``exact_permutation``;
    - ``sequential_pvalue`` (deflation test) and ``heldout_statistic``/``heldout_pvalue``/
      ``heldout_adjusted_pvalue``/``heldout_coverage`` (leave-one-block-out test);
    - ``stat[<sample>]``: per-sample statistic (unit pair mass under ``n_spots``);
    - ``dominance``: largest single-sample share of the driving statistic;
    - differential only: ``group_a_statistic``, ``group_b_statistic``, ``driver``,
      ``loo_min``/``loo_max``/``loo_sign_flips`` (leave-one-sample-out contrast);
    - cross only: ``pairing_in_driver`` (+u with +v or +u with -v) and
      ``mirror_cosine`` (same genes on both sides suggests spillover);
    - ``moran_mean``/``moran_min`` and ``depth_corr_mean``/``depth_corr_max_abs``.
    """
    import pandas as pd

    from tanpopo.results import load_result

    result = load_result(adata, analysis_id, variant=variant)
    record = adata.uns["tanpopo"][str(analysis_id)]
    variant_name = getattr(result, "variant", "default")
    metadata = record.get("result_metadata", {}).get(str(variant_name), {})
    values = np.asarray(result.values, dtype=float)
    k = len(values)
    is_cross = not hasattr(result, "gene_loadings")
    frame = pd.DataFrame({"mode": np.arange(k), "value": values})
    abs_values = np.abs(values)
    ratio = np.full(k, np.inf)
    ratio[:-1] = abs_values[:-1] / np.maximum(abs_values[1:], 1e-300)
    frame["near_degenerate_next"] = ratio < 1.05

    inference = metadata.get("mode_inference", {}) or {}
    if inference.get("pvalues") is not None:
        frame["pvalue"] = np.asarray(inference["pvalues"], dtype=float)[:k]
    for key in ("minimum_attainable_pvalue", "exact", "n_labellings"):
        if key in inference:
            frame["exact_permutation" if key == "exact" else key] = inference[key]
    if inference.get("sequential_pvalues") is not None:
        frame["sequential_pvalue"] = _padded(inference["sequential_pvalues"], k)
    heldout = inference.get("heldout") or {}
    for key, column in (
        ("statistic", "heldout_statistic"),
        ("pvalues", "heldout_pvalue"),
        ("adjusted_pvalues", "heldout_adjusted_pvalue"),
        ("coverage", "heldout_coverage"),
    ):
        if heldout.get(key) is not None:
            frame[column] = _padded(heldout[key], k)

    statistic = _metadata_array(metadata, "sample_mode_statistic")
    names = _names(metadata, "sample_names")
    group_a = _names(metadata, "group_a")
    group_b = _names(metadata, "group_b")
    if statistic is not None:
        statistic = statistic[:, :k]
        if names is None or len(names) != statistic.shape[0]:
            names = [f"sample_{i}" for i in range(statistic.shape[0])]
        for i, name in enumerate(names):
            frame[f"stat[{name}]"] = statistic[i]
        if group_a and group_b:
            ia = [names.index(x) for x in group_a]
            ib = [names.index(x) for x in group_b]
            mean_a = statistic[ia].mean(axis=0)
            mean_b = statistic[ib].mean(axis=0)
            frame["group_a_statistic"] = mean_a
            frame["group_b_statistic"] = mean_b
            if is_cross:
                driver_is_a = np.abs(mean_a) >= np.abs(mean_b)
                contrast = mean_a - mean_b
            else:
                driver_is_a = values >= 0
                contrast = values
            frame["driver"] = np.where(driver_is_a, "A", "B")
            if is_cross:
                driver_stat = np.where(driver_is_a, mean_a, mean_b)
                frame["pairing_in_driver"] = np.where(driver_stat >= 0, "+u with +v", "+u with -v")
            dom = np.full(k, np.nan)
            loo_min = np.full(k, np.nan)
            loo_max = np.full(k, np.nan)
            flips = np.zeros(k, dtype=int)
            for j in range(k):
                rows = ia if driver_is_a[j] else ib
                share = np.abs(statistic[rows, j])
                dom[j] = share.max() / share.sum() if share.sum() > 0 else np.nan
                loo = []
                for drop in ia + ib:
                    a = [i for i in ia if i != drop]
                    b = [i for i in ib if i != drop]
                    if a and b:
                        loo.append(statistic[a, j].mean() - statistic[b, j].mean())
                loo = np.asarray(loo)
                if loo.size:
                    loo_min[j], loo_max[j] = loo.min(), loo.max()
                    flips[j] = int(np.sum(np.sign(loo) != np.sign(contrast[j])))
            frame["dominance"] = dom
            frame["loo_min"] = loo_min
            frame["loo_max"] = loo_max
            frame["loo_sign_flips"] = flips
        elif statistic.shape[0] > 1:
            share = np.abs(statistic)
            frame["dominance"] = share.max(axis=0) / np.maximum(share.sum(axis=0), 1e-300)

    for key, label in (
        ("sample_mode_moran", "moran"),
        ("sample_mode_depth_correlation", "depth_corr"),
        ("sample_target_depth_correlation", "target_depth_corr"),
        ("sample_neighbour_depth_correlation", "neighbour_depth_corr"),
    ):
        array = _metadata_array(metadata, key)
        if array is None:
            continue
        array = array[:, :k]
        if label == "moran":
            frame["moran_mean"] = np.nanmean(array, axis=0)
            frame["moran_min"] = np.nanmin(array, axis=0)
        else:
            frame[f"{label}_mean"] = np.nanmean(array, axis=0)
            frame[f"{label}_max_abs"] = np.nanmax(np.abs(array), axis=0)
    mirror = _metadata_array(metadata, "mode_mirror_cosine")
    if mirror is not None:
        frame["mirror_cosine"] = mirror[:k]
    return frame
