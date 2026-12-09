from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from tanpopo.data import preprocess_anndata, preprocess_anndata_shared_genes
from tanpopo.results import register_cross_result, register_program_result
from tanpopo.utils import as_value, timed


def _anndata():
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError("AnnData workflows require anndata") from exc
    return ad


def name_samples(fnames, sample_names):
    if sample_names is None:
        sample_names = [fname.stem for fname in fnames]
    if len(sample_names) != len(fnames):
        raise ValueError("Supply exactly one --name for each input")
    if len(set(sample_names)) != len(sample_names):
        raise ValueError("Sample names must be unique")
    return sample_names


def load_preprocess_sample(fname, verbose=False, **kwargs):
    ad = _anndata()
    with timed("Loading data", verbose):
        adata = ad.read_h5ad(fname)
        preprocess_anndata(adata, **kwargs)
    return adata


def _elem_io():
    try:
        from anndata.io import read_elem, write_elem
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem, write_elem
    return read_elem, write_elem


def read_lean(fname, layer=None, spatial_key="spatial"):
    """Read only what a multi-sample fit uses: obs, var, the analysed matrix and the coordinates.

    Stored results (``tanpopo_*`` obsm, varm and var columns, uns) and other layers are skipped, so a
    file that collects the results of many fits (``--in-place``) does not slow later fits down.
    """
    import h5py

    ad = _anndata()
    read_elem, _ = _elem_io()
    with h5py.File(fname, "r") as f:
        matrix = read_elem(f["layers"][layer] if layer else f["X"])
        var = read_elem(f["var"])
        var = var[[c for c in var if not str(c).startswith("tanpopo_")]]
        return ad.AnnData(
            X=None if layer else matrix,
            obs=read_elem(f["obs"]),
            var=var,
            layers={layer: matrix} if layer else None,
            obsm={spatial_key: read_elem(f["obsm"][spatial_key])},
        )


def load_preprocess_samples(fnames, sample_names=None, verbose=False, lean=False, **kwargs):
    ad = _anndata()
    read = (lambda fname: read_lean(fname, kwargs.get("layer"))) if lean else ad.read_h5ad
    with timed("Loading data", verbose):
        adatas = [read(fname) for fname in fnames]
        preprocess_anndata_shared_genes(adatas, **kwargs)
        sample_names = name_samples(fnames, sample_names)
    return adatas, sample_names


def preprocess_cfg(
    target_sum,
    transform,
    min_counts,
    min_spot_fraction,
    covariates,
    label_key,
    layer,
    include=None,
    exclude=None,
):
    cov = None if covariates is None else [x.strip() for x in covariates.split(",") if x.strip()]
    return {
        "target_sum": target_sum,
        "transform": as_value(transform),
        "min_counts": min_counts,
        "min_spot_fraction": min_spot_fraction,
        "covariates": cov,
        "include": include,
        "exclude": exclude,
        "label_key": label_key,
        "layer": layer,
    }


def model_cfg(model):
    keys = (
        "radius",
        "objective",
        "scale_exponent",
        "spot_operator",
        "sample_weighting",
        "expression_rank",
        "gain_ridge",
        "graph_normalisation",
        "geometry_normalisation",
        "distance_bins",
    )
    return {key: getattr(model, key) for key in keys if hasattr(model, key)}


def add_metadata(
    adata,
    analysis_id,
    preprocessing,
    model,
    extra=None,
    *,
    variant="default",
    analysis_type=None,
):
    """Attach stable metadata to a stored analysis result."""
    record = adata.uns.setdefault("tanpopo", {}).setdefault(str(analysis_id), {})
    if analysis_type is not None:
        record["analysis_type"] = str(analysis_type)
    record["preprocessing"] = preprocessing
    record["scope"] = "geometry_standardised_spatial_covariance"
    variant_metadata = record.setdefault("result_metadata", {}).setdefault(str(variant), {})
    variant_metadata["model"] = model
    if extra:
        variant_metadata.update(extra)
    return record


MODE_STATISTICS = (
    ("sample_mode_covariance_", "sample_mode_covariance"),
    ("sample_mode_statistic_", "sample_mode_statistic"),
    ("sample_mode_variance_", "sample_mode_variance"),
    ("sample_mode_moran_", "sample_mode_moran"),
    ("sample_mode_depth_correlation_", "sample_mode_depth_correlation"),
    ("sample_target_depth_correlation_", "sample_target_depth_correlation"),
    ("sample_neighbour_depth_correlation_", "sample_neighbour_depth_correlation"),
    ("mode_mirror_cosine_", "mode_mirror_cosine"),
    ("aggregate_mode_statistic_", "aggregate_mode_statistic"),
    ("contrast_mode_statistic_", "contrast_mode_statistic"),
    ("group_a_mode_statistic_", "group_a_mode_statistic"),
    ("group_b_mode_statistic_", "group_b_mode_statistic"),
)


def store_mode_statistics(record, model, variant="default"):
    """Copy per-sample/per-mode interpretation statistics into result metadata."""
    metadata = record.setdefault("result_metadata", {}).setdefault(str(variant), {})
    for attr, key in MODE_STATISTICS:
        if hasattr(model, attr):
            metadata[key] = np.asarray(getattr(model, attr))
    if hasattr(model, "sample_coefficients_"):
        metadata["sample_coefficients"] = np.asarray(model.sample_coefficients_)
    if hasattr(model, "contrast_coefficients_"):
        metadata["contrast_coefficients"] = np.asarray(model.contrast_coefficients_)
    return metadata


def full_mode(mode, obs_idx, n_obs):
    out = np.full((n_obs, mode.shape[1]), np.nan, dtype=float)
    out[np.asarray(obs_idx, dtype=int)] = mode
    return out


def _store_gene_spatial_covariance(adata, prefix, model):
    adata.var[f"{prefix}_gene_spatial_covariance"] = model.gene_spatial_scores()


def geometry_diagnostics_cfg(model, sample_names=None):
    """Return H5AD-friendly per-sample geometry diagnostics."""
    diagnostics = getattr(model, "geometry_diagnostics_", None)
    if diagnostics is None:
        return None
    if sample_names is None:
        sample_names = [f"sample_{i}" for i in range(len(diagnostics))]
    return {str(name): diag for name, diag in zip(sample_names, diagnostics)}


def store_sample_result(adata, model, analysis_id, key="", sample_index=0):
    prefix = f"tanpopo_{analysis_id}{key}"
    variant = "default" if not key else key.lstrip("_")
    sample = model.samples[sample_index]
    modes_key = f"{prefix}_spot_modes"
    loadings_key = f"{prefix}_gene_loadings"
    scores_key = f"{prefix}_gene_scores"
    covariance_key = f"{prefix}_gene_spatial_covariance"
    adata.obsm[modes_key] = full_mode(model.spot_modes[sample_index], sample.obs_idx, adata.n_obs)
    adata.varm[loadings_key] = model.gene_loadings
    adata.varm[scores_key] = model.gene_scores
    _store_gene_spatial_covariance(adata, prefix, model)
    record = register_program_result(
        adata,
        analysis_id,
        loadings_key=loadings_key,
        modes_key=modes_key,
        gene_scores_key=scores_key,
        gene_covariance_key=covariance_key,
        values=model.eigenvalues,
        variant=variant,
        analysis_type="program",
    )
    store_mode_statistics(record, model, variant)


def concat_adata_samples(adatas, sample_names):
    ad = _anndata()
    if len(adatas) == 1:
        return adatas[0].copy()
    return ad.concat(
        adatas,
        label="sample",
        keys=[str(x) for x in sample_names],
        index_unique="-",
        join="inner",
        merge="unique",
    )


def store_multi_sample_result(adatas, sample_names, model, analysis_id, key=""):
    prefix = f"tanpopo_{analysis_id}{key}"
    variant = "default" if not key else key.lstrip("_")
    modes_key = f"{prefix}_spot_modes"
    loadings_key = f"{prefix}_gene_loadings"
    scores_key = f"{prefix}_gene_scores"
    covariance_key = f"{prefix}_gene_spatial_covariance"
    for i, adata in enumerate(adatas):
        adata.obsm[modes_key] = full_mode(
            model.spot_modes[i], model.samples[i].obs_idx, adata.n_obs
        )
    combined = concat_adata_samples(adatas, sample_names)
    combined.varm[loadings_key] = model.gene_loadings
    combined.varm[scores_key] = model.gene_scores
    _store_gene_spatial_covariance(combined, prefix, model)
    record = register_program_result(
        combined,
        analysis_id,
        loadings_key=loadings_key,
        modes_key=modes_key,
        gene_scores_key=scores_key,
        gene_covariance_key=covariance_key,
        values=model.eigenvalues,
        variant=variant,
        analysis_type="program",
    )
    store_mode_statistics(record, model, variant)
    return combined


def store_multi_sample_cross_result(adatas, sample_names, model, analysis_id):
    """Store shared or differential cross-program results across samples."""
    prefix = f"tanpopo_{analysis_id}"
    for adata, sample, target_modes, neighbour_modes in zip(
        adatas, model.samples, model.target_modes, model.neighbour_modes
    ):
        target = np.full((adata.n_obs, target_modes.shape[1]), np.nan)
        neighbour = np.full((adata.n_obs, neighbour_modes.shape[1]), np.nan)
        target[sample.target_idx] = target_modes
        neighbour[sample.neighbour_idx] = neighbour_modes
        adata.obsm[f"{prefix}_target_modes"] = target
        adata.obsm[f"{prefix}_neighbour_modes"] = neighbour

    combined = concat_adata_samples(adatas, sample_names)
    combined.varm[f"{prefix}_target_loadings"] = model.target_loadings
    combined.varm[f"{prefix}_neighbour_loadings"] = model.neighbour_loadings
    record = register_cross_result(
        combined,
        analysis_id=analysis_id,
        target_loadings_key=f"{prefix}_target_loadings",
        neighbour_loadings_key=f"{prefix}_neighbour_loadings",
        target_modes_key=f"{prefix}_target_modes",
        neighbour_modes_key=f"{prefix}_neighbour_modes",
        singular_values=model.singular_values,
        analysis_type="cross",
    )
    metadata = store_mode_statistics(record, model, "default")
    if hasattr(model, "base_sample_weights_"):
        metadata["base_sample_weights"] = np.asarray(model.base_sample_weights_)
    return combined


def store_cross_result(adata, model, analysis_id):
    prefix = f"tanpopo_{analysis_id}"
    target = np.full((adata.n_obs, model.target_modes.shape[1]), np.nan)
    neighbour = np.full((adata.n_obs, model.neighbour_modes.shape[1]), np.nan)
    target[model.target_idx] = model.target_modes
    neighbour[model.neighbour_idx] = model.neighbour_modes
    adata.obsm[f"{prefix}_target_modes"] = target
    adata.obsm[f"{prefix}_neighbour_modes"] = neighbour
    adata.varm[f"{prefix}_target_loadings"] = model.target_loadings
    adata.varm[f"{prefix}_neighbour_loadings"] = model.neighbour_loadings
    record = register_cross_result(
        adata,
        analysis_id=analysis_id,
        target_loadings_key=f"{prefix}_target_loadings",
        neighbour_loadings_key=f"{prefix}_neighbour_loadings",
        target_modes_key=f"{prefix}_target_modes",
        neighbour_modes_key=f"{prefix}_neighbour_modes",
        singular_values=model.singular_values,
        analysis_type="cross",
    )
    store_mode_statistics(record, model, "default")


def _is_result(key):
    return str(key).startswith("tanpopo_") and key != "tanpopo_covariates"


def _store_sample_moran(combined, record, sample_names):
    """Per-sample Moran's I of each program's cell scores, so diagnostics can be read from one sample's file."""
    from tanpopo.diagnostics import _sample_moran

    for variant, spec in record.get("results", {}).items():
        key = spec.get("modes_key")
        metadata = record.get("result_metadata", {}).get(variant, {})
        radius = (metadata.get("model") or {}).get("radius")
        if key in combined.obsm and radius is not None:
            scores = np.asarray(combined.obsm[key], dtype=float)
            metadata["sample_moran_i"] = _sample_moran(combined, scores, float(radius), list(sample_names))


@contextmanager
def _locked(path):
    """Hold an exclusive lock on ``path`` (via a hidden lock file beside it) across processes."""
    with open(path.with_name(f".{path.name}.lock"), "w") as handle:
        try:
            import fcntl
        except ImportError:  # ponytail: no cross-process lock on Windows; run --in-place fits one at a time there
            fcntl = None
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _add_in_place(path, analysis_id, record, obs_names, obsm, var, varm):
    """Add one sample's results to its h5ad: write a locked copy, then replace the file in one step."""
    import h5py

    read_elem, write_elem = _elem_io()
    gzip = {"compression": "gzip"}
    tmp = path.with_name(f".{path.name}.tanpopo-tmp")
    with _locked(path):
        shutil.copyfile(path, tmp)
        with h5py.File(tmp, "a") as f:
            cells = pd.Index(read_elem(f["obs"][f["obs"].attrs["_index"]])).astype(str)
            genes = pd.Index(read_elem(f["var"][f["var"].attrs["_index"]])).astype(str)
            for key, value in obsm.items():
                frame = pd.DataFrame(value, index=obs_names).reindex(cells)
                write_elem(f["obsm"], key, frame.to_numpy(), dataset_kwargs=gzip)
            for key, value in varm.items():
                frame = pd.DataFrame(np.asarray(value), index=var.index).reindex(genes)
                write_elem(f["varm"], key, frame.to_numpy(), dataset_kwargs=gzip)
            order = [str(c) for c in f["var"].attrs["column-order"]]
            for column, values in var.items():
                fill = False if values.dtype == bool else np.nan
                write_elem(f["var"], column, values.reindex(genes, fill_value=fill).to_numpy())
                order += [] if column in order else [column]
            if len(var.columns):
                f["var"].attrs["column-order"] = order
            if "tanpopo" in f["uns"]:
                write_elem(f["uns"]["tanpopo"], analysis_id, record)
            else:
                write_elem(f["uns"], "tanpopo", {analysis_id: record})
        os.replace(tmp, path)


def write_sample_files(combined, sample_names, fnames, analysis_id, output_dir=None):
    """Write each sample's share of a multi-sample result to one file per sample.

    With ``output_dir``, ``output_dir/<sample>.h5ad`` holds the sample's cells (obs and coordinates) and
    the results, without expression. Without it, the results are added to each sample's input file:
    cell scores (NaN for cells the fit did not analyse) and gene loadings (NaN for genes it did not use)
    aligned to the file's own cells and genes. Either way each file carries the analysis record, with
    ``members``: every sample of the fit, its result file and its input file (paths relative to the
    file's folder), and the sample the file holds.
    """
    ad = _anndata()
    analysis_id = str(analysis_id)
    names = [str(name) for name in sample_names]
    fnames = [Path(f) for f in fnames]
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        targets = [Path(output_dir) / f"{name}.h5ad" for name in names]
    else:
        targets = fnames
    record = combined.uns["tanpopo"][analysis_id]
    _store_sample_moran(combined, record, names)
    obsm_keys = [k for k in combined.obsm if _is_result(k)]
    var = combined.var[[c for c in combined.var if _is_result(c)]]
    varm = {k: np.asarray(combined.varm[k]) for k in combined.varm if _is_result(k)}
    sample = combined.obs["sample"].astype(str).to_numpy()
    for name, target in zip(names, targets):
        here = target.resolve().parent
        relative = [os.path.relpath(Path(p).resolve(), here) for p in (*targets, *fnames)]
        members = {"samples": names, "files": relative[: len(names)], "inputs": relative[len(names) :], "sample": name}
        own = {**record, "members": members}
        rows = sample == name
        obs_names = combined.obs_names[rows].str.removesuffix(f"-{name}")
        obsm = {k: np.asarray(combined.obsm[k])[rows] for k in obsm_keys}
        if output_dir is None:
            _add_in_place(target, analysis_id, own, obs_names, obsm, var, varm)
            continue
        obs = combined.obs.loc[rows].drop(columns="sample")
        obs.index = obs_names
        obsm["spatial"] = np.asarray(combined.obsm["spatial"])[rows]
        piece = ad.AnnData(obs=obs, var=var, obsm=obsm, varm=varm, uns={"tanpopo": {analysis_id: own}})
        piece.write_h5ad(target, compression="gzip")
