from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from typer.testing import CliRunner

from tanpopo.data import foreign_gene_mask
from tanpopo.models import (
    DifferentialCrossSpatialProgramModel,
    DifferentialSpatialProgramModel,
    LabelDecompositionModel,
    SharedSpatialProgramModel,
    SpatialProgramModel,
)

runner = CliRunner()


def _samples(seed=7, n_samples=4, n=120, g=16):
    rng = np.random.default_rng(seed)
    Ws, coords = [], []
    for s in range(n_samples):
        x = np.linspace(0, 12, n)
        X = rng.normal(size=(n, g)) * np.linspace(0.2, 3.0, g)
        X[:, :4] += (1.5 if s < n_samples // 2 else 0.2) * np.sin(x / 1.5)[:, None]
        Ws.append(X)
        coords.append(np.c_[x, np.zeros(n)])
    return Ws, coords


def test_scale_exponent_end_points_match_named_objectives():
    Ws, coords = _samples()
    base = SpatialProgramModel(1.5).fit(Ws[0], coords[0], 3)
    zero = SpatialProgramModel(1.5, scale_exponent=0.0).fit(Ws[0], coords[0], 3)
    one = SpatialProgramModel(1.5, scale_exponent=1.0).fit(Ws[0], coords[0], 3)
    std = SpatialProgramModel(1.5, objective="gene_standardized").fit(Ws[0], coords[0], 3)
    half = SpatialProgramModel(1.5, scale_exponent=0.5).fit(Ws[0], coords[0], 3)
    np.testing.assert_allclose(zero.eigenvalues, base.eigenvalues)
    np.testing.assert_allclose(one.eigenvalues, std.eigenvalues)
    assert not np.allclose(half.eigenvalues, base.eigenvalues)
    with pytest.raises(ValueError):
        SpatialProgramModel(1.5, objective="gain", scale_exponent=0.5)
    with pytest.raises(ValueError):
        SpatialProgramModel(1.5, objective="gene_standardized", scale_exponent=0.5)


@pytest.mark.parametrize("exponent", [0.0, 0.5])
def test_per_sample_statistics_sum_to_fitted_values(exponent):
    Ws, coords = _samples()
    single = SpatialProgramModel(1.5, scale_exponent=exponent).fit(Ws[0], coords[0], 3)
    shared = SharedSpatialProgramModel(1.5, scale_exponent=exponent).fit(Ws, coords, 3)
    diff = DifferentialSpatialProgramModel(
        1.5, positive_samples=[0, 1], negative_samples=[2, 3], scale_exponent=exponent
    ).fit(Ws, coords, 3)
    for model in (single, shared, diff):
        np.testing.assert_allclose(model.aggregate_mode_statistic_, model.eigenvalues, rtol=1e-6)
        assert model.sample_mode_statistic_.shape == (len(model.samples), 3)
        assert np.all(np.isfinite(model.sample_mode_moran_))
    depth = diff.sample_mode_depth_correlation_  # NaN: dense data, constant detection
    assert np.all(np.isnan(depth) | (np.abs(depth) <= 1 + 1e-12))


def test_exact_enumeration_includes_observed_labelling_and_inherits_exponent():
    Ws, coords = _samples()
    model = DifferentialSpatialProgramModel(
        1.5, positive_samples=[0, 1], negative_samples=[2, 3], scale_exponent=0.5
    ).fit(Ws, coords, 3)
    pvalues = model.permutation_test(1000, seed=0)
    assert model.permutation_exact_ and model.permutation_labellings_ == 6
    assert model.permutation_max_abs_eigenvalues_.shape == (6,)
    # Labelling (0, 1) is the observed one; it only reproduces |lambda_0| when the null
    # refit uses the same gene-scaling exponent. Its complement (2, 3) ties with it.
    null = model.permutation_max_abs_eigenvalues_
    np.testing.assert_allclose(null[0], np.max(np.abs(model.eigenvalues)), rtol=1e-6)
    np.testing.assert_allclose(null[-1], null[0], rtol=1e-6)
    assert model.minimum_attainable_pvalue_ == pytest.approx(2 / 6)
    assert pvalues[0] >= 2 / 6 - 1e-12
    selection = model.select_modes(alpha=0.5)
    np.testing.assert_allclose(selection.pvalues, pvalues)


@pytest.mark.parametrize("exponent", [0.0, 0.5])
def test_differential_cross_statistics_and_mirror_cosine(exponent):
    rng = np.random.default_rng(3)
    g, Xs, coords, targets, neighbours = 12, [], [], [], []
    v = np.zeros(g)
    v[:3] = 1 / np.sqrt(3)
    for s in range(4):
        n = 160
        x = np.linspace(0, 16, n)
        field = np.sin(x / 2) * (2.0 if s < 2 else 0.2)
        X = rng.normal(scale=0.3, size=(n, g)) + field[:, None] * v
        Xs.append(X)
        coords.append(np.c_[x, np.zeros(n)])
        targets.append(np.arange(n) % 2 == 0)
        neighbours.append(np.arange(n) % 2 == 1)
    model = DifferentialCrossSpatialProgramModel(
        1.5, positive_samples=[0, 1], negative_samples=[2, 3], scale_exponent=exponent
    ).fit(Xs, coords, 2, target_masks=targets, neighbour_masks=neighbours)
    np.testing.assert_allclose(model.contrast_mode_statistic_, model.singular_values, rtol=1e-6)
    # The same genes on both sides (the spillover signature) give |cos(u, v)| near 1.
    assert abs(model.mode_mirror_cosine_[0]) > 0.9
    assert model.sample_target_depth_correlation_.shape == (4, 2)


def test_between_label_modes_are_truncated_to_rank():
    rng = np.random.default_rng(55)
    n, g = 160, 25
    coords = np.c_[np.linspace(0, 12, n), np.zeros(n)]
    labels = np.where(np.arange(n) < n // 2, "A", "B")
    X = rng.normal(size=(n, g))
    X[labels == "B", :4] += 1.5
    model = LabelDecompositionModel(1.2).fit(X, coords, labels, 3)
    assert len(model.results_["between"]["eigenvalues"]) == 1
    assert len(model.results_["within"]["eigenvalues"]) == 3


def test_foreign_gene_mask_keeps_target_substate_genes():
    # genes: 0 owned by "other" (foreign), 1 target-specific, 2 shared, 3 unexpressed,
    # 4 specific to target sub-state "T2" (kept although the pooled target mean is low).
    labels = np.array(["T1"] * 18 + ["T2"] * 2 + ["other"] * 20)
    W = np.zeros((40, 5))
    W[labels == "other", 0] = 5.0
    W[labels == "T1", 0] = 0.4
    W[np.isin(labels, ["T1", "T2"]), 1] = 3.0
    W[:, 2] = 2.0
    W[labels == "T2", 4] = 4.0
    mask = foreign_gene_mask(sp.csr_matrix(W), labels, ["T1", "T2"], threshold=0.2, min_cells=1)
    np.testing.assert_array_equal(mask, [True, False, False, False, False])
    # Two samples: label means are averaged over the samples containing the label.
    mask2 = foreign_gene_mask([W, W * 0.5], [labels, labels], ["T1", "T2"], min_cells=1)
    np.testing.assert_array_equal(mask2, mask)


def test_fine_states_keep_minority_markers_and_small_states_are_ignored():
    # Coarse "Mac" = 90 resting + 30 SPP1-high cells; "Glia" (40 cells) expresses SPP1 broadly.
    coarse = np.array(["Mac"] * 120 + ["Glia"] * 40 + ["Rare"] * 3)
    fine = np.array(["Mac rest"] * 90 + ["Mac SPP1"] * 30 + ["Glia"] * 40 + ["Rare"] * 3)
    W = np.zeros((163, 3))
    W[90:120, 0] = 6.0  # SPP1 in the minority macrophage state: Mac mean 1.5
    W[120:160, 0] = 9.0  # glia mean 9 -> coarse ratio 0.17 < 0.2
    W[:120, 1] = 1.0  # macrophage gene; a 3-cell label with a huge value must not count
    W[160:, 1] = 50.0
    W[120:160, 2] = 3.0  # glia gene absent from macrophages
    coarse_only = foreign_gene_mask(W, coarse, ["Mac"])
    with_fine = foreign_gene_mask(W, coarse, ["Mac"], fine_labels=fine)
    np.testing.assert_array_equal(coarse_only, [True, False, True])
    np.testing.assert_array_equal(with_fine, [False, False, True])
    assert foreign_gene_mask(W, coarse, ["Mac"], min_cells=1)[1]  # tiny label counted -> excluded


ad = pytest.importorskip("anndata")


def _labelled_adata(seed, shift):
    rng = np.random.default_rng(seed)
    n, g = 120, 10
    x = np.linspace(0, 12, n)
    labels = np.where(np.arange(n) % 3 == 0, "Imm", "Fib")
    X = rng.poisson(2.0, size=(n, g)).astype(float)
    X[:, :3] += shift * (1 + np.sin(x))[:, None]
    X[labels == "Imm", 9] += 20.0  # immune marker
    X[labels == "Fib", 9] = rng.poisson(0.5, size=(labels == "Fib").sum())  # low spillover
    adata = ad.AnnData(X=X)
    adata.var_names = [f"g{i}" for i in range(g)]
    adata.obs_names = [f"c{i}" for i in range(n)]
    adata.obs["L0"] = pd.Categorical(labels)
    adata.obsm["spatial"] = np.c_[x, np.zeros(n)]
    return adata


def test_cli_exclusion_records_gene_mask_and_exports_diagnostics(tmp_path: Path):
    from tanpopo.workflows import app

    paths = []
    for i, shift in enumerate([2.0, 2.0, 0.0, 0.0]):
        path = tmp_path / f"s{i}.h5ad"
        _labelled_adata(600 + i, shift).write_h5ad(path)
        paths.append(str(path))
    out = tmp_path / "diff.h5ad"
    args = ["differential", "-ia", paths[0], "-ia", paths[1], "-ib", paths[2], "-ib", paths[3]]
    args += ["-o", str(out), "--analysis-id", "d", "--radius", "1.5", "--components", "2"]
    args += ["--min-counts", "0", "--label-key", "L0", "--labels", "Fib", "--exclude-foreign"]
    args += ["--scale-exponent", "0.5", "--permutations", "100"]
    fitted = runner.invoke(app, args)
    assert fitted.exit_code == 0, fitted.output

    stored = ad.read_h5ad(out)
    column = [c for c in stored.var.columns if c.endswith("_gene_included")]
    assert len(column) == 1
    included = stored.var[column[0]].to_numpy()
    assert not included[9] and included[:3].all()
    loadings = stored.varm[[k for k in stored.varm if k.endswith("gene_loadings")][0]]
    np.testing.assert_allclose(loadings[9], 0.0)

    csv = tmp_path / "diag.csv"
    exported = runner.invoke(
        app, ["export", "-i", str(out), "-o", str(csv), "--analysis-id", "d", "--diagnostics"]
    )
    assert exported.exit_code == 0, exported.output
    table = pd.read_csv(csv)
    assert len(table) == 2
    for column in ("value", "pvalue", "minimum_attainable_pvalue", "driver", "loo_sign_flips"):
        assert column in table.columns
    assert table["exact_permutation"].all()
    assert table["minimum_attainable_pvalue"].iloc[0] == pytest.approx(2 / 6)


def test_diagnostics_count_each_patient_once(tmp_path: Path):
    """Two sections of one patient (block) enter group statistics, dominance and LOO as one."""
    from tanpopo.workflows import app

    paths = []
    for i, shift in enumerate([2.0, 2.0, 1.0, 0.0, 0.0]):
        path = tmp_path / f"s{i}.h5ad"
        _labelled_adata(700 + i, shift).write_h5ad(path)
        paths.append(str(path))
    out = tmp_path / "diff.h5ad"
    args = ["differential", "-ia", paths[0], "-ia", paths[1], "-ia", paths[2], "-ib", paths[3], "-ib", paths[4]]
    args += ["-o", str(out), "--analysis-id", "d", "--radius", "1.5", "--components", "2", "--min-counts", "0"]
    args += ["--blocks", "p,p,q,r,s", "--permutations", "50", "--heldout-permutations", "50"]
    fitted = runner.invoke(app, args)
    assert fitted.exit_code == 0, fitted.output
    csv = tmp_path / "diag.csv"
    exported = runner.invoke(app, ["export", "-i", str(out), "-o", str(csv), "--analysis-id", "d", "--diagnostics"])
    assert exported.exit_code == 0, exported.output
    table = pd.read_csv(csv)
    stat = table[[f"stat[s{i}]" for i in range(5)]].to_numpy()
    patients_a = np.c_[stat[:, :2].mean(axis=1), stat[:, 2]]  # p (two sections), q
    np.testing.assert_allclose(table["group_a_statistic"], patients_a.mean(axis=1))
    np.testing.assert_allclose(table["group_b_statistic"], stat[:, 3:].mean(axis=1))
    np.testing.assert_allclose(table["value"], table["group_a_statistic"] - table["group_b_statistic"], rtol=1e-6)
    driver_a = table["value"].to_numpy() >= 0
    share = np.where(driver_a[:, None], np.abs(patients_a), np.abs(stat[:, 3:]))
    np.testing.assert_allclose(table["dominance"], share.max(axis=1) / share.sum(axis=1))
    assert table["moran_mean"].between(-1, 1).all()
    assert table["heldout_min_fold_cos"].between(0, 1 + 1e-9).all()


def test_morans_i_is_textbook_and_bounded():
    from tanpopo.diagnostics import morans_i

    rng = np.random.default_rng(1)
    x, y = np.meshgrid(np.arange(40.0), np.arange(40.0))
    coords = np.c_[x.ravel(), y.ravel()]
    smooth = np.sin(coords[:, 0] / 6) + np.cos(coords[:, 1] / 6)
    checker = (-1.0) ** (x.ravel() + y.ravel())
    scores = np.c_[smooth, rng.normal(size=len(coords)), checker]
    i = morans_i(coords, scores, radius=1.2)  # 4 rook neighbours at distance 1, none further
    assert i[0] > 0.9 and abs(i[1]) < 0.05 and i[2] == pytest.approx(-1.0, abs=0.02)
    # Equal weights reduce to the usual formula with a row-standardised rook matrix.
    W = sp.csr_matrix(np.abs(coords[:, None, :] - coords[None, :, :]).sum(axis=2) == 1, dtype=float)
    W = sp.diags(1 / np.asarray(W.sum(axis=1)).ravel()) @ W
    z = smooth - smooth.mean()
    assert i[0] == pytest.approx(len(z) / W.sum() * z @ (W @ z) / (z @ z))


def test_preprocessing_never_reuses_stored_covariates():
    from tanpopo.data import preprocess_anndata

    adata = _labelled_adata(1, 0.0)
    adata.obsm["tanpopo_covariates"] = np.ones((adata.n_obs, 1))  # left by an earlier fit
    preprocess_anndata(adata, min_counts=0)
    assert "tanpopo_covariates" not in adata.obsm
    preprocess_anndata(adata, min_counts=0, covariates=["log_detected_genes"])
    assert adata.obsm["tanpopo_covariates"].shape == (adata.n_obs, 1)
