from pathlib import Path

import anndata as ad
import numpy as np
from typer.testing import CliRunner

from tanpopo.results import ProgramResult, load_result
from tanpopo.workflows import app

runner = CliRunner()


def _example_adata(seed=500):
    rng = np.random.default_rng(seed)
    n, g = 48, 12
    x = np.linspace(0, 8, n)
    X = rng.poisson(2.0, size=(n, g)).astype(float)
    X[:, :3] += 2.0 * (1 + np.sin(x))[:, None]
    adata = ad.AnnData(X=X)
    adata.var_names = [f"g{i}" for i in range(g)]
    adata.obs_names = [f"c{i}" for i in range(n)]
    adata.obsm["spatial"] = np.c_[x, np.zeros(n)]
    return adata


def test_program_cli_h5ad_round_trip_and_export(tmp_path: Path):
    input_path = tmp_path / "input.h5ad"
    output_path = tmp_path / "output.h5ad"
    csv_path = tmp_path / "loadings.csv"
    _example_adata().write_h5ad(input_path)

    fitted = runner.invoke(
        app,
        [
            "programs",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--analysis-id",
            "test",
            "--radius",
            "1.5",
            "--components",
            "3",
            "--geometry-normalisation",
            "mass",
            "--min-counts",
            "0",
        ],
    )
    assert fitted.exit_code == 0, fitted.output

    stored = ad.read_h5ad(output_path)
    result = load_result(stored, "test")
    assert isinstance(result, ProgramResult)
    assert result.gene_loadings.shape == (stored.n_vars, 3)
    assert result.spot_modes.shape == (stored.n_obs, 3)

    exported = runner.invoke(
        app,
        [
            "export",
            "-i",
            str(output_path),
            "-o",
            str(csv_path),
            "--analysis-id",
            "test",
        ],
    )
    assert exported.exit_code == 0, exported.output
    assert csv_path.exists()
    assert csv_path.read_text().startswith("gene,Mode 0")


def test_baseline_pca_uses_schema_without_scanpy(tmp_path: Path):
    input_path = tmp_path / "input_pca.h5ad"
    output_path = tmp_path / "pca.h5ad"
    _example_adata(seed=501).write_h5ad(input_path)
    fitted = runner.invoke(
        app,
        [
            "pca",
            "-i",
            str(input_path),
            "-o",
            str(output_path),
            "--analysis-id",
            "pca",
            "--components",
            "4",
            "--min-counts",
            "0",
        ],
    )
    assert fitted.exit_code == 0, fitted.output
    stored = ad.read_h5ad(output_path)
    result = load_result(stored, "pca")
    assert isinstance(result, ProgramResult)
    assert result.value_name == "variance"
    assert result.gene_loadings.shape == (stored.n_vars, 4)
    assert result.spot_modes.shape == (stored.n_obs, 4)
    variance_ratio = stored.uns["tanpopo"]["pca"]["result_metadata"]["default"]["variance_ratio"]
    assert np.all(np.asarray(variance_ratio) >= 0)
    assert np.asarray(variance_ratio).sum() <= 1.0 + 1e-8


def test_differential_cli_saves_operators_and_infer_recomputes(tmp_path: Path):
    paths = []
    for i in range(5):
        path = tmp_path / f"s{i}.h5ad"
        _example_adata(seed=600 + i).write_h5ad(path)
        paths.append(str(path))
    output = tmp_path / "diff.h5ad"
    args = ["differential", "-ia", paths[0], "-ia", paths[1], "-ia", paths[2]]
    args += ["-ib", paths[3], "-ib", paths[4], "-o", str(output), "-id", "d", "-r", "1.5", "-k", "2"]
    args += ["--min-counts", "0", "--blocks", "p1,p1,p2,p3,p4", "--permutations", "50"]
    args += ["--sequential", "--heldout-permutations", "50", "--save-operators"]
    fitted = runner.invoke(app, args)
    assert fitted.exit_code == 0, fitted.output

    stored = ad.read_h5ad(output)
    metadata = stored.uns["tanpopo"]["d"]["result_metadata"]["default"]
    first = metadata["mode_inference"]
    assert first["exact"] and first["n_labellings"] == 6
    assert len(first["sequential_pvalues"]) == 2
    assert first["heldout"]["pvalues"].shape == (2,)
    assert list(metadata["units"]) == ["p1", "p2", "p3", "p4"]
    assert "log_detected_genes" in stored.uns["tanpopo"]["d"]["preprocessing"]["covariates"]
    assert metadata["operator_cache"]["operators"].shape[0] == 5

    recomputed = tmp_path / "infer.h5ad"
    inferred = runner.invoke(
        app,
        ["infer", "-i", str(output), "-o", str(recomputed), "-id", "d", "--permutations", "50",
         "--sequential", "--heldout-permutations", "50"],
    )
    assert inferred.exit_code == 0, inferred.output
    second = ad.read_h5ad(recomputed).uns["tanpopo"]["d"]["result_metadata"]["default"]["mode_inference"]
    for key in ("pvalues", "sequential_pvalues"):
        np.testing.assert_allclose(second[key], first[key])
    np.testing.assert_allclose(second["heldout"]["statistic"], first["heldout"]["statistic"])


def test_multi_sample_results_per_sample_file(tmp_path: Path):
    """--output-dir and --in-place hold the same results as one combined file (-o), per sample."""
    import pandas as pd

    paths = []
    for i in range(4):
        adata = _example_adata(seed=700 + i)
        if i == 0:
            adata = adata[:, :-1].copy()  # g11 missing here: the fit drops it, the others pad it
        paths.append(tmp_path / f"s{i}.h5ad")
        adata.write_h5ad(paths[-1])
    base = ["-id", "d", "-r", "1.5", "-k", "2", "--min-counts", "0"]
    fit = ["differential", "-ia", str(paths[0]), "-ia", str(paths[1])]
    fit += ["-ib", str(paths[2]), "-ib", str(paths[3]), *base]
    combined, folder = tmp_path / "combined.h5ad", tmp_path / "out"
    for extra in (["-o", str(combined)], ["--output-dir", str(folder)], ["--in-place"]):
        result = runner.invoke(app, fit + extra)
        assert result.exit_code == 0, result.output
    assert runner.invoke(app, fit + ["-o", str(combined), "--in-place"]).exit_code != 0

    reference = ad.read_h5ad(combined)
    key = "tanpopo_d_spot_modes"
    for path in paths:
        rows = (reference.obs["sample"] == path.stem).to_numpy()
        own, piece = ad.read_h5ad(path), ad.read_h5ad(folder / path.name)
        np.testing.assert_allclose(own.obsm[key], reference.obsm[key][rows])
        np.testing.assert_allclose(piece.obsm[key], reference.obsm[key][rows])
        assert own.X is not None and piece.X is None
        members = own.uns["tanpopo"]["d"]["members"]
        assert list(members["files"]) == list(members["inputs"]) == [p.name for p in paths]
        assert members["sample"] == path.stem
        assert list(piece.uns["tanpopo"]["d"]["members"]["inputs"]) == [f"../{p.name}" for p in paths]
    loadings = ad.read_h5ad(paths[1]).varm["tanpopo_d_gene_loadings"]
    assert np.isnan(loadings[-1]).all() and not np.isnan(loadings[:-1]).any()

    for extra in (["--diagnostics"], []):
        frames = []
        for source in (combined, paths[2], folder / "s1.h5ad"):
            out = tmp_path / f"export_{source.stem}.csv"
            exported = runner.invoke(app, ["export", "-i", str(source), "-id", "d", "-o", str(out), *extra])
            assert exported.exit_code == 0, exported.output
            frames.append(pd.read_csv(out))
        assert extra == [] or "moran_mean" in frames[0]  # one file holds one sample: Moran's I is stored
        pd.testing.assert_frame_equal(frames[0], frames[1])
        pd.testing.assert_frame_equal(frames[0], frames[2])

    shared = ["shared", "-i", str(paths[0]), "-i", str(paths[1]), *base[2:], "-id", "s", "--in-place"]
    assert runner.invoke(app, shared).exit_code == 0
    assert {"d", "s"} <= set(ad.read_h5ad(paths[0]).uns["tanpopo"])
