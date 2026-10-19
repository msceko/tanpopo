# Changelog

## Unreleased

### Phase 1: exact operator cache and valid inference

- `differential` and `cross-differential` (covariance objectives) now solve from an exact
  per-section operator cache (`tanpopo.cache.OperatorCache`). Permutation tests no longer
  refit on cells; results match the previous refits to solver precision.
- Covariates are residualised **within each section** (block-diagonal projector; each
  section has its own slopes). Results change when `--covariates` is used.
- Differential workflows residualise `log_detected_genes` by default
  (`--no-depth-covariate` to disable).
- `--blocks` / `--strata`: block (patient) permutation with block-weighted contrasts and
  within-stratum labellings (`tanpopo.contrast.ContrastDesign`).
- `--sequential`: deflation (step-down) permutation test; `--components auto` selects with
  it when given.
- `--heldout-permutations` / `--heldout-basis-rank`: in-package leave-one-block-out test with
  permutation around the whole loop (replaces `results/lesion_work/cv_heldout.py`).
- `--save-operators` and the new `tanpopo infer` command recompute inference from the
  output file.
- Square kernels are built without the identity-pair LIL pass; projected gene operators,
  diagonals and variances use low-rank projector factors instead of dense projected
  copies; the duplicate CSC expression copies were removed.
- Removed dead code (`SumGeneOperator`, `GeneKernel.scores_from_loadings`,
  `utils.center_columns`, refit-based contrast helpers). `requires-python >= 3.10`;
  LICENSE, CITATION.cff, ruff and GitHub Actions CI added.

### Earlier unreleased changes

- Added `--scale-exponent` (alpha in [0, 1]) interpolating `covariance` (0) and
  `gene_standardized` (1) by scaling genes with residual variance^(-alpha/2); permutation
  nulls use the same exponent. Not available for `gain`.
- Added `--exclude-foreign` / `--foreign-threshold` / `--foreign-label-key` /
  `--foreign-min-cells`: per-analysis gene masks for segmentation-spillover genes. With
  fine states the test compares like with like, which keeps minority-state markers. The
  masks are recorded in `var["tanpopo_<id>_gene_included"]` (cross:
  target/neighbour columns) and `gene_selection` metadata.
- Stored per-sample mode statistics, Moran's I and depth correlations for every model, and
  mirror cosines for cross modes; added `export --diagnostics`.
- Sample-label permutation tests now enumerate all labellings exactly when the requested
  permutation count covers them, and record `minimum_attainable_pvalue`; automatic mode
  selection rejects designs that cannot reach `--mode-alpha`.
- With `--scale-exponent > 0` the per-gene scale is stored in
  `var["tanpopo_<id>_gene_scale"]`. Loadings are projection weights, and the expression
  pattern is `loadings / scale**2`.
- Cross-model per-sample statistics are now in solver units for scaled objectives
  (previously off by the loading norms under `gene_standardized`), so
  `sum_s c_s * statistic_s` equals the singular value.
- Exact permutation p-values count tied labellings (relative tolerance 1e-7). Balanced
  designs report the 2 / C(n, n_A) floor. Automatic selection uses exact p-values.
- `decompose-labels` drops numerically null between-label modes (rank <= n_labels - 1).
- `log_total_counts` warns when computed from a non-integer layer.
- Tests and docs use the registered `pca` command name.

## 0.3.0

Release-oriented geometry branch cleanup.

### Scientific core

- Made geometry-standardised spatial covariance the single primary statistic.
- Kept `covariance`, `gene_standardized` and `gain` gene-space objectives.
- Retained square, shared, differential, cross, shared-cross and differential-cross
  models.
- Removed mark-variogram support and the analytical `null_center` experimental path.
- Retained exact label decomposition and PCA as diagnostics/baselines rather than primary
  program-discovery methods.
- Standardised square and bipartite pair measures through common `none`, `mass` and
  `distance` geometry-normalisation modes.

### Inference and diagnostics

- Added maximum-statistic permutation inference and automatic mode selection.
- Added `--components auto`, `--max-components` and `--mode-alpha` to core program
  workflows.
- Added effective spatial dimension as a participation-ratio diagnostic.
- Cached projected expression bases for `gain` permutation tests so automatic inference
  recomputes only the low-dimensional spatial numerator.
- Integrated spatial-information analysis on top of the native gain model, projector,
  geometry and inference machinery instead of maintaining a second implementation.

### Result and utility layer

- Added versioned result schema `schema_version = 1` and typed `ProgramResult` /
  `CrossProgramResult` loaders.
- Added schema-driven `inspect`, `export`, `compare`, `compare-spots`, `plot`, `cluster`
  and `gsea` utilities.
- Restored a standalone preprocessing workflow.
- Added optional dependency groups for plotting, Leiden clustering and GSEA.
- Renamed the public CLI around a small related command family: `programs`, `shared`,
  `differential`, `cross`, `cross-shared`, `cross-differential`, `decompose-labels` and
  `baseline-pca` (since renamed `pca`).

### Cleanup

- Removed deprecated `alpha` compatibility handling, legacy class aliases and historical
  result-key aliases.
- Removed the old migration document; this release intentionally establishes a new
  schema/API because no external compatibility contract exists yet.
- Bumped the package version to `0.3.0`.
