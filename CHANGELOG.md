# Changelog

## Unreleased

### Per-sample output of multi-sample fits

- `shared`, `differential`, `cross-shared` and `cross-differential` take `--output-dir DIR`
  (one results-only file per sample, `DIR/<sample>.h5ad`) or `--in-place` (results added to
  each input file, written through a locked copy that replaces the file). Each file's record
  gets `members`: the fit's samples, their result and input files, and the sample it holds.
  `-o` is unchanged.
- In these modes inputs are read without stored results (`io.read_lean`), and the per-sample
  Moran's I is stored as `sample_moran_i`, which `mode_diagnostics` uses when present.
- `export` leaves out genes whose loadings are all NaN (genes outside the fit in a per-sample
  file).

### Re-analysis helpers

- `ContrastInference.subset(samples, in_a, strata=None)` re-tests a sub-contrast of the
  stored sections (a patient left out, a site or batch slice) without refitting; blocks,
  weights and gene scales carry over.
- `dense=True` on `ContrastInference` / `from_record` (and `top_square_modes`,
  `top_cross_modes`) solves without ARPACK, which can crawl without failing on
  near-degenerate spectra. Results are unchanged.
- `diagnostics.block_gates` computes the per-patient gates of `mode_diagnostics` (group
  means, driver, dominance, leave-one-block-out) from a samples x modes statistic array, and
  `utils.mirror_cosine` the cross-mode mirror cosine, so simulations can compute the gates
  exactly as the diagnostics do. `mode_diagnostics` output is unchanged.

### Phase 1 audit fixes

- **Held-out results are now in program order.** The held-out test re-solves the observed
  contrast inside its label-free subspace, and near-equal eigenvalues can come out of that
  re-solution in a different order. Its per-mode outputs (`statistic`, `pvalues`,
  `adjusted_pvalues`, `unit_scores`, `fold_cos`, `null_statistic`) were indexed by the
  re-solved order, so a program could be reported with a neighbouring program's held-out
  result, while `coverage` was already indexed by program.
  - Each observed program is now matched one-to-one (Hungarian assignment on |cos|; cross:
    geometric mean of both sides with agreeing signs) to the re-solved mode that tested it,
    and every output is returned in program order.
  - New `program_cos` and `program_mode` record the match. Programs without a counterpart
    (|cos| < `min_program_cos`, default 0.8) get NaN.
  - The test itself and the max-T adjusted p-values are unchanged.
  - `export --diagnostics` adds `heldout_match_cos`.
  - Results written by earlier versions keep the re-solved order.
- `tanpopo infer` works on cross results (`CrossProgramResult` gained `variant`).
- `--include` / `--exclude` take comma-separated labels and compare them as strings (they
  failed for any value before).
- Under exact enumeration the observed labelling always counts towards its own p-value, so
  round-off (e.g. `--dtype float32`) cannot push p below the attainable floor. One tie
  helper is shared by all permutation p-values.
- The top-eigenvalue solves of the permutation and sequential tests fall back to dense
  solvers when ARPACK does not converge.
- `differential --operator label` checks `--label-key` like the other commands.
- Docs: `morans_i` is bounded by [-1, 1] only when every cell has a neighbour; the stored
  `sample_mode_moran` is the operator-kernel ratio, not the textbook Moran's I of the
  diagnostics; the mirror cosine is signed and taken over all genes.

### Manuscript-campaign changes

- Group statistics, dominance and the leave-one-out sign check count each block
  (patient) once, as the contrast weights it.
- `moran_mean` / `moran_min` in the diagnostics are the classical Moran's I
  (row-standardised Wendland weights) of the stored cell scores.
- The held-out test returns `fold_cos` (each mode's match to its refit counterpart per
  left-out unit) and `null_statistic` (the permutation distribution of t). The diagnostics
  add `heldout_min_fold_cos`.
- `--sequential-stop/--no-sequential-stop` (on by default) stops the sequential test at
  the first mode with p > `--mode-alpha`; later modes are NaN. `infer` takes `--mode-alpha`.
- Preprocessing drops `obsm["tanpopo_covariates"]` when no covariates are requested, so a
  later fit of the same file never reuses them silently.
- Dense fallbacks when ARPACK does not converge in the top-mode solves.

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
  LICENSE, CITATION.cff and ruff added.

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
