# Tanpopo 0.3

Tanpopo discovers multigene spatial covariance programs from spatial transcriptomics while
standardising the cell-pair geometry used to measure them. The same framework supports a
single tissue, replicated tissues, condition contrasts, and paired target-neighbour
(cell-cell context) programs.

The release API is intentionally narrow: one spatial statistic, a small set of related
models, explicit geometry normalisation, permutation-based mode inference, and utilities
for inspecting and interpreting stored results.

## Installation

```bash
pip install .
```

Optional utilities have small extras:

```bash
pip install '.[plot]'
pip install '.[cluster]'
pip install '.[gsea]'
pip install '.[dev]'
```

## Scientific model

For sample `s`, let `Y_s` be centred/residualised spot-by-gene expression and `A_s` a
zero-diagonal spatial pair-weight matrix. Tanpopo's primary gene-space operator is

\[
G_s = Y_s^T A_s Y_s.
\]

An eigenvector of `G_s` is a multigene direction whose scores covary across nearby,
distinct cells. Self-edges are always removed before graph normalisation.

For target-neighbour analyses, target expression `Y_t` and neighbour expression `Y_u`
are connected by a rectangular pair matrix `A_tu`:

\[
C_s = Y_{t,s}^T A_{tu,s}Y_{u,s}.
\]

Its SVD produces paired target and neighbour gene programs.

Tanpopo does **not** expose a mark-variogram objective in this release. Variograms answer a
different biological question and require different interpretation, especially for
bipartite target-neighbour analyses.

## Geometry normalisation

Spatial covariance can change because biology changes or because different tissues offer
different numbers and distances of cell pairs. Tanpopo therefore separates construction
of the pair measure from expression analysis.

`--geometry-normalisation` has three values:

- `distance` (default): all biological samples use the same weighted pair-distance
  distribution over distance bins that have support in every sample;
- `mass`: only total pair mass is standardised;
- `none`: retain the degree-normalised pair graph without cross-sample pair-measure
  standardisation. This is useful mainly for ablations.

For a square sample the normalised pair mass is `n_s`. For target-neighbour samples it is
`sqrt(n_target * n_neighbour)`. With the default multi-sample `n_spots` weighting this
makes every biological sample contribute one unit of total pair measure before a group
contrast is applied.

Distance normalisation changes pair weights, not expression values. It therefore avoids
regressing genuine boundary-, compartment-, or gradient-associated expression out of the
features themselves.

## Objectives

All program models expose three gene-space objectives.

### `covariance` (default)

Directly eigendecomposes the geometry-standardised spatial covariance operator. This is
the primary Tanpopo estimand and the recommended default.

### `gene_standardized`

Scales genes by residual expression variance before solving the covariance problem. This
can be useful when high-variance genes otherwise dominate the spectrum.

### Gene-scaling exponent (`--scale-exponent`)

`covariance` and `gene_standardized` are the end points of one family: each gene is scaled
by `residual_variance^(-alpha/2)` before the spatial operator, so `alpha = 0` is
`covariance` and `alpha = 1` is `gene_standardized`. `--scale-exponent 0.5` gives a
Pareto-type compromise that lifts low-abundance regulators (transcription factors,
receptors) without letting the noisiest genes dominate. The scaling uses expression
variance, never spatial autocovariance, and permutation nulls use the same gene scaling. Positive exponents also up-weight low-level contaminating transcripts, so in
cell-type-restricted analyses combine them with `--exclude-foreign`.

With `alpha > 0` the stored gene loadings are projection weights (`spot scores = Y @
loadings`) and the per-gene scale is stored in `var["tanpopo_<id>_gene_scale"]`. The
raw-space expression pattern of a mode is `loadings / scale**2`; `tanpopo-sim
evaluate-subspace` uses this column to compare patterns with the injected truth.

### Excluding segmentation spillover (`--exclude-foreign`)

With `--label-key` and `--labels` (or `--target-labels` / `--neighbour-labels` for cross
workflows), `--exclude-foreign` drops genes whose best analysed population has a mean below
`--foreign-threshold` (default 0.2) times the best population overall. Populations with
fewer than `--foreign-min-cells` (default 20) cells are ignored.

Give fine states with `--foreign-label-key` (for example `CellAnnotation.Level3`); this is
recommended. The fine states of the analysed cells are then compared with the fine states
of all other cells. Coarse label means dilute minority-state markers, so without fine
states SPP1 is excluded from macrophages because Level0 "Macrophages" averages over all
macrophage states. A contaminated niche state is still compared with the gene's true
owner state, so CD3E in follicle-resident fibroblasts stays excluded. Multi-sample
workflows average per-label means over the samples that contain the label. Excluded genes
receive zero loadings; the choice is recorded per analysis in
`var["tanpopo_<id>_gene_included"]` (`_target_gene_included` / `_neighbour_gene_included`
for cross results) and in the analysis metadata under `gene_selection`. The `tanpopo_sim`
`target_expressed` gene pool uses the identical criterion, and its `evaluate-subspace`
reads these columns to report attainable recovery.

### `gain`

Solves the generalized spatial-gain problem

\[
Y^TAYv = \lambda (Y^TY + \tau I)v
\]

in a truncated expression SVD. This asks for spatial covariance relative to available
non-spatial expression variance and is also used by the `spatial-info` diagnostic.

## Core workflows

Run `tanpopo --help` for the complete command list.

### Single-sample programs

```bash
tanpopo programs \
  -i sample.h5ad \
  -o sample_programs.h5ad \
  --layer logcounts \
  --radius 20 \
  --components 10 \
  --analysis-id spatial
```

Restrict to a cell type with `--label-key` and `--labels`.

### Shared programs across biological samples

```bash
tanpopo shared \
  -i donor1.h5ad -i donor2.h5ad -i donor3.h5ad \
  -o shared.h5ad \
  --layer logcounts \
  --radius 20 \
  --components 10
```

Each biological sample contributes separately; cells are not concatenated into one graph.

### Differential programs

```bash
tanpopo differential \
  -ia conditionA_1.h5ad -ia conditionA_2.h5ad \
  -ib conditionB_1.h5ad -ib conditionB_2.h5ad \
  -o differential.h5ad \
  --layer logcounts \
  --radius 20 \
  --components 10 \
  --permutations 1000
```

The signed operator is the weighted group-A minus group-B spatial covariance. Positive
eigenvalues correspond to stronger covariance in group A and negative eigenvalues to
group B. Sample-label permutations use the maximum absolute eigenvalue for family-wise
mode inference. When `--permutations` is at least the number of distinct group labellings,
all labellings are enumerated exactly (including the observed one) and
`p = #(null >= observed) / n_labellings`; the stored `minimum_attainable_pvalue` shows the
resolution the design allows (e.g. 4 vs 2 samples gives 1/15; with equal group sizes a
labelling and its complement tie, so 3 vs 3 gives 2/20).

### Cross programs

```bash
tanpopo cross \
  -i sample.h5ad \
  -o cross.h5ad \
  --layer logcounts \
  --label-key CellAnnotation.Level0 \
  --target-labels Fibroblasts \
  --neighbour-labels Macrophages \
  --radius 20 \
  --components 10
```

Overlapping target and neighbour masks are allowed, but a biological cell is never paired
with itself. Identity pairs are removed by original observation ID before bipartite degree
normalisation.

### Shared and differential cross programs

```bash
tanpopo cross-shared \
  -i donor1.h5ad -i donor2.h5ad \
  -o shared_cross.h5ad \
  --label-key CellAnnotation.Level0 \
  --target-labels Fibroblasts \
  --neighbour-labels Macrophages \
  --radius 20
```

```bash
tanpopo cross-differential \
  -ia conditionA_1.h5ad -ia conditionA_2.h5ad \
  -ib conditionB_1.h5ad -ib conditionB_2.h5ad \
  -o differential_cross.h5ad \
  --label-key CellAnnotation.Level0 \
  --target-labels Fibroblasts \
  --neighbour-labels Macrophages \
  --radius 20 \
  --permutations 1000
```

A differential cross operator is rectangular. Its singular values are non-negative, so
they do not carry a group-direction sign. The signed biological object is each rank-one
component of the group-A minus group-B cross-covariance matrix. Per-sample mode
covariances are stored to aid interpretation.

### Where multi-sample results are written

By default (`-o`) `shared`, `differential`, `cross-shared` and `cross-differential` write one
file: every input sample's cells concatenated (`obs['sample']` names the sample), with their
expression and the results. With many fits over the same samples these files mostly repeat the
inputs' expression. Two options write one file per sample instead:

- `--output-dir DIR` writes `DIR/<sample>.h5ad`: the sample's cells (obs and coordinates) and
  the results, without expression.
- `--in-place` adds the results to each input file, next to its expression. Give every fit its
  own `--analysis-id`: a fit replaces an earlier one with the same id in the same file. Writes
  go to a copy of the file under a lock, which then replaces the file in one step, so fits
  running in parallel on the same samples and readers of the files are safe (on Windows the
  lock is missing: run `--in-place` fits one at a time there).

```bash
tanpopo differential -ia A1.h5ad -ia A2.h5ad -ib B1.h5ad -ib B2.h5ad \
  -id A_vs_B_fibroblasts --label-key cell_type --labels Fibroblasts --in-place
```

In each sample's file the cell scores cover that sample's cells (NaN for cells the fit did not
analyse) and the gene loadings that sample's genes (NaN for genes outside the fit, which uses the
genes of all its samples). The record `uns['tanpopo'][analysis_id]` is the fit's full record
(values, per-sample statistics, inference, settings) plus `members`: the fit's `samples`, their
result `files` and `inputs` (paths relative to this file's folder) and the `sample` this file
holds, so any one file leads to the others. Fits read their inputs without stored results, so
files that collect many fits stay quick to fit. `tanpopo export`, `plot` and `cluster` work on
any of the files; `export --diagnostics` gives the same table as for the combined file, because
the per-sample Moran's I is stored at fit time (`sample_moran_i`). With `--save-operators` every
file gets its own copy of the stored operators.

## Differential inference

`differential` and `cross-differential` (covariance objectives) build one exact gene-space
operator per section once, `M_s = (P_s W_s)^T K_s (P_s W_s)` (cross: target x neighbour).
Any group contrast is then `D (sum_s c_s w_s M_s) D`, so permutations, held-out folds and
deflation steps are dense eigen/singular solves that never revisit cells.

```bash
tanpopo differential -ia A1.h5ad -ia A2.h5ad -ia A3.h5ad -ib B1.h5ad -ib B2.h5ad -ib B3.h5ad \
  --blocks P1,P1,P2,P3,P4,P5 --strata R1,R1,R2,R1,R1,R2 \
  --components auto --permutations 1000 --sequential \
  --heldout-permutations 1000 --save-operators -o differential.h5ad
```

- `--blocks` gives the exchangeable unit (e.g. patient) of each input, in `-ia` then `-ib`
  order. Labels are permuted over blocks, a block never splits between groups, and each
  block counts once in the contrast (`c_s = +-1 / (n_units_in_group x n_sections_of_block)`).
  Without it every section is its own unit.
- `--strata` (e.g. sequencing run) restricts permutations to within strata. Labellings are
  enumerated exactly when `--permutations` covers them.
- `--sequential` adds a deflation (step-down) permutation test after Vitale et al. (2017):
  the null for mode j is the leading statistic of each relabelled operator after projecting
  out observed modes 0..j-1, so subdominant modes are not judged against the dominant one.
  p-values are non-decreasing, so testing stops at the first mode with p > `--mode-alpha`
  (later modes are reported as NaN; `--no-sequential-stop` computes them all). With
  `--components auto` selection uses these p-values.
- `--heldout-permutations N` runs a leave-one-block-out test: for every labelling the
  contrast is refitted without each block, the full-data mode is matched to its best refit
  mode, the left-out block is scored on it, and a Welch t compares groups. The whole loop is
  repeated for every relabelling, so the p-value accounts for the matching. Computation uses
  a label-free subspace of each section's leading `--heldout-basis-rank` spatial directions;
  `coverage` reports how much of each mode lies in it. The contrast is re-solved in that
  subspace, so each program is matched one-to-one to the re-solved mode that tested it
  (`program_cos`) and results are reported in program order; a program without a
  counterpart (|cos| < 0.8) gets NaN. Needs two blocks per group.
- `--depth-covariate` (default on) residualises `log_detected_genes` within each section;
  `--no-depth-covariate` restores the previous behaviour.
- `--save-operators` stores the per-section operators in `uns` (sections x active genes^2
  values; use `--dtype float32` to halve them). `tanpopo infer -i differential.h5ad -id
  <analysis-id> --permutations 5000 --sequential --heldout-permutations 2000` then
  recomputes inference for the stored modes without the inputs.
  In Python, `ContrastInference.from_record(record)` rebuilds the same object from that
  record; `.subset(samples, in_a)` re-tests a sub-contrast (a patient left out, a site or
  batch slice) without refitting, and `dense=True` solves without ARPACK.

`export --diagnostics` adds `sequential_pvalue`, `heldout_statistic`, `heldout_pvalue`,
`heldout_adjusted_pvalue` (max over modes), `heldout_coverage`, `heldout_min_fold_cos` (the
weakest match of the mode to its refit counterpart over left-out blocks) and
`heldout_match_cos` columns.

## Automatic spatial mode selection

A fixed mode count is still accepted:

```bash
--components 10
```

For inferential selection use:

```bash
--components auto --max-components 30 --permutations 500 --mode-alpha 0.05
```

Tanpopo fits up to `--max-components`, constructs a permutation null for the maximum
spatial statistic, and retains modes with family-wise p-values at or below
`--mode-alpha`.

The null statistic follows the fitted model:

| workflow | permutation | maximum null statistic |
| --- | --- | --- |
| `programs`, `shared` | random labelling within each biological sample | largest eigenvalue |
| `differential` | biological-sample group labels | largest absolute eigenvalue |
| `cross`, `cross-shared` | neighbour identities within each sample | largest singular value |
| `cross-differential` | biological-sample group labels | largest singular value |

Automatic selection can return zero modes. This is intentional: a dataset with no
supported spatial structure should not be forced to return a program. For the `gain`
objective, the projected expression basis is cached and reused across permutations; only
the low-dimensional spatial numerator is recomputed. Automatic selection refuses a design
whose smallest attainable p-value exceeds `--mode-alpha`.

## Spatial-information diagnostics

`spatial-info` uses the same projector, geometry normalisation, gain objective and
max-statistic inference as the program models; it is not a parallel implementation.

```bash
tanpopo spatial-info \
  -i sample.h5ad \
  --layer logcounts \
  --radius 20 \
  --max-components 30 \
  --permutations 500
```

It reports:

- maximum spatial gain;
- the max-statistic null threshold;
- null-threshold-corrected spectral gain;
- selected mode count;
- effective spatial dimension (participation ratio of positive gain above the null);
- graph/pair-measure diagnostics.

A radius curve can reuse the same diagnostic definition:

```bash
tanpopo spatial-info -i sample.h5ad --radii 10,20,40,80 --permutations 200
```

The radius with the largest in-sample gain should not automatically be treated as an
unbiased scale estimate. The curve is a diagnostic; radius choice should also consider
physical interpretation and robustness.

## Diagnostics and baselines

### Label decomposition

`decompose-labels` exactly decomposes sample-centred covariance into between-label,
within-label and coupling operators. It is intended as a diagnostic for asking whether a
spatial signal is explained mostly by cell-type organization or by within-cell-type
expression structure. The between-label operator has rank at most `n_labels - 1`; numerically
null between-label modes are dropped and counted in `null_modes_dropped`.

```bash
tanpopo decompose-labels \
  -i sample.h5ad \
  --label-key CellAnnotation.Level0 \
  --radius 20
```

### PCA baseline

`pca` stores an ordinary PCA result using the same schema as Tanpopo program
results, so downstream comparison utilities can use it directly.

## Result schema

Tanpopo 0.3 writes a versioned result record under:

```text
adata.uns['tanpopo'][analysis_id]
```

with:

```text
tanpopo_version
analysis_type
preprocessing
scope
results[variant]
result_metadata[variant]
```

The `results` entry identifies the corresponding `varm`, `obsm` and gene-level fields.
Use `tanpopo.results.load_result()` rather than hard-coding storage keys.

```python
from tanpopo.results import load_result

result = load_result(adata, "spatial")
print(result.values)
print(result.gene_loadings)
```

Analyses with multiple outputs, such as per-label programs or label decomposition, store
named `variant`s. Model settings are recorded per variant so analyses whose masks imply
different automatic radii remain unambiguous.

## Utilities

### Inspect

```bash
tanpopo inspect -i sample.h5ad
```

Shows AnnData metadata, Tanpopo results and mean nearest-neighbour spacing.

### Preprocess

```bash
tanpopo preprocess -i raw.h5ad -o processed.h5ad --transform log1p --target-sum 10000
```

This exposes Tanpopo's normalisation/filtering path without fitting a model.

### Export

```bash
tanpopo export -i result.h5ad -o loadings.csv --analysis-id spatial
```

For cross results add `--side target` or `--side neighbour`.

`--diagnostics` writes one row per mode instead of loadings: the value and a near-degenerate
flag, p-value and minimum attainable p-value, per-sample statistics, single-block (patient)
dominance, leave-one-block-out contrast range and sign flips (differential), the driving group and
`+u/+v` pairing (cross-differential), per-sample Moran's I, correlation with genes detected
per cell (a depth axis), and for cross modes the mirror cosine `cos(u_k, v_k)` (values near 1
mean the same genes on both sides, typical of segmentation spillover). Per-sample statistics
sum to the fitted value: `sum_s sign_s * statistic_s = lambda`.

```bash
tanpopo export -i differential.h5ad -o modes.csv --analysis-id differential --diagnostics
```

### Compare programs

```bash
tanpopo compare \
  --input-a result_a.h5ad --analysis-a spatial \
  --input-b result_b.h5ad --analysis-b spatial
```

Ordinary programs are matched one-to-one with the Hungarian algorithm and compared by
signed/absolute cosine similarity, top-gene overlap and top-k subspace overlap. Cross
programs compare the paired rank-one target-neighbour component, which is invariant to a
simultaneous sign flip of the two loading vectors.

`compare-spots` performs analogous one-to-one comparison of stored spot-mode spaces.

### Plot, cluster and GSEA

`plot`, `cluster` and `gsea` consume the versioned result schema. Plotting uses only
Matplotlib. Scanpy/Leiden clustering and GSEA are optional extras so they do not expand
the numerical core dependency surface.

## Python API

```python
from tanpopo import SpatialProgramModel

model = SpatialProgramModel(
    radius=20,
    objective="covariance",
    geometry_normalisation="distance",
    distance_bins=10,
).fit(X, coords, 20)

model.permutation_test(500, seed=1)
selection = model.select_modes(alpha=0.05)
model.truncate_modes(selection.selected_modes)
```

Related public models are:

- `SharedSpatialProgramModel`
- `DifferentialSpatialProgramModel`
- `CrossSpatialProgramModel`
- `SharedCrossSpatialProgramModel`
- `DifferentialCrossSpatialProgramModel`
- `LabelDecompositionModel`

Differential inference on the operator cache:

```python
from tanpopo import DifferentialSpatialProgramModel

model = DifferentialSpatialProgramModel(
    20,
    positive_samples=[0, 1, 2],
    negative_samples=[3, 4, 5],
    blocks=["P1", "P1", "P2", "P3", "P4", "P5"],  # sections 0 and 1 are one patient
).fit(Ws, coords, 10, covariates=depths)
model.permutation_test(1000)              # max-|eigenvalue| FWER p-values
model.sequential_test(1000, alpha=0.05)   # deflation p-values
model.heldout_test(1000)                  # dict: statistic, pvalues, adjusted_pvalues, coverage,
                                          # unit_scores, fold_cos, null_statistic, program_cos
```

## Geometry diagnostics

Stored diagnostics include pair mass, weighted distance quantiles, degree variation and
isolated fractions. Distance-normalised models additionally store raw/standardised bin
masses, common distance support and reference weights. Bipartite analyses report row and
column connectivity separately and the number of removed identity pairs.

Tanpopo currently receives coordinates rather than a reliable tissue observation window,
so classical observation-window edge corrections are not applied.

## Development

```bash
ruff check . && pytest -q tests
```

The tests cover square and bipartite geometry normalisation, differential and shared
program recovery, cross-program identity handling, exact label decomposition, result
schema loading, permutation mode selection and spatial-information diagnostics.

Before publishing a result, prefer an explicit physical radius, sufficient biological
replicates, and enough permutations for the p-value resolution required by the analysis.
