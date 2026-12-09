from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Annotated

import typer


class ObjectiveTypes(str, Enum):
    covariance = "covariance"
    gene_standardized = "gene_standardized"
    gain = "gain"


class SpotOperatorTypes(str, Enum):
    none = "none"
    sample = "sample"
    label = "label"


class SampleWeightingTypes(str, Enum):
    none = "none"
    n_spots = "n_spots"


class GraphNormalisationTypes(str, Enum):
    symmetric = "symmetric"
    none = "none"


class GeometryNormalisationTypes(str, Enum):
    none = "none"
    mass = "mass"
    distance = "distance"


class TransformTypes(str, Enum):
    sqrt = "sqrt"
    log1p = "log1p"


class Dtypes(str, Enum):
    float32 = "float32"
    float64 = "float64"


InputPath = Annotated[
    Path,
    typer.Option("--input", "-i", exists=True, dir_okay=False, readable=True),
]
InputPaths = Annotated[
    list[Path],
    typer.Option("--input", "-i", exists=True, dir_okay=False, readable=True),
]
InputPathsA = Annotated[
    list[Path],
    typer.Option("--input-a", "-ia", exists=True, dir_okay=False, readable=True),
]
InputPathsB = Annotated[
    list[Path],
    typer.Option("--input-b", "-ib", exists=True, dir_okay=False, readable=True),
]
OutputPath = Annotated[Path | None, typer.Option("--output", "-o", dir_okay=False)]
OutputDir = Annotated[
    Path | None,
    typer.Option(
        "--output-dir",
        file_okay=False,
        help=(
            "Instead of one combined file (-o), write one file per input sample, DIR/<name>.h5ad, holding "
            "its cells, coordinates and results but no expression."
        ),
    ),
]
InPlace = Annotated[
    bool,
    typer.Option(
        "--in-place",
        help=(
            "Instead of writing a new file, add each sample's results to its input file. Give every fit a "
            "distinct --analysis-id: a fit replaces an earlier one with the same id."
        ),
    ),
]
Layer = Annotated[
    str | None, typer.Option("--layer", help="AnnData layer to analyse instead of X.")
]
LabelKey = Annotated[
    str | None, typer.Option("--label-key", help="obs column defining cell types.")
]
Labels = Annotated[
    str | None,
    typer.Option(
        "--labels",
        help="Cell type(s) to analyse, comma separated. 'all' analyses each label separately.",
    ),
]
TargetLabels = Annotated[
    str,
    typer.Option("--target-labels", help="Target cell label(s), comma separated."),
]
NeighbourLabels = Annotated[
    str, typer.Option("--neighbour-labels", help="Neighbour cell label(s), comma separated.")
]
SampleNames = Annotated[
    list[str] | None, typer.Option("--name", help="Name for each input sample.")
]
ExperimentId = Annotated[
    str,
    typer.Option("--analysis-id", "-id", help="Identifier for Tanpopo outputs."),
]
Radius = Annotated[float | None, typer.Option("--radius", "-r", help="Wendland support radius.")]
Components = Annotated[
    str,
    typer.Option(
        "--components",
        "-k",
        help="Number of programs, or 'auto' for permutation-selected modes.",
    ),
]
FixedComponents = Annotated[
    int, typer.Option("--components", "-k", min=1, help="Number of programs.")
]
MaxComponents = Annotated[
    int,
    typer.Option(
        "--max-components",
        min=1,
        help="Maximum number of modes fitted when --components auto is used.",
    ),
]
ModeAlpha = Annotated[
    float,
    typer.Option(
        "--mode-alpha",
        min=0.0,
        max=1.0,
        help="FWER level for automatic mode selection; must lie strictly between 0 and 1.",
    ),
]
Objective = Annotated[
    ObjectiveTypes,
    typer.Option(
        "--objective",
        help="Spatial objective: covariance, gene_standardized, or gain.",
    ),
]
ExpressionRank = Annotated[
    int,
    typer.Option(
        "--expression-rank",
        help="Expression subspace rank used by objective=gain.",
    ),
]
GainRidge = Annotated[
    float,
    typer.Option("--gain-ridge", help="Ridge added to the expression metric for gain."),
]
GraphNormalisation = Annotated[
    GraphNormalisationTypes,
    typer.Option("--graph-normalisation", help="Spatial graph degree normalisation."),
]
GeometryNormalisation = Annotated[
    GeometryNormalisationTypes,
    typer.Option(
        "--geometry-normalisation",
        help="Geometry balancing: none, mass, or distance.",
    ),
]
DistanceBins = Annotated[
    int,
    typer.Option(
        "--distance-bins",
        min=1,
        help="Equal-width distance bins used by geometry-normalisation=distance.",
    ),
]
SpotOperator = Annotated[
    SpotOperatorTypes,
    typer.Option("--operator", help="Spot-space centering: sample, label, or none."),
]
SampleWeighting = Annotated[
    SampleWeightingTypes,
    typer.Option("--sample-weighting", help="How biological samples are balanced."),
]
Transform = Annotated[TransformTypes | None, typer.Option("--transform")]
MinCounts = Annotated[int | None, typer.Option("--min-counts")]
MinSpotFraction = Annotated[float | None, typer.Option("--min-spot-fraction")]
TargetSum = Annotated[
    float | None,
    typer.Option("--target-sum", help="Per-cell normalisation target; omitted by default."),
]
Covariates = Annotated[
    str | None,
    typer.Option(
        "--covariates",
        help="Comma-separated: log_total_counts,log_detected_genes,mito_fraction,ribo_fraction.",
    ),
]
Include = Annotated[
    str | None,
    typer.Option("--include", help="Keep only cells with these --label-key labels (comma-separated)."),
]
Exclude = Annotated[
    str | None,
    typer.Option("--exclude", help="Drop cells with these --label-key labels (comma-separated)."),
]
Dtype = Annotated[Dtypes, typer.Option("--dtype")]
Verbose = Annotated[bool, typer.Option("--verbose")]

Permutations = Annotated[
    int,
    typer.Option(
        "--permutations",
        min=0,
        help="Permutation replicates for mode inference; required by --components auto.",
    ),
]
RandomSeed = Annotated[int, typer.Option("--seed", help="Random seed.")]
ScaleExponent = Annotated[
    float | None,
    typer.Option(
        "--scale-exponent",
        min=0.0,
        max=1.0,
        help=(
            "Gene-scaling exponent alpha in [0, 1] for objective=covariance: each gene is "
            "scaled by its residual expression variance^(-alpha/2) before the spatial "
            "operator (0 = no scaling, 0.5 = Pareto-type, 1 = gene_standardized). "
            "Values > 0 up-weight low-abundance genes and also any contaminating genes, so "
            "combine them with --exclude-foreign for cell-type-restricted analyses."
        ),
    ),
]
ExcludeForeign = Annotated[
    bool,
    typer.Option(
        "--exclude-foreign",
        help=(
            "Exclude genes the analysed cell type carries mainly through segmentation "
            "spillover: highest mean over the analysed labels < --foreign-threshold x the "
            "highest mean over all labels. Requires --label-key with --labels (or target/neighbour labels)."
        ),
    ),
]
ForeignThreshold = Annotated[
    float,
    typer.Option(
        "--foreign-threshold",
        min=0.0,
        max=1.0,
        help="Relative-expression threshold used by --exclude-foreign.",
    ),
]
ForeignLabelKey = Annotated[
    str | None,
    typer.Option(
        "--foreign-label-key",
        help=(
            "obs column of fine states (e.g. CellAnnotation.Level3) used by --exclude-foreign: "
            "a gene is kept if its best fine state among the analysed cells reaches the threshold "
            "relative to the best fine state elsewhere, so minority-state markers are not diluted."
        ),
    ),
]
ForeignMinCells = Annotated[
    int,
    typer.Option("--foreign-min-cells", min=1, help="Ignore labels/states with fewer cells in --exclude-foreign."),
]
Blocks = Annotated[
    str | None,
    typer.Option(
        "--blocks",
        help=(
            "Comma-separated exchangeable unit (e.g. patient) per input, in -ia then -ib "
            "order. Labels are permuted over blocks and each block counts once in the contrast."
        ),
    ),
]
Strata = Annotated[
    str | None,
    typer.Option(
        "--strata",
        help="Comma-separated stratum (e.g. run) per input; permutations stay within strata.",
    ),
]
Sequential = Annotated[
    bool,
    typer.Option(
        "--sequential",
        help=(
            "Also run the deflation (step-down) permutation test; --components auto then "
            "selects leading modes by sequential p-values instead of the max-statistic."
        ),
    ),
]
SequentialStop = Annotated[
    bool,
    typer.Option(
        "--sequential-stop/--no-sequential-stop",
        help=(
            "Stop the sequential test at the first mode with p > --mode-alpha. Later "
            "p-values cannot pass (they are non-decreasing) and are reported as NaN."
        ),
    ),
]
HeldoutPermutations = Annotated[
    int,
    typer.Option(
        "--heldout-permutations",
        min=0,
        help="Labellings for the leave-one-block-out held-out test (0 = off).",
    ),
]
HeldoutBasisRank = Annotated[
    int,
    typer.Option(
        "--heldout-basis-rank",
        min=1,
        help="Leading spatial directions per sample spanning the held-out test subspace.",
    ),
]
SaveOperators = Annotated[
    bool,
    typer.Option(
        "--save-operators",
        help=(
            "Store the per-sample gene operators in the output (uns) so `tanpopo infer` "
            "can recompute inference without the input files. Adds samples x genes^2 values."
        ),
    ),
]
DepthCovariate = Annotated[
    bool,
    typer.Option(
        "--depth-covariate/--no-depth-covariate",
        help="Residualise log_detected_genes within each sample (on by default).",
    ),
]
