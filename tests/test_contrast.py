import numpy as np
import pytest
from scipy.stats import kstest

from tanpopo.cache import OperatorCache
from tanpopo.contrast import (
    ContrastDesign,
    ContrastInference,
    _match_programs,
    _permutation_pvalues,
)
from tanpopo.data import prepare_cross_samples, prepare_samples
from tanpopo.inference import max_statistic_pvalues
from tanpopo.models import DifferentialSpatialProgramModel


def _residualised(W, covariates):
    X = W - W.mean(axis=0)
    C = covariates - covariates.mean(axis=0)
    Q, _ = np.linalg.qr(C)
    return X - Q @ (Q.T @ X)


def _line_samples(rng, n_samples, g=9):
    Ws, coords, covs = [], [], []
    for i in range(n_samples):
        n = 60 + 7 * i
        x = np.sort(rng.uniform(0, 10, n))
        Ws.append(rng.poisson(1.5, size=(n, g)).astype(float))
        coords.append(np.c_[x, rng.uniform(0, 1, n)])
        covs.append(rng.normal(size=(n, 2)))
    return Ws, coords, covs


def test_square_cache_matches_dense_per_sample_operator():
    rng = np.random.default_rng(1)
    Ws, coords, covs = _line_samples(rng, 3)
    samples = prepare_samples(Ws, coords, 1.5, covariates=covs)
    cache = OperatorCache.build_square(samples, "sample")
    weights = rng.uniform(0.5, 2, size=3)
    for i, sample in enumerate(samples):
        X = _residualised(sample.W.toarray(), sample.covariates)
        np.testing.assert_allclose(cache.operators[i], X.T @ (sample.K @ X), atol=1e-10)
        np.testing.assert_allclose(cache.left_variance[i], np.sum(X * X, axis=0), atol=1e-10)
    np.testing.assert_allclose(cache.diagonal(weights), np.diagonal(cache.combine(weights)), atol=1e-12)
    np.testing.assert_allclose(cache.variances(weights)[0], weights @ cache.left_variance)


def test_cross_cache_matches_dense_per_sample_operator():
    rng = np.random.default_rng(2)
    Ws, coords, covs = _line_samples(rng, 2)
    targets = [np.arange(len(w)) % 2 == 0 for w in Ws]
    neighbours = [~t for t in targets]
    samples = prepare_cross_samples(Ws, coords, 1.5, targets, neighbours, covariates=covs)
    cache = OperatorCache.build_cross(samples)
    for i, sample in enumerate(samples):
        Xt = _residualised(sample.W_target.toarray(), sample.covariates_target)
        Xu = _residualised(sample.W_neighbour.toarray(), sample.covariates_neighbour)
        np.testing.assert_allclose(cache.operators[i], Xt.T @ (sample.K @ Xu), atol=1e-10)


def test_block_labellings_never_split_blocks_and_respect_strata():
    blocks = ["p1", "p1", "p2", "p3", "p4", "p4", "p5", "p6"]
    strata = ["r1", "r1", "r1", "r1", "r2", "r2", "r2", "r2"]
    design = ContrastDesign(8, [0, 1, 2, 4, 5], [3, 6, 7], blocks=blocks, strata=strata)
    assert design.n_units == 6
    rng = np.random.default_rng(0)
    for n in (1000, 2):  # exact enumeration, then random draws
        masks, exact, total = design.labellings(n, rng)
        assert exact == (n >= total)
        assert total == 9  # C(3, 2) unit labellings in r1 times C(3, 1) in r2
        for mask in masks:
            sample_labels = mask[design.unit_of]
            for b in set(blocks):
                idx = [i for i, x in enumerate(blocks) if x == b]
                assert len(set(sample_labels[idx])) == 1
            for h in (0, 1):
                assert mask[design.unit_strata == h].sum() == design.observed[design.unit_strata == h].sum()
    # Each block counts once: the two sections of p1 share p1's 1/n_A weight.
    c = design.coefficients(design.observed)
    np.testing.assert_allclose(c[[0, 1]], 1.0 / 3.0 / 2.0)
    np.testing.assert_allclose(c[2], 1.0 / 3.0)
    np.testing.assert_allclose(c[c > 0].sum(), 1.0)
    np.testing.assert_allclose(c[c < 0].sum(), -1.0)
    with pytest.raises(ValueError, match="both groups"):
        ContrastDesign(3, [0, 1], [2], blocks=["a", "b", "b"])


def _synthetic_inference(rng, n_a, n_b, g=8, strong=0.0, weak=0.0):
    Q, _ = np.linalg.qr(rng.normal(size=(g, g)))
    ops = []
    for s in range(n_a + n_b):
        A = rng.normal(size=(g, 2 * g)) / np.sqrt(2 * g)
        M = A @ A.T
        if s < n_a:
            M += strong * np.outer(Q[:, 0], Q[:, 0]) + weak * np.outer(Q[:, 1], Q[:, 1])
        ops.append(M)
    cache = OperatorCache("square", np.stack(ops), np.ones((n_a + n_b, g)))
    design = ContrastDesign(n_a + n_b, range(n_a), range(n_a, n_a + n_b))
    return ContrastInference(cache, design, np.ones(n_a + n_b))


def test_null_pvalues_are_uniform_for_max_statistic_and_sequential_steps():
    rng = np.random.default_rng(10)
    p_max, p_seq = [], []
    for _ in range(150):
        null_only = _synthetic_inference(rng, 5, 5)
        values, _, _ = null_only.solve(1)
        null, exact, _ = null_only.permutation_test(1000)
        assert exact
        p_max.append(max_statistic_pvalues(np.abs(values), null, exact)[0])
        # Mode 0 is real; mode 1 is null and must stay calibrated after deflation.
        inference = _synthetic_inference(rng, 5, 5, strong=10.0)
        values, left, right = inference.solve(2)
        p_seq.append(inference.sequential_test(values, left, right, 1000)[0][1])
    for p in (np.asarray(p_max), np.asarray(p_seq)):
        assert kstest(p, "uniform").pvalue > 0.01
        assert np.mean(p <= 0.05) <= 0.1


def test_sequential_test_detects_mode_masked_by_dominant_mode():
    rng = np.random.default_rng(3)
    inference = _synthetic_inference(rng, 5, 5, g=12, strong=10.0, weak=1.5)
    values, left, right = inference.solve(3)
    null, exact, _ = inference.permutation_test(1000)
    p_max = max_statistic_pvalues(np.abs(values), null, exact)
    p_seq, _, _ = inference.sequential_test(values, left, right, 1000, alpha=0.05)
    assert p_max[0] <= 0.05 and p_seq[0] <= 0.05
    assert p_max[1] > 0.5 and p_seq[1] <= 0.05
    assert np.all(np.diff(p_seq[np.isfinite(p_seq)]) >= 0)


def test_heldout_test_is_calibrated_and_detects_reproducible_mode():
    rng = np.random.default_rng(4)
    pvalues = [_synthetic_inference(rng, 4, 4).heldout_test(1, 1000)["pvalues"][0] for _ in range(60)]
    assert kstest(pvalues, "uniform").pvalue > 0.01
    inference = _synthetic_inference(rng, 4, 4, strong=3.0)
    values, left, _ = inference.solve(1)
    result = inference.heldout_test(1, 1000, observed_left=left)
    assert result["exact"] and result["n_labellings"] == 70
    assert result["pvalues"][0] <= result["minimum_attainable_pvalue"] + 1e-12
    assert result["coverage"][0] > 0.999
    # The reproducible mode is found again whichever unit is left out; nulls are kept.
    assert result["fold_cos"].shape == (8, 1)
    assert 0.9 < result["fold_cos"].min() <= 1 + 1e-9
    assert result["null_statistic"].shape == (70, 1)
    observed = result["statistic"][0]
    assert result["pvalues"][0] == pytest.approx(np.mean(result["null_statistic"][:, 0] >= observed - 1e-7 * abs(observed)))


def test_heldout_outputs_follow_the_observed_program_order():
    rng = np.random.default_rng(14)
    inference = _synthetic_inference(rng, 4, 4, g=8, strong=6.0, weak=3.0)
    _, left, _ = inference.solve(4)
    base = inference.heldout_test(3, 100, observed_left=left[:, :3])
    flipped = inference.heldout_test(3, 100, observed_left=left[:, [2, 1, 0]])
    np.testing.assert_array_equal(base["program_mode"], [0, 1, 2])
    np.testing.assert_array_equal(flipped["program_mode"], [2, 1, 0])
    assert np.all(flipped["program_cos"] > 0.999)
    for key, axis in (("statistic", 0), ("pvalues", 0), ("coverage", 0), ("unit_scores", 1),
                      ("fold_cos", 1), ("null_statistic", 1)):
        np.testing.assert_allclose(flipped[key], np.flip(base[key], axis=axis))
    np.testing.assert_allclose(flipped["adjusted_pvalues"], base["adjusted_pvalues"][::-1])
    # A program none of the re-solved modes tested gets no result rather than a neighbour's.
    lonely = inference.heldout_test(3, 100, observed_left=left[:, [0, 1, 3]])
    assert lonely["program_mode"][2] == -1 and lonely["program_cos"][2] < 0.8
    assert np.isnan(lonely["pvalues"][2]) and np.isnan(lonely["unit_scores"][:, 2]).all()
    np.testing.assert_allclose(lonely["pvalues"][:2], base["pvalues"][:2])


def test_cross_programs_match_on_both_sides_with_agreeing_signs():
    rng = np.random.default_rng(15)
    U, _ = np.linalg.qr(rng.normal(size=(10, 3)))
    V, _ = np.linalg.qr(rng.normal(size=(9, 3)))
    order, signs = [1, 2, 0], np.array([-1.0, 1.0, -1.0])
    mode, cos = _match_programs(U, V, U[:, order] * signs, V[:, order] * signs, 0.8)
    np.testing.assert_array_equal(mode, [2, 0, 1])
    np.testing.assert_allclose(cos, 1.0)
    # Opposite signs on the two sides are not the same pairing.
    mode, _ = _match_programs(U, V, U[:, order], -V[:, order], 0.8)
    np.testing.assert_array_equal(mode, [-1, -1, -1])


def test_exact_pvalues_count_the_observed_labelling():
    # Round-off can move the recomputed observed statistic below the tie tolerance.
    null = np.array([[1.0], [2.0], [4.999]])
    assert _permutation_pvalues(np.array([5.0]), null, exact=True)[0] == pytest.approx(1 / 3)
    assert max_statistic_pvalues([5.0], null[:, 0], exact=True)[0] == pytest.approx(1 / 3)
    assert max_statistic_pvalues([5.0], null[:, 0], exact=False)[0] == pytest.approx(1 / 4)


def test_differential_blocks_weight_patients_once_and_match_cache_operator():
    rng = np.random.default_rng(5)
    Ws, coords, _ = _line_samples(rng, 5)
    model = DifferentialSpatialProgramModel(
        1.5, positive_samples=[0, 1, 2], negative_samples=[3, 4], blocks=["a", "a", "b", "c", "d"]
    ).fit(Ws, coords, 3)
    np.testing.assert_allclose(model.contrast_coefficients_, [0.25, 0.25, 0.5, -0.5, -0.5])
    explicit = np.zeros((9, 9))
    for c, sample in zip(model.sample_coefficients_, model.samples):
        X = sample.W.toarray() - sample.W.toarray().mean(axis=0)
        explicit += c * X.T @ (sample.K @ X)
    values = np.linalg.eigvalsh(explicit)
    np.testing.assert_allclose(
        model.eigenvalues, values[np.argsort(np.abs(values))[::-1][:3]], rtol=1e-8, atol=1e-10
    )
    assert model.permutation_test(100)[0] >= model.minimum_attainable_pvalue_
    assert model.permutation_labellings_ == 6  # C(4, 2) labellings of the four blocks


def test_cache_stores_only_active_genes_without_changing_the_fit():
    rng = np.random.default_rng(6)
    Ws, coords, _ = _line_samples(rng, 4)
    for W in Ws:
        W[:, [0, 5]] = 0.0  # e.g. genes excluded as foreign
    model = DifferentialSpatialProgramModel(
        1.5, positive_samples=[0, 1], negative_samples=[2, 3], scale_exponent=0.5
    ).fit(Ws, coords, 3)
    cache = model.operator_cache()
    assert cache.operators.shape == (4, 7, 7)
    np.testing.assert_array_equal(model.gene_loadings[[0, 5]], 0.0)
    explicit = np.zeros((9, 9))
    for c, sample in zip(model.sample_coefficients_, model.samples):
        X = sample.W.toarray() - sample.W.toarray().mean(axis=0)
        explicit += c * X.T @ (sample.K @ X)
    scale = model.gene_scale_
    values = np.linalg.eigvalsh(scale[:, None] * explicit * scale[None, :])
    np.testing.assert_allclose(
        model.eigenvalues, values[np.argsort(np.abs(values))[::-1][:3]], rtol=1e-8, atol=1e-10
    )
    assert np.isfinite(model.sequential_test(6, alpha=None)).all()


def test_sequential_stop_matches_full_test_until_first_failure():
    rng = np.random.default_rng(7)
    inference = _synthetic_inference(rng, 5, 5, g=12, strong=10.0, weak=1.5)
    values, left, right = inference.solve(5)
    full, _, _ = inference.sequential_test(values, left, right, 1000)
    stopped, _, _ = inference.sequential_test(values, left, right, 1000, alpha=0.05)
    first_fail = int(np.argmax(full > 0.05))
    assert full[first_fail] > 0.05 and np.isfinite(full).all()
    np.testing.assert_allclose(stopped[: first_fail + 1], full[: first_fail + 1])
    assert np.isnan(stopped[first_fail + 1 :]).all()


def test_top_modes_fall_back_to_dense_when_arpack_fails(monkeypatch):
    from scipy.sparse.linalg import ArpackNoConvergence

    import tanpopo.contrast as contrast

    def fail(*args, **kwargs):
        raise ArpackNoConvergence("no convergence", np.zeros(0), np.zeros((0, 0)))

    monkeypatch.setattr(contrast, "eigsh", fail)
    monkeypatch.setattr(contrast, "svds", fail)
    rng = np.random.default_rng(8)
    A = rng.normal(size=(300, 300))
    G = A + A.T
    vals, _ = contrast.top_square_modes(G, 3, signed=False)
    np.testing.assert_allclose(vals, np.sort(np.linalg.eigvalsh(G))[::-1][:3])
    _, s, _ = contrast.top_cross_modes(A, 3)
    np.testing.assert_allclose(s, np.linalg.svd(A, compute_uv=False)[:3])


def test_dense_solves_never_call_arpack(monkeypatch):
    import tanpopo.contrast as contrast

    def called(*args, **kwargs):
        raise AssertionError("ARPACK called with dense=True")

    monkeypatch.setattr(contrast, "eigsh", called)
    monkeypatch.setattr(contrast, "svds", called)
    rng = np.random.default_rng(9)
    A = rng.normal(size=(300, 300))
    vals, _ = contrast.top_square_modes(A + A.T, 3, dense=True)
    np.testing.assert_allclose(np.abs(vals), np.sort(np.abs(np.linalg.eigvalsh(A + A.T)))[::-1][:3])
    contrast.top_cross_modes(A, 3, dense=True)
    inference = _synthetic_inference(rng, 3, 3, g=80, strong=2.0)  # g > 64: ARPACK by default
    dense = ContrastInference.from_record(inference.to_record(), dense=True)
    values, left, right = dense.solve(2)
    dense.permutation_test(4)
    dense.sequential_test(values, left, right, 4)


def test_subset_matches_a_contrast_built_on_the_kept_samples():
    rng = np.random.default_rng(10)
    inference = _synthetic_inference(rng, 4, 4, strong=1.0)
    keep, in_a = [0, 1, 2, 5, 6, 7], [True, True, True, False, False, False]
    sub = inference.subset(keep, in_a)
    cache = inference.cache
    reference = ContrastInference(OperatorCache("square", cache.operators[keep], cache.left_variance[keep]),
                                  ContrastDesign(6, range(3), range(3, 6)), inference.weights[keep])
    np.testing.assert_allclose(sub.solve(3)[0], reference.solve(3)[0])
    np.testing.assert_allclose(sub.permutation_test(20)[0], reference.permutation_test(20)[0])
    everything = inference.subset(range(8), inference.design.observed[inference.design.unit_of])
    np.testing.assert_allclose(everything.solve(3)[0], inference.solve(3)[0])
