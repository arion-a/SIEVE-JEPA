"""Tests for matched_pairs_core.py with known answers.  Run:  python test_matched_pairs_core.py
Every check compares against an independent computation (brute-force enumeration or a closed form)."""
import itertools
import numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
import matched_pairs_core as core


def grid_codes(dims):
    return np.stack(np.unravel_index(np.arange(int(np.prod(dims))), dims), axis=1)


def make_embedding(dims, D, seed, interaction):
    """Nonlinear embedding of a full grid with (optionally) an interaction between factors 0 and 1 whose conditional
    mean given either factor alone is zero, so every main effect is unchanged by it."""
    rng = np.random.default_rng(seed)
    codes = grid_codes(dims)
    feats = [rng.standard_normal((L, D)) for L in dims]
    Z = sum(feats[k][codes[:, k]] for k in range(len(dims)))
    if interaction:
        f0 = rng.standard_normal(dims[0]); f0 -= f0.mean()
        f1 = rng.standard_normal(dims[1]); f1 -= f1.mean()
        Z = Z + 3.0 * (f0[codes[:, 0]] * f1[codes[:, 1]])[:, None] * rng.standard_normal(D)[None, :]
    return Z, codes


def test_exact_matches_bruteforce():
    dims, D = (4, 3, 5), 6
    for interaction in (False, True):
        Z, codes = make_embedding(dims, D, seed=1, interaction=interaction)
        N = len(Z)
        diff = Z[:, None, :] - Z[None, :, :]                     # all ordered pairs (a, b), a = b included
        outer = np.einsum("abi,abj->abij", diff, diff)
        V_full = outer.mean(axis=(0, 1))
        for k in range(len(dims)):
            same = codes[:, None, k] == codes[None, :, k]
            V_frz = outer[same].mean(axis=0)
            S_brute = V_full - V_frz
            S_exact = core.exact_main_effect(Z, dims, k)
            assert np.allclose(S_brute, S_exact, atol=1e-10), (interaction, k, np.abs(S_brute - S_exact).max())
    print("ok  exact main effect == V_full - V_frozen by brute-force enumeration (with and without interactions)")


def test_interaction_does_not_change_main_effect():
    dims, D = (4, 3, 5), 6
    Za, _ = make_embedding(dims, D, 1, False)
    Zb, _ = make_embedding(dims, D, 1, True)
    # factors 2 has no part in the interaction: its main effect must be identical
    assert np.allclose(core.exact_main_effect(Za, dims, 2), core.exact_main_effect(Zb, dims, 2), atol=1e-10)
    # factors 0 and 1: interaction has zero conditional mean given each factor alone -> also identical
    for k in (0, 1):
        assert np.allclose(core.exact_main_effect(Za, dims, k), core.exact_main_effect(Zb, dims, k), atol=1e-10)
    print("ok  zero-conditional-mean interaction leaves every main effect unchanged")


def test_samplers_invariants():
    dims = (5, 4, 3, 6)
    rng = np.random.default_rng(0)
    mask = rng.random(int(np.prod(dims))) < 0.8
    n = 200_000
    for axis in range(len(dims)):
        p = core.frozen_pairs(dims, axis, mask, n, rng)
        ca, cb = (np.stack(np.unravel_index(p[:, i], dims), axis=1) for i in (0, 1))
        assert p.shape == (n, 2)
        assert np.all(ca[:, axis] == cb[:, axis]), "frozen axis must agree"
        assert mask[p[:, 0]].all() and mask[p[:, 1]].all(), "both rows must be allowed"
        # law check: given a's level on `axis`, b is uniform over the ALLOWED rows of that slice
        slice_rows = np.flatnonzero(mask & (np.stack(np.unravel_index(np.arange(len(mask)), dims), axis=1)[:, axis] == 0))
        sel = ca[:, axis] == 0
        freq = np.bincount(p[sel, 1], minlength=len(mask))[slice_rows] / sel.sum()
        assert np.abs(freq * len(slice_rows) - 1).max() < 0.15, ("b not uniform over allowed slice rows", axis)
        assert np.bincount(p[sel, 1], minlength=len(mask)).sum() == np.bincount(p[sel, 1], minlength=len(mask))[slice_rows].sum()
    # with nothing masked, every other axis is exactly uniform in expectation
    full_mask = np.ones(len(mask), bool)
    for axis in range(len(dims)):
        p = core.frozen_pairs(dims, axis, full_mask, n, rng)
        cb = np.stack(np.unravel_index(p[:, 1], dims), axis=1)
        for j in range(len(dims)):
            freq = np.bincount(cb[:, j], minlength=dims[j]) / n
            assert np.abs(freq - 1 / dims[j]).max() < 0.012, ("other axis not ~uniform", axis, j, freq)
    q = core.full_pairs(np.flatnonzero(mask), n, rng)
    assert mask[q].all()
    print("ok  frozen/full pair samplers: shared axis agrees, rows allowed, other axes uniform when nothing is masked")


def test_sampled_estimator_converges_to_exact():
    dims, D = (4, 3, 5), 6
    Z, _ = make_embedding(dims, D, seed=2, interaction=True)
    allowed = np.ones(len(Z), bool)
    rng = np.random.default_rng(3)
    n = 400_000
    M_full = core.second_moment(Z, core.full_pairs(np.flatnonzero(allowed), n, rng))
    for k in range(len(dims)):
        M_frz = core.second_moment(Z, core.frozen_pairs(dims, k, allowed, n, rng))
        S_hat = core.isolate(M_full, M_frz)
        S = core.exact_main_effect(Z, dims, k)
        rel = np.linalg.norm(S_hat - S) / np.linalg.norm(S)
        assert rel < 0.05, (k, rel)
    print("ok  sampled S_hat (400k pairs) within 5% (Frobenius) of the exact main effect")


def test_rank_rules_known_answers():
    w = np.array([5, 3, 1, 0.5, 0.01, -0.2, -0.3])
    assert core.mirror_rank(w) == 4
    assert core.floor_rank(w, 0.5) == 3          # strictly greater than eps
    assert core.floor_rank(w, 0.0) == 5
    assert core.theta_profile(np.array([1.0, 0.5, 0.1, 0.01]), [0.5, 0.25, 0.1, 0.05, 0.01]) == [1, 2, 2, 3, 3]
    assert core.nonzero_rank(np.array([2.0, 1.0, 1e-12, 0.0])) == 2
    w2, v2 = core.eig_desc(np.diag([1.0, 3.0, 2.0]))
    assert list(w2) == [3.0, 2.0, 1.0] and abs(v2[1, 0]) == 1.0
    print("ok  mirror / floor / theta-profile / nonzero rank rules on known spectra")


def test_planted_ranks_exact_and_with_interaction():
    dims, D, ranks = (6, 5, 4), 20, (2, 3, 1)
    rng = np.random.default_rng(5)
    codes = grid_codes(dims)
    Z = np.zeros((len(codes), D))
    for k, r in enumerate(ranks):
        A = rng.standard_normal((D, r))
        feat = rng.standard_normal((dims[k], r))                  # level -> r-dim latent (generic)
        Z += feat[codes[:, k]] @ A.T
    f0 = rng.standard_normal(dims[0]); f0 -= f0.mean()
    f1 = rng.standard_normal(dims[1]); f1 -= f1.mean()
    Z += 2.0 * (f0[codes[:, 0]] * f1[codes[:, 1]])[:, None] * rng.standard_normal(D)[None, :]
    got = tuple(core.nonzero_rank(core.eig_desc(core.exact_main_effect(Z, dims, k))[0], 1e-9) for k in range(3))
    assert got == ranks, (got, ranks)
    print("ok  exact matched pairs recovers planted ranks", got, "despite the factor0 x factor1 interaction")


def test_bernstein_floor_covers():
    rng = np.random.default_rng(7)
    d, rows, n, trials, delta = 5, 3000, 2000, 400, 0.05
    Z = rng.uniform(-1, 1, (rows, d))
    V = 2.0 * np.cov(Z.T, bias=True)                             # exact E[DD^T] over independent uniform row pairs
    R2, ell = core.range_bound_sq(Z), float(np.log(2 * d / delta))
    covered = 0
    for _ in range(trials):
        M = core.second_moment(Z, core.full_pairs(np.arange(rows), n, rng))
        covered += np.linalg.norm(M - V, 2) <= core.bernstein_floor(M, n, R2, ell)
    assert covered / trials >= 0.97, covered / trials
    # the self-bounding norm bound must dominate the true norm
    assert core.moment_norm_upper_bound(np.linalg.norm(V, 2), n, R2, ell) >= np.linalg.norm(V, 2)
    print(f"ok  Bernstein floor covers ||M-V|| in {covered}/{trials} trials (nominal >= 95%)")


if __name__ == "__main__":
    for t in (test_exact_matches_bruteforce, test_interaction_does_not_change_main_effect, test_samplers_invariants,
              test_sampled_estimator_converges_to_exact, test_rank_rules_known_answers,
              test_planted_ranks_exact_and_with_interaction, test_bernstein_floor_covers):
        t()
    print("ALL TESTS PASSED")
