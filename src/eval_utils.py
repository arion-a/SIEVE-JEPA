"""Shared evaluation for the comparison runs, so every method uses the same whitening (the encoder's own, from panel.build), the same held-out linear probe and the same ceiling rule.
Pure functions; a probe set is a dict (H, Z, sp, ceil, ok)."""
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402,F401
import numpy as np
import torch
import clips_continuous as C
import compare_dsreg_clips as K
import perturbation_baseline as DJ
import lagband as L
import panel as PN
import sieve_core as sc

N, NAMES = C.N_LATENT, K.NAMES
GC = [C.FACTORS[f] for f in NAMES]


def probe_set(h, n, seed):
    """n i.i.d. latents -> whitened embeddings; first half trains the probe, second half scores it; ceiling = linear probe on the full embedding; ok = factors with ceiling >= 0.10."""
    z = torch.randn(n, N, generator=torch.Generator().manual_seed(seed))
    H, Z = PN.embed_z(h, z).double().numpy(), z.double().numpy()
    sp = dict(train=np.arange(n // 2), test=np.arange(n // 2, n))
    ceil = sc._r2(H, Z, GC, sp["train"], sp["test"], [N])[0]
    return dict(H=H, Z=Z, sp=sp, ceil=ceil, ok=[f for f, c in zip(NAMES, ceil) if c >= 0.10])


def score(P, V, k):
    """own R2, fraction of ceiling (None below the 0.10 gate) and max leakage of the block V (D, m) for factor k."""
    return L.lin_scores(P["H"] @ V, P["Z"], GC, P["sp"], k, P["ceil"])


def mean_frac(P, res):
    return float(np.mean([res[f]["frac"] for f in P["ok"]]))


def perturbation_baseline_scores(h, P, delta, n_base, seed):
    """{factor: score} of the true-width perturbation baseline block (perturbation size delta in standard-normal units) from n_base i.i.d. base states."""
    z = torch.randn(n_base, N, generator=torch.Generator().manual_seed(seed))
    hz = lambda zz: PN.embed_z(h, zz)
    return {f: score(P, DJ.perturbation_baseline_block(hz, z, torch.eye(N)[:, C.FACTORS[f]], delta)[1][:, :len(C.FACTORS[f])], k) for k, f in enumerate(NAMES)}


def loewner(A, B, tol_rel=1e-6):
    """Check A <= B in the Loewner order for symmetric A, B: smallest eigenvalue of (B - A) against the explicit tolerance -tol_rel * lambda_max(B).  Returns the numbers that were compared, so they can be logged."""
    assert A.shape == B.shape and np.allclose(A, A.T) and np.allclose(B, B.T), "operators must be square and symmetric"
    w = np.linalg.eigvalsh((B - A + (B - A).T) / 2)
    tol = tol_rel * float(np.linalg.eigvalsh(B)[-1])
    assert np.isfinite(w).all(), "NaN eigenvalue in the Loewner check"
    return dict(min_eig=float(w[0]), tol=-tol, holds=bool(w[0] >= -tol))
