"""When does time-scale separation break?  K independent AR(1) factors with half-lives spaced geometrically over [HL_MIN, HL_MAX] frames, embedded by a known (partly nonlinear) map
and whitened to K dimensions.  Total frames are fixed, so a longer clip T means fewer sequences.  Label-free readouts from h alone:
  jd    : MCC after the rotation that jointly diagonalises the lag-difference matrices (needs no speeds)
  band  : 1-d block = top eigenvector of the octave band holding the factor's half-life (needs the speeds), scored by R2 of z_k on the block
  raw / random-rotation MCC are the controls.
python src/lagband_sweep.py --out results/lagband_sweep.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402
import bandloss_eval as BE
from metrics import latent_mcc

HL_MIN, HL_MAX, FRAMES = 2.0, 512.0, 2 ** 19


def ar1(hl, n, T, g):
    """(n, T, K) stationary AR(1) with the given half-lives (frames)."""
    rho = 0.5 ** (1 / hl)
    z = np.empty((n, T, len(hl)))
    z[:, 0] = g.normal(size=(n, len(hl)))
    for t in range(1, T):
        z[:, t] = rho * z[:, t - 1] + np.sqrt(1 - rho ** 2) * g.normal(size=(n, len(hl)))
    return z


def embed(K, alpha, seed):
    """z (..., K) -> whitened (..., K): linear mix blended with a tanh map (alpha = nonlinearity), PCA-whitened on iid latents."""
    g = np.random.default_rng(seed)
    A, B, W = g.normal(size=(K, 3 * K)), g.normal(size=(K, 3 * K)) / 2, g.normal(size=(3 * K, 3 * K)) / np.sqrt(3 * K)
    f = lambda z: (1 - alpha) * z @ A + alpha * np.tanh(z @ B) @ W
    E = f(np.random.default_rng(seed + 1).normal(size=(20000, K)))
    mu, (w, V) = E.mean(0), np.linalg.eigh(np.cov(E.T))
    P = V[:, ::-1][:, :K] / np.sqrt(w[::-1][:K])
    return lambda z: (f(z) - mu) @ P


def moment(d):
    d = d.reshape(-1, d.shape[-1])
    return d.T @ d / len(d)


def lag_moments(H, lags):
    return [moment(H[:, t:] - H[:, :H.shape[1] - t]) for t in lags]


def inf_moment(H, g, n_pairs=200000):
    n, T = H.shape[:2]
    i = g.integers(n, size=n_pairs)
    j = (i + 1 + g.integers(n - 1, size=n_pairs)) % n
    return moment(H[i, g.integers(T, size=n_pairs)] - H[j, g.integers(T, size=n_pairs)])


def band_r2(H, z, hl, lags, g):
    """Mean over factors of the R2 of z_k on the top eigenvector of its pre-registered octave band."""
    Ms = [np.zeros_like(moment(H[:, :1]))] + lag_moments(H, lags) + [inf_moment(H, g)]
    bands = [b - a for a, b in zip(Ms, Ms[1:])]
    out = []
    for k, h in enumerate(hl):
        i = next((i for i, l in enumerate(lags) if l > h), len(lags))
        v = np.linalg.eigh(bands[i])[1][:, -1]
        out.append(np.corrcoef(H.reshape(-1, H.shape[-1]) @ v, z[..., k].ravel())[0, 1] ** 2)
    return float(np.mean(out))


def run(K, T, alpha, seed):
    g, hl = np.random.default_rng(seed), np.geomspace(HL_MIN, HL_MAX, K)
    z = ar1(hl, max(FRAMES // T, 8), T, g)
    H = embed(K, alpha, 100 + seed)(z)
    lags = [t for t in 2 ** np.arange(0, 12) if t <= T // 2]
    zt, Ht = torch.tensor(z[:, ::4].reshape(-1, K)), torch.tensor(H[:, ::4].reshape(-1, K))
    Rjd = BE.joint_rotation([torch.tensor(M) for M in lag_moments(H, lags)], restarts=4, iters=400)
    Q, _ = np.linalg.qr(g.normal(size=(K, K)))
    return dict(K=K, T=T, alpha=alpha, seed=seed, raw=latent_mcc(zt, Ht), random=latent_mcc(zt, Ht @ torch.tensor(Q)), jd=latent_mcc(zt, Ht @ Rjd.T), band=band_r2(H, z, hl, lags, g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--T", type=int, nargs="+", default=[128, 512, 2048])
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.0, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default=str(paths.RESULTS / "lagband_sweep.json"))
    a = ap.parse_args()
    rows = []
    for al in a.alpha:
        for K in a.K:
            for T in a.T:
                r = [run(K, T, al, s) for s in a.seeds]
                rows += r
                print("alpha %.1f K %2d T %4d " % (al, K, T) + " ".join("%s %.2f" % (k, np.mean([x[k] for x in r])) for k in ("raw", "random", "jd", "band")), flush=True)
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
