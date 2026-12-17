"""Approximate matched pairs from pixel-only factor estimates (soft labels).
Estimates z_hat = to_latent(features(x)) come from hard-coded motion/appearance priors on the pixels (Lucas-Kanade velocity, disc mask, border median), never from the encoder or the latents.
Pair rule for factor k: each clip is matched to its nearest neighbour in z_hat[:, C_k]; the fraction q of closest pairs is kept; every other factor is free (iid pool).
matched pairs then reads  S_k = M_full - V_frozen[k]  (V_frozen from the matched pairs, M_full from random pairs); block_k = top-m_k eigenvectors; score = linear probe, fraction of ceiling.
Arms: oracle (match on the TRUE z_k), estimated (match on z_hat_k), shuffled (z_hat_k given to random clips: no information), exact matched pairs (shared z_k), perturbation baseline (delta = 0.05, 0.5, 2), Haar null.
python src/pixel_estimated_pairs.py [--encoders hand_a0 hand_a2 hand_a4 lejepa_seed0_steps20000] [--sigmas 0 0.02]"""
import argparse, json
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402,F401
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
import clips_continuous as C
import compare_dsreg_clips as K
import perturbation_baseline as DJ
import matched_pairs_core as core
import hand_encoder as H
import lagband as L
import panel as PN
import sieve_core as sc
from compare_dsreg_pickcube import haar

N, NAMES, QS = C.N_LATENT, K.NAMES, (0.05, 0.2, 1.0)


# ---------- pure functions ----------
def pool(h, n, sigma, seed, bs=1000):
    """iid latents z (n, 7) as float64, whitened embeddings h(x) and pixel-only estimates z_hat for the same (noisy) clips."""
    z = torch.randn(n, N, generator=torch.Generator().manual_seed(seed))
    g = torch.Generator().manual_seed(seed + 1)
    def one(zc):
        x = C.observe(zc)
        x = x + sigma * torch.randn(x.shape, generator=g)
        return h(x), H.to_latent(H.features(x))
    with torch.no_grad():
        parts = [one(z[i:i + bs]) for i in range(0, n, bs)]
    cat = lambda j: torch.cat([p[j] for p in parts]).double().numpy()
    return z.double().numpy(), cat(0), cat(1)


def nn_pairs(c, q):
    """(i, j): each row i matched to its nearest neighbour j in coordinates c; only the fraction q of closest pairs is kept."""
    d, j = NearestNeighbors(n_neighbors=2).fit(c).kneighbors(c)
    i = np.flatnonzero(d[:, 1] <= np.quantile(d[:, 1], q))
    return i, j[i, 1]


def matched_pairs_block(Hh, M_full, i, j, m):
    """Top-m eigenvectors of S = M_full - V_frozen, V_frozen the pair-difference moment of the matched pairs (i, j)."""
    return L.top(core.isolate(M_full, L.moment(Hh[i] - Hh[j])), m)[1]


def mean_frac(res, ok):
    return float(np.mean([res[f]["frac"] for f in ok]))


def estimator_r2(z, zh):
    """Squared correlation of each estimated coordinate with its true latent."""
    return [float(np.corrcoef(z[:, i], zh[:, i])[0, 1] ** 2) for i in range(N)]


# ---------- run ----------
def run_encoder(name, sigma, n_pool, n_probe, seeds, deltas):
    h = PN.build(name)
    z, Hh, Zh = pool(h, n_pool, sigma, 1 + 10 * seeds)      # seeds = evaluation seed (0 reproduces the baseline)
    zp, Hp, _ = pool(h, n_probe, sigma, 2 + 10 * seeds)
    half = n_probe // 2
    sp, gc = dict(train=np.arange(half), test=np.arange(half, n_probe)), [C.FACTORS[f] for f in NAMES]
    ceil = sc._r2(Hp, zp, gc, sp["train"], sp["test"], [N])[0]
    ok = [f for f, c in zip(NAMES, ceil) if c >= 0.10]
    rng = np.random.default_rng(seeds)
    perm = lambda: rng.permutation(n_pool)
    M_full = L.moment(Hh[perm()] - Hh[perm()])
    score = lambda V, k: L.lin_scores(Hp @ V, zp, gc, sp, k, ceil)
    out = dict(encoder=name, sigma=sigma, ceiling=[float(c) for c in ceil], estimator_r2={f: float(np.mean(np.array(estimator_r2(z, Zh))[C.FACTORS[f]])) for f in NAMES}, arms={})
    arms = out["arms"]
    for q in QS:
        for arm, coords in (("oracle", z), ("estimated", Zh), ("shuffled", Zh[rng.permutation(n_pool)])):
            arms.setdefault(str(q), {})[arm] = {}
            for k, f in enumerate(NAMES):
                idx = C.FACTORS[f]
                i, j = nn_pairs(coords[:, idx], q)
                arms[str(q)][arm][f] = score(matched_pairs_block(Hh, M_full, i, j, len(idx)), k) | dict(max_gap=float(np.abs(z[i][:, idx] - z[j][:, idx]).max()),
                                                                                                   true_gap=float(np.sqrt(((z[i][:, idx] - z[j][:, idx]) ** 2).sum(1)).mean()))
    za, zb = torch.randn(n_pool // 2, N), torch.randn(n_pool // 2, N)
    hz = lambda zz: PN.embed_z(h, zz, sigma, 3 + 10 * seeds)
    Ha, Mf = hz(za), K.moment(hz(za), hz(zb))
    out["exact_matched_pairs"], out["perturbation_baseline"], out["haar"] = {}, {str(d): {} for d in deltas}, {}
    for k, f in enumerate(NAMES):
        idx = C.FACTORS[f]
        VB = L.top(core.isolate(Mf, K.moment(Ha, hz(K.share_pairs(za, zb, idx)))), len(idx))[1]
        out["exact_matched_pairs"][f] = score(VB, k)
        out["haar"][f] = score(haar(N, np.random.default_rng(k))[:, :len(idx)], k)
        for d in deltas:
            _, V, _ = DJ.perturbation_baseline_block(hz, torch.randn(1500, N, generator=torch.Generator().manual_seed(7 + seeds)), torch.eye(N)[:, idx], d)
            out["perturbation_baseline"][str(d)][f] = score(V[:, :len(idx)], k)
    return out, ok


def summary(out, ok):
    m = lambda r: np.mean([r[f]["frac"] for f in ok])
    l = lambda r: np.mean([r[f]["leak"] for f in ok])
    lines = [f"{out['encoder']} sigma {out['sigma']}: ceilings {np.round(out['ceiling'], 2)} | estimator R2 " + " ".join(f"{f[:3]} {v:.2f}" for f, v in out["estimator_r2"].items())]
    for q, a in out["arms"].items():
        lines.append(f"   q={q}: " + "  ".join(f"{k} {m(v):.2f}/{l(v):.2f}" for k, v in a.items()))
    lines.append("   exact matched pairs %.2f/%.2f | haar %.2f | perturbation baseline " % (m(out["exact_matched_pairs"]), l(out["exact_matched_pairs"]), m(out["haar"])) + " ".join(f"d{d} {m(v):.2f}" for d, v in out["perturbation_baseline"].items()))
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["hand_a0", "hand_a2", "hand_a4", "lejepa_seed0_steps20000"])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.02])
    ap.add_argument("--n-pool", type=int, default=12000)
    ap.add_argument("--n-probe", type=int, default=6000)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.05, 0.5, 2.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="evaluation seeds; per-seed JSON goes to results/multiseed/, results/pixel_estimated_pairs.json is not touched")
    a = ap.parse_args()
    (paths.RESULTS / "multiseed").mkdir(parents=True, exist_ok=True)
    for sd in a.seeds:
        res = []
        for name in a.encoders:
            for s in a.sigmas:
                out, ok = run_encoder(name, s, a.n_pool, a.n_probe, sd, a.deltas)
                res.append(out | dict(eval_seed=sd))
                print(f"seed {sd} " + summary(out, ok) + "   (cells: mean frac of ceiling / mean leakage)", flush=True)
        (paths.RESULTS / "multiseed" / f"pixel_estimated_pairs_seed{sd}.json").write_text(json.dumps(res))
