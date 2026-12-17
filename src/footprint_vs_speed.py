"""2x2: do DSReg (needs distinct footprints) and joint diagonalisation of lag matrices (needs distinct speeds) fail in different places?
Latents: K independent AR(1) factors.  Observation x = tanh(z Phi) in P pixels.
  footprint 'distinct': factor k acts only on its own block of P/K pixels  (sparse, non-overlapping Jacobian columns: DSReg's structural diversity holds)
  footprint 'same'    : every factor acts on every pixel with its own random pattern  (dense Jacobians: no sparsity to exploit)
  speeds 'distinct'   : half-lives geometric over [2, 256] frames;   'equal': all 16 frames  (no time-scale diversity)
Representation h = PCA-whitened x composed with a random rotation (an encoder's basis is arbitrary).  Score: latent MCC (one-to-one matching of |corr|), mean over seeds.
python src/footprint_vs_speed.py --out results/footprint_vs_speed.json"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402
import bandloss_eval as BE
import lagband_sweep as S
from dsreg import fit_dsreg, whiten
from metrics import latent_mcc

K, P = 8, 64


def world(footprint, speeds, seed, n=64, T=512):
    g = np.random.default_rng(seed)
    hl = np.geomspace(2, 256, K) if speeds == "distinct" else np.full(K, 16.0)
    z = S.ar1(hl, n, T, g)
    Phi = g.normal(size=(K, P)) * (0.8 / np.sqrt(K) if footprint == "same" else 0.8)
    if footprint == "distinct":
        Phi *= np.kron(np.eye(K), np.ones((1, P // K)))
    x = np.tanh(z @ Phi)
    w, V = np.linalg.eigh(np.cov(x.reshape(-1, P).T))
    pc = (x - x.reshape(-1, P).mean(0)) @ V[:, ::-1][:, :K] / np.sqrt(w[::-1][:K])
    Q, _ = np.linalg.qr(g.normal(size=(K, K)))
    return z, x, pc @ Q, g


def score(footprint, speeds, seed, steps, restarts, anchors):
    z, x, H, g = world(footprint, speeds, seed)
    lags = [t for t in 2 ** np.arange(0, 9) if t <= 256]
    flat = lambda a: torch.tensor(a[:, ::4].reshape(-1, a.shape[-1]))
    zt, Ht = flat(z), flat(H)
    idx = g.choice(len(Ht), anchors, replace=False)
    h_anc, _, W = whiten(Ht[idx].float())
    x_anc = flat(x)[idx].float()
    t0 = time.time()
    Rd, _ = fit_dsreg(h_anc, x_anc, k=32, ridge=1e-3, steps=steps, lr=1e-2, restarts=restarts)
    td = time.time() - t0
    Rj = BE.joint_rotation([torch.tensor(M) for M in S.lag_moments(H, lags)], restarts=4, iters=400)
    Hw = (Ht - Ht.mean(0)).float() @ W
    Q, _ = np.linalg.qr(g.normal(size=(K, K)))
    return dict(footprint=footprint, speeds=speeds, seed=seed, unrotated=latent_mcc(zt, Ht), random=latent_mcc(zt, Ht @ torch.tensor(Q)),
                dsreg=latent_mcc(zt, Hw.double() @ Rd.double().T), jd=latent_mcc(zt, Ht @ Rj.T), dsreg_seconds=td)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--restarts", type=int, default=12)
    ap.add_argument("--anchors", type=int, default=512)
    ap.add_argument("--out", default=str(paths.RESULTS / "footprint_vs_speed.json"))
    a = ap.parse_args()
    rows = []
    for fp in ("distinct", "same"):
        for sp in ("distinct", "equal"):
            r = [score(fp, sp, s, a.steps, a.restarts, a.anchors) for s in a.seeds]
            rows += r
            print("footprint %-8s speeds %-8s " % (fp, sp) + " ".join("%s %.2f+-%.2f" % (k, np.mean([x[k] for x in r]), np.std([x[k] for x in r])) for k in ("unrotated", "random", "dsreg", "jd")) +
                  " (dsreg %.0fs)" % np.mean([x["dsreg_seconds"] for x in r]), flush=True)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
