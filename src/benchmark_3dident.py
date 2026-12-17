"""Second continuous benchmark (Step 3): 3DIdent (Zimmermann et al. 2021; Zenodo 4502485), rendered 3D scenes with 10 CONTINUOUS ground-truth latents (raw_latents.npy, one row per image).
Factors (blocks), angles entered as (cos, sin): position (x, y, z: 3 coords), rotation (3 angles: 6), spotlight position (angle: 2), spotlight hue (2), object hue (2), background hue (2).
What can and cannot be run on a FIXED image set (no renderer): regression baseline (regression on the recorded factor values) and approximate matched-pair matched pairs (nearest neighbours in z_k, the rest free) can; perturbation baseline, the total-effect operator
T_k and the Loewner chain need to move one factor with the others held fixed, which needs the Blender renderer, so they are NOT run here.
Pre-registered hyperparameters of regression baseline are reused unchanged (degree 6, lam 1e-3, two-fold cross-fit).
python methods/benchmark_3dident.py --root /workspace/3dident/test --encoder dino_s|resnet18 [--n 20000] [--seeds 0 1 2]"""
import argparse, json
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402,F401
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from PIL import Image
import matched_pairs_core as core
import regression_baseline as DC
from eval_utils import loewner

GROUPS = dict(position=[0, 1, 2], rotation=[3, 4, 5], spot_position=[6], spot_hue=[7], object_hue=[8], background_hue=[9])
PERIODIC = {3, 4, 5, 6, 7, 8, 9}                      # angle columns; position (0-2) is a plain coordinate; verified against the printed ranges at run time


def coords(raw, cols):
    """(n, d) coordinates of a factor: plain columns as they are, angle columns as (cos, sin).  raw_latents.npy is scaled to [-1, 1]; angles are raw * pi (the column order position, rotation, spotlight position, spotlight hue, object hue, background hue is the one documented for 3DIdent and is not re-verified here)."""
    return np.concatenate([np.stack([np.cos(np.pi * raw[:, c]), np.sin(np.pi * raw[:, c])], 1) if c in PERIODIC else raw[:, [c]] for c in cols], 1)


def load_images(root, ids, size=224):
    digits = int(np.ceil(np.log10(len(np.load(f"{root}/raw_latents.npy", mmap_mode="r")))))
    return torch.stack([torch.from_numpy(np.asarray(Image.open(f"{root}/images/{str(i).zfill(digits)}.png").convert("RGB").resize((size, size)))).permute(2, 0, 1) for i in ids])


@torch.no_grad()
def embed(name, imgs, device, bs=256):
    if name == "dino_s":
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
        f = lambda x: m(x)
    elif name == "resnet18":
        import torchvision
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(device).eval()
        m.fc = torch.nn.Identity()
        f = lambda x: m(x)
    else:
        raise ValueError(name)
    mean, std = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return torch.cat([f(((imgs[i:i + bs].to(device).float() / 255) - mean) / std).cpu() for i in range(0, len(imgs), bs)]).double().numpy()


def whiten(E, r=64):
    E = E - E.mean(0)
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    return (E @ Vt[:r].T) / (S[:r] / np.sqrt(len(E)))


def r2(X, Y, tr, te):
    """Held-out R2 per column of Y from a linear ridge (alpha 1) on X."""
    P = Ridge(alpha=1.0).fit(X[tr], Y[tr]).predict(X[te])
    return 1 - ((Y[te] - P) ** 2).sum(0) / ((Y[te] - Y[te].mean(0)) ** 2).sum(0)


def overlap(Q1, Q2):
    return float(np.linalg.norm(Q1.T @ Q2) ** 2 / min(Q1.shape[1], Q2.shape[1]))


def run(H, raw, seed):
    n = len(H)
    perm = np.random.default_rng(seed).permutation(n)
    tr, te = perm[: n // 2], perm[n // 2:]
    Z = {f: coords(raw, c) for f, c in GROUPS.items()}
    ceil = {f: float(r2(H, Z[f], tr, te).mean()) for f in GROUPS}
    ok = [f for f in GROUPS if ceil[f] >= 0.10]
    rng = np.random.default_rng(seed + 1)
    Hc = H - H.mean(0)
    Mfull = 2 * (Hc.T @ Hc) / n                                    # 2 Cov(h) = E[(h(a) - h(b))(.)^T] for independent draws
    out = dict(ceiling=ceil, factors={})
    for f in GROUPS:
        m, phi = Z[f].shape[1], DC.poly_basis(Z[f])
        S = DC.cross_fit_operator(phi, H, seed=seed)
        w, V = core.eig_desc(S)
        assert np.isfinite(w).all() and np.allclose(S, S.T), "operator must be finite and symmetric"
        lw = loewner(S, Mfull)                                     # S_k = 2 Cov(E[h | z_k]) <= 2 Cov(h): the only link of the chain that a fixed image set can test
        Sp = DC.permuted_operator(phi, H, seed=seed)
        Vp = core.eig_desc(Sp)[1]
        d, j = NearestNeighbors(n_neighbors=2).fit(Z[f]).kneighbors(Z[f])
        keep = np.flatnonzero(d[:, 1] <= np.quantile(d[:, 1], 0.2))
        Vb = core.eig_desc(core.isolate(Mfull, (lambda D: D.T @ D / len(D))(H[keep] - H[j[keep, 1]])))[1]    # approximate matched pairs: nearest neighbour in z_k, the rest free
        Q = np.linalg.qr(rng.standard_normal((H.shape[1], m)))[0]
        blocks = dict(regression_baseline=V[:, :m], null_permuted=Vp[:, :m], approx_matched_pairs=Vb[:, :m], random=Q)
        res = {}
        for a, B in blocks.items():
            g = {h: float(r2(H @ B, Z[h], tr, te).mean()) for h in GROUPS}
            res[a] = dict(own=g[f], frac=g[f] / ceil[f] if ceil[f] >= 0.10 else None, leak=max(v for h, v in g.items() if h != f))
        out["factors"][f] = dict(width=m, eig_top=[float(x) for x in w[:m + 2]], loewner_S_le_Mfull=lw, overlap_c_vs_approx_b=overlap(V[:, :m], Vb[:, :m]), arms=res)
    out["ok"] = ok
    return out


if __name__ == "__main__":
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    raw = np.load(f"{a.root}/raw_latents.npy")[: a.n].astype(np.float64)
    print("latent ranges (min, max) per column:", [(round(float(c.min()), 2), round(float(c.max()), 2)) for c in raw.T], flush=True)
    H = whiten(embed(a.encoder, load_images(a.root, range(a.n)), a.device))
    res = []
    for s in a.seeds:
        r = run(H, raw, s)
        res.append(r)
        print(a.encoder, "seed", s, "ceilings", {f: round(v, 2) for f, v in r["ceiling"].items()}, flush=True)
        for f, x in r["factors"].items():
            print(f"  {f:<14} C {x['arms']['regression_baseline']['frac']} approxB {x['arms']['approx_matched_pairs']['frac']} null {x['arms']['null_permuted']['frac']} random {x['arms']['random']['frac']} overlap(C,B~) {x['overlap_c_vs_approx_b']:.2f}", flush=True)
    out = _P(paths.RESULTS) / "benchmark_3dident"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"3dident_{a.encoder}.json").write_text(json.dumps(res))
