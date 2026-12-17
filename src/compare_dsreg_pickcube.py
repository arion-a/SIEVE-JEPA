"""Setting 2: DSReg added to the PickCube comparison. Same frozen whitened embeddings (controls/emb/pickcube_<enc>_seed<s>.npy), same probes.
Ground truth = the factors' real-valued coordinates (levels.json), reduced to their rank (13 scalar coordinates over the 9 factors).
Arms, each a set of coordinates read from the same whitened Z:
  unrotated : Z itself                          matched_pairs : per factor, top eigenvectors of S_k = M_full - M_frozen_k (matched pairs, true factor values)
  dsreg     : Z @ R^T, R = fit_dsreg(Z, pixels)  (label-free; paper's algorithm, REDUCED budget, see args)   random : Haar-random rotation of Z
Metrics: (1) latent MCC over all 13 true coordinates (unmatched = 0; matching done on TRAIN rows, score on TEST rows);
         (2) per factor, test R2 of the factor from its block (linear ridge and MLP probe), fraction of the full-embedding ceiling, and leakage.
         Block widths: matched_pairs_auto = counted mirror rank; matched_pairs_c / dsreg / unrotated / random = c_f (number of true coordinates of the factor).
python compare_dsreg_pickcube.py --cache <dir> --emb-dir ../controls/emb --enc random --seeds 0 1 2 --out results_pickcube"""
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
# data.py, sieve_core.py, whitening_copy.py, matched_pairs_core.py here are unmodified COPIES of the originals (originals are never imported or edited)
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402
from dsreg import fit_dsreg
import data as H_data
import sieve_core as sc
import matched_pairs_core as core
from whitening_copy import ZCAWhitening
from control_shuffle import mlp_r2          # my own earlier script (new file): the fixed MLP probe

ARMS = ("unrotated", "matched_pairs_auto", "matched_pairs_c", "dsreg", "random")


def true_coords(levels, lay, codes, rows):
    """Per factor (N, c_f): real-valued coordinates, centred, reduced to their rank (so collinear levels give one coordinate)."""
    out = []
    for f in lay.order:
        L = np.array(levels["levels"][f], float).reshape(len(levels["levels"][f]), -1)
        C = L[codes[:, lay.axes.index(f)]]
        C = C - C[rows].mean(0)
        _, s, vt = np.linalg.svd(C[rows], full_matrices=False)
        out.append(C @ vt[: int((s > 1e-6 * s[0]).sum())].T)
    return out


def abs_corr(T, H, rows):
    t, h = T[rows] - T[rows].mean(0), H[rows] - H[rows].mean(0)
    return np.abs(t.T @ h) / np.sqrt((t ** 2).sum(0)[:, None] * (h ** 2).sum(0)[None] + 1e-30)


def match(T, H, tr):
    """Hungarian assignment of true coordinates to columns of H, fitted on train rows. Returns (true idx, H cols)."""
    return linear_sum_assignment(-abs_corr(T, H, tr))


def mcc(T, H, tr, te):
    """Mean over ALL true coordinates of |corr| on test rows under the train-row matching (a true coordinate with no column scores 0)."""
    r, c = match(T, H, tr)
    return float(abs_corr(T, H, te)[r, c].sum() / T.shape[1])


def haar(n, rng):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def probe_scores(X, Y, gc, sp, k, ceil, epochs):
    """own R2 / fraction of ceiling / leakage of the columns X for factor k, with both probes."""
    out = {}
    for name, g in (("linear", sc._r2(X, Y, gc, sp["train"], sp["test"], [X.shape[1]])[0]), ("mlp", mlp_r2(X, Y, gc, sp, epochs=epochs))):
        others = [j for j in range(len(gc)) if j != k]
        out[name] = dict(own=float(g[k]), frac=float(g[k] / ceil[name][k]) if ceil[name][k] >= 0.10 else None, leak=float(g[others].max()))
    return out


def run(enc, seed, a, images, lay, codes, levels):
    t0 = time.time()
    Z0 = np.load(Path(a.emb_dir) / f"pickcube_{enc}_seed{seed}.npy").astype(np.float64)
    sp = sc.make_splits(len(codes))
    Y, groups = sc.build_targets(codes, lay)
    gc = [groups[f] for f in lay.order]
    sc.RMAX = min(a.rmax, Z0.shape[1])
    Z = sc.preprocess(Z0, sp["train"], "white", ZCAWhitening)
    tr, te = sp["train"], sp["test"]
    ceil = dict(linear=list(sc.ceiling(Z, Y, groups, sp, lay)["test"].values()), mlp=list(mlp_r2(Z, Y, gc, sp, epochs=a.mlp_epochs)))
    coords = true_coords(levels, lay, codes, tr)
    T, widths = np.concatenate(coords, 1), [c.shape[1] for c in coords]
    owner = np.repeat(np.arange(len(widths)), widths)                       # true coordinate -> factor index
    rng = np.random.default_rng(900 + seed)
    # --- DSReg (label-free): anchors = random train images, observations = 12x12x3 pooled pixels
    anc = rng.choice(tr, a.anchors, replace=False)
    pix = np.asarray(images[anc], np.float32).reshape(len(anc), 12, 8, 12, 8, 3).mean((2, 4)).reshape(len(anc), -1) / 255.0
    R, info = fit_dsreg(torch.tensor(Z[anc], dtype=torch.float32), torch.tensor(pix), k=a.k, ridge=1e-3, steps=a.steps, lr=1e-2, restarts=a.restarts)
    Zd = Z @ R.numpy().astype(np.float64).T
    print(f"[{enc} s{seed} {time.time() - t0:5.0f}s] dsreg criterion {info['criterion_before']:.4f} -> {info['criterion_after']:.4f}", flush=True)
    Zr = Z @ haar(Z.shape[1], rng).T
    # --- matched pairs blocks (matched pairs), one pair draw
    n = a.pairs
    M_full = core.second_moment(Z, core.full_pairs(tr, n, rng))
    V, ranks = {}, []
    for f in lay.order:
        w, Vf = core.eig_desc(core.isolate(M_full, core.second_moment(Z, core.frozen_pairs(lay.dims, lay.axes.index(f), sp["train_mask"], n, rng))))
        V[f] = Vf[:, : sc.RMAX]
        ranks.append(core.mirror_rank(w))
    Bcat = np.concatenate([Z @ V[f][:, : max(r, 1)] for f, r in zip(lay.order, ranks)], 1)
    res = dict(encoder=enc, seed=seed, ceiling=ceil, widths=widths, mirror_ranks=ranks, dsreg_criterion=[info["criterion_before"], info["criterion_after"]],
               budget=dict(anchors=a.anchors, k=a.k, steps=a.steps, restarts=a.restarts, pairs=n, pixels="12x12x3"),
               mcc=dict(unrotated=mcc(T, Z, tr, te), matched_pairs_blocks_as_is=mcc(T, Bcat, tr, te), dsreg=mcc(T, Zd, tr, te), random=mcc(T, Zr, tr, te)), factors={})
    mats = {"unrotated": Z, "dsreg": Zd, "random": Zr}
    cols = {nm: match(T, M, tr) for nm, M in mats.items()}
    for k, f in enumerate(lay.order):
        c = widths[k]
        blocks = {"matched_pairs_auto": Z @ V[f][:, : max(ranks[k], 1)], "matched_pairs_c": Z @ V[f][:, :c]}
        for nm, M in mats.items():
            r, cc = cols[nm]
            blocks[nm] = M[:, cc[np.isin(r, np.flatnonzero(owner == k))]]
        res["factors"][f] = {nm: dict(width=int(X.shape[1]), **probe_scores(X, Y, gc, sp, k, ceil, a.mlp_epochs)) for nm, X in blocks.items()}
        print(f"[{enc} s{seed} {time.time() - t0:5.0f}s] {f} done", flush=True)
    res["seconds"] = time.time() - t0
    return res


def summarize(out):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{out}/pickcube_*_seed*.json"))]
    m = lambda xs: float(np.mean([x for x in xs if x is not None]))
    print(f"{len(runs)} runs; budget {runs[0]['budget']}\n")
    print("latent MCC over 13 true coordinates (test rows):  " + "  ".join(f"{k} {m([r['mcc'][k] for r in runs]):.3f}" for k in runs[0]["mcc"]))
    for probe in ("linear", "mlp"):
        print(f"\nper-factor block recovery, {probe} probe: mean over the 9 factors and seeds (fraction of that probe's ceiling, leakage)")
        for arm in ARMS:
            fr = [r["factors"][f][arm][probe]["frac"] for r in runs for f in r["factors"]]
            lk = [r["factors"][f][arm][probe]["leak"] for r in runs for f in r["factors"]]
            wd = [r["factors"][f][arm]["width"] for r in runs for f in r["factors"]]
            print(f"  {arm:14s} width {m(wd):4.1f}   frac {m(fr):.2f}   leak {m(lk):.2f}   (frac undefined for {sum(x is None for x in fr)} of {len(fr)} cells)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--emb-dir", default="../controls/emb")
    ap.add_argument("--enc", default="random")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--anchors", type=int, default=512)
    ap.add_argument("--k", type=int, default=96)                # must exceed d (=64); the paper uses 32 for d <= 14
    ap.add_argument("--steps", type=int, default=600)           # paper: 3000
    ap.add_argument("--restarts", type=int, default=3)          # paper: 12
    ap.add_argument("--pairs", type=int, default=120000)
    ap.add_argument("--rmax", type=int, default=64)
    ap.add_argument("--mlp-epochs", type=int, default=30)       # the fixed probe of control_shuffle.py; lower only for smoke tests
    ap.add_argument("--out", default="results_pickcube")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        images, lay, codes = H_data.load("pickcube", a.cache)
        levels = json.load(open(Path(a.cache) / "pickcube" / "levels.json"))
        for s in a.seeds:
            f = out / f"pickcube_{a.enc}_seed{s}.json"
            if not f.exists():
                f.write_text(json.dumps(run(a.enc, s, a, images, lay, codes, levels)))
    summarize(out)


if __name__ == "__main__":
    main()
