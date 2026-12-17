"""matched pairs with a choice of probe (linear ridge | nonlinear MLP) and two null controls, same pair/eval code as run_discrete.py.
For each factor k, with r = mirror rank of the REAL S_k, test-R2 of the top-r block against the TRUE factor k, for:
  real    : S_k = M_full - M_frozen(true factor-k labels)
  shuffle : 'shared factor k' pairs built from labels of k permuted over train images (pairs carry no label information)
  random  : r random orthonormal directions in the whitened space
Probe 'mlp' (fixed before seeing results): 2x256 ReLU, Adam 1e-3, wd 1e-4, batch 512, 30 epochs, seed 0, all factor targets jointly;
fit on train images, scored on held-out test images, for the blocks AND for the full-embedding ceiling.
python control_shuffle.py --cache <dir> --out <dir> --data pickcube --encoders random --seeds 0 1 2 --probe mlp"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def shuffled_pairs(train_rows, labels, L, n, rng):
    """a uniform over train rows; b uniform over train rows sharing a's PERMUTED label (labels shuffled over the train rows)."""
    s = rng.permutation(labels[train_rows])
    order = np.argsort(s, kind="stable")
    starts = np.searchsorted(s[order], np.arange(L))
    counts = np.bincount(s, minlength=L)
    ia = rng.integers(0, len(train_rows), n)
    g = s[ia]
    ib = order[starts[g] + (rng.random(n) * counts[g]).astype(int)]
    return np.stack([train_rows[ia], train_rows[ib]], axis=1)


def mlp_r2(X, Y, gc, sp, epochs=30, seed=0):
    """Nonlinear probe: R2 per factor group (variance-weighted over its standardised target columns), fit on train rows, scored on test rows."""
    import torch
    torch.manual_seed(seed)
    f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    xt, yt, xe = f32(X[sp["train"]]), f32(Y[sp["train"]]), f32(X[sp["test"]])
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, yt.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        p = torch.randperm(len(xt))
        for i in range(0, len(xt), 512):
            b = p[i:i + 512]
            opt.zero_grad()
            ((net(xt[b]) - yt[b]) ** 2).mean().backward()
            opt.step()
    with torch.no_grad():
        pred = net(xe).numpy()
    Ye = Y[sp["test"]]
    sse, sst = ((Ye - pred) ** 2).sum(0), ((Ye - Ye.mean(0)) ** 2).sum(0)
    return np.array([1 - sse[g].sum() / sst[g].sum() for g in gc])


def scorer(probe, sc, Z, Y, gc, sp):
    """groups_at(V, r) -> per-factor test R2 of the top-r columns of V."""
    rl = list(range(1, sc.RMAX + 1))
    if probe == "linear":
        return lambda V, r: sc._r2(Z @ V[:, : sc.RMAX], Y, gc, sp["train"], sp["test"], rl)[min(r, sc.RMAX) - 1]
    return lambda V, r: mlp_r2(Z @ V[:, :r], Y, gc, sp)


def block_scores(g, k, others, c):
    return dict(own=float(g[k]), frac=float(g[k] / c) if c >= 0.10 else None, leak=float(g[others].max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pickcube", choices=["pickcube", "shapes3d", "fake"])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="controls")
    ap.add_argument("--encoders", nargs="+", default=["random"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--pairs", type=int, default=120000)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--rmax", type=int, default=128)
    ap.add_argument("--probe", default="linear", choices=["linear", "mlp"])
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE.parent)); import paths  # noqa: E402
    import data as H_data
    import sieve_core as sc
    import matched_pairs_core as core
    import run_discrete as R
    zca = R.load_module("whitening_copy", HERE / "whitening_copy.py").ZCAWhitening
    out = Path(a.out)
    (out / "emb").mkdir(parents=True, exist_ok=True)
    images, lay, codes = H_data.load(a.data, a.cache)
    sp = sc.make_splits(len(codes))
    Y, groups = sc.build_targets(codes, lay)
    gc = [groups[f] for f in lay.order]
    n_f, n = len(lay.order), a.pairs
    for enc in a.encoders:
        for seed in a.seeds:
            t0 = time.time()
            log = lambda *s: print(f"[{enc} s{seed} {time.time() - t0:6.0f}s]", *s, flush=True)
            Z0 = R.embeddings(a.data, enc, seed, images, lay, codes, sp, out, a.steps, 224, log).astype(np.float64)
            sc.RMAX = min(a.rmax, Z0.shape[1])
            Z = sc.preprocess(Z0, sp["train"], "white", zca)
            ceil_lin = sc.ceiling(Z, Y, groups, sp, lay)["test"]
            at = scorer(a.probe, sc, Z, Y, gc, sp)
            ceil = ceil_lin if a.probe == "linear" else dict(zip(lay.order, map(float, mlp_r2(Z, Y, gc, sp))))
            log("ceilings linear", {f: round(v, 2) for f, v in ceil_lin.items()}, "| probe", {f: round(v, 2) for f, v in ceil.items()})
            rows = {f: [] for f in lay.order}
            for d in range(a.draws):
                rng = np.random.default_rng(777 * seed + d)
                M_full = core.second_moment(Z, core.full_pairs(sp["train"], n, rng))
                for k, f in enumerate(lay.order):
                    ax = lay.axes.index(f)
                    others, c = [j for j in range(n_f) if j != k], ceil[f]
                    M_real = core.second_moment(Z, core.frozen_pairs(lay.dims, ax, sp["train_mask"], n, rng))
                    M_null = core.second_moment(Z, shuffled_pairs(sp["train"], codes[:, ax], lay.dims[ax], n, rng))
                    w, V = core.eig_desc(core.isolate(M_full, M_real))
                    r = core.mirror_rank(w)
                    if r < 1:
                        continue
                    wn, Vn = core.eig_desc(core.isolate(M_full, M_null))
                    Q = np.linalg.qr(rng.standard_normal((Z.shape[1], sc.RMAX)))[0]
                    rows[f].append(dict(r_real=r, r_null=core.mirror_rank(wn), real=block_scores(at(V, r), k, others, c),
                                        shuffle=block_scores(at(Vn, r), k, others, c), random=block_scores(at(Q, r), k, others, c)))
                log("draw", d, "done")
            (out / f"{a.data}_{enc}_seed{seed}_{a.probe}.json").write_text(json.dumps(dict(
                encoder=enc, seed=seed, data=a.data, probe=a.probe, ceiling=ceil, ceiling_linear=ceil_lin, rows=rows, order=list(lay.order))))
            log("wrote")


if __name__ == "__main__":
    main()
