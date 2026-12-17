"""Head-to-head on trained LeJEPA clip encoders: label-free coordinate methods vs this project's block readouts, one common score.
Per encoder (whitened 7-d embedding h; probe set of i.i.d. latents; full-h linear ceiling per factor):
  coordinate arms (a rotation of h; blocks are the columns Hungarian-matched to each factor on train rows = an oracle matching that FAVOURS these arms):
    unrotated | random rotation | dsreg (vendored, paper-default budget by default) | jd (post-hoc joint diagonalisation of the lag-difference matrices of base-speed sequences)
  subspace arms (top-m_k eigenvectors, m_k = true width of factor k):
    matched_pairs (matched pairs sharing the factor) | regression_baseline (cross-fit polynomial regression on the factor values) | lagband (band holding the factor's pre-registered half-life) | random subspace
Scores: MCC over the 7 coordinates (coordinate arms only); per factor, linear-probe R2 of the block / full-h ceiling ("frac", factors with ceiling < 0.10 skipped) and leakage (max R2 on other factors).
python src/head_to_head.py --ckpts checkpoints/lejepa_plain_seed{0,1,2}_steps20000.pt --device cuda --out results/head_to_head.json"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402  (all project folders on sys.path)
import clips_continuous as C
import clips_dynamic as D
import lagband as L
import bandloss_eval as BE
import regression_baseline as DC
import matched_pairs_core as core
import sieve_core as sc
from compare_dsreg_clips import moment as pair_moment, share_pairs
from compare_dsreg_pickcube import haar, match, mcc
from dsreg import fit_dsreg
from world import sample_latents

CPU, N, NAMES = torch.device("cpu"), C.N_LATENT, list(C.FACTORS)
WIDTHS, GC = [len(C.FACTORS[f]) for f in NAMES], [C.FACTORS[f] for f in NAMES]
OWNER = np.concatenate([[i] * w for i, w in enumerate(WIDTHS)])


# ---------- pure pieces ----------
def block_score(X, Zn, sp, k, ceil):
    """(frac of ceiling or None, leakage) of the columns X for factor k, linear probe."""
    g = sc._r2(X, Zn, GC, sp["train"], sp["test"], [X.shape[1]])[0]
    return (float(g[k] / ceil[k]) if ceil[k] >= 0.10 else None), float(np.delete(g, k).max())


def coordinate_blocks(Hr, Zn, sp):
    """Columns of the rotated embedding Hr assigned to each factor by Hungarian matching on the train rows (oracle assignment)."""
    r, c = match(Zn, Hr, sp["train"])
    return [Hr[:, c[np.isin(r, np.flatnonzero(OWNER == k))]] for k in range(len(NAMES))]


def subspace_blocks(Hn, Vs):
    return [Hn @ V for V in Vs]


def summarise(blocks, Zn, sp, ceil):
    out = [block_score(X, Zn, sp, k, ceil) for k, X in enumerate(blocks)]
    fr = [f for f, _ in out if f is not None]
    return dict(frac=float(np.mean(fr)), leak=float(np.mean([l for _, l in out])), per_factor={n: o[0] for n, o in zip(NAMES, out)}, widths=[int(X.shape[1]) for X in blocks])


def lagband_blocks(HA, seed):
    M_inf = L.full_moment(HA, 200000, np.random.default_rng(seed))
    bands = L.ladder(HA, M_inf)
    return [L.top(bands[D.predicted_band("base", C.FACTORS[n])], w)[1] for n, w in zip(NAMES, WIDTHS)]


# ---------- one encoder ----------
def run(path, a):
    t0 = time.time()
    emb, mean, W, kind, tseed, steps = L.load_encoder(path, a.device)
    dev = torch.device(a.device)
    h = torch.no_grad()(lambda z, bs=2000: torch.cat([(emb(C.observe(z[i:i + bs])) - mean) @ W for i in range(0, len(z), bs)]))     # emb renders-to-device and returns on CPU
    with torch.no_grad():
        ev = DC.eval_set(h, a.probe, tseed)
        Hn, Zn, sp = ev["Hn"], ev["Zn"], ev["sp"]
        ceil = sc._r2(Hn, Zn, GC, sp["train"], sp["test"], [Hn.shape[1]])[0]
        # sequences with heterogeneous speeds (label-free time structure for jd and lagband)
        zs = D.simulate("base", a.seqs, a.T, 500 + tseed)
        HA = h(zs.reshape(-1, N)).reshape(a.seqs, a.T, -1).double().numpy()
        z_anc = sample_latents(a.anchors, N, CPU)
        h_anc, x_anc = h(z_anc).to(dev), C.observe(z_anc).flatten(1).to(dev)
        za, zb = sample_latents(a.pairs, N, CPU), sample_latents(a.pairs, N, CPU)
        Ha = h(za)
        M_full = pair_moment(Ha, h(zb))
        zr = sample_latents(a.n_c, N, CPU)
        Hr_c, Zr_c = h(zr).double().numpy(), zr.double().numpy()
    g = np.random.default_rng(tseed + 3)
    R_dsreg, info = fit_dsreg(h_anc, x_anc, k=a.k, ridge=1e-3, steps=a.steps_dsreg, lr=1e-2, restarts=a.restarts)
    R_jd = BE.joint_rotation([torch.tensor(L.lag_moment(HA, t)) for t in D.LAGS])
    rot = dict(unrotated=Hn, random=Hn @ haar(Hn.shape[1], g).T, dsreg=Hn @ R_dsreg.cpu().double().numpy().T, jd=Hn @ R_jd.numpy().T)
    res = dict(ckpt=Path(path).name, kind=kind, seed=tseed, dense_r2=ev["dense"], dsreg_criterion=[info["criterion_before"], info["criterion_after"]], budget=dict(restarts=a.restarts, steps=a.steps_dsreg, anchors=a.anchors, k=a.k))
    res["coordinate"] = {nm: dict(mcc=mcc(Zn, X, sp["train"], sp["test"]), **summarise(coordinate_blocks(X, Zn, sp), Zn, sp, ceil)) for nm, X in rot.items()}
    Vdb, Vdc = [], []
    for k, (idx, m) in enumerate(zip(GC, WIDTHS)):
        Vdb.append(core.eig_desc(core.isolate(M_full, pair_moment(Ha, h(share_pairs(za, zb, idx)))))[1][:, :m])
        Vdc.append(core.eig_desc(DC.cross_fit_operator(DC.poly_basis(Zr_c[:, idx]), Hr_c))[1][:, :m])
    res["subspace"] = {nm: summarise(subspace_blocks(Hn, Vs), Zn, sp, ceil) for nm, Vs in
                       dict(matched_pairs=Vdb, regression_baseline=Vdc, lagband=lagband_blocks(HA, tseed), random=[haar(Hn.shape[1], g)[:, :m] for m in WIDTHS]).items()}
    res["seconds"] = time.time() - t0
    print(f"{res['ckpt']} R2 {res['dense_r2']:.2f} | " + " ".join(f"{k} {v['frac']:.2f}" for k, v in {**res['coordinate'], **res['subspace']}.items()) + f" | MCC " + " ".join(f"{k} {v['mcc']:.2f}" for k, v in res["coordinate"].items()) + f" | {res['seconds']:.0f}s", flush=True)
    return res


def table(rows):
    arms = [("coordinate", k) for k in rows[0]["coordinate"]] + [("subspace", k) for k in rows[0]["subspace"]]
    ms = lambda xs: f"{np.mean(xs):.2f} ± {np.std(xs, ddof=1) if len(xs) > 1 else 0:.2f}"
    print(f"\n{len(rows)} encoders: mean ± sd of frac of ceiling | leakage | MCC (coordinate arms)")
    for kind, k in arms:
        r = [x[kind][k] for x in rows]
        print(f"  {kind:10s} {k:10s} frac {ms([v['frac'] for v in r])}   leak {ms([v['leak'] for v in r])}" + (f"   MCC {ms([v['mcc'] for v in r])}" if kind == "coordinate" else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--restarts", type=int, default=12)       # DSReg paper defaults
    ap.add_argument("--steps-dsreg", type=int, default=3000)
    ap.add_argument("--anchors", type=int, default=512)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--probe", type=int, default=5000)
    ap.add_argument("--pairs", type=int, default=30000)
    ap.add_argument("--n-c", type=int, default=20000)
    ap.add_argument("--seqs", type=int, default=48)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--out", default=str(paths.RESULTS / "head_to_head.json"))
    a = ap.parse_args()
    rows = [run(p, a) for p in a.ckpts]
    table(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(rows=rows, args=vars(a))))


if __name__ == "__main__":
    main()
