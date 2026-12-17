"""Setting 3: matched pairs vs DSReg on continuous moving-disc clips (clips_continuous.py), where DSReg's assumptions (continuous latents, smooth injective
observation map, LeJEPA-style linearly identified encoder, distinct footprints) and matched pairs's (independent factors, simulator-matched pairs, smooth encoder)
are both checked, not assumed.  Encoder = CNN trained with the authors' LeJEPA objective (vendor_dsreg/synthetic/lejepa.py), or an untrained CNN ('random').
Reported per seed: assumption diagnostics (dense R2 / MCC of the encoder, footprint overlap, ladder-vs-matched pairs interaction), then
  MCC over the 7 latent coordinates (matching on train states, scored on test states) for: unrotated h | dsreg | matched_pairs blocks as-is | matched_pairs+DSReg inside blocks | null | random
  per-factor block recovery of the true latents (linear ridge and MLP probe: fraction of the full-h ceiling, leakage) | counted vs true block rank.
python compare_dsreg_clips.py --encoder lejepa --seeds 0 --steps 6000 --out results_clips"""
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402
from dsreg import fit_dsreg, whiten
from world import sample_latents
from lejepa import train_encoder
from metrics import dense_r2, latent_mcc
import clips_continuous as C
import matched_pairs_core as core
import sieve_core as sc
from compare_dsreg_pickcube import abs_corr, match, mcc, haar, probe_scores   # helpers written for setting 2 (my own new file)
from control_shuffle import mlp_r2

CPU = torch.device("cpu")
NAMES = list(C.FACTORS)
BLOCK_ARMS = ("unrotated", "matched_pairs_auto", "matched_pairs_c", "dsreg", "null_c", "random")
# Pre-registered (fixed before any result was seen): the data counts as INSIDE the intersection of both methods' assumptions only if all of these hold.
#  DSReg  : dense_r2 = affine R2 of z from h (linear identifiability); identical_footprint_pairs = pairs of latents with identical footprints (Structural Diversity)
#  matched pairs / SIEVE : ladder_gap_median = median relative gap ||Delta_k - S_k|| / ||S_k|| (0 = additive, what the original ladder needs); rank_exact_share = share of factors
#                     whose counted rank equals the true width; spectral_gap = min over factors of lambda_c / lambda_(c+1) of S_k (rank is readable);
#                     cross_overlap_max = max squared overlap between different factors' blocks (0 = orthogonal blocks, so no leakage by construction)
CRITERIA = dict(dense_r2=0.95, identical_footprint_pairs=0, ladder_gap_median=0.3, rank_exact_share=0.8, spectral_gap=3.0, cross_overlap_max=0.1)


def make_cnn(N, seed, w=32):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(3 * C.T, w, 3, 2, 1), nn.GELU(), nn.Conv2d(w, 2 * w, 3, 2, 1), nn.GELU(), nn.Conv2d(2 * w, 4 * w, 3, 2, 1), nn.GELU(),
                         nn.Flatten(), nn.Linear(4 * w * (C.S // 8) ** 2, 256), nn.GELU(), nn.Linear(256, N))


def encode(enc, z, bs=2000):
    with torch.no_grad():
        return torch.cat([enc(C.observe(z[i:i + bs])) for i in range(0, len(z), bs)])


def moment(Ha, Hb):
    d = (Ha - Hb).double().numpy()
    return d.T @ d / len(d)


def share_pairs(za, zb, idx):
    """zb with the coordinates idx replaced by za's (the factor is shared, everything else is redrawn)."""
    out = zb.clone()
    out[:, idx] = za[:, idx]
    return out


def top_vectors(S):
    w, V = core.eig_desc(S)
    return w, V


def run(a, seed):
    t0 = time.time()
    N, n = C.N_LATENT, a.pairs
    log = lambda *s: print(f"[{a.encoder} s{seed} {time.time() - t0:5.0f}s]", *s, flush=True)
    torch.manual_seed(seed)
    enc = make_cnn(N, 77777 + seed)
    train_log = []
    if a.encoder == "lejepa":
        z_ev = sample_latents(5000, N, CPU)
        train_log = train_encoder(enc, C.observe, z_ev, C.observe(z_ev), N=N, rho=0.95, lamb=0.01, steps=a.steps, batch_size=a.batch, lr=a.lr, log_every=a.log_every)
    enc.eval()
    _, mean, W = whiten(encode(enc, sample_latents(5000, N, CPU)))
    hw = lambda z: (encode(enc, z) - mean) @ W
    z_tr, z_te = sample_latents(5000, N, CPU), sample_latents(5000, N, CPU)
    H = torch.cat([hw(z_tr), hw(z_te)])
    Zl = torch.cat([z_tr, z_te])
    Hn, Zn = H.double().numpy(), Zl.double().numpy()
    sp = dict(train=np.arange(5000), test=np.arange(5000, 10000))
    tr, te = sp["train"], sp["test"]
    gc = [C.FACTORS[f] for f in NAMES]
    owner = np.zeros(N, int)
    for i, f in enumerate(NAMES):
        owner[C.FACTORS[f]] = i
    widths = [len(C.FACTORS[f]) for f in NAMES]
    log("encoder ready; dense R2(h->z) %.3f  MCC %.3f" % (dense_r2(z_te, H[5000:]), latent_mcc(z_te, H[5000:])))
    # --- assumption diagnostic D3: dependency footprints of the renderer (exact, autograd-free central differences)
    Fp = C.footprints(torch.randn(200, N))
    foot = {}
    for tau in (0.05, 0.1, 0.25):
        M = Fp >= tau * Fp.max(1, keepdim=True).values
        J = np.array([[float((M[i] & M[j]).sum() / (M[i] | M[j]).sum()) for j in range(N)] for i in range(N)])
        off = J[np.triu_indices(N, 1)]
        foot[str(tau)] = dict(jaccard_mean=float(off.mean()), jaccard_max=float(off.max()), identical_pairs=int((off > 0.999).sum()))
    # --- matched pairs with simulator-matched pairs, ladder pairs for the interaction diagnostic
    za, zb = sample_latents(n, N, CPU), sample_latents(n, N, CPU)
    Ha, Hb = hw(za), hw(zb)
    M_full = moment(Ha, Hb)
    zc, zd = sample_latents(n * len(NAMES), N, CPU), sample_latents(n * len(NAMES), N, CPU)
    Hc, Hd = hw(zc), hw(zd)
    V, Vnull, ranks, S_norm, inter, gaps = {}, {}, [], [], [], []
    ladder_prev, ladder_idx = np.zeros((N, N)), []
    for k, f in enumerate(NAMES):
        idx = C.FACTORS[f]
        S = core.isolate(M_full, moment(Ha, hw(share_pairs(za, zb, idx))))
        w, V[f] = top_vectors(S)
        ranks.append(core.mirror_rank(w))
        c = len(idx)
        gaps.append(float(w[c - 1] / max(w[c], 1e-12)))                                      # spectral gap after the c signal eigenvalues
        _, Vnull[f] = top_vectors(core.isolate(M_full, moment(Hc[k * n:(k + 1) * n], Hd[k * n:(k + 1) * n])))   # pairs that share nothing
        ladder_idx += idx                                                                    # rung k: factors NAMES[:k+1] redrawn, the rest copied from a
        zl = za.clone()
        zl[:, ladder_idx] = zb[:, ladder_idx]
        Mk = moment(Ha, hw(zl)) if k < len(NAMES) - 1 else M_full
        inter.append(float(np.linalg.norm((Mk - ladder_prev) - S) / np.linalg.norm(S)))
        S_norm.append(float(np.linalg.norm(S)))
        ladder_prev = Mk
    ov = [float(np.linalg.norm(V[NAMES[j]][:, :widths[j]].T @ V[NAMES[l]][:, :widths[l]]) ** 2 / min(widths[j], widths[l]))
          for j in range(len(NAMES)) for l in range(j + 1, len(NAMES))]                      # 0 = the two factors' blocks are orthogonal
    log("matched pairs ranks (mirror)", ranks, "true", widths, "| spectral gaps", [round(x, 1) for x in gaps], "| max block overlap %.2f" % max(ov),
        "| ladder-vs-matched pairs relative gap", [round(x, 2) for x in inter])
    # --- DSReg: label-free, anchors = fresh states, observations = the clips
    z_anc = sample_latents(a.anchors, N, CPU)
    x_anc, h_anc = C.observe(z_anc).flatten(1), hw(z_anc)
    R, info = fit_dsreg(h_anc, x_anc, k=a.k, ridge=1e-3, steps=a.steps_dsreg, lr=1e-2, restarts=a.restarts)
    Hd_ = Hn @ R.double().numpy().T
    log("dsreg criterion %.5f -> %.5f" % (info["criterion_before"], info["criterion_after"]))
    # --- hybrid: matched pairs block of width c, then DSReg's rotation inside the block (c >= 2 only)
    blocks_c, blocks_hyb, blocks_null = [], [], []
    for f, c in zip(NAMES, widths):
        Vc = V[f][:, :c]
        blocks_c.append(Hn @ Vc)
        blocks_null.append(Hn @ Vnull[f][:, :c])
        if c >= 2:
            Rb, _ = fit_dsreg(h_anc @ torch.tensor(Vc, dtype=torch.float32), x_anc, k=a.k, ridge=1e-3, steps=a.steps_dsreg, lr=1e-2, restarts=a.restarts)
            blocks_hyb.append(Hn @ Vc @ Rb.double().numpy().T)
        else:
            blocks_hyb.append(Hn @ Vc)
    g = np.random.default_rng(seed + 11)
    Hr = Hn @ haar(N, g).T
    res = dict(encoder=a.encoder, seed=seed, widths=widths, names=NAMES, mirror_ranks=ranks, ladder_vs_matched_pairs_gap=inter, S_frobenius=S_norm,
               spectral_gap=gaps, cross_overlap_mean=float(np.mean(ov)), cross_overlap_max=float(np.max(ov)),
               dense_r2=dense_r2(z_te, H[5000:]), encoder_mcc=latent_mcc(z_te, H[5000:]), footprints=foot, train_log=train_log[-3:],
               budget=dict(steps=a.steps, steps_dsreg=a.steps_dsreg, restarts=a.restarts, anchors=a.anchors, k=a.k, pairs=n, paper_defaults="3000 steps x 12 restarts, 512 anchors, k=32"),
               dsreg_criterion=[info["criterion_before"], info["criterion_after"]])
    res["mcc"] = dict(unrotated=mcc(Zn, Hn, tr, te), dsreg=mcc(Zn, Hd_, tr, te), matched_pairs_blocks_as_is=mcc(Zn, np.concatenate(blocks_c, 1), tr, te),
                      matched_pairs_plus_dsreg_in_blocks=mcc(Zn, np.concatenate(blocks_hyb, 1), tr, te), matched_pairs_null=mcc(Zn, np.concatenate(blocks_null, 1), tr, te),
                      random=mcc(Zn, Hr, tr, te))
    log("MCC", {k: round(v, 3) for k, v in res["mcc"].items()})
    # --- per-factor block recovery of the true latents (linear + MLP probes)
    ceil = dict(linear=sc._r2(Hn, Zn, gc, tr, te, [N])[0], mlp=mlp_r2(Hn, Zn, gc, sp, epochs=a.mlp_epochs))
    res["ceiling"] = {k: [float(x) for x in v] for k, v in ceil.items()}
    mats = {"unrotated": Hn, "dsreg": Hd_, "random": Hr}
    cols = {nm: match(Zn, Mx, tr) for nm, Mx in mats.items()}
    res["factors"] = {}
    for k, (f, c) in enumerate(zip(NAMES, widths)):
        blocks = {"matched_pairs_auto": Hn @ V[f][:, : max(ranks[k], 1)], "matched_pairs_c": blocks_c[k], "null_c": blocks_null[k]}
        for nm, Mx in mats.items():
            r, cc = cols[nm]
            blocks[nm] = Mx[:, cc[np.isin(r, np.flatnonzero(owner == k))]]
        res["factors"][f] = {nm: dict(width=int(X.shape[1]), **probe_scores(X, Zn, gc, sp, k, ceil, a.mlp_epochs)) for nm, X in blocks.items()}
        log(f, "done")
    res["seconds"] = time.time() - t0
    return res


def summarize(out):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{out}/clips_*_seed*.json"))]
    m = lambda xs: float(np.mean([x for x in xs if x is not None]))
    print(f"{len(runs)} runs ({', '.join(sorted({r['encoder'] for r in runs}))}); budget {runs[0]['budget']}\n")
    print("ASSUMPTION DIAGNOSTICS")
    print(f"  encoder dense R2(h->z) {m([r['dense_r2'] for r in runs]):.3f}   encoder MCC {m([r['encoder_mcc'] for r in runs]):.3f}   (D2: linear identifiability)")
    for tau in ("0.05", "0.1", "0.25"):
        print(f"  footprints tau={tau}: Jaccard mean {m([r['footprints'][tau]['jaccard_mean'] for r in runs]):.2f} max {m([r['footprints'][tau]['jaccard_max'] for r in runs]):.2f} identical pairs {m([r['footprints'][tau]['identical_pairs'] for r in runs]):.0f}   (D3: distinct footprints)")
    print("  ladder-vs-matched pairs relative gap per factor (interaction; 0 = additive): " + "  ".join(f"{f} {m([r['ladder_vs_matched_pairs_gap'][i] for r in runs]):.2f}" for i, f in enumerate(runs[0]['names'])))
    print("  counted rank vs true: " + "  ".join(f"{f} {m([r['mirror_ranks'][i] for r in runs]):.1f}/{runs[0]['widths'][i]}" for i, f in enumerate(runs[0]['names'])))
    print("  spectral gap lambda_c/lambda_(c+1) of S_k: " + "  ".join(f"{f} {m([r['spectral_gap'][i] for r in runs]):.1f}" for i, f in enumerate(runs[0]['names']))
          + f"   |  block overlap between factors: mean {m([r['cross_overlap_mean'] for r in runs]):.3f} max {m([r['cross_overlap_max'] for r in runs]):.3f}")
    c = CRITERIA
    checks = [("DSReg   D2 dense R2(h->z) >= %.2f" % c["dense_r2"], m([r["dense_r2"] for r in runs]) >= c["dense_r2"], "%.3f" % m([r["dense_r2"] for r in runs])),
              ("DSReg   D3 identical footprint pairs <= %d (tau 0.1)" % c["identical_footprint_pairs"], m([r["footprints"]["0.1"]["identical_pairs"] for r in runs]) <= c["identical_footprint_pairs"], "%.0f" % m([r["footprints"]["0.1"]["identical_pairs"] for r in runs])),
              ("SIEVE   additivity: median ladder-vs-matched pairs gap <= %.2f" % c["ladder_gap_median"], float(np.median([m([r["ladder_vs_matched_pairs_gap"][i] for r in runs]) for i in range(len(runs[0]["names"]))])) <= c["ladder_gap_median"], "%.2f" % float(np.median([m([r["ladder_vs_matched_pairs_gap"][i] for r in runs]) for i in range(len(runs[0]["names"]))]))),
              ("matched pairs rank readable: share with counted rank = true >= %.1f" % c["rank_exact_share"], m([float(np.mean(np.array(r["mirror_ranks"]) == np.array(r["widths"]))) for r in runs]) >= c["rank_exact_share"], "%.2f" % m([float(np.mean(np.array(r["mirror_ranks"]) == np.array(r["widths"]))) for r in runs])),
              ("matched pairs spectral gap >= %.1f for every factor" % c["spectral_gap"], min(m([r["spectral_gap"][i] for r in runs]) for i in range(len(runs[0]["names"]))) >= c["spectral_gap"], "%.1f" % min(m([r["spectral_gap"][i] for r in runs]) for i in range(len(runs[0]["names"])))),
              ("matched pairs blocks of different factors orthogonal: max overlap <= %.2f" % c["cross_overlap_max"], m([r["cross_overlap_max"] for r in runs]) <= c["cross_overlap_max"], "%.3f" % m([r["cross_overlap_max"] for r in runs]))]
    print("\n  INTERSECTION CHECKLIST (thresholds fixed before the run):")
    for name, ok, val in checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}   measured {val}")
    print(f"    => data is {'INSIDE' if all(ok for _, ok, _ in checks) else 'NOT fully inside'} the intersection of both methods' assumptions")
    print("\nLATENT MCC over the 7 coordinates (test states, matching fitted on train): " + "  ".join(f"{k} {m([r['mcc'][k] for r in runs]):.3f}" for k in runs[0]["mcc"]))
    for probe in ("linear", "mlp"):
        print(f"\nPER-FACTOR BLOCK RECOVERY, {probe} probe (mean over factors and seeds)")
        for arm in BLOCK_ARMS:
            fr = [r["factors"][f][arm][probe]["frac"] for r in runs for f in r["factors"]]
            lk = [r["factors"][f][arm][probe]["leak"] for r in runs for f in r["factors"]]
            print(f"  {arm:14s} width {m([r['factors'][f][arm]['width'] for r in runs for f in r['factors']]):4.1f}   frac of ceiling {m(fr):.2f}   leakage {m(lk):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="lejepa", choices=["lejepa", "random"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=6000)          # paper (MLP encoder): 20000
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--pairs", type=int, default=30000)
    ap.add_argument("--anchors", type=int, default=512)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--steps-dsreg", type=int, default=1000)    # paper: 3000
    ap.add_argument("--restarts", type=int, default=6)          # paper: 12
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--out", default="results_clips")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        for s in a.seeds:
            f = out / f"clips_{a.encoder}_seed{s}.json"
            if not f.exists():
                f.write_text(json.dumps(run(a, s)))
    summarize(out)


if __name__ == "__main__":
    main()
