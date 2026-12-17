"""regression baseline: the regression version of matched pairs for continuous latents (no pairs, no perturbations).
matched pairs's S_k = V_full - V_frozen,k = 2 Cov(E[h | z_k]) exactly (matched_pairs_core), so regression baseline estimates the SAME operator by regression: ridge of h on a fixed polynomial
basis of factor k's recorded coordinates, cross-fitted on two disjoint halves (noise symmetric about 0, so matched pairs's mirror rule applies unchanged):
    S_hat_k = 2 sym Cov(g1(z_k), g2(z_k)).      Needs recorded continuous factor values and independent factors; i.i.d. samples, nothing paired.
Basis size (total degree) is fixed in advance and sets the maximum rank.  Null: permute z_k.  Same encoders, probes, controls and matched pairs arm as perturbation_baseline.py.
--encoder: a checkpoint (*.pt, 7-d CNN pilot) or a frozen pretrained name (dino_s | dino_b | vjepa), loaded exactly as in the lag-band runs.
python regression_baseline.py --encoder checkpoints/lejepa_seed0_steps20000.pt"""
import argparse, json, sys
from itertools import product
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths                                           # noqa: E402  (that project's paths.py: simulators, encoders, methods, shared matched pairs code on sys.path)
import compare_dsreg_clips as K
import clips_continuous as C
import matched_pairs_core as core
import sieve_core as sc
import lagband as L                                    # load_encoder: trained checkpoints and frozen pretrained encoders (DINO, V-JEPA)
import perturbation_baseline as J                                   # overlap, CRITERIA, verdict (same pre-registered checks)
from compare_dsreg_pickcube import probe_scores, haar
from control_shuffle import mlp_r2
from metrics import dense_r2
from world import sample_latents

CPU = torch.device("cpu")
NAMES, N = K.NAMES, C.N_LATENT
DEGREE, LAM = 6, 1e-3          # pre-registered, not tuned: total degree 6 -> 27 features for a 2-d factor, 6 for a 1-d factor; ridge lam * n on unit-scale features


# ---------- pure functions ----------
def uniformise(z):
    """Per-column rank transform to (-1, 1): monotone, so the information in z_k is unchanged."""
    return 2 * (z.argsort(0).argsort(0) + 0.5) / len(z) - 1


def legendre(x, deg):
    """(n, deg+1) Legendre polynomials orthonormal on U(-1,1)."""
    p = [np.ones_like(x), x]
    for n in range(1, deg):
        p.append(((2 * n + 1) * x * p[n] - n * p[n - 1]) / (n + 1))
    return np.stack(p[:deg + 1], -1) * np.sqrt(2 * np.arange(deg + 1) + 1)


def poly_basis(z, degree=DEGREE):
    """(n, C(d+degree, d) - 1) tensor-product Legendre features of total degree <= degree, constant dropped."""
    u = uniformise(np.asarray(z, np.float64))
    P = [legendre(u[:, j], degree) for j in range(u.shape[1])]
    idx = [i for i in product(range(degree + 1), repeat=u.shape[1]) if 0 < sum(i) <= degree]
    return np.stack([np.prod([P[j][:, a] for j, a in enumerate(i)], 0) for i in idx], 1)


def ridge_fit(phi, h, lam):
    pm, hm = phi.mean(0), h.mean(0)
    X = phi - pm
    B = np.linalg.solve(X.T @ X + lam * len(X) * np.eye(X.shape[1]), X.T @ (h - hm))
    return lambda p: (p - pm) @ B + hm


def cross_fit_operator(phi, h, lam=LAM, seed=0):
    """2 sym Cov(g1, g2) with g1, g2 fitted on disjoint random halves and evaluated at all points."""
    perm = np.random.default_rng(seed).permutation(len(h))
    a, b = perm[:len(h) // 2], perm[len(h) // 2:]
    f1, f2 = ridge_fit(phi[a], h[a], lam)(phi), ridge_fit(phi[b], h[b], lam)(phi)
    C12 = (f1 - f1.mean(0)).T @ (f2 - f2.mean(0)) / len(h)
    return C12 + C12.T


def permuted_operator(phi, h, lam=LAM, seed=0):
    """Null: z_k rows permuted, which breaks the link z_k -> h."""
    return cross_fit_operator(phi[np.random.default_rng(seed + 1).permutation(len(h))], h, lam, seed)


# ---------- evaluation: pure functions of their arguments (randomness enters only through explicit seeds / pre-drawn samples) ----------
def eval_set(h, n, seed):
    """Probe data as in perturbation_baseline: n train + n test i.i.d. latents, their embeddings, and the dense R2(h -> z) of the encoder."""
    torch.manual_seed(1000 + seed)
    z = torch.cat([sample_latents(n, N, CPU), sample_latents(n, N, CPU)])
    H = h(z)
    return dict(Hn=H.double().numpy(), Zn=z.double().numpy(), sp=dict(train=np.arange(n), test=np.arange(n, 2 * n)), dense=dense_r2(z[n:], H[n:]))


def ceilings(ev, gc, epochs):
    """Full-embedding linear and MLP probe R2 per factor: the reference every block is measured against."""
    d = ev["Hn"].shape[1]
    return dict(linear=sc._r2(ev["Hn"], ev["Zn"], gc, ev["sp"]["train"], ev["sp"]["test"], [d])[0], mlp=mlp_r2(ev["Hn"], ev["Zn"], gc, ev["sp"], epochs=epochs))


def linear_image(ev):
    """A (D x N) with h ~ A z + b fitted on the train split: the best linear image of each latent coordinate (reference for overlap_with_linear_truth)."""
    tr = ev["sp"]["train"]
    return np.linalg.lstsq(np.c_[ev["Zn"][tr], np.ones(len(tr))], ev["Hn"][tr], rcond=None)[0][:N].T


def matched_pairs_operator(h, za, zb, Ha, M_full, idx):
    """Matched-pair matched pairs: S_hat_k = V_full - V_frozen,k, where the pair (za, zb with coordinates idx copied from za) shares factor k."""
    return core.isolate(M_full, K.moment(Ha, h(K.share_pairs(za, zb, idx))))


def factor_record(k, name, idx, ctx):
    """Everything reported for one factor: spectra, counted widths, matched pairs comparison, probe scores of every block arm, degree sensitivity."""
    Zr, Hr, deg = ctx["Zr"][:, idx], ctx["Hr"], ctx["degree"]
    m, d = len(idx), ctx["Hr"].shape[1]
    phi = poly_basis(Zr, deg)
    w, V = core.eig_desc(cross_fit_operator(phi, Hr))
    wB, VB = core.eig_desc(matched_pairs_operator(ctx["h"], ctx["za"], ctx["zb"], ctx["Ha"], ctx["M_full"], idx))
    wp, Vp = core.eig_desc(permuted_operator(phi, Hr))
    r = core.mirror_rank(w)
    blocks = {"regression_auto": V[:, :max(r, 1)], "regression_c": V[:, :m], "matched_pairs_c": VB[:, :m], "null_permuted": Vp[:, :m],
              "random": haar(d, np.random.default_rng(ctx["seed"] + 5 + k))[:, :m]}
    sens = {str(s): (lambda ws, Vs: dict(counted_width=core.mirror_rank(ws), overlap_with_primary=J.overlap(Vs[:, :m], V[:, :m])))(
        *core.eig_desc(cross_fit_operator(poly_basis(Zr, s), Hr))) for s in ctx["sens"]}
    return dict(
        eigenvalues=w.tolist(), counted_width=r, counted_width_matched_pairs=core.mirror_rank(wB), rank_above_perm_null=int((w > wp[0]).sum()), perm_null_top_eig=float(wp[0]),
        vs_matched_pairs=dict(operator_rel_err=float(np.linalg.norm(cross_fit_operator(phi, Hr) - (wB * VB) @ VB.T) / np.linalg.norm((wB * VB) @ VB.T)),
                         block_overlap=J.overlap(V[:, :m], VB[:, :m]), top_eig_ratio=float(w[0] / wB[0])),
        sensitivity=sens,
        arms={nm: dict(width=int(Vb.shape[1]), overlap_with_linear_truth=J.overlap(Vb, ctx["A"][:, idx]),
                       **probe_scores(ctx["Hn"] @ Vb, ctx["Zn"], ctx["gc"], ctx["sp"], k, ctx["ceil"], ctx["epochs"])) for nm, Vb in blocks.items()})


def assemble(header, records):
    """Per-factor records (dict name -> record) -> the result layout shared with perturbation_baseline.json (verdict and summarisers read it)."""
    names = list(records)
    col = lambda key: [records[f][key] for f in names]
    return {**header, "eigenvalues": {f: records[f]["eigenvalues"] for f in names}, "counted_width": col("counted_width"),
            "counted_width_matched_pairs": col("counted_width_matched_pairs"), "rank_above_perm_null": col("rank_above_perm_null"),
            "perm_null_top_eig": col("perm_null_top_eig"), "vs_matched_pairs": {f: records[f]["vs_matched_pairs"] for f in names},
            "factors": {f: records[f]["arms"] for f in names},
            "sensitivity": {str(s): {f: records[f]["sensitivity"][str(s)] for f in names} for s in header["sens"]}}


def with_verdict(res):
    return {**res, "verdict": [dict(check=c, passed=bool(ok), measured=v) for c, ok, v in J.verdict(res, arm="regression_c", null="null_permuted")]}


def report(res):
    """Text summary of one result (the only place that prints)."""
    head = f"{res['kind']} steps {res['steps']} D={res['embed_dim']} dense R2(h->z) {res['dense_r2']:.3f}  n={res['n']} degree={res['degree']}"
    fr = lambda x, arm: "  n/a" if x[arm]["linear"]["frac"] is None else f"{x[arm]['linear']['frac']:.2f}"   # n/a: probe ceiling < 0.10 (factor not linearly encoded)
    rows = [f"{f:10s} width {res['counted_width'][i]} (B {res['counted_width_matched_pairs'][i]}, above-null {res['rank_above_perm_null'][i]}) true {res['widths'][i]}"
            f" | lin frac reg {fr(x, 'regression_c')} B {fr(x, 'matched_pairs_c')} null {fr(x, 'null_permuted')} random {fr(x, 'random')} | leak reg {x['regression_c']['linear']['leak']:.2f}"
            f" | vs B: err {res['vs_matched_pairs'][f]['operator_rel_err']:.2f} overlap {res['vs_matched_pairs'][f]['block_overlap']:.3f}"
            for i, (f, x) in enumerate(res["factors"].items())]
    return "\n".join([head, *rows, *[("PASS " if v["passed"] else "FAIL ") + v["check"] + " | " + v["measured"] for v in res["verdict"]]])


def run(a, s=0):
    """s = evaluation seed offset (0 reproduces the baseline): moves every latent draw, the cross-fit split and the random-subspace controls; degree and lam stay pre-registered."""
    emb, mean, W, kind, seed, steps = L.load_encoder(a.encoder, a.device)
    seed0, seed = seed, seed + s
    encode = torch.no_grad()(lambda z, bs=2000: torch.cat([emb(C.observe(z[i:i + bs].to(a.device))) for i in range(0, len(z), bs)]))
    h = lambda z: (encode(z) - mean) @ W
    ev = eval_set(h, 5000, seed)
    gc, widths = [C.FACTORS[f] for f in NAMES], [len(C.FACTORS[f]) for f in NAMES]
    zr = sample_latents(a.n, N, CPU)                       # regression baseline data: n i.i.d. clips with recorded latents, nothing paired
    za, zb = sample_latents(a.pairs, N, CPU), sample_latents(a.pairs, N, CPU)   # matched-pair matched pairs comparison arm (as in perturbation_baseline)
    Ha = h(za)
    ctx = dict(h=h, Hr=h(zr).double().numpy(), Zr=zr.double().numpy(), za=za, zb=zb, Ha=Ha, M_full=K.moment(Ha, h(zb)), seed=seed, degree=a.degree, sens=a.sens,
               epochs=a.mlp_epochs, gc=gc, A=linear_image(ev), ceil=ceilings(ev, gc, a.mlp_epochs), **ev)
    header = dict(encoder=a.encoder, kind=kind, seed=seed0, eval_seed=s, steps=steps, embed_dim=int(ev["Hn"].shape[1]), widths=widths, names=NAMES, dense_r2=ev["dense"], n=a.n,
                  degree=a.degree, lam=LAM, sens=a.sens, pairs=a.pairs, ceiling={k: [float(x) for x in v] for k, v in ctx["ceil"].items()}, criteria=J.CRITERIA)
    return with_verdict(assemble(header, {f: factor_record(k, f, C.FACTORS[f], ctx) for k, f in enumerate(NAMES)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=str(paths.CKPT / "lejepa_seed0.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=60000, help="i.i.d. clips for the regression")
    ap.add_argument("--degree", type=int, default=DEGREE)
    ap.add_argument("--pairs", type=int, default=30000, help="pairs for the matched-pair matched pairs comparison arm")
    ap.add_argument("--sens", type=int, nargs="+", default=[3, 9])
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="evaluation seeds; per-seed JSON goes to --out, existing single-seed results are not touched")
    ap.add_argument("--out", default=str(HERE.parent / "continuous_latent_pair_matching" / "results" / "multiseed"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for sd in a.seeds:
        res = run(a, sd)
        print(report(res))
        (out / f"regression_baseline_{Path(a.encoder).stem}_seed{sd}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
