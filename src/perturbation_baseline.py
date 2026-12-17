"""perturbation baseline: the Jacobian version of matched pairs for continuous latents (no exact matching).
matched pairs isolates factor k with pairs that SHARE its value; here the factor is perturbed instead, so for a smooth encoder h(z):
    J_k = dh/dz_(C_k)  (D x m_k, central finite differences of the simulator),   G_k = E_z[ J_k J_k^T ],   block_k = top eigenvectors of G_k.
Needs: the ability to nudge one factor with the rest fixed (the clip renderer), independent factors, a smooth encoder.  Does not need exact matches,
distinct footprints, or a linear encoder.  Width rule (fixed in advance): split-half.  G_k is positive semidefinite, so the mirror rule does not apply;
G1, G2 are estimated on independent halves of the base states and r_hat = #{eigenvalues of G_k > max(||G1 - G2||_op, 1e-6 * lambda_1)}.
python src/ --encoder checkpoints/lejepa_seed0.pt --out results/perturbation_baseline"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402  (all project folders on sys.path)
import clip_encoders as E                             # build / embedding for lejepa | ae | vae | random
import compare_dsreg_clips as K                       # encode, moment, share_pairs, NAMES (also puts the vendored dsreg code on sys.path)
import clips_continuous as C
import matched_pairs_core as core
import sieve_core as sc
from compare_dsreg_pickcube import probe_scores, haar
from control_shuffle import mlp_r2
from metrics import dense_r2
from world import sample_latents

CPU = torch.device("cpu")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")        # the encoder runs on the GPU when there is one; every latent draw and operator stays on the CPU
NAMES, N = K.NAMES, C.N_LATENT
# Pre-registered success criteria (fixed before any perturbation baseline result was seen), per encoder, on held-out states:
CRITERIA = dict(margin_over_nulls=0.20,    # mean fraction of ceiling (linear probe) of the true-width block must exceed BOTH nulls by this much
                leak_not_above_null=True,  # mean leakage must not exceed the random-direction null's
                rank_within_1_share=0.70)  # counted width within +-1 of the true width for at least this share of factors


# ---------- pure functions ----------
def fd_jacobian(h, z, U, delta):
    """(n, D, m): central differences of h(z) along the m columns of U (N x m, latent-space directions); U = identity columns gives coordinates."""
    return torch.stack([(h(z + delta * U[:, c]) - h(z - delta * U[:, c])) / (2 * delta) for c in range(U.shape[1])], -1)


def gram(J):
    """E[J J^T] over the leading axis, float64."""
    J = J.double().numpy()
    return np.einsum("ndm,nem->de", J, J) / len(J)


def split_half_rank(G, G1, G2, tol=1e-6):
    """Number of eigenvalues of G above the split-half noise level max(||G1 - G2||_op, tol * lambda_1)."""
    w = np.linalg.eigvalsh((G + G.T) / 2)[::-1]
    return int((w > max(np.linalg.norm(G1 - G2, 2), tol * w[0])).sum())


def overlap(A, B):
    """Mean squared cosine of the principal angles between the column spans of A and B (1 = same span, 0 = orthogonal)."""
    qa, qb = np.linalg.qr(A)[0], np.linalg.qr(B)[0]
    return float(np.linalg.norm(qa.T @ qb) ** 2 / min(qa.shape[1], qb.shape[1]))


def perturbation_baseline_block(h, z, U, delta):
    """(eigenvalues desc, eigenvectors, split-half rank) of G for the perturbation directions U, from base states z (even number)."""
    J = fd_jacobian(h, z, U, delta)
    G, half = gram(J), len(z) // 2
    w, V = core.eig_desc(G)
    return w, V, split_half_rank(G, gram(J[:half]), gram(J[half:]))


def verdict(res, c=CRITERIA, arm="perturbation_baseline_c", null="null_direction"):
    m = lambda arm, key: float(np.mean([res["factors"][f][arm]["linear"][key] for f in NAMES if res["factors"][f][arm]["linear"]["frac"] is not None]))
    checks = [("true-width block beats both nulls by >= %.2f (linear frac of ceiling)" % c["margin_over_nulls"],
               m(arm, "frac") - max(m(null, "frac"), m("random", "frac")) >= c["margin_over_nulls"],
               "%s %.2f, %s %.2f, random %.2f" % (arm, m(arm, "frac"), null, m(null, "frac"), m("random", "frac"))),
              ("leakage not above the random-direction null", m(arm, "leak") <= m(null, "leak"),
               "%s %.2f vs null %.2f" % (arm, m(arm, "leak"), m(null, "leak"))),
              ("counted width within +-1 of true for >= %.0f%% of factors" % (100 * c["rank_within_1_share"]),
               float(np.mean(np.abs(np.array(res["counted_width"]) - np.array(res["widths"])) <= 1)) >= c["rank_within_1_share"],
               "counted %s true %s" % (res["counted_width"], res["widths"]))]
    return checks


# ---------- run ----------
def run(a, s=0):
    """s = evaluation seed offset (0 reproduces the single-seed baseline); it moves every latent draw, never the encoder or the pre-registered settings."""
    ck = torch.load(a.encoder, map_location=CPU)
    kind = ck.get("kind", "lejepa")
    enc = E.build(kind, N, ck["seed"])
    enc.load_state_dict(ck["state"])
    emb = E.embedding(kind, enc, N).to(DEV)
    mean, W = ck["mean"], ck["W"]
    h = lambda z: (K.encode(lambda x: emb(x.to(DEV)).cpu(), z) - mean) @ W
    torch.manual_seed(1000 + ck["seed"] + s)
    g = np.random.default_rng(ck["seed"] + 5 + 100 * s)
    n_eval = 5000
    zb, z_tr, z_te = sample_latents(a.base, N, CPU), sample_latents(n_eval, N, CPU), sample_latents(n_eval, N, CPU)
    Zl = torch.cat([z_tr, z_te])
    Hl = h(Zl)
    Hn, Zn = Hl.double().numpy(), Zl.double().numpy()
    sp = dict(train=np.arange(n_eval), test=np.arange(n_eval, 2 * n_eval))
    gc = [C.FACTORS[f] for f in NAMES]
    widths = [len(C.FACTORS[f]) for f in NAMES]
    dense = dense_r2(z_te, Hl[n_eval:])
    ceil = dict(linear=sc._r2(Hn, Zn, gc, sp["train"], sp["test"], [N])[0], mlp=mlp_r2(Hn, Zn, gc, sp, epochs=a.mlp_epochs))
    B = np.linalg.lstsq(np.c_[Zn[sp["train"]], np.ones(n_eval)], Hn[sp["train"]], rcond=None)[0]   # h ~ A z + b ; A = B[:N].T (D x N)
    A = B[:N].T
    res = dict(encoder=a.encoder, kind=kind, seed=ck["seed"], eval_seed=s, steps=ck["steps"], widths=widths, names=NAMES, dense_r2=dense, delta=a.delta, base=a.base,
               ceiling={k: [float(x) for x in v] for k, v in ceil.items()}, criteria=CRITERIA, eigenvalues={}, counted_width=[], counted_width_matched_pairs=[],
               factors={}, sensitivity={})
    print(f"{kind} steps {ck['steps']}  dense R2(h->z) {dense:.3f}   ceilings linear {np.round(ceil['linear'], 2)} mlp {np.round(ceil['mlp'], 2)}", flush=True)
    za, zb2 = sample_latents(a.pairs, N, CPU), sample_latents(a.pairs, N, CPU)        # matched-pair matched pairs on the same encoder, for comparison
    Ha, M_full = h(za), K.moment(h(za), h(zb2))
    V_true, V_by_delta = {}, {d: {} for d in a.sens}
    for k, (f, m) in enumerate(zip(NAMES, widths)):
        idx = C.FACTORS[f]
        U = torch.eye(N)[:, idx]
        w, V, r = perturbation_baseline_block(h, zb, U, a.delta)
        res["eigenvalues"][f], res["counted_width"] = w.tolist(), res["counted_width"] + [r]
        V_true[f] = V[:, :m]
        Ur = torch.tensor(np.linalg.qr(g.standard_normal((N, m)))[0], dtype=torch.float32)
        _, Vn, _ = perturbation_baseline_block(h, zb, Ur, a.delta)
        Q = haar(N, g)[:, :m]
        wB, VB = core.eig_desc(core.isolate(M_full, K.moment(Ha, h(K.share_pairs(za, zb2, idx)))))
        res["counted_width_matched_pairs"].append(core.mirror_rank(wB))
        blocks = {"perturbation_baseline_auto": V[:, :max(r, 1)], "perturbation_baseline_c": V[:, :m], "matched_pairs_c": VB[:, :m], "null_direction": Vn[:, :m], "random": Q}
        res["factors"][f] = {nm: dict(width=int(Vb.shape[1]), overlap_with_linear_truth=overlap(Vb, A[:, idx]),
                                      **probe_scores(Hn @ Vb, Zn, gc, sp, k, ceil, a.mlp_epochs)) for nm, Vb in blocks.items()}
        for d in a.sens:
            wd, Vd, rd = perturbation_baseline_block(h, zb, U, d)
            V_by_delta[d][f] = Vd[:, :m]
            res["sensitivity"].setdefault(str(d), {})[f] = dict(counted_width=rd, overlap_with_primary=overlap(Vd[:, :m], V[:, :m]))
        print(f, "width counted", r, "true", m, "| lin frac J %.2f null_dir %.2f random %.2f | leak J %.2f" % tuple(
            [res["factors"][f][x]["linear"][y] or 0 for x, y in (("perturbation_baseline_c", "frac"), ("null_direction", "frac"), ("random", "frac"), ("perturbation_baseline_c", "leak"))]), flush=True)
    pairs = [(i, j) for i in range(len(NAMES)) for j in range(i + 1, len(NAMES))]
    res["cross_block_overlap"] = dict(max=float(max(overlap(V_true[NAMES[i]], V_true[NAMES[j]]) for i, j in pairs)),
                                      mean=float(np.mean([overlap(V_true[NAMES[i]], V_true[NAMES[j]]) for i, j in pairs])))
    res["verdict"] = [dict(check=c, passed=bool(ok), measured=v) for c, ok, v in verdict(res)]
    for x in res["verdict"]:
        print(("PASS" if x["passed"] else "FAIL"), x["check"], "|", x["measured"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=str(paths.CKPT / "lejepa_seed0.pt"))
    ap.add_argument("--base", type=int, default=4000)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--pairs", type=int, default=30000, help="pairs for the matched-pair matched pairs comparison arm")
    ap.add_argument("--sens", type=float, nargs="+", default=[0.02, 0.1])
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="evaluation seeds (latent draws); per-seed JSON goes to --out, the single-seed baseline files are not touched")
    ap.add_argument("--out", default=str(paths.RESULTS / "multiseed"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for sd in a.seeds:
        (out / f"perturbation_baseline_{Path(a.encoder).stem}_seed{sd}.json").write_text(json.dumps(run(a, sd)))


if __name__ == "__main__":
    main()
