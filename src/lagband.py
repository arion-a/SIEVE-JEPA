"""Lag-band (time-scale) structure function.  For frame embeddings h(t) (whitened) in sequences,
    M_tau = E[(h(t+tau) - h(t))(h(t+tau) - h(t))^T]   (same sequence),   M_inf = same with frames from different sequences,
    Band_i = M_(lag_i) - M_(lag_(i-1)),  M_0 = 0,  last band = M_inf - M_(lag_max).
A factor with persistence acf_k(tau) contributes 2 Var_k (acf_k(lag_(i-1)) - acf_k(lag_i)) to Band_i, so it dominates the band holding its half-life.
Block of factor k (width m_k known) = top-m_k eigenvectors of its PRE-REGISTERED band (first lag with expected latent acf < 0.5); all bands are scored and reported.
Nulls: shuffled ladder (partner frames from another sequence), Haar-random subspace, variance (top-m eigenvectors of M_inf: what the largest-variance directions decode with no band information).  Probe: ridge, own R2 / ceiling (fraction), leakage = max R2 on other factors.
python src/ --encoder checkpoints/lejepa_seed0_steps20000.pt --setting base --sigma 0 --out results/v1"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402  (all project folders on sys.path)
import clip_encoders as E
import pretrained as P
import compare_dsreg_clips as K
import clips_continuous as C
import clips_dynamic as D
import clips_hires as H
import matched_pairs_core as core
import sieve_core as sc
from compare_dsreg_pickcube import haar

CPU, NAMES, N = torch.device("cpu"), K.NAMES, C.N_LATENT
# Pre-registered success criteria (fixed before any result), per encoder, over factors with linear ceiling >= 0.10:
CRITERIA = dict(margin_over_nulls=0.20,     # mean frac of the predicted-band block exceeds BOTH nulls (shuffled, random) by this much
                leak_not_above_null=True,   # mean leakage <= the shuffled null's
                band_match_share=0.70)      # share of factors whose best-scoring band is the predicted band


# ---------- pure functions ----------
def moment(d):
    d = d.reshape(-1, d.shape[-1])
    return d.T @ d / len(d)


def lag_moment(H, tau, shift=0):
    """M_tau for H (n, T, D); shift = 1 pairs each frame with the frame tau later in the NEXT sequence (shuffled null: no temporal link)."""
    return moment(np.roll(H, -shift, 0)[:, tau:] - H[:, :H.shape[1] - tau])


def full_moment(H, n_pairs, rng):
    """M_inf: frames drawn independently from different sequences."""
    n, T = H.shape[:2]
    i = rng.integers(n, size=n_pairs)
    j = (i + 1 + rng.integers(n - 1, size=n_pairs)) % n
    return moment(H[i, rng.integers(T, size=n_pairs)] - H[j, rng.integers(T, size=n_pairs)])


def ladder(H, M_inf, shift=0, lags=D.LAGS):
    """Band operators, len(lags) + 1 of them: (0, l_0], (l_0, l_1], ..., (l_last, inf)."""
    Ms = [np.zeros_like(M_inf)] + [lag_moment(H, t, shift) for t in lags] + [M_inf]
    return [b - a for a, b in zip(Ms, Ms[1:])]


def top(S, m):
    w, V = core.eig_desc(S)
    return w, V[:, :m]


def lin_scores(X, Z, gc, sp, k, ceil):
    """Linear probe of the columns X: own R2, fraction of ceiling (None if ceiling < 0.10), max leakage to other factors."""
    g = sc._r2(X, Z, gc, sp["train"], sp["test"], [X.shape[1]])[0]
    return dict(own=float(g[k]), frac=float(g[k] / ceil[k]) if ceil[k] >= 0.10 else None, leak=float(np.delete(g, k).max()))


def verdict(res, c=CRITERIA):
    ok = [f for f in NAMES if res["factors"][f]["predicted"]["frac"] is not None]
    m = lambda arm, key: float(np.mean([res["factors"][f][arm][key] for f in ok]))
    match = np.mean([int(np.argmax(res["factors"][f]["frac_by_band"])) == res["factors"][f]["predicted_band"] for f in ok])
    return [("predicted-band block beats both nulls by >= %.2f (frac of ceiling)" % c["margin_over_nulls"],
             m("predicted", "frac") - max(m("shuffled", "frac"), m("random", "frac")) >= c["margin_over_nulls"],
             "band %.2f, shuffled %.2f, random %.2f" % (m("predicted", "frac"), m("shuffled", "frac"), m("random", "frac"))),
            ("leakage not above the shuffled null", m("predicted", "leak") <= m("shuffled", "leak"),
             "band %.2f vs shuffled %.2f" % (m("predicted", "leak"), m("shuffled", "leak"))),
            ("best band == predicted band for >= %.0f%% of factors" % (100 * c["band_match_share"]), bool(match >= c["band_match_share"]), "share %.2f" % match)]


def evaluate(H_a, Z_a, H_p, Z_p, H_t, Z_t, widths, bands_pred, seed, n_pairs=200000):
    """Everything downstream of the embeddings.  H_a, Z_a: (n, T, .) sequences the moments come from; H_p/Z_p, H_t/Z_t: (n, .) probe train / test frames."""
    rng, g = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    M_inf = full_moment(H_a, n_pairs, rng)
    true, shuf = ladder(H_a, M_inf), ladder(H_a, M_inf, shift=1)
    Hn, Zn = np.concatenate([H_p, H_t]), np.concatenate([Z_p, Z_t])
    sp = dict(train=np.arange(len(H_p)), test=np.arange(len(H_p), len(Hn)))
    gc = [C.FACTORS[f] for f in NAMES]
    ceil = sc._r2(Hn, Zn, gc, sp["train"], sp["test"], [Hn.shape[1]])[0]
    out = dict(ceiling=[float(x) for x in ceil], factors={}, M_inf_trace=float(np.trace(M_inf)))
    for k, (f, m, b) in enumerate(zip(NAMES, widths, bands_pred)):
        score = lambda V: lin_scores(Hn @ V, Zn, gc, sp, k, ceil)
        w, V = top(true[b], m)
        by_band = [score(top(S, m)[1]) for S in true]
        out["factors"][f] = dict(width=m, predicted_band=b, predicted=score(V), shuffled=score(top(shuf[b], m)[1]), random=score(haar(Hn.shape[1], g)[:, :m]), variance=score(top(M_inf, m)[1]),
                                 frac_by_band=[s["frac"] if s["frac"] is not None else 0.0 for s in by_band], counted_width=core.mirror_rank(w),
                                 band_eigenvalues=w.tolist())
    return out


# ---------- run ----------
def embed(emb, z, sigma, seed, device="cpu", bs=2000, observe=C.observe):
    """(n, T, 7) latents -> (n, T, D) embeddings of the clips, rendered on `device`, optional Gaussian pixel noise sigma."""
    g, zf = torch.Generator(device=device).manual_seed(seed), z.reshape(-1, N)
    def clip(zc):
        x = observe(zc.to(device))
        return x + sigma * torch.randn(x.shape, generator=g, device=device)
    with torch.no_grad():
        out = torch.cat([emb(clip(zf[i:i + bs])) for i in range(0, len(zf), bs)])
    return out.reshape(*z.shape[:2], -1)


def load_encoder(name, device, observe=C.observe, bs=500):
    """(emb, mean, W, kind, seed, steps): a trained checkpoint (*.pt, 7-dim embedding) or a frozen pretrained encoder (dino_s | dino_b | vjepa, whitened to R directions)."""
    if name.endswith(".pt"):
        ck = torch.load(name, map_location=CPU)
        kind = ck.get("kind", "lejepa")
        enc = E.build(kind, N, ck["seed"])
        enc.load_state_dict(ck["state"])
        net = E.embedding(kind, enc, N).to(device)
        return (lambda x: net(x.to(device)).cpu()), ck["mean"], ck["W"], kind, ck["seed"], ck["steps"]
    emb = P.build(name, device)
    return (emb, *P.fit_whitening(emb, device, observe=observe, bs=bs), name, 0, 0)


def run(a, s=0):
    """s = evaluation seed offset (0 reproduces the baseline): moves the simulated sequences, the embedding noise and the pair sampling."""
    px = getattr(a, "res", 0)       # 0: the 24-px clips upsampled by the encoder (baseline); else render natively at res x res (pretrained encoders only)
    observe, bs = ((lambda z: H.observe(z, px)), 100) if px else (C.observe, 2000)
    if px:
        P.RES.update(dino=px, vjepa=px)
    emb, mean, W, kind, seed, steps = load_encoder(a.encoder, a.device, observe, bs)
    seed = seed + s
    h = lambda x: ((x - mean) @ W).double().numpy()
    zA, zB = D.simulate(a.setting, a.seqs, a.T, 100 + seed), D.simulate(a.setting, a.seqs_test, a.T, 200 + seed)
    HA, HB = h(embed(emb, zA, a.sigma, 1 + s, a.device, bs, observe)), h(embed(emb, zB, a.sigma, 2 + s, a.device, bs, observe))
    widths, pred = [len(C.FACTORS[f]) for f in NAMES], [D.predicted_band(a.setting, C.FACTORS[f]) for f in NAMES]
    flat = lambda x, s: x[:, ::s].reshape(-1, x.shape[-1])
    res = evaluate(HA, zA.double().numpy(), flat(HA, 8), flat(zA.double().numpy(), 8), flat(HB, 16), flat(zB.double().numpy(), 16), widths, pred, seed)
    res.update(res=px, eval_seed=s, encoder=a.encoder, kind=kind, steps=steps, setting=a.setting, sigma=a.sigma, T=a.T, seqs=a.seqs, lags=list(D.LAGS), criteria=CRITERIA,
               acf={f: [D.acf(zA, t, C.FACTORS[f]) for t in D.LAGS] for f in NAMES}, corr_position_velocity=float(np.corrcoef(zA[..., 0].flatten(), zA[..., 2].flatten())[0, 1]))
    res["verdict"] = [dict(check=c, passed=bool(ok), measured=v) for c, ok, v in verdict(res)]
    print(kind, steps, a.setting, "sigma", a.sigma, "ceil", np.round(res["ceiling"], 2), "pred bands", pred, flush=True)
    for x in res["verdict"]:
        print(("PASS" if x["passed"] else "FAIL"), x["check"], "|", x["measured"], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, help="path to a checkpoint (*.pt) or a pretrained name: dino_s | dino_b | vjepa")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--setting", choices=list(D.SETTINGS), default="base")
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--seqs", type=int, default=160)
    ap.add_argument("--seqs-test", type=int, default=64)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--res", type=int, default=0, help="0: baseline 24-px clips upsampled by the encoder; else render natively at this many pixels (pretrained encoders only; files get a _res<N> tag)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="evaluation seeds (sequences, noise, pairs); per-seed JSON goes to --out, results/v1 baselines are not touched")
    ap.add_argument("--out", default=str(paths.RESULTS / "multiseed"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for sd in a.seeds:
        (out / f"v1_{Path(a.encoder).stem}_{a.setting}_s{a.sigma}{f'_res{a.res}' if a.res else ''}_seed{sd}.json").write_text(json.dumps(run(a, sd)))


if __name__ == "__main__":
    main()
