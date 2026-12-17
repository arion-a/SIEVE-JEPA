"""Does the lag-band method separate factors when the embedding is a known function of the latents?  h = whiten((1-a) z A + a tanh(z B) C), a = nonlinearity strength.
a = 0: linear mixing by a random matrix (the method must recover the blocks exactly, else the code is wrong); a -> 1: increasingly nonlinear mixing, the regime of a frozen pretrained encoder.
python src/lagband_synthetic.py --out results/multiseed/lagband_synthetic.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402
import lagband as L
import clips_continuous as C
import clips_dynamic as D

DIM, R = 96, 32


def embedding(alpha, seed):
    """z (..., 7) -> (..., DIM): linear mix blended with a random one-hidden-layer tanh map."""
    g = np.random.default_rng(seed)
    A, B, W = g.normal(size=(7, DIM)), g.normal(size=(7, DIM)) / 2, g.normal(size=(DIM, DIM)) / np.sqrt(DIM)
    return lambda z: (1 - alpha) * z @ A + alpha * np.tanh(z @ B) @ W


def whiten(f, seed, n=20000, r=R):
    """PCA-whitening to r directions fitted on iid latent draws (the recipe used for the pretrained encoders)."""
    E = f(np.random.default_rng(seed).normal(size=(n, 7)))
    mean = E.mean(0)
    w, V = np.linalg.eigh(np.cov((E - mean).T))
    return lambda z: (f(z) - mean) @ (V[:, ::-1][:, :r] / np.sqrt(w[::-1][:r]))


def run(alpha, setting, seed, seqs=160, seqs_test=64, T=512):
    h = whiten(embedding(alpha, 1000 + seed), 2000 + seed)
    zA, zB = (D.simulate(setting, n, T, s + seed).double().numpy() for n, s in ((seqs, 100), (seqs_test, 200)))
    HA, HB = h(zA), h(zB)
    widths, pred = [len(C.FACTORS[f]) for f in L.NAMES], [D.predicted_band(setting, C.FACTORS[f]) for f in L.NAMES]
    flat = lambda x, s: x[:, ::s].reshape(-1, x.shape[-1])
    res = L.evaluate(HA, zA, flat(HA, 8), flat(zA, 8), flat(HB, 16), flat(zB, 16), widths, pred, seed)
    ok = [f for f in L.NAMES if res["factors"][f]["predicted"]["frac"] is not None]
    m = lambda arm, k="frac": float(np.mean([res["factors"][f][arm][k] for f in ok]))
    match = float(np.mean([int(np.argmax(res["factors"][f]["frac_by_band"])) == res["factors"][f]["predicted_band"] for f in ok]))
    return dict(alpha=alpha, setting=setting, seed=seed, **{a: m(a) for a in ("predicted", "shuffled", "random", "variance")}, leak=m("predicted", "leak"), match=match)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--settings", nargs="+", default=["base", "equal"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=str(paths.RESULTS / "multiseed" / "lagband_synthetic.json"))
    a = ap.parse_args()
    rows = []
    for al in a.alphas:
        for st in a.settings:
            r = [run(al, st, s) for s in a.seeds]
            rows += r
            print("alpha %.2f %-5s " % (al, st) + " ".join("%s %.2f" % (k, np.mean([x[k] for x in r])) for k in ("predicted", "shuffled", "random", "variance", "leak", "match")), flush=True)
    Path(a.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
