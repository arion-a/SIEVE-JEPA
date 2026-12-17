"""matched pairs on Shapes3D on a full-grid dataset.  Functional style: pure helpers + one main().
Pre-fixed rules (none tuned): r_mirror , r_cert (Bernstein floor), theta profile over THETAS (all reported).
Usage: python run_shapes3d.py --cache <dir> --encoders ae vae ... --seeds 0 1 2 --out <dir> [--emb-dir <dir>]
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402
import matched_pairs_core as core

HERE = Path(__file__).resolve().parent
THETAS = [0.5, 0.25, 0.1, 0.05, 0.01]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recovery_at(r, ct, k, others, ceiling_test, rmax):
    """own R2 / leakage / fraction-of-ceiling for the top-r eigenvectors (ct rows are r = 1..rmax). r is capped at rmax and flagged."""
    if r < 1:
        return dict(r=r, capped=False, own=None, leak=None, frac=None)
    rc = min(r, rmax)
    own, leak = float(ct[rc - 1, k]), float(ct[rc - 1, others].max())
    return dict(r=r, capped=r > rmax, own=own, leak=leak, frac=None if ceiling_test < 0.10 else own / ceiling_test)


def design_report(sc, S, eps, Z, Y, gc, sp, ceil, k, name, n_factors):
    """Everything reported for one block (one S_k estimate): spectrum, rank counts, probe recovery."""
    w, V = core.eig_desc(S)
    rl = list(range(1, sc.RMAX + 1))
    X = Z @ V[:, : sc.RMAX]
    cv = sc._r2(X, Y, gc, sp["fit"], sp["val"], rl)
    ct = sc._r2(X, Y, gc, sp["train"], sp["test"], rl)
    others = [j for j in range(n_factors) if j != k]
    label = sc.block_summary(cv[:, k], cv[:, others].max(1), ct[:, k], ct[:, others].max(1), ceil["val"][name], ceil["test"][name])
    r_mir, r_cert = core.mirror_rank(w), core.floor_rank(w, eps)
    c = ceil["test"][name]
    return dict(top=w[:20].tolist(), lam_min=float(w[-1]), eps=float(eps), r_mirror=r_mir, r_cert=r_cert, n_neg=int((w < 0).sum()),
                at_mirror=recovery_at(r_mir, ct, k, others, c, sc.RMAX), at_cert=recovery_at(r_cert, ct, k, others, c, sc.RMAX),
                label_rule=dict(selected_r=label["selected_r"], frac_sel=label["frac_sel"], leak_sel=label["leak_sel"]))


def run_variant(sc, sv, Z, lay, Y, groups, sp, enc_seed, pairs_list, draws, delta, log):
    n_f, D = len(lay.order), Z.shape[1]
    gc = [groups[f] for f in lay.order]
    ceil = sc.ceiling(Z, Y, groups, sp, lay)
    ladder_exact = sc.signed_diffs(sc.exact_moments(Z, lay))
    R2 = core.range_bound_sq(Z[sp["train"]])
    ell = float(np.log(2 * D * (n_f + 1) / delta))
    exact = {}
    for k, f in enumerate(lay.order, 1):
        wB, _ = core.eig_desc(core.exact_main_effect(Z, lay.dims, lay.axes.index(f)))
        wA, _ = core.eig_desc(ladder_exact[k])
        exact[f] = dict(L_minus_1=int(lay.dims[lay.axes.index(f)] - 1), B_top=wB[:20].tolist(), B_nonzero=core.nonzero_rank(wB),
                        B_profile=core.theta_profile(wB, THETAS), A_top=wA[:20].tolist(), A_profile=core.theta_profile(wA, THETAS),
                        A_nonzero=core.nonzero_rank(wA))
    train_rows, train_mask = sp["train"], sp["train_mask"]
    runs = {}
    for ni, n in enumerate(pairs_list):
        for d in range(draws):
            rng = np.random.default_rng(1000 * enc_seed + 10 * d + ni)
            M_full = core.second_moment(Z, core.full_pairs(train_rows, n, rng))
            M_frz = [core.second_moment(Z, core.frozen_pairs(lay.dims, lay.axes.index(f), train_mask, n, rng)) for f in lay.order]
            M_lad = sv.difference_moments(Z, {k: sc.make_pairs(lay, train_mask, k, n, rng) for k in range(1, n_f + 1)})
            S_A = sv.signed_moment_differences(M_lad)
            e_full = core.bernstein_floor(M_full, n, R2, ell)
            e_lad = {k: core.bernstein_floor(M_lad[k], n, R2, ell) for k in M_lad}
            runs[f"n{n}_draw{d}"] = {
                f: dict(B=design_report(sc, core.isolate(M_full, M_frz[k - 1]), e_full + core.bernstein_floor(M_frz[k - 1], n, R2, ell),
                                        Z, Y, gc, sp, ceil, k - 1, f, n_f),
                        A=design_report(sc, S_A[k], e_lad[k] + (e_lad[k - 1] if k > 1 else 0.0), Z, Y, gc, sp, ceil, k - 1, f, n_f))
                for k, f in enumerate(lay.order, 1)}
            log("n", n, "draw", d, "done")
    return dict(ceiling=ceil, R2=R2, exact=exact, runs=runs)


def embeddings_for(args, enc, seed, images, lay, codes, sp, out, log):
    name = f"{args.data}_{enc}_seed{seed}"
    candidates = ([Path(args.emb_dir) / f"{name}.npy"] if args.emb_dir else []) + [out / "emb" / f"{name}.npy"]
    found = next((c for c in candidates if c.exists()), None)
    if found is not None:
        log("reused", found)
        return np.load(found)
    import torch
    import discrete_encoders as E
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fn = E.dino_fn(dev) if enc == "dino" else E.train_encoder(
        enc, torch.as_tensor(np.asarray(images), device=dev), torch.as_tensor(codes, device=dev), lay, sp["train"], seed, args.steps, dev, log=log)
    Z0 = E.embed(fn, images, dev)
    np.save(out / "emb" / f"{name}.npy", Z0)
    return Z0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vendor", default=str(HERE / "vendor_copy"))
    ap.add_argument("--encoders", nargs="+", default=["ae"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--data", default="shapes3d", choices=["shapes3d", "fake"])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results_matched_pairs")
    ap.add_argument("--emb-dir", default=None)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--pairs", type=int, nargs="+", default=[6000, 120000])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--variants", nargs="+", default=["nowhite", "white"])
    args = ap.parse_args()
    sys.dont_write_bytecode = True
    import data as H_data
    import sieve_core as sc
    sv = load_module("sieve_copy", Path(args.vendor) / "sieve_copy.py")            # byte-identical copy of the original sieve.py
    zca = load_module("whitening_copy", Path(args.vendor) / "whitening_copy.py").ZCAWhitening
    out = Path(args.out)
    (out / "emb").mkdir(parents=True, exist_ok=True)
    images, lay, codes = H_data.load(args.data, args.cache)
    sp = sc.make_splits(len(codes))
    Y, groups = sc.build_targets(codes, lay)
    for enc in args.encoders:
        for seed in args.seeds:
            t0 = time.time()
            log = lambda *s: print(f"[{enc} s{seed} {time.time() - t0:6.0f}s]", *s, flush=True)
            Z0 = embeddings_for(args, enc, seed, images, lay, codes, sp, out, log).astype(np.float64)
            log("embeddings", Z0.shape)
            variants = {v: run_variant(sc, sv, sc.preprocess(Z0, sp["train"], v, zca), lay, Y, groups, sp, seed, args.pairs, args.draws, args.delta, log)
                        for v in args.variants}
            res = dict(encoder=enc, seed=seed, data=args.data, D=int(Z0.shape[1]), pairs=args.pairs, draws=args.draws, thetas=THETAS, variants=variants)
            (out / f"{args.data}_{enc}_seed{seed}.json").write_text(json.dumps(res))
            log("wrote")


if __name__ == "__main__":
    main()
