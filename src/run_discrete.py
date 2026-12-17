"""matched pairs (isolated main-effect operator, automatic rank) on a full-grid dataset, several encoders, GPU.
Uses run_shapes3d.run_variant and sieve_core on whitened embeddings.
python run_discrete.py --cache <dir> --out <dir> --encoders random ae vae lejepa dino vjepa --seeds 0 1 2"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def embeddings(data, enc, seed, images, lay, codes, sp, out, steps, vres, log):
    f = out / "emb" / f"{data}_{enc}_seed{seed}.npy"
    if f.exists():
        log("reused", f)
        return np.load(f)
    import torch
    import discrete_encoders as E
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if enc == "vjepa":
        from vjepa_encoder import vjepa_fn
        fn = vjepa_fn(dev, res=vres)
    elif enc == "dino":
        fn = E.dino_fn(dev)
    else:
        fn = E.train_encoder(enc, torch.as_tensor(np.asarray(images), device=dev), torch.as_tensor(codes, device=dev), lay, sp["train"], seed, steps, dev, log=log)
    Z = E.embed(fn, images, dev, bs=256 if enc == "vjepa" else 4096)
    np.save(f, Z)
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pickcube", choices=["pickcube", "shapes3d", "fake"])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--encoders", nargs="+", default=["ae"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--pairs", type=int, nargs="+", default=[120000])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--vjepa-res", type=int, default=224)
    ap.add_argument("--rmax", type=int, default=128, help="largest block rank evaluated (capped at the embedding dimension)")
    ap.add_argument("--delta", type=float, default=0.05)
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    import data as H_data
    import sieve_core as sc
    import run_shapes3d as run
    sv = load_module("sieve_copy", HERE / "vendor_copy" / "sieve_copy.py")
    zca = load_module("whitening_copy", HERE / "vendor_copy" / "whitening_copy.py").ZCAWhitening
    out = Path(a.out)
    (out / "emb").mkdir(parents=True, exist_ok=True)
    images, lay, codes = H_data.load(a.data, a.cache)
    sp = sc.make_splits(len(codes))
    Y, groups = sc.build_targets(codes, lay)
    for enc in a.encoders:
        for seed in a.seeds:
            t0 = time.time()
            log = lambda *s: print(f"[{enc} s{seed} {time.time() - t0:6.0f}s]", *s, flush=True)
            Z0 = embeddings(a.data, enc, seed, images, lay, codes, sp, out, a.steps, a.vjepa_res, log).astype(np.float64)
            sc.RMAX = min(a.rmax, Z0.shape[1])
            log("embeddings", Z0.shape, "rmax", sc.RMAX)
            Z = sc.preprocess(Z0, sp["train"], "white", zca)
            v = run.run_variant(sc, sv, Z, lay, Y, groups, sp, seed, a.pairs, a.draws, a.delta, log)
            res = dict(encoder=enc, seed=seed, data=a.data, D=int(Z0.shape[1]), rmax=sc.RMAX, pairs=a.pairs, draws=a.draws, order=list(lay.order),
                       dims=list(lay.dims), thetas=run.THETAS, variants={"white": v})
            (out / f"{a.data}_{enc}_seed{seed}.json").write_text(json.dumps(res))
            log("wrote")


if __name__ == "__main__":
    main()
