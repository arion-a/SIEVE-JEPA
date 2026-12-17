"""Trains (or builds) a clip encoder of kind lejepa | ae | vae | random and SAVES it (weights + whitening statistics) for perturbation_baseline.py.
The lejepa branch is the same as compare_dsreg_clips.py (same seeds, same order of random draws).
python train_clip_encoder.py --kind lejepa --seed 0 --steps 20000"""
import argparse, sys, time
from pathlib import Path
import torch

sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402  (all project folders on sys.path)
import clip_encoders as E
import clips_continuous as C
from dsreg import whiten
from world import sample_latents

CPU = torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="lejepa", choices=E.KINDS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None, help="default 3e-3 for lejepa, 1e-3 for ae / vae")
    ap.add_argument("--out", default=str(paths.CKPT))
    a = ap.parse_args()
    N, t0, log = C.N_LATENT, time.time(), []
    lr = a.lr or (3e-3 if a.kind == "lejepa" else 1e-3)
    torch.manual_seed(a.seed)
    enc = E.build(a.kind, N, a.seed)
    if a.kind == "lejepa":
        z_ev = sample_latents(5000, N, CPU)                       # same order of draws as compare_dsreg_clips.run
        log = E.train_lejepa(enc, C.observe, z_ev, C.observe(z_ev), N=N, rho=0.95, lamb=0.01, steps=a.steps, batch_size=a.batch, lr=lr, log_every=500)
    elif a.kind in ("ae", "vae"):
        log = E.train_recon(a.kind, enc, N, a.steps, a.batch, lr)
    steps = 0 if a.kind == "random" else a.steps
    emb = E.embedding(a.kind, enc, N)
    _, mean, W = whiten(E.K.encode(emb, sample_latents(5000, N, CPU)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.kind}_seed{a.seed}.pt" if a.kind == "random" or (a.kind == "lejepa" and a.steps == 6000) else out / f"{a.kind}_seed{a.seed}_steps{a.steps}.pt"
    torch.save(dict(kind=a.kind, state=enc.state_dict(), mean=mean, W=W, seed=a.seed, steps=steps, lr=lr, train_log=log[-5:], seconds=time.time() - t0), f)
    print("saved", f, "seconds", round(time.time() - t0), "last log", log[-1] if log else None)


if __name__ == "__main__":
    main()
