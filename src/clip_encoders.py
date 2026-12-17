"""Encoders for the continuous clips (clips_continuous.py): LeJEPA (vendored loss), autoencoder, beta-VAE, untrained CNN.  All share the CNN backbone of
compare_dsreg_clips.make_cnn and have an N = 7 dimensional embedding (the beta-VAE embedding is the posterior mean).  Latents are drawn fresh every step."""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
import compare_dsreg_clips as K            # make_cnn, encode (puts the vendored dsreg code on sys.path)
import clips_continuous as C
from lejepa import lr_at, train_encoder as train_lejepa
from world import sample_latents

KINDS = ("lejepa", "ae", "vae", "random")


class Slice(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x[..., :self.n]


def make_decoder(N, w=32):
    s = C.S // 8
    return nn.Sequential(nn.Linear(N, 256), nn.GELU(), nn.Linear(256, 4 * w * s * s), nn.GELU(), nn.Unflatten(1, (4 * w, s, s)),
                         nn.ConvTranspose2d(4 * w, 2 * w, 4, 2, 1), nn.GELU(), nn.ConvTranspose2d(2 * w, w, 4, 2, 1), nn.GELU(),
                         nn.ConvTranspose2d(w, 3 * C.T, 4, 2, 1), nn.Sigmoid())


def build(kind, N, seed):
    return K.make_cnn(2 * N if kind == "vae" else N, 77777 + seed)


def embedding(kind, enc, N):
    return (nn.Sequential(enc, Slice(N)) if kind == "vae" else enc).eval()


def train_recon(kind, enc, N, steps, batch, lr, beta=4.0, log_every=500):
    """Autoencoder (squared error summed over pixels) or beta-VAE (+ beta * KL), trained on fresh Gaussian latents rendered by the simulator."""
    dec = make_decoder(N)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    log = []
    for step in range(steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr)
        x = C.observe(sample_latents(batch, N, torch.device("cpu")))
        out = enc(x)
        if kind == "vae":
            mu, logv = out.chunk(2, 1)
            out = mu + torch.randn_like(mu) * (0.5 * logv).exp()
            kl = -0.5 * (1 + logv - mu.square() - logv.exp()).sum() / batch
        else:
            kl = 0.0
        loss = (dec(out) - x).square().sum() / batch + beta * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0:
            log.append(dict(step=step, loss=float(loss)))
            print(f"  [{kind}] step {step:5d} loss {float(loss):.3f}", flush=True)
    return log
