"""Encoder panel for the experiments.  build(name) -> h(x): clips (B, 18, 24, 24) -> whitened (B, 7) float tensor (CPU).
Names: hand_a<dial> (hand-written pixel encoder, curvature dial a), or a checkpoint stem in checkpoints/ (lejepa_seed0_steps20000, ae_seed0_steps6000, random_seed0, ...)."""
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402
import torch
import clips_continuous as C
import hand_encoder as H
import lagband as L
import pretrained as P

N = C.N_LATENT


def build(name, device="cpu"):
    """h(x): clips on `device` -> whitened embeddings on `device` (h.device records it)."""
    if name.startswith("hand_a"):
        emb = H.make("B", float(name[len("hand_a"):]))
        mean, W = P.fit_whitening(emb, device, n=4000, r=N)
    else:
        emb, mean, W, *_ = L.load_encoder(str(paths.CKPT / f"{name}.pt"), device)
    mean, W = mean.to(device), W.to(device)
    h = lambda x: (emb(x.to(device)).to(device) - mean) @ W
    h.device = device
    return h


def embed_z(h, z, sigma=0.0, seed=0, bs=1000):
    """(..., 7) latents -> (..., D) whitened embeddings (CPU) of the rendered clips (+ Gaussian pixel noise sigma); rendering and encoding run on h.device."""
    dev = getattr(h, "device", "cpu")
    g, zf = torch.Generator(device=dev).manual_seed(seed), z.reshape(-1, N)
    def clip(zc):
        x = C.observe(zc.to(dev))
        return x + sigma * torch.randn(x.shape, generator=g, device=dev)
    with torch.no_grad():
        out = torch.cat([h(clip(zf[i:i + bs])).cpu() for i in range(0, len(zf), bs)])
    return out.reshape(*z.shape[:-1], -1)
