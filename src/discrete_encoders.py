"""Encoders for the matched-pairs benchmark: random-init CNN, conv autoencoder, beta-VAE, LeJEPA (SIGReg), frozen DINOv2-small.
All CNN encoders share one backbone (4 stride-2 convs + linear -> D=64). Encoders are trained on TRAIN-split images only.
Training time is small by design (STEPS) -- see README for what that implies."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_EMB = 64
# LeJEPA 'temporal' persistence per factor (prob. the factor is unchanged between the two views) comes from the Layout (lay.rho).


def conv_enc(out, side=64):
    return nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                         nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
                         nn.Flatten(), nn.Linear(256 * (side // 16) ** 2, out))


def conv_dec(d, side=64):
    s = side // 16
    return nn.Sequential(nn.Linear(d, 256 * s * s), nn.ReLU(), nn.Unflatten(1, (256, s, s)),
                         nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
                         nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())


class SIGReg(nn.Module):  # same estimator as synthetic/world_and_encoder/lejepa.py (sliced characteristic function)
    def __init__(self, knots=17, slices=256, t_max=3.0):
        super().__init__()
        self.slices = slices
        t = torch.linspace(0, t_max, knots)
        dt = t_max / (knots - 1)
        q = torch.full((knots,), 2 * dt)
        q[[0, -1]] = dt
        self.register_buffer("t", t)
        self.register_buffer("target", torch.exp(-0.5 * t.square()))
        self.register_buffer("w", q * torch.exp(-0.5 * t.square()))

    def forward(self, h):
        dirs = F.normalize(torch.randn(h.shape[1], self.slices, device=h.device), dim=0)
        p = (h @ dirs).unsqueeze(-1) * self.t
        err = (p.cos().mean(0) - self.target).square() + p.sin().mean(0).square()
        return (err @ self.w).mean() * len(h)


def to_x(imgs, idx):
    return imgs[idx].permute(0, 3, 1, 2).float() / 255.0


def neighbour_codes(codes, lay, gen):
    """Second LeJEPA view: each factor stays with prob lay.rho, else moves one step (circular: +-1 mod n, ordinal: +-1 reflected
    at the ends, nominal: uniform different class). Analogue of the synthetic world's temporal OU views."""
    new = codes.clone()
    for ax, f in enumerate(lay.axes):
        n, kind = lay.dims[ax], lay.kinds[f]
        move = torch.rand(len(codes), device=codes.device, generator=gen) > lay.rho[f]
        if kind == "nominal":
            step = torch.randint(1, n, (len(codes),), device=codes.device, generator=gen)
            cand = (codes[:, ax] + step) % n
        else:
            sgn = torch.randint(0, 2, (len(codes),), device=codes.device, generator=gen) * 2 - 1
            cand = codes[:, ax] + sgn
            if kind == "circular":
                cand = cand % n
            else:
                cand = torch.where((cand < 0) | (cand >= n), codes[:, ax] - sgn, cand)
        new[:, ax] = torch.where(move, cand, codes[:, ax])
    return new


def lr_scale(step, steps):
    """constant for the first half, cosine decay to 0 in the second half."""
    h = steps // 2
    return 1.0 if step < h else 0.5 * (1 + math.cos(math.pi * (step - h) / max(steps - h, 1)))


def loss_fn(kind, enc, dec, sig, x_a, x_b):
    """Training loss per encoder kind. x_b is the second view (LeJEPA only)."""
    if kind == "lejepa":
        h = enc(torch.cat([x_a, x_b])).reshape(2, len(x_a), -1)
        return 0.95 * (h.mean(0) - h).square().mean() + 0.05 * sig(h.flatten(0, 1))
    if kind == "ae":
        return F.mse_loss(dec(enc(x_a)), x_a, reduction="sum") / len(x_a)
    mu, logv = enc(x_a).chunk(2, 1)  # beta-VAE, beta = 4
    z = mu + torch.randn_like(mu) * (0.5 * logv).exp()
    kl = -0.5 * (1 + logv - mu.square() - logv.exp()).sum() / len(x_a)
    return F.mse_loss(dec(z), x_a, reduction="sum") / len(x_a) + 4.0 * kl


def train_encoder(kind, imgs, codes, lay, train_idx, seed, steps, device, bs=256, log=print):
    """Imperative training boundary. Returns a callable batch -> embedding (eval mode); kind in {random, ae, vae, lejepa}."""
    torch.manual_seed(seed)
    side = imgs.shape[1]
    enc = conv_enc(D_EMB * (2 if kind == "vae" else 1), side).to(device)
    if kind != "random":
        dec = conv_dec(D_EMB, side).to(device) if kind in ("ae", "vae") else None
        sig = SIGReg().to(device) if kind == "lejepa" else None
        base = 5e-4 if kind == "lejepa" else 1e-3
        opt = torch.optim.AdamW(list(enc.parameters()) + (list(dec.parameters()) if dec else []), lr=base,
                                weight_decay=1e-4 if kind == "lejepa" else 0)
        tr, gen = torch.as_tensor(train_idx, device=device), torch.Generator(device=device)
        gen.manual_seed(seed)
        strides = torch.as_tensor(np.cumprod((list(lay.dims[1:]) + [1])[::-1])[::-1].copy(), device=device)
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = base * lr_scale(step, steps)
            a = tr[torch.randint(0, len(tr), (bs,), device=device, generator=gen)]
            b = (neighbour_codes(codes[a], lay, gen) * strides).sum(1) if kind == "lejepa" else None
            loss = loss_fn(kind, enc, dec, sig, to_x(imgs, a), to_x(imgs, b) if b is not None else None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 1000 == 0 or step == steps - 1:
                log(f"   [{kind} seed{seed}] step {step} loss {loss.item():.4f}")
    enc.eval()
    return (lambda x: enc(x).chunk(2, 1)[0]) if kind == "vae" else enc


@torch.no_grad()
def embed(fn, imgs, device, bs=4096):
    out = []
    for s in range(0, len(imgs), bs):
        x = torch.as_tensor(np.asarray(imgs[s:s + bs]), device=device).permute(0, 3, 1, 2).float() / 255.0
        out.append(fn(x).float().cpu())
    return torch.cat(out).numpy()


def dino_fn(device):
    """Frozen DINOv2-small (HF 'facebook/dinov2-small'); input upsampled 64->112 (8x8 patches), output CLS (384-d)."""
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-small").to(device).half().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def fn(x):
        x = F.interpolate(x, size=112, mode="bilinear", align_corners=False)
        return m(pixel_values=((x - mean) / std).half()).pooler_output
    return fn
