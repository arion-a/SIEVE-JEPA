"""Hand-written encoder h(x): clips (B, 3T, S, S) -> (B, 7), built from explicit pixel operations (no learning), then rotated and bent by a curvature dial.
  features(x) -> 7 estimates in latent-coordinate order [pos_x, pos_y, vel_x, vel_y, radius, colour, background] of the SIMULATOR'S physical parameters:
     background b : median of the border pixels                       disc mask alpha : |pixel - b| summed over channels, divided by its per-frame maximum
     radius       : sqrt(sum alpha / pi)  (mean over frames)           colour c         : alpha^4-weighted mean of the red channel
     position     : alpha-weighted centroid, mean over frames minus (T-1)/2 * velocity (= position at frame 0)          velocity         : Lucas-Kanade flow (flow_velocity.lk_velocity)
  to_latent(f)   -> inverse of the renderer's squashing (logit), so tier B coordinates are ~ the latents z (an oracle-knowledge step: marked as such)
  make(tier, a, seed) -> emb(x): tier 'A' = raw physical features; tier 'B' = to_latent(features); then h = R (g + a tanh(M g)), R Haar rotation, M N(0, 1/7) mixing; a = 0 is linear in g."""
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402,F401
import math
import torch
import clips_continuous as C
import flow_velocity as FV

LO_HI = dict(pos=(6.0, 18.0), vel=(-1.2, 1.2), rad=(2.0, 4.5), bg=(0.15, 0.65))


def disc_alpha(x):
    """Pixel-only disc mask: (B, 3T, S, S) clip -> (I (B,T,3,S,S), border-median background b (B,1,1,1,1), alpha (B,T,S,S) in [0,1])."""
    B = len(x)
    I = x.view(B, C.T, 3, C.S, C.S)
    border = torch.cat([I[..., 0, :], I[..., -1, :], I[..., :, 0], I[..., :, -1]], -1)                 # (B, T, 3, 4S)
    b = border.mean(2).flatten(1).median(1).values.view(B, 1, 1, 1, 1)
    d = (I - b).abs().sum(2)                                                                          # (B, T, S, S)
    return I, b, (d / d.flatten(2).max(2).values.clamp_min(1e-6).view(B, C.T, 1, 1)).clamp(0, 1)


def features(x):
    B = len(x)
    I, b, a = disc_alpha(x)
    yy, xx = torch.meshgrid(torch.arange(C.S, dtype=x.dtype, device=x.device), torch.arange(C.S, dtype=x.dtype, device=x.device), indexing="ij")
    w = a.flatten(2).sum(2).clamp_min(1e-6)
    cx, cy = (a * xx).flatten(2).sum(2) / w, (a * yy).flatten(2).sum(2) / w                           # (B, T)
    radius = (w / math.pi).sqrt().mean(1)
    w4 = a ** 4
    colour = (w4 * I[:, :, 0]).flatten(1).sum(1) / w4.flatten(1).sum(1).clamp_min(1e-6)
    v = FV.lk_velocity(x, 1.0)
    h = (C.T - 1) / 2                                                                                   # the latent is the position at frame 0: mean centroid = x0 + v * (T-1)/2
    return torch.stack([cx.mean(1) - h * v[:, 0], cy.mean(1) - h * v[:, 1], v[:, 0], v[:, 1], radius, colour, b.flatten()], 1)


def logit(u):
    u = u.clamp(0.01, 0.99)
    return torch.log(u / (1 - u)) / 1.7


def to_latent(f):
    """Invert the renderer's squash p = lo + (hi - lo) sigmoid(1.7 z) coordinate by coordinate."""
    u = lambda p, k: (p - LO_HI[k][0]) / (LO_HI[k][1] - LO_HI[k][0])
    return torch.stack([logit(u(f[:, 0], "pos")), logit(u(f[:, 1], "pos")), logit(u(f[:, 2], "vel")), logit(u(f[:, 3], "vel")),
                        logit(u(f[:, 4], "rad")), logit(f[:, 5]), logit(u(f[:, 6], "bg"))], 1)


def make(tier="B", a=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = C.N_LATENT
    R = torch.linalg.qr(torch.randn(n, n, generator=g))[0]
    M = torch.randn(n, n, generator=g) / math.sqrt(n)

    @torch.no_grad()
    def emb(x):
        f = features(x)
        f = to_latent(f) if tier == "B" else (f - torch.tensor([12., 12., 0., 0., 3.2, .5, .4], device=x.device)) / torch.tensor([3.5, 3.5, .7, .7, .7, .3, .15], device=x.device)
        return (f + a * torch.tanh(f @ M.to(x.device))) @ R.to(x.device)
    return emb
