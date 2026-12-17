"""Continuous moving-disc clips: a smooth, injective observation map x = g(z) from 7 independent standard-Gaussian latents.
Pure torch, deterministic, differentiable (so exact dependency footprints dx/dz come from autograd).
Latent -> physical parameter by smooth monotone squashing p = lo + (hi - lo) * sigmoid(1.7 z)  (the Gaussian CDF up to a small error).
Factors (blocks) for matched pairs:  position (z0,z1) | velocity (z2,z3) | radius (z4) | colour (z5) | background (z6).
A clip is T frames of S x S RGB, a soft-edged disc moving linearly; x has shape (..., 3*T, S, S) (frames stacked in channels).
Footprints: position acts on every frame, velocity only on frames t >= 1 (growing with t), radius on the disc edge, colour on the disc interior
and its channels, background on all pixels outside the disc  ->  distinct but overlapping supports (Structural Diversity is checked, not assumed)."""
import torch

T, S = 6, 24
FACTORS = {"position": [0, 1], "velocity": [2, 3], "radius": [4], "colour": [5], "background": [6]}
N_LATENT = 7


def squash(z, lo, hi):
    return lo + (hi - lo) * torch.sigmoid(1.7 * z)


def observe(z):
    """z: (..., 7) standard-Gaussian latents -> (..., 3*T, S, S) clip. Smooth in z (soft disc edge, no thresholds)."""
    lead = z.shape[:-1]
    z = z.reshape(-1, N_LATENT)
    x0, y0 = squash(z[:, 0], 6.0, 18.0), squash(z[:, 1], 6.0, 18.0)
    vx, vy = squash(z[:, 2], -1.2, 1.2), squash(z[:, 3], -1.2, 1.2)
    r, c, b = squash(z[:, 4], 2.0, 4.5), torch.sigmoid(1.7 * z[:, 5]), squash(z[:, 6], 0.15, 0.65)
    colour = torch.stack([c, torch.full_like(c, 0.5), 1.0 - c], 1)                       # (B, 3), injective in z5
    t = torch.arange(T, dtype=z.dtype, device=z.device).view(1, T, 1, 1)
    yy, xx = torch.meshgrid(torch.arange(S, dtype=z.dtype, device=z.device), torch.arange(S, dtype=z.dtype, device=z.device), indexing="ij")
    cx, cy = x0.view(-1, 1, 1, 1) + vx.view(-1, 1, 1, 1) * t, y0.view(-1, 1, 1, 1) + vy.view(-1, 1, 1, 1) * t   # (B, T, 1, 1)
    dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + 1e-6)                            # (B, T, S, S)
    alpha = torch.sigmoid((r.view(-1, 1, 1, 1) - dist) / 0.6).unsqueeze(2)               # (B, T, 1, S, S)
    img = b.view(-1, 1, 1, 1, 1) * (1 - alpha) + colour.view(-1, 1, 3, 1, 1) * alpha    # (B, T, 3, S, S)
    return img.reshape(*lead, T * 3, S, S)


def footprints(z, eps=1e-3):
    """Exact per-latent dependency magnitude |dx_p/dz_i| averaged over the states z (n, 7): returns (7, p). Central differences of the renderer."""
    out = []
    for i in range(N_LATENT):
        dz = torch.zeros(N_LATENT)
        dz[i] = eps
        out.append(((observe(z + dz) - observe(z - dz)) / (2 * eps)).abs().mean(0).flatten())
    return torch.stack(out)
