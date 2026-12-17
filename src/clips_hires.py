"""High-resolution, noise-free version of clips_continuous.observe: the SAME latent -> physical-parameter map (so factors, widths and every result stay comparable), drawn natively on an S x S grid
instead of 24 x 24 upsampled.  Lengths (position, velocity, radius) are the 24-px values times k = S / 24; the disc edge is anti-aliased over `edge` pixels (default: one pixel, a sharp edge).
At S = 224: disc radius 19-42 px, up to ~11 px of motion per frame, no blur from interpolation.  Pure torch, deterministic, runs on whatever device z lives on."""
import torch
import clips_continuous as C

T, N_LATENT = C.T, C.N_LATENT


def observe(z, S=224, edge=0.75):
    """z: (..., 7) standard-Gaussian latents -> (..., 3*T, S, S) clip in [0, 1]."""
    lead, k = z.shape[:-1], S / C.S
    z = z.reshape(-1, N_LATENT)
    x0, y0 = k * C.squash(z[:, 0], 6.0, 18.0), k * C.squash(z[:, 1], 6.0, 18.0)
    vx, vy = k * C.squash(z[:, 2], -1.2, 1.2), k * C.squash(z[:, 3], -1.2, 1.2)
    r, c, b = k * C.squash(z[:, 4], 2.0, 4.5), torch.sigmoid(1.7 * z[:, 5]), C.squash(z[:, 6], 0.15, 0.65)
    colour = torch.stack([c, torch.full_like(c, 0.5), 1.0 - c], 1)
    v = lambda a: a.view(-1, 1, 1, 1)
    t = torch.arange(T, dtype=z.dtype, device=z.device).view(1, T, 1, 1)
    g = torch.arange(S, dtype=z.dtype, device=z.device) + 0.5                              # pixel centres
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    dist = torch.sqrt((xx - (v(x0) + v(vx) * t)) ** 2 + (yy - (v(y0) + v(vy) * t)) ** 2 + 1e-6)
    alpha = torch.sigmoid((v(r) - dist) / (edge / 2)).unsqueeze(2)
    img = b.view(-1, 1, 1, 1, 1) * (1 - alpha) + colour.view(-1, 1, 3, 1, 1) * alpha
    return img.reshape(*lead, T * 3, S, S)
