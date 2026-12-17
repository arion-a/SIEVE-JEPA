"""Rate-of-change object at the pixel level (pixel-estimated pairs).  Brightness constancy  I_t + v . grad I = 0  solved per clip by least squares over all pixels,
frames and channels (global Lucas-Kanade):   (sum grad I grad I^T) v = - sum grad I I_t.   Optional Gaussian pre-blur widens the range of motions the linearisation tolerates.
Tested against the true velocity latents: R^2 of a linear map v_hat -> true per-frame velocity (px / frame).
python src/flow_velocity.py [--n 4000] [--device cuda]"""
import argparse, json
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402,F401
import numpy as np
import torch
import torch.nn.functional as F
import clips_continuous as C


def blur(x, sigma):
    """Separable Gaussian blur of (n, 3, S, S) frames (reflect padding); sigma 0 = identity."""
    if sigma == 0:
        return x
    r = int(3 * sigma + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    for dim in (2, 3):
        shape = [1, 1, 1, 1]
        shape[dim] = -1
        x = F.conv2d(F.pad(x, [r, r, 0, 0] if dim == 3 else [0, 0, r, r], mode="reflect"), k.view(shape).expand(3, 1, *shape[2:]), groups=3)
    return x


def lk_velocity(x, sigma=0.0):
    """x: (B, 3T, S, S) clips -> (B, 2) estimated (vx, vy) in pixels / frame.  Central differences: I_t = (I[t+1] - I[t-1]) / 2, gradients of the frame mean I[t-1..t+1] on interior pixels."""
    B = len(x)
    I = blur(x.view(B * C.T, 3, C.S, C.S), sigma).view(B, C.T, 3, C.S, C.S)
    It = (I[:, 2:] - I[:, :-2]) / 2                                               # (B, T-2, 3, S, S)
    Im = (I[:, :-2] + I[:, 1:-1] + I[:, 2:]) / 3
    Ix, Iy = (Im[..., :, 2:] - Im[..., :, :-2]) / 2, (Im[..., 2:, :] - Im[..., :-2, :]) / 2   # x = last axis (columns), y = rows
    Ix, Iy, It = Ix[..., 1:-1, :], Iy[..., :, 1:-1], It[..., 1:-1, 1:-1]                 # common interior (S-2, S-2)
    s = lambda a: a.flatten(1).sum(1)
    Ixx, Ixy, Iyy = s(Ix * Ix), s(Ix * Iy), s(Iy * Iy)
    bx, by = -s(Ix * It), -s(Iy * It)
    det = (Ixx * Iyy - Ixy ** 2).clamp_min(1e-12)
    return torch.stack([(Iyy * bx - Ixy * by) / det, (Ixx * by - Ixy * bx) / det], 1)


def true_velocity(z):
    """(n, 2) per-frame velocity (vx, vy) used by the renderer."""
    return torch.stack([C.squash(z[:, 2], -1.2, 1.2), C.squash(z[:, 3], -1.2, 1.2)], 1)


def r2_linear(v_hat, v):
    """R^2 of the best affine map from v_hat (n, 2) to each column of v (n, 2); half train / half test."""
    X = np.c_[v_hat.numpy().astype(np.float64), np.ones(len(v_hat))]
    Y, h = v.numpy().astype(np.float64), len(X) // 2
    W = np.linalg.lstsq(X[:h], Y[:h], rcond=None)[0]
    res, tot = ((X[h:] @ W - Y[h:]) ** 2).sum(0), ((Y[h:] - Y[h:].mean(0)) ** 2).sum(0)
    return (1 - res / tot).tolist()


def evaluate(n, sigmas, device, noise=0.0, seed=0, bs=1000):
    z = torch.randn(n, C.N_LATENT, generator=torch.Generator().manual_seed(seed))
    v = true_velocity(z)
    g = torch.Generator(device=device).manual_seed(seed + 1)
    clip = lambda zc: (lambda x: x + noise * torch.randn(x.shape, generator=g, device=device))(C.observe(zc.to(device)))
    out = {}
    for s in sigmas:
        vh = torch.cat([lk_velocity(clip(z[i:i + bs]), s).cpu() for i in range(0, n, bs)])
        out[str(s)] = dict(r2_vx_vy=r2_linear(vh, v), corr_vx=float(np.corrcoef(vh[:, 0], v[:, 0])[0, 1]), corr_vy=float(np.corrcoef(vh[:, 1], v[:, 1])[0, 1]),
                           slope_vx=float(np.polyfit(v[:, 0].numpy(), vh[:, 0].numpy(), 1)[0]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01, 0.03], help="Gaussian pixel noise levels")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(paths.RESULTS / "flow_velocity.json"))
    a = ap.parse_args()
    res = {str(nz): evaluate(a.n, a.sigmas, a.device, nz) for nz in a.noise}
    for nz, rs in res.items():
      for s, r in rs.items():
        print(f"pixel noise {nz}  blur sigma {s}: R2(vx, vy) = {r['r2_vx_vy'][0]:.3f}, {r['r2_vx_vy'][1]:.3f}   corr {r['corr_vx']:.3f}, {r['corr_vy']:.3f}   slope(vx_hat / vx) {r['slope_vx']:.2f}")
    _P(a.out).write_text(json.dumps(res))
