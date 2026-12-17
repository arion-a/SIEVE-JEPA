"""Dynamic latents for the continuous clips: z(t) in R^7 evolves over time; frame t is the clip x(t) = clips_continuous.observe(z(t)) (latents frozen inside the 6-frame window).
Settings (persistence rho per latent group; rho = AR(1) coefficient, half-life = ln 0.5 / ln rho frames):
  base      position .9 | velocity .6 | radius .98 | colour .995 | background .999            (independent AR(1), unit-variance Gaussian marginals)
  equal     base, but colour has radius' rho (.98): two factors with one time scale (the identifiability limit)
  permuted  position .999 | velocity .995 | radius .9 | colour .6 | background .98            (same rho values, different owners)
  physical  base rho for radius/colour/background; velocity AR(1) rho .6; position INTEGRATES velocity: p(t+1) = .95 p(t) + .3 v(t) (leaky, rescaled to unit variance)
            -> position and velocity are dependent (printed as corr), as for a moving object."""
from itertools import accumulate
import math
import torch
import clips_continuous as C

N = C.N_LATENT
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
BURN, RHO_P, KAPPA = 400, 0.95, 0.3
BASE = dict(position=.9, velocity=.6, radius=.98, colour=.995, background=.999)
SETTINGS = dict(base=BASE, equal=dict(BASE, colour=.98), physical=BASE,
                permuted=dict(position=.999, velocity=.995, radius=.9, colour=.6, background=.98))


def rho_vec(setting):
    """(7,) persistence per latent coordinate."""
    r = torch.zeros(N)
    for f, idx in C.FACTORS.items():
        r[idx] = SETTINGS[setting][f]
    return r


def ar1(rho, n, T, g):
    """(n, T, 7) stationary AR(1): z(t+1) = rho z(t) + sqrt(1 - rho^2) eps, z(0) ~ N(0, 1)."""
    eps = torch.randn(T, n, N, generator=g)
    step = lambda z, e: rho * z + (1 - rho ** 2).sqrt() * e
    return torch.stack(list(accumulate(eps[1:], step, initial=eps[0])), 1)


def position_var(rho_v):
    """Stationary variance of p(t+1) = RHO_P p(t) + KAPPA v(t) for unit-variance AR(1) v with coefficient rho_v."""
    return KAPPA ** 2 / (1 - RHO_P ** 2) * (1 + RHO_P * rho_v) / (1 - RHO_P * rho_v)


def simulate(setting, n, T, seed):
    """(n, T, 7) latent sequences; deterministic given (setting, n, T, seed)."""
    g, rho = torch.Generator().manual_seed(seed), rho_vec(setting)
    if setting != "physical":
        return ar1(rho, n, T, g)
    z = ar1(rho, n, T + BURN, g)
    p = accumulate(z[:, :-1, 2:4].unbind(1), lambda p, v: RHO_P * p + KAPPA * v, initial=torch.zeros(n, 2))
    pos = torch.stack(list(p), 1) / math.sqrt(position_var(float(rho[2])))
    return torch.cat([pos, z[:, :, 2:]], 2)[:, BURN:]


def acf(z, tau, idx):
    """Autocorrelation at lag tau of the latent coordinates idx, pooled over sequences, time and coordinates."""
    a, b = z[:, tau:, idx], z[:, :-tau, idx]
    a, b = a - a.mean((0, 1)), b - b.mean((0, 1))
    return float(((a * b).mean((0, 1)) / (a.square().mean((0, 1)) * b.square().mean((0, 1))).sqrt()).mean())


def acf_curve(setting, idx, lags=LAGS):
    """Expected autocorrelation of the factor at each lag: rho^tau for the AR(1) settings (exact); a fixed-seed 2000-sequence simulation for 'physical'."""
    if setting != "physical":
        return [SETTINGS[setting][next(f for f, i in C.FACTORS.items() if list(i) == list(idx))] ** t for t in lags]
    z = simulate(setting, 2000, 512, 12345)
    return [acf(z, t, idx) for t in lags]


def predicted_band(setting, idx, lags=LAGS):
    """Pre-registered band of a factor: index i of the first lag with expected acf < 0.5 (band i = lags (lags[i-1], lags[i]]); len(lags) = the open band beyond the last lag.
    Independent of the evaluation sample, so it cannot flip with sampling noise."""
    return next((i for i, a in enumerate(acf_curve(setting, idx, lags)) if a < 0.5), len(lags))
