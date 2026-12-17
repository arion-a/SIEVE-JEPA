"""Unit tests for clips_dynamic.py and lagband.py.  python -B test_lagband.py"""
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402  (all project folders on sys.path)
import clips_continuous as C
import clips_dynamic as D
import lagband as L
from perturbation_baseline import overlap


def test_ar1_marginals_and_persistence():
    z = D.simulate("base", 300, 512, 0)
    assert abs(float(z.mean())) < 0.05 and abs(float(z.std()) - 1) < 0.05
    for f, rho in D.BASE.items():
        a = D.acf(z, 1, C.FACTORS[f])
        assert abs(a - rho) < 0.02, (f, a, rho)


def test_determinism_and_shape():
    a, b = D.simulate("base", 4, 50, 3), D.simulate("base", 4, 50, 3)
    assert a.shape == (4, 50, 7) and torch.equal(a, b) and not torch.equal(a, D.simulate("base", 4, 50, 4))


def test_physical_position_integrates_velocity():
    z = D.simulate("physical", 400, 512, 0)
    assert z.shape == (400, 512, 7) and abs(float(z[..., :2].std()) - 1) < 0.08
    c = float(np.corrcoef(z[..., 0].flatten(), z[..., 2].flatten())[0, 1])
    assert c > 0.1, c                                                                      # dependent factors by construction
    assert abs(D.acf(z, 1, [2]) - 0.6) < 0.03 and D.acf(z, 4, [0]) > D.acf(z, 4, [2])      # position slower than velocity


def test_predicted_bands():
    assert [D.predicted_band("base", C.FACTORS[f]) for f in C.FACTORS] == [3, 1, 6, 8, 9]
    assert D.predicted_band("equal", [4]) == D.predicted_band("equal", [5]) == 6
    assert [D.predicted_band("permuted", C.FACTORS[f]) for f in C.FACTORS] == [9, 8, 3, 1, 6]
    ph = [D.predicted_band("physical", C.FACTORS[f]) for f in C.FACTORS]
    assert ph[1:] == [1, 6, 8, 9] and ph[0] > 3, ph                          # integration makes position slower than base


def _eval(setting, seed=0):
    z = D.simulate(setting, 200, 512, seed).double().numpy()
    Q = np.linalg.qr(np.random.default_rng(seed).standard_normal((7, 7)))[0]               # encoder = a rotation of the latents (linear, whitened)
    H = z @ Q
    zt = D.simulate(setting, 100, 512, seed + 1).double().numpy()
    flat = lambda x, s: x[:, ::s].reshape(-1, 7)
    pred = [D.predicted_band(setting, C.FACTORS[f]) for f in C.FACTORS]
    res = L.evaluate(H, z, flat(H, 8), flat(z, 8), flat(zt @ Q, 16), flat(zt, 16), [2, 2, 1, 1, 1], pred, seed)
    return res, Q


def test_bands_recover_blocks_when_time_scales_differ():
    res, Q = _eval("base")
    fs = res["factors"]
    assert all(fs[f]["predicted"]["frac"] > 0.9 for f in C.FACTORS), {f: fs[f]["predicted"] for f in fs}
    assert np.mean([fs[f]["predicted"]["frac"] - fs[f]["shuffled"]["frac"] for f in fs]) > 0.3      # shuffled null = random top-m of noise, mean over factors


def test_equal_time_scales_stay_mixed():
    res, _ = _eval("equal")
    assert res["factors"]["radius"]["predicted_band"] == res["factors"]["colour"]["predicted_band"]
    fr = [res["factors"][f]["predicted"]["frac"] for f in ("radius", "colour")]
    assert min(fr) < 0.9, fr                       # one direction cannot isolate either of the two same-scale factors


def test_shuffled_ladder_has_no_signal():
    z = D.simulate("base", 200, 512, 0).double().numpy()
    M = L.full_moment(z, 100000, np.random.default_rng(0))
    nrm = lambda S: np.linalg.norm(S, 2)
    # band 0 of the shuffled ladder is M_inf itself (no lag to subtract); every later band must be small next to the same true band
    assert all(nrm(s) < 0.5 * nrm(t) for s, t in zip(L.ladder(z, M, shift=1)[1:], L.ladder(z, M)[1:]))



def test_hires_renderer_matches_baseline_geometry_and_is_finite():
    import clips_hires as H
    z = torch.randn(8, 7, generator=torch.Generator().manual_seed(0))
    x24, x96 = C.observe(z), H.observe(z, 96)
    assert x96.shape == (8, 3 * C.T, 96, 96) and bool(torch.isfinite(x96).all()) and float(x96.min()) >= 0 and float(x96.max()) <= 1
    down = torch.nn.functional.adaptive_avg_pool2d(x96, 24)                                  # same scene: the pooled hi-res clip must resemble the 24-px one
    assert float((down - x24).abs().mean()) < 0.03, float((down - x24).abs().mean())
    assert torch.equal(H.observe(z, 96), x96)                                                # deterministic


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n, flush=True)
