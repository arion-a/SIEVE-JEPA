"""Sanity test (python -B tests/test_benchmark_3dident.py): on a synthetic mixing of 10 continuous latents, regression baseline finds each factor's block (frac close to 1, far above the permuted null), no NaN, operators symmetric."""
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402,F401
import numpy as np
import benchmark_3dident as B

rng = np.random.default_rng(0)
n = 6000
raw = np.concatenate([rng.uniform(-1, 1, (n, 3)), rng.uniform(-1, 1, (n, 7))], 1)
Z = np.concatenate([B.coords(raw, c) for c in B.GROUPS.values()], 1)
A = rng.standard_normal((Z.shape[1], 24))
H = np.tanh(0.3 * Z @ A) + 0.01 * rng.standard_normal((n, 24))            # mildly curved mixing
r = B.run(B.whiten(H, 20), raw, 0)
for f, x in r["factors"].items():
    c, p, rd = (x["arms"][a]["frac"] for a in ("regression_baseline", "null_permuted", "random"))
    print(f"{f:<14} regression_baseline {c:.2f} null {p:.2f} random {rd:.2f} overlap(C, approx B) {x['overlap_c_vs_approx_b']:.2f}")
    assert np.isfinite(x["eig_top"]).all() and c > 0.7 and c > p + 0.2, f
print("ok")
