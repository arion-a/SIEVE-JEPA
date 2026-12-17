"""matched-pairs core: numpy-only core (data layout, nested pairs, exact moments, probes, rank rule).

Method code (difference_moments, signed_moment_differences, ZCAWhitening) is IMPORTED READ-ONLY from
`sieve original results/pickcube/autoencoder_and_sieve/` (path given by env SIEVE_METHOD_DIR or the repo default).
Nothing in the original folders is modified.
"""
import importlib.util
import os
from pathlib import Path

from typing import NamedTuple

import numpy as np


class Layout(NamedTuple):
    """A full-factorial grid. axes: flat-index axis order (last varies fastest); dims: levels per axis; order: rung order fast->slow;
    kinds: axis -> circular | ordinal | nominal (how a factor is turned into probe targets); rho: LeJEPA persistence per axis."""
    axes: tuple
    dims: tuple
    order: tuple
    kinds: dict
    rho: dict


# ---- Shapes3D layout -------------------------------------------------------------------------------------------
# h5 / flat-index axis order (last axis varies fastest in the flat index):
H5_ORDER = ["floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation"]
DIMS_FULL = (10, 10, 10, 8, 4, 15)
# SIEVE rung order, fast -> slow (rung 1 = orientation ... rung 6 = floor hue). Rationale: object-attached factors
# (pose-like) are redrawn first, scene/background factors last, mirroring PickCube/Blender (pose fast, background slow).
ORDER = ["orientation", "scale", "shape", "object_hue", "wall_hue", "floor_hue"]
HUES = {"floor_hue", "wall_hue", "object_hue"}
SHAPES3D = Layout(tuple(H5_ORDER), DIMS_FULL, tuple(ORDER),
                  {**{h: "circular" for h in HUES}, "scale": "ordinal", "orientation": "ordinal", "shape": "nominal"},
                  {"orientation": .30, "scale": .45, "shape": .60, "object_hue": .75, "wall_hue": .85, "floor_hue": .95})
# PickCube grid (ManiSkill PickCube-v1, 96x96): 9 factors, order fast -> slow as in dataset_gen/generate_pickcube_grid.py.
_PC = ("gripper_opening", "arm_pose", "cube_yaw", "cube_position", "cube_colour", "light_tint", "brightness", "camera_distance_elevation", "camera_azimuth")
PICKCUBE = Layout(_PC, (3, 3, 4, 4, 3, 3, 3, 3, 3), _PC,
                  dict(zip(_PC, ("ordinal", "nominal", "ordinal", "nominal", "nominal", "nominal", "ordinal", "nominal", "ordinal"))),
                  dict(zip(_PC, (.30, .38, .46, .55, .63, .71, .79, .87, .95))))  # rho: assumption, linear from .30 to .95
RMAX = int(os.environ.get("SIEVE_RMAX", 16))  # rank-sweep cap; default 16 reproduces all earlier results
FIXED_R, ALPHA, LEAK, OWN_FRAC, EPS = 4, 1.0, 0.25, 0.90, 1e-5
BANDS = [(0.75, "strong"), (0.50, "substantial"), (0.25, "partial"), (-1e9, "little")]

DEFAULT_METHOD_DIR = Path(__file__).resolve().parent.parent / "sieve original results" / "pickcube" / "autoencoder_and_sieve"


def load_method(method_dir=None):
    method_dir = Path(method_dir or os.environ.get("SIEVE_METHOD_DIR") or DEFAULT_METHOD_DIR)
    mods = {}
    for name in ("sieve", "whitening"):
        spec = importlib.util.spec_from_file_location("orig_" + name, method_dir / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mods[name] = m
    return mods


def band(frac):
    for lo, name in BANDS:
        if frac >= lo:
            return name


def codes_for(dims):
    n = int(np.prod(dims))
    return np.stack(np.unravel_index(np.arange(n), dims), 1)


def build_targets(codes, lay=SHAPES3D):
    """Probe targets per factor, each column standardised (so every column weighs equally in R2).
    circular -> (cos, sin) of 2*pi*i/n ; ordinal -> level index ; nominal -> one-hot.
    Returns Y (N, P), groups {factor: [col ids]} in lay.order."""
    cols, groups, c = [], {}, 0
    for f in lay.order:
        ax = lay.axes.index(f)
        i, n = codes[:, ax], lay.dims[ax]
        kind = lay.kinds[f]
        if kind == "circular":
            parts = [np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)]
        elif kind == "nominal":
            parts = [(i == j).astype(float) for j in range(n)]
        else:
            parts = [i.astype(float)]
        groups[f] = list(range(c, c + len(parts)))
        c += len(parts)
        cols += parts
    Y = np.stack(cols, 1)
    Y = (Y - Y.mean(0)) / np.maximum(Y.std(0), 1e-12)
    return Y, groups


def make_splits(n, seed=123):
    """80/20 train/test over images; the train part is split 80/20 again into fit/val (rank selection only)."""
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    ntr = int(0.8 * n)
    tr, te = p[:ntr], p[ntr:]
    nfit = int(0.8 * len(tr))
    train_mask = np.zeros(n, bool)
    train_mask[tr] = True
    return dict(train=np.sort(tr), test=np.sort(te), fit=np.sort(tr[:nfit]), val=np.sort(tr[nfit:]), train_mask=train_mask)


def make_pairs(lay, train_mask, k, n, rng):
    """Rung k: factors lay.order[:k] redrawn uniformly (with replacement), lay.order[k:] identical. Both images in train.
    Pairs identical on all active factors are rejected (as in pairs.py)."""
    dims, tr = lay.dims, np.flatnonzero(train_mask)
    active = [lay.axes.index(f) for f in lay.order[:k]]
    out, got = [], 0
    while got < n:
        m = int((n - got) * 1.6) + 1000
        a = rng.choice(tr, m)
        ca = np.stack(np.unravel_index(a, dims), 1)
        cb = ca.copy()
        for ax in active:
            cb[:, ax] = rng.integers(0, dims[ax], m)
        b = np.ravel_multi_index(tuple(cb.T), dims)
        ok = (ca != cb).any(1) & train_mask[b]
        pr = np.stack([a[ok], b[ok]], 1)
        out.append(pr)
        got += len(pr)
    return np.concatenate(out)[:n]


def exact_moments(Z, lay=SHAPES3D):
    """Noise-free M_k from the full grid: M_k = 2*(E[zz^T] - E_held[mu mu^T]) / (1 - 1/n_active)
    (the last factor accounts for rejecting identical pairs). Uses ALL grid rows."""
    N, D = Z.shape
    dims = lay.dims
    E = Z.reshape(*dims, D)
    S = Z.T @ Z / N
    M = {}
    for k in range(1, len(lay.order) + 1):
        act = tuple(lay.axes.index(f) for f in lay.order[:k])
        mu = E.mean(axis=act).reshape(-1, D)
        n_act = int(np.prod([dims[a] for a in act]))
        M[k] = 2 * (S - mu.T @ mu / len(mu)) / (1 - 1 / n_act)
    return M


def signed_diffs(M):
    out, prev = {}, np.zeros_like(M[1])
    for k in sorted(M):
        out[k] = M[k] - prev
        prev = M[k]
    return out


def top_vectors(dM, rmax=RMAX):
    """top-rmax eigenvectors (descending signed eigenvalue) of each symmetrised dM_k; also eigenvalues."""
    V, vals = {}, {}
    for k, m in dM.items():
        w, v = np.linalg.eigh((m + m.T) / 2)
        o = np.argsort(w)[::-1]
        V[k], vals[k] = v[:, o][:, :rmax], w[o]
        assert V[k].shape[1] == rmax, f"embedding dimension {len(w)} < {rmax}: rank sweep needs D >= {rmax}"
    return V, vals


# ---- ridge probes from sufficient statistics -------------------------------------------------------------------
def raw_sums(A, idx):
    a = A[idx]
    return a.T @ a, a.sum(0), len(idx)


def _cc(G, s, n, c):
    return G - np.outer(s, c) - np.outer(c, s) + n * np.outer(c, c)


def r2_prefix(Gfit, Geval, px, rlist, group_cols, alpha=ALPHA):
    """A = [X | Y], X has px columns. Ridge (alpha) on the first r columns of X, fit on `Gfit` rows, R2 on `Geval` rows
    (variance-weighted over the standardised target columns of each group). Returns [len(rlist), n_groups]."""
    (Gf, sf, nf), (Ge, se, ne) = Gfit, Geval
    cf = sf / nf
    Cf, Ce, Co = _cc(Gf, sf, nf, cf), _cc(Ge, se, ne, cf), _cc(Ge, se, ne, se / ne)
    Eyy, sst = np.diag(Ce)[px:], np.diag(Co)[px:]
    out = []
    for r in rlist:
        xi = np.arange(r)
        B = np.linalg.solve(Cf[np.ix_(xi, xi)] + alpha * np.eye(r), Cf[xi, px:])
        Exy, Exx = Ce[xi, px:], Ce[np.ix_(xi, xi)]
        sse = Eyy - 2 * np.einsum("ij,ij->j", B, Exy) + np.einsum("ij,ik,kj->j", B, Exx, B)
        out.append([1 - sse[g].sum() / sst[g].sum() for g in group_cols])
    return np.array(out)


def _r2(Z, Y, gc, tr, ev, rl):
    """R2 [len(rl), n_groups] of ridge on the first r columns of Z (r in rl), fit on rows `tr`, scored on rows `ev`."""
    A = np.hstack([Z, Y])
    return r2_prefix(raw_sums(A, tr), raw_sums(A, ev), Z.shape[1], rl, gc)


def ceiling(Z, Y, groups, sp, lay=SHAPES3D):
    gc, p = [groups[f] for f in lay.order], Z.shape[1]
    out = lambda tr, ev: dict(zip(lay.order, map(float, _r2(Z, Y, gc, sp[tr], sp[ev], [p])[0])))
    return dict(val=out("fit", "val"), test=out("train", "test"))


def block_summary(own_v, leak_v, own_t, leak_t, ceil_val, ceil_test):
    """Pure: rank rule on validation curves, then test numbers at the selected rank and at the fixed rank.
    frac = own / ceiling; undefined (None) if the ceiling is < 0.10; 'no clean block' -> frac 0."""
    low = ceil_test < 0.10
    frac = lambda o: None if low else float(o / ceil_test)
    ok = np.flatnonzero((own_v >= OWN_FRAC * ceil_val) & (leak_v <= LEAK))
    f = FIXED_R - 1
    sel = (dict(selected_r=int(ok[0]) + 1, own_sel=float(own_t[ok[0]]), leak_sel=float(leak_t[ok[0]]), frac_sel=frac(own_t[ok[0]]))
           if len(ok) else dict(selected_r=None, own_sel=None, leak_sel=None, frac_sel=None if low else 0.0))
    return dict(ceiling_test=ceil_test, own_curve=own_t.tolist(), leak_curve=leak_t.tolist(),
                own_val_curve=own_v.tolist(), leak_val_curve=leak_v.tolist(), fixed_r=FIXED_R,
                own_fixed=float(own_t[f]), leak_fixed=float(leak_t[f]), frac_fixed=frac(own_t[f]), **sel)


def evaluate_blocks(Z, Y, groups, V, ceil, sp, lay=SHAPES3D):
    """Per rung k (factor lay.order[k-1]): own/leakage R2 curves over r=1..16 (val for the rank rule, test for reporting)."""
    gc, rl = [groups[f] for f in lay.order], list(range(1, RMAX + 1))
    res = {}
    for k, f in enumerate(lay.order, 1):
        X = Z @ V[k]
        cv, ct = _r2(X, Y, gc, sp["fit"], sp["val"], rl), _r2(X, Y, gc, sp["train"], sp["test"], rl)
        off = [j for j in range(len(lay.order)) if j != k - 1]
        res[f] = block_summary(cv[:, k - 1], cv[:, off].max(1), ct[:, k - 1], ct[:, off].max(1), ceil["val"][f], ceil["test"][f])
    return res


def preprocess(Z0, train, variant, zca):
    """whitened (ZCA fitted on train rows) or mean-centred only."""
    return zca(EPS).fit(Z0[train]).transform(Z0) if variant == "white" else Z0 - Z0[train].mean(0)


def sampled_run(Z, lay, Y, groups, sp, ceil, dMex, Vex, n, rng, sv):
    """One pair draw: n pairs per rung -> dM_k -> blocks -> metrics (+ agreement with the exact noise-free dM_k)."""
    pairs = {k: make_pairs(lay, sp["train_mask"], k, n, rng) for k in range(1, len(lay.order) + 1)}
    dM = sv.signed_moment_differences(sv.difference_moments(Z, pairs))
    V, _ = top_vectors(dM)
    r = evaluate_blocks(Z, Y, groups, V, ceil, sp, lay)
    for k, f in enumerate(lay.order, 1):
        s = np.linalg.svd(V[k][:, :FIXED_R].T @ Vex[k][:, :FIXED_R], compute_uv=False)
        r[f].update(dM_rel_err_vs_exact=float(np.linalg.norm(dM[k] - dMex[k]) / np.linalg.norm(dMex[k])),
                    block_overlap_vs_exact_r4=float((s ** 2).mean()))
    return r


def run_variants(Z0, lay, Y, groups, sp, enc_seed, ndraws, pair_counts, mods):
    """Z0: raw embeddings (N,D) for the full grid in flat-index order -> {variant: ceiling, exact, runs{n_draw}}."""
    sv, zca = mods["sieve"], mods["whitening"].ZCAWhitening
    out = {}
    for variant in ("white", "nowhite"):
        Z = preprocess(Z0, sp["train"], variant, zca)
        ceil = ceiling(Z, Y, groups, sp, lay)
        dMex = signed_diffs(exact_moments(Z, lay))
        Vex, valsex = top_vectors(dMex)
        runs = {f"n{n}_draw{d}": sampled_run(Z, lay, Y, groups, sp, ceil, dMex, Vex, n,
                                              np.random.default_rng(1000 * enc_seed + 10 * d + i), sv)
                for i, n in enumerate(pair_counts) for d in range(ndraws)}
        out[variant] = dict(ceiling=ceil, exact=evaluate_blocks(Z, Y, groups, Vex, ceil, sp, lay), runs=runs,
                            exact_eigvals_top={str(k): v[:RMAX].tolist() for k, v in valsex.items()})
    return out
