"""matched pairs (leave-one-out / frozen-factor contrast) - pure functions only.  No I/O, no globals, no argument parsing.

Definitions (solution sec. 1, Thm 5).  h = encoder output, D = h_a - h_b, V(pair design) = E[D D^T].
  V_full   : a, b drawn independently (all factors redrawn).
  V_frz[k] : a, b agree on factor k, everything else redrawn independently.
  S_k = V_full - V_frz[k] = 2 Cov(E[h | z_k])        (exact, no assumption on interactions or nuisance)
"""
import numpy as np


# ---------- spectra and rank rules ----------
def eig_desc(S):
    """Eigenvalues (descending) and matching eigenvectors (columns) of the symmetrised S."""
    w, v = np.linalg.eigh((S + S.T) / 2)
    order = np.argsort(w)[::-1]
    return w[order], v[:, order]


def mirror_rank(w):
    """#{eigenvalues > |smallest eigenvalue|}.  Heuristic (solution sec 5.4 H1): noise bulk is ~symmetric about 0."""
    return int((w > abs(w[-1])).sum())


def floor_rank(w, eps):
    """#{eigenvalues > eps}."""
    return int((w > eps).sum())


def theta_profile(w, thetas):
    """For each theta: #{w_i > theta * w_0}.  Requires w_0 > 0 (use on PSD / exact spectra)."""
    return [int((w > t * w[0]).sum()) for t in thetas]


def nonzero_rank(w, rel_tol=1e-9):
    return int((w > rel_tol * w[0]).sum())


# ---------- noise floor (solution Lemma 2, range contract ||D||^2 <= R2) ----------
def moment_norm_upper_bound(norm_M, n, R2, ell):
    """Solve ||V|| <= ||M|| + a sqrt(||V||) + c  for ||V|| (self-bounding form of the Bernstein bound)."""
    a = np.sqrt(2.0 * R2 * ell / n)
    c = 2.0 * R2 * ell / (3.0 * n)
    return ((a + np.sqrt(a * a + 4.0 * (norm_M + c))) / 2.0) ** 2


def bernstein_floor(M, n, R2, ell):
    """High-probability bound on ||M_hat - V||_op for n i.i.d. pairs with ||D||^2 <= R2 (ell = ln(2 d N_T / delta))."""
    normV = moment_norm_upper_bound(np.linalg.norm(M, 2), n, R2, ell)
    return float(np.sqrt(2.0 * R2 * normV * ell / n) + 2.0 * R2 * ell / (3.0 * n))


def range_bound_sq(Z_rows):
    """R2 with ||z_a - z_b|| <= 2 max_i ||z_i - mean||  for every pair of the given rows."""
    return float((2.0 * np.linalg.norm(Z_rows - Z_rows.mean(0), axis=1).max()) ** 2)


# ---------- exact (population) matched pairs on a complete factorial grid ----------
def exact_main_effect(Z, dims, axis):
    """S = 2 Cov(E[h | z_axis]) for rows of Z in C-order of `dims` (balanced full grid)."""
    E = Z.reshape(*dims, Z.shape[1])
    other = tuple(j for j in range(len(dims)) if j != axis)
    c = E.mean(axis=other) - Z.mean(axis=0)          # (L_axis, D) deviations of the group means
    return 2.0 * (c.T @ c) / dims[axis]


# ---------- pair samplers (return int array (n, 2) of row indices) ----------
def full_pairs(allowed, n, rng):
    """Two independent draws from the allowed row indices."""
    return np.stack([rng.choice(allowed, n), rng.choice(allowed, n)], axis=1)


def frozen_pairs(dims, axis, allowed_mask, n, rng):
    """a uniform over allowed rows; b shares a's level on `axis`, every other axis uniform and independent;
    b must be an allowed row (rejection)."""
    allowed = np.flatnonzero(allowed_mask)
    out, have = [], 0
    while have < n:
        m = int((n - have) * 1.5) + 1000
        a = rng.choice(allowed, m)
        ca = np.stack(np.unravel_index(a, dims), axis=1)
        cb = np.stack([ca[:, j] if j == axis else rng.integers(0, dims[j], m) for j in range(len(dims))], axis=1)
        b = np.ravel_multi_index(tuple(cb.T), dims)
        keep = allowed_mask[b]
        out.append(np.stack([a[keep], b[keep]], axis=1))
        have += int(keep.sum())
    return np.concatenate(out)[:n]


# ---------- moments and isolation ----------
def second_moment(Z, pairs):
    """mean of (z_a - z_b)(z_a - z_b)^T over pairs, float64 accumulation."""
    d = Z[pairs[:, 0]].astype(np.float64) - Z[pairs[:, 1]].astype(np.float64)
    return d.T @ d / len(d)


def isolate(M_full, M_frozen):
    """S_k_hat = M_full - M_frozen_k."""
    return M_full - M_frozen
