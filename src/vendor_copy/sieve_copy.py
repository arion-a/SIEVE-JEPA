import numpy as np

def difference_moments(z, pairs_by_rung):
    '''M_k = E[(z_a-z_b)(z_a-z_b)^T], preserving full matrix.'''
    d, moments = z.shape[1], {}
    for k, pairs in pairs_by_rung.items():
        delta = z[pairs[:, 0]] - z[pairs[:, 1]]
        moments[k] = (delta.T @ delta) / len(delta)
    return moments

def signed_moment_differences(moments):
    out = {}
    prev = np.zeros_like(next(iter(moments.values())))
    for k in sorted(moments):
        out[k] = moments[k] - prev
        prev = moments[k]
    return out

def extract_blocks(delta_moments, ranks):
    '''
    Extract top positive eigendirections of each signed Delta M_k.
    Returns per-rung basis, signed eigenvalues, and eigengap.
    This is a practical estimator, not an exact guarantee for finite samples.
    '''
    blocks, diagnostics = {}, {}
    for k, mat in delta_moments.items():
        vals, vecs = np.linalg.eigh((mat + mat.T) / 2)
        order = np.argsort(vals)[::-1]
        vals, vecs = vals[order], vecs[:, order]
        r = int(ranks[k-1])
        positive = int(np.sum(vals > 0))
        if r > positive:
            raise ValueError(
                f"Rung {k}: requested rank {r}, but only {positive} positive "
                "eigenvalues. Revisit rank or pair design."
            )
        blocks[k] = vecs[:, :r]
        gap = float(vals[r-1] - vals[r]) if r < len(vals) else float("nan")
        diagnostics[k] = {
            "eigenvalues": vals.tolist(),
            "positive_eigenvalues": positive,
            "selected_rank": r,
            "boundary_gap": gap,
            "negative_eigenvalue_mass": float(np.abs(vals[vals < 0]).sum()),
        }
    return blocks, diagnostics

def factor_probe_r2(z, meta, basis, factor, train_mask, test_mask):
    '''Linear ridge readout from one block; R2 computed on held-out rows.'''
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    y = meta[factor].to_numpy()
    if y.dtype.kind not in "iuf":
        # Encode categorical values consistently across the full metadata column.
        y, _ = __import__("pandas").factorize(y.astype(str))
    X = z @ basis
    model = Ridge(alpha=1.0)
    model.fit(X[train_mask], y[train_mask])
    pred = model.predict(X[test_mask])
    return float(r2_score(y[test_mask], pred, multioutput="variance_weighted"))
