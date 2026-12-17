import numpy as np

class ZCAWhitening:
    def __init__(self, eps=1e-5):
        self.eps = eps
        self.mean_ = None
        self.W_ = None

    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        xc = x - self.mean_
        cov = (xc.T @ xc) / max(1, len(xc) - 1)
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 0.0)
        self.W_ = (vecs * (1.0 / np.sqrt(vals + self.eps))) @ vecs.T
        return self

    def transform(self, x):
        if self.W_ is None:
            raise RuntimeError("Call fit before transform.")
        return (np.asarray(x, dtype=np.float64) - self.mean_) @ self.W_
