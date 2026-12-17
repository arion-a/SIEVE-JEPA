"""Shapes3D loading (DeepMind 3dshapes.h5) and a tiny synthetic 'fake' grid for smoke tests."""
import numpy as np
from pathlib import Path

from sieve_core import DIMS_FULL, H5_ORDER, PICKCUBE, SHAPES3D, codes_for

URL = "https://storage.googleapis.com/3d-shapes/3dshapes.h5"  # 267,573,662 bytes (checked with HTTP HEAD)
FAKE_DIMS = (4, 4, 4, 3, 2, 5)


def _hue_rgb(i, n):
    h = i / n
    return 0.5 + 0.5 * np.cos(2 * np.pi * (h[:, None] + np.array([0, 1 / 3, 2 / 3])[None]))


def render_fake(dims):
    codes = codes_for(dims)
    N = len(codes)
    img = np.zeros((N, 64, 64, 3), np.float32)
    fl, wl, ob = (_hue_rgb(codes[:, j], dims[j]) for j in range(3))
    img[:, 40:] = fl[:, None, None, :]
    img[:, :40] = wl[:, None, None, :]
    for n in range(N):
        s = 8 + 4 * codes[n, 3]
        x = 6 + 10 * codes[n, 5]
        y = 24 + (6 if codes[n, 4] else 0)
        img[n, y:y + s, x:x + s] = ob[n]
    return (img * 255).astype(np.uint8), codes


def canonical_order(codes, dims):
    """Pure: permutation that puts the rows of a full grid into C-order of `dims` (last axis fastest); asserts the grid is complete and unique."""
    flat = np.ravel_multi_index(tuple(codes.T), dims)
    assert len(flat) == int(np.prod(dims)) and len(np.unique(flat)) == len(flat), "metadata is not a complete full-factorial grid"
    return np.argsort(flat)


def load_pickcube(cache):
    """PickCube grid from <cache>/pickcube/{images.npy, metadata.csv} (metadata holds categorical level ids 'L0'..). Rows are re-ordered into
    C-order of the factor axes so that the flat index <-> factor codes layout holds (asserted)."""
    import csv
    d = Path(cache) / "pickcube"
    rows = list(csv.DictReader(open(d / "metadata.csv")))
    codes = np.array([[int(r[f][1:]) for f in PICKCUBE.axes] for r in rows])
    assert (codes.max(0) + 1 == np.array(PICKCUBE.dims)).all(), "level counts differ from the PickCube layout"
    perm = canonical_order(codes, PICKCUBE.dims)
    ids = np.array([int(r["image_id"]) for r in rows])[perm]
    im = np.load(d / "images.npy", mmap_mode="r")
    assert im.shape[1:] == (96, 96, 3) and im.dtype == np.uint8, (im.shape, im.dtype)
    out = np.ascontiguousarray(im[ids])
    assert (codes_for(PICKCUBE.dims) == codes[perm]).all()
    return out


def load(kind, cache):
    """Returns images uint8 (N,H,W,3), Layout, codes (N,K) int in the layout's flat-index order."""
    if kind == "fake":
        im, codes = render_fake(FAKE_DIMS)
        return im, SHAPES3D._replace(dims=FAKE_DIMS), codes
    if kind == "pickcube":
        return load_pickcube(cache), PICKCUBE, codes_for(PICKCUBE.dims)
    import h5py
    cache = Path(cache)
    npy = cache / "shapes3d_images.npy"
    codes = codes_for(DIMS_FULL)
    if npy.exists():
        return np.load(npy, mmap_mode="r"), SHAPES3D, codes
    with h5py.File(cache / "3dshapes.h5", "r") as f:
        labels = f["labels"][:]
        assert labels.shape == (480000, 6), labels.shape
        # verify the assumed flat-index <-> factor layout against the file's own labels
        for j in range(6):
            _, inv = np.unique(np.round(labels[:, j], 6), return_inverse=True)
            assert (inv == codes[:, j]).all(), f"label layout mismatch on axis {j} ({H5_ORDER[j]})"
        im = f["images"][:]
    assert im.shape == (480000, 64, 64, 3) and im.dtype == np.uint8
    np.save(npy, im)
    return im, SHAPES3D, codes
