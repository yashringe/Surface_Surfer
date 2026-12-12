"""Curved surface coordinates: rows of writing bend over diagonal folds, and stop cleanly where a
fold hides the cloth behind it."""

import numpy as np

from surfacetype.curved import curved_anchor


def _grid(h=120, w=160, s=0.005):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    return xs * s, ys * s


def test_rows_bend_over_a_diagonal_fold():
    X, Y = _grid()
    Z = 2.0 + 0.08 * np.exp(-(((X - 0.4) - (Y - 0.3)) / 0.08) ** 2)  # a ridge running at 45°
    P = np.stack([X, Y, Z], -1).astype(np.float32)
    ca = curved_anchor(P, np.ones(X.shape, bool), max_side=400)
    row = ca.uv[60, :, 1]
    # Without the fold the row would keep one v; over it the row climbs and drops by centimetres.
    assert np.ptp(row) > 0.02, np.ptp(row)
    flat = curved_anchor(np.stack([X, Y, np.full_like(X, 2.0)], -1).astype(np.float32), np.ones(X.shape, bool), max_side=400)
    assert np.ptp(flat.uv[60, :, 1]) < 1e-3


def test_hidden_cloth_behind_a_fold_is_a_clean_cut():
    X, Y = _grid()
    # The near cloth (top) is 30 cm closer than the far cloth (bottom); the depth model blurs the
    # cliff into a ramp a few pixels tall.
    t = np.clip((Y - 0.3) / 0.03, 0, 1)
    Z = 1.7 + 0.3 * (3 * t**2 - 2 * t**3)
    P = np.stack([X, Y, Z], -1).astype(np.float32)
    ca = curved_anchor(P, np.ones(X.shape, bool), max_side=400)
    steps = np.abs(np.diff(ca.uv[:, 80, 1]))
    # Almost all of the hidden stretch is one jump, not smeared over the ramp's rows.
    assert steps.max() > 0.8 * (steps.sum() - np.median(steps) * len(steps)), (steps.max(), steps.sum())
