"""Unrestricted, zero-padded normalized cross-correlation and k-Shape for 24h profiles."""
import numpy as np


def normalized(x):
    centered = x-x.mean(axis=1, keepdims=True)
    den = np.linalg.norm(centered, axis=1, keepdims=True)
    if (den <= 1e-12).any():
        raise ValueError("k-Shape requires a nonconstant daily profile")
    return centered/den


def shift_rows(x, shift):
    idx = np.arange(x.shape[1])[None, :]-np.asarray(shift)[:, None]
    return np.where((idx >= 0) & (idx < x.shape[1]), np.take_along_axis(x, idx.clip(0,x.shape[1]-1), axis=1), 0)


def nearest(x, centers):
    lags = np.arange(1-x.shape[1], x.shape[1])
    best, shifts = [], []
    for center in centers:
        cc = x @ shift_rows(np.tile(center, (len(lags),1)), lags).T
        pos = cc.argmax(axis=1)
        best.append(1-cc[np.arange(len(x)), pos].clip(-1,1))
        shifts.append(lags[pos])
    return np.stack(best, axis=1), np.stack(shifts, axis=1)


def shape_fit(x, k, seed):
    z = normalized(x)
    centers = z[np.random.default_rng(seed).choice(len(z), k, replace=False)]
    best = np.inf
    for step in range(1, 101):
        distances, shifts = nearest(z, centers)
        lab = distances.argmin(axis=1)
        objective = np.square(distances[np.arange(len(x)), lab]).sum()
        if objective >= best-1e-10 or len(np.unique(lab)) < k:
            break
        best, labels = objective, lab.copy()
        for j in range(k):
            aligned = shift_rows(z[lab == j], -shifts[lab == j, j])
            y = aligned-aligned.mean(axis=1, keepdims=True)
            _, vec = np.linalg.eigh(y.T@y)
            c = vec[:, -1]
            centers[j] = c if (aligned@c).sum() >= 0 else -c
    if not np.isfinite(best):
        raise ValueError("Empty k-Shape start")
    return labels, best, step


def sbd_matrix(x):
    z = normalized(x)
    best = np.zeros((len(z), len(z)))
    for lag in range(z.shape[1]):
        cc = z[:, lag:] @ z[:, :z.shape[1]-lag].T
        np.maximum(best, cc, out=best)
        np.maximum(best, cc.T, out=best)
    d = 1-best.clip(-1,1)
    np.fill_diagonal(d, 0)
    return d
