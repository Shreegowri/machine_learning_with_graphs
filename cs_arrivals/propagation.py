"""Fifty-step reference Autoscale with optional no-propagation choices."""
import numpy as np

from correct_smooth.propagation import diffuse, normalize


def corrected(op, probabilities, train, train_y, alpha, steps, sigma=None):
    if alpha == 0 or not len(train):
        return probabilities
    r = np.zeros_like(probabilities)
    r[train] = -probabilities[train]
    r[train, train_y] += 1
    if sigma is None:
        sigma = np.abs(r[train]).sum(dtype=np.float64) / len(train)
    r = diffuse(op, r, alpha, steps, clip=(-1, 1))
    mag = np.abs(r).sum(axis=1, keepdims=True)
    factor = np.ones_like(mag)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        np.divide(sigma, mag, where=mag > 0, out=factor)
    factor[(~np.isfinite(factor)) | (factor > 1000)] = 1
    return probabilities + factor * r


def smoothed(op, scores, train, train_y, alpha, steps):
    base = scores.copy()
    base[train] = 0
    base[train, train_y] = 1
    if alpha == 0:
        return np.clip(base,0,1)
    return diffuse(op, base, alpha, steps, clip=(0,1))


def select(op, p, train, train_y, val, val_y, cfg):
    best_count = -1
    best = None
    for ac in cfg["correction_grid"]:
        c = corrected(op, p, train, train_y, ac, cfg["steps"])
        for asm in cfg["smoothing_grid"]:
            scores = smoothed(op, c, train, train_y, asm, cfg["steps"])
            count = int((scores[val].argmax(1) == val_y).sum())
            if count > best_count:
                best_count = count
                best = dict(ac=ac, asm=asm, steps=cfg["steps"], validation_accuracy=count/len(val))
    return best


def frozen(settings):
    def predict(op, p, train, train_y, sigma=None):
        c = corrected(op, p, train, train_y, settings["ac"],settings["steps"],sigma)
        return {"cs": smoothed(op, c, train, train_y, settings["asm"],settings["steps"])}
    return predict
