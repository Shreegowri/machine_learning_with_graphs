from __future__ import annotations

import numpy as np
from scipy import sparse


def normalize(adjacency, kind="symmetric"):
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv = np.zeros_like(degree, dtype=np.float32)
    np.divide(1.0, degree, out=inv, where=degree > 0)
    if kind == "symmetric":
        d = sparse.diags(np.sqrt(inv))
        return (d @ adjacency @ d).tocsr()
    if kind == "row":
        return (sparse.diags(inv) @ adjacency).tocsr()
    if kind == "column":
        return (adjacency @ sparse.diags(inv)).tocsr()
    raise ValueError(f"Unknown normalization: {kind}")


def diffuse(operator, initial, alpha, steps, clip=None, fixed_indices=None):
    if not 0 <= alpha <= 1 or steps < 0:
        raise ValueError("Invalid diffusion parameters")
    initial = np.asarray(initial, dtype=np.float32)
    result = initial.copy()
    for _ in range(steps):
        result = alpha * (operator @ result) + (1 - alpha) * initial
        if clip is not None:
            np.clip(result, *clip, out=result)
        if fixed_indices is not None:
            result[fixed_indices] = initial[fixed_indices]
    return result


def residuals(probabilities, train_indices, train_labels):
    """Accept only the permitted labels, never a whole-graph label vector."""
    train_indices = np.asarray(train_indices)
    train_labels = np.asarray(train_labels)
    if len(train_indices) == 0 or train_labels.shape != (len(train_indices),):
        raise ValueError("Provide one training label per training index, with a nonempty training set")
    if not np.isfinite(probabilities).all():
        raise ValueError("Base predictions must be finite")
    error = np.zeros_like(probabilities, dtype=np.float32)
    error[train_indices] = np.eye(probabilities.shape[1], dtype=np.float32)[train_labels] - probabilities[train_indices]
    return error


def correct(probabilities, train_indices, train_labels, operator, alpha=0.9, steps=50,
            method="autoscale", scale=1.0):
    error = residuals(probabilities, train_indices, train_labels)
    if method == "autoscale":
        propagated = diffuse(operator, error, alpha, steps, clip=(-1, 1))
        sigma = np.abs(error[train_indices]).sum() / len(train_indices)
        mass = np.abs(propagated).sum(axis=1, keepdims=True)
        factors = np.ones_like(mass)
        # Subnormal residual mass can overflow this intermediate ratio. The
        # reference guard immediately replaces infinite/overlarge scales by 1.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            np.divide(sigma, mass, out=factors, where=mass > 0)
        factors[(~np.isfinite(factors)) | (factors > 1000)] = 1
        result = probabilities + factors * propagated
    elif method == "fixed":
        propagated = diffuse(operator, error, alpha, steps, fixed_indices=train_indices)
        result = probabilities + scale * propagated
    else:
        raise ValueError(f"Unknown correction: {method}")
    return np.where(np.isfinite(result), result, probabilities).astype(np.float32)


def smooth(scores, label_indices, labels, operator, alpha=0.9, steps=50):
    initial = scores.copy()
    if len(label_indices) != len(labels):
        raise ValueError("Seed labels and indices must have equal lengths")
    initial[label_indices] = np.eye(scores.shape[1], dtype=np.float32)[labels]
    return diffuse(operator, initial, alpha, steps, clip=(0, 1))


def predict_cs(probabilities, train_indices, train_labels, adjacency, parameters):
    correction_operator = normalize(adjacency, "row" if parameters["method"] == "fixed" else "symmetric")
    corrected = correct(probabilities, train_indices, train_labels, correction_operator,
                        parameters["correction_alpha"], parameters["steps"],
                        parameters["method"], parameters.get("scale", 1.0))
    return smooth(corrected, train_indices, train_labels, normalize(adjacency),
                  parameters["smoothing_alpha"], parameters["steps"])


def tune_postprocessing(probabilities, adjacency, train_indices, train_labels, validation_indices,
                        validation_labels, alphas, scales, steps=50, methods=("autoscale", "fixed")):
    """Tune exclusively on explicit validation labels; batch candidate diffusions.

    Returns scores and parameters for each independently selected ablation.
    The FDiff grid also includes alpha=1, the paper's fixed harmonic diffusion.
    Ties are resolved by deterministic candidate order, never test performance.
    """
    sym, row = normalize(adjacency), normalize(adjacency, "row")
    n, c = probabilities.shape
    results = {}

    def retain(name, scores, parameters, corrected=None):
        accuracy = float(np.mean(scores[validation_indices].argmax(axis=1) == validation_labels))
        if name not in results or accuracy > results[name]["validation_accuracy"]:
            results[name] = {"scores": scores.copy(), "parameters": parameters.copy(),
                             "validation_accuracy": accuracy}
            if corrected is not None:
                results[name]["corrected"] = corrected.copy()

    for alpha in alphas:
        params = {"smoothing_alpha": alpha, "steps": steps}
        retain("smooth", smooth(probabilities, train_indices, train_labels, sym, alpha, steps), params)
        retain("lp", smooth(np.zeros_like(probabilities), train_indices, train_labels, sym, alpha, steps), params)

    for method, operator in [("autoscale", sym), ("fixed", row)]:
        if method not in methods:
            continue
        candidates, parameters = [], []
        for alpha in list(alphas) + ([1.0] if method == "fixed" and 1.0 not in alphas else []):
            base = correct(probabilities, train_indices, train_labels, operator, alpha, steps, method, 1.0)
            for scale in ([1.0] if method == "autoscale" else scales):
                corrected = base if method == "autoscale" else probabilities + scale * (base - probabilities)
                params = {"method": method, "correction_alpha": alpha, "scale": scale, "steps": steps}
                retain(f"correct_{method}", corrected, params)
                candidates.append(corrected)
                parameters.append(params)
        # All candidates share the graph; one sparse multiply handles all of them.
        initial = np.concatenate(candidates, axis=1)
        initial[train_indices] = np.tile(np.eye(c, dtype=np.float32)[train_labels], (1, len(candidates)))
        for alpha in alphas:
            outputs = diffuse(sym, initial, alpha, steps, clip=(0, 1))
            for j, params in enumerate(parameters):
                retain(f"cs_{method}", outputs[:, j * c:(j + 1) * c],
                       {**params, "smoothing_alpha": alpha}, candidates[j])
    return results

