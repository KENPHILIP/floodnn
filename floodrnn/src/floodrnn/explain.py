"""Explainability: gradient x input saliency (from BPTT) and permutation feature importance."""
import numpy as np
from sklearn.metrics import average_precision_score

def saliency(model, X, batch=512):
    """Mean |dL/dx * x| per (time step, feature) for the predicted logit. Uses the model's own backward pass."""
    acc = np.zeros(X.shape[1:]); n = 0
    for s in range(0, len(X), batch):
        xb = X[s:s + batch]; out, ctx = model.forward(xb)
        _, dx, _ = model.backward(np.ones(len(xb)), ctx, want_dx=True)   # d(sum logit)/dx
        acc += np.abs(dx * xb).sum(0); n += len(xb)
    return acc / n

def permutation_importance(model, X, y, feature_names, n_repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, model.predict(X)); res = {}
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy(); perm = rng.permutation(len(X)); Xp[:, :, j] = X[perm][:, :, j]
            drops.append(base - average_precision_score(y, model.predict(Xp)))
        res[name] = (float(np.mean(drops)), float(np.std(drops)))
    return base, res
