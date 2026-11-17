import itertools

import numpy as np

from ntl.common import bal_acc, log, log_softmax


def to_logp(arr, kind, T=1.0):
    """Member output -> log-probabilities. kind: 'dec' (SVC decision values) or 'prob'."""
    if kind == "dec":
        return log_softmax(np.asarray(arr) / T)
    return np.log(np.clip(arr, 1e-9, 1.0))


def fit_weights(val_logps, y, step=0.1):
    """Grid search simplex weights maximising balanced accuracy on validation log-probs."""
    names = list(val_logps)
    grid = np.round(np.arange(0, 1 + 1e-9, step), 3)
    best = (-1, None)
    for w in itertools.product(grid, repeat=len(names)):
        if abs(sum(w) - 1) > 1e-6:
            continue
        s = bal_acc(y, sum(wi * val_logps[n] for wi, n in zip(w, names)))
        if s > best[0] + 1e-9:
            best = (s, dict(zip(names, w)))
    log(f"blend weights {best[1]} -> val bal_acc {best[0]:.4f}")
    return best[1], best[0]


def combine(logps, weights):
    return sum(weights[n] * logps[n] for n in weights if weights[n] > 0)
