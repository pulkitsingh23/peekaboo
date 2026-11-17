"""Per-prompt assignment post-processing.

Each prompt is answered once by (almost) every model, so within a prompt group the
predictions should be a one-to-one matching. We solve it with the Hungarian algorithm
on log-probabilities. On test, prompt groups are unknown, so we estimate them by
clustering passages on topic (content-word TF-IDF), then match within each cluster.

    python src/assign.py oof/<name>.npy [more.npy ...]   # averages the given OOFs
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import LABELS  # noqa: E402


def assign_groups(probs: np.ndarray, groups: np.ndarray, eps=1e-9) -> np.ndarray:
    """Hungarian matching inside each group. Groups larger than K get multiple 'slots' per label."""
    K = probs.shape[1]
    pred = probs.argmax(1).copy()
    logp = np.log(probs + eps)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) < 2:
            continue
        reps = int(np.ceil(len(idx) / K))
        cost = -np.tile(logp[idx], (1, reps))  # n x (K*reps)
        r, c = linear_sum_assignment(cost)
        pred[idx[r]] = c % K
    return pred


def topic_clusters(texts, n_clusters=None, distance_threshold=None) -> np.ndarray:
    """Cluster passages by topic. Content words only (stop words removed, lowercase)."""
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1,
                        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b").fit_transform(texts)
    ac = AgglomerativeClustering(n_clusters=n_clusters, distance_threshold=distance_threshold,
                                 metric="cosine", linkage="average")
    return ac.fit_predict(X.toarray())


if __name__ == "__main__":
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    y = tr["model"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    probs = np.mean([np.load(p) for p in sys.argv[1:]], axis=0)
    print(f"argmax              {balanced_accuracy_score(y, probs.argmax(1)):.4f}")
    print(f"oracle prompt groups {balanced_accuracy_score(y, assign_groups(probs, tr['prompt_id'].to_numpy())):.4f}")
    n_true = tr["prompt_id"].nunique()
    for k in [n_true, int(n_true * 1.2), int(n_true * 1.5)]:
        cl = topic_clusters(tr["text"], n_clusters=k)
        print(f"clusters k={k:4d} ARI={adjusted_rand_score(tr['prompt_id'], cl):.3f} "
              f"bal_acc={balanced_accuracy_score(y, assign_groups(probs, cl)):.4f}")
