"""Experiment harness: GroupKFold OOF probabilities for several feature/model configs.

    python src/exp.py <config> [<config> ...]

Saves OOF probs to oof/<config>.npy (rows aligned to train.csv, cols = LABELS order).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import LABELS  # noqa: E402

OOF_DIR = ROOT / "oof"
OOF_DIR.mkdir(exist_ok=True)


def vec(kind):
    if kind == "char15":
        return TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=2, sublinear_tf=True,
                               lowercase=False, max_features=300_000)
    if kind == "charwb25":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                               lowercase=False)
    if kind == "char36":
        return TfidfVectorizer(analyzer="char", ngram_range=(3, 6), min_df=3, sublinear_tf=True,
                               lowercase=False, max_features=500_000)
    if kind == "word12":
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                               token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    if kind == "word13":
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 3), min_df=2, sublinear_tf=True,
                               token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    if kind == "word1":
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 1), min_df=1, sublinear_tf=True,
                               token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    raise KeyError(kind)


CONFIGS = {
    # name: (vectorizer kinds, model factory)
    "lr_c15_w12": (["char15", "word12"], lambda: LogisticRegression(C=10, max_iter=3000)),
    "lr_c15_w12_C30": (["char15", "word12"], lambda: LogisticRegression(C=30, max_iter=3000)),
    "svc_c15_w12": (["char15", "word12"], lambda: CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)),
    "svc_cwb_w13": (["charwb25", "word13"], lambda: CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)),
    "svc_c36_w13": (["char36", "word13"], lambda: CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)),
    "sgd_c15_w12": (["char15", "word12"], lambda: SGDClassifier(loss="modified_huber", alpha=2e-5,
                                                                max_iter=50, random_state=0)),
}


def load():
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    y = tr["model"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    return tr, y


def folds(tr, n=5):
    return list(GroupKFold(n_splits=n).split(tr, groups=tr["prompt_id"]))


def run(name, tr, y, fs):
    kinds, make = CONFIGS[name]
    oof = np.zeros((len(tr), len(LABELS)))
    t = time.time()
    for tri, vai in fs:
        vs = [vec(k) for k in kinds]
        Xtr = hstack([v.fit_transform(tr["text"].iloc[tri]) for v in vs]).tocsr()
        Xva = hstack([v.transform(tr["text"].iloc[vai]) for v in vs]).tocsr()
        m = make().fit(Xtr, y[tri])
        p = m.predict_proba(Xva)
        oof[np.ix_(vai, m.classes_)] = p
    np.save(OOF_DIR / f"{name}.npy", oof)
    print(f"{name:20s} bal_acc={balanced_accuracy_score(y, oof.argmax(1)):.4f}  ({time.time()-t:.0f}s)", flush=True)
    return oof


if __name__ == "__main__":
    tr, y = load()
    fs = folds(tr)
    for name in sys.argv[1:] or CONFIGS:
        run(name, tr, y, fs)
