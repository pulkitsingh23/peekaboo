"""Linear TF-IDF model trained on the external open pool, validated on all of train.csv.

The open pool (crtproduction/name-that-llm-open-pool) excludes train prompts, so scoring on
train.csv is a leak-free proxy for unseen-prompt test performance.

    python src/pool_linear.py                # fit on pool, score on train -> oof/pool_svc.npy
    python src/pool_linear.py --final        # fit on pool + train, save models/pool_svc.joblib
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import LABELS  # noqa: E402

POOL = ROOT / "data" / "external" / "open_pool" / "ntl_open_pool.parquet"
L2I = {l: i for i, l in enumerate(LABELS)}


def load_pool(max_rows=None, seed=0):
    p = pd.read_parquet(POOL, columns=["text", "model", "flag_kb_proxy_after_ruling", "match_weight"])
    p = p[~p["flag_kb_proxy_after_ruling"]].reset_index(drop=True)
    if max_rows and len(p) > max_rows:
        p = p.sample(max_rows, random_state=seed).reset_index(drop=True)
    return p


class Feats:
    def __init__(self):
        self.vs = [
            TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=5, sublinear_tf=True,
                            lowercase=False, max_features=1_000_000, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                            token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=500_000, dtype=np.float32),
        ]

    def fit_transform(self, t):
        return hstack([v.fit_transform(t) for v in self.vs]).tocsr()

    def transform(self, t):
        return hstack([v.transform(t) for v in self.vs]).tocsr()


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    pool = load_pool(a.max_rows)
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    fit_df = pd.concat([pool, tr], ignore_index=True) if a.final else pool
    print(f"fit rows={len(fit_df)}", flush=True)

    f = Feats()
    X = f.fit_transform(fit_df["text"])
    print(f"features {X.shape} ({time.time()-t0:.0f}s)", flush=True)
    y = fit_df["model"].map(L2I).to_numpy()
    clf = LinearSVC(C=a.C, class_weight="balanced").fit(X, y)
    print(f"fit done ({time.time()-t0:.0f}s)", flush=True)

    if a.final:
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump({"feats": f, "clf": clf}, ROOT / "models" / "pool_svc.joblib", compress=3)
        print("saved models/pool_svc.joblib")
        return

    dec = clf.decision_function(f.transform(tr["text"]))
    yt = tr["model"].map(L2I).to_numpy()
    print(f"pool->train bal_acc={balanced_accuracy_score(yt, dec.argmax(1)):.4f}  ({time.time()-t0:.0f}s)")
    (ROOT / "oof").mkdir(exist_ok=True)
    np.save(ROOT / "oof" / "pool_svc_dec.npy", dec)
    np.save(ROOT / "oof" / "pool_svc.npy", softmax(dec, 0.1))


if __name__ == "__main__":
    main()
