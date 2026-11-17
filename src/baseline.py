"""Name That LLM - TF-IDF + linear model baseline.

Runs unchanged locally (reads ./data) and as a Kaggle notebook/script
(reads /kaggle/input/competitions/name-that-llm). Writes submission.parquet
to the working directory.

    python src/baseline.py            # 5-fold GroupKFold CV + fit + predict
    python src/baseline.py --no-cv    # skip CV (what the Kaggle rerun uses)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]

KAGGLE_DIR = Path("/kaggle/input/competitions/name-that-llm")
LOCAL_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR = KAGGLE_DIR if KAGGLE_DIR.exists() else LOCAL_DIR


def build_vectorizers():
    # Character n-grams capture punctuation / formatting habits (em-dashes,
    # curly quotes, list markers); word n-grams capture vocabulary and phrasing.
    char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=2,
                           sublinear_tf=True, lowercase=False, max_features=300_000)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                           sublinear_tf=True, lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                           max_features=200_000)
    return char, word


def featurize(train_text, other_texts):
    char, word = build_vectorizers()
    X = hstack([char.fit_transform(train_text), word.fit_transform(train_text)]).tocsr()
    others = [hstack([char.transform(t), word.transform(t)]).tocsr() for t in other_texts]
    return X, others


def make_model():
    return LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced")


def cross_validate(train: pd.DataFrame, n_splits: int = 5) -> float:
    oof = np.empty(len(train), dtype=object)
    gkf = GroupKFold(n_splits=n_splits)
    for fold, (tr, va) in enumerate(gkf.split(train, train["model"], groups=train["prompt_id"])):
        X_tr, (X_va,) = featurize(train["text"].iloc[tr], [train["text"].iloc[va]])
        clf = make_model().fit(X_tr, train["model"].iloc[tr])
        oof[va] = clf.predict(X_va)
        score = balanced_accuracy_score(train["model"].iloc[va], oof[va])
        print(f"fold {fold}: balanced_acc={score:.4f}")
    total = balanced_accuracy_score(train["model"], oof)
    print(f"OOF balanced accuracy: {total:.4f}")
    return total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--out", default="submission.parquet")
    args, _ = ap.parse_known_args(argv)  # tolerate Jupyter's own argv

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    print(f"data dir: {DATA_DIR}  train={train.shape}  test={test.shape}")
    assert set(train["model"]) <= set(LABELS), set(train["model"]) - set(LABELS)

    if not args.no_cv:
        cross_validate(train)

    X, (X_test,) = featurize(train["text"], [test["text"]])
    clf = make_model().fit(X, train["model"])
    preds = clf.predict(X_test)

    sub = pd.DataFrame({"id": test["id"], "model": preds})
    assert sub["model"].isin(LABELS).all() and sub["id"].is_unique and not sub.isna().any().any()
    sub.to_parquet(args.out, index=False)
    print(f"wrote {args.out} ({len(sub)} rows)")
    print(sub["model"].value_counts().head(), file=sys.stderr)


if __name__ == "__main__":
    main()
