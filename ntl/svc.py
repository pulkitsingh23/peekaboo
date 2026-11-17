import numpy as np

from ntl.common import K, log


def make_vectorizers(smoke=False):
    from sklearn.feature_extraction.text import TfidfVectorizer
    md = 1 if smoke else 5
    return [
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=md, sublinear_tf=True,
                        lowercase=False, max_features=1_000_000, dtype=np.float32),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=min(md, 3), sublinear_tf=True,
                        token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=500_000, dtype=np.float32),
    ]


def fit_svc(texts, y, C=0.3, smoke=False):
    from scipy.sparse import hstack
    from sklearn.svm import LinearSVC
    vecs = make_vectorizers(smoke)
    X = hstack([v.fit_transform(texts) for v in vecs]).tocsr()
    log(f"svc features {X.shape}")
    clf = LinearSVC(C=C, class_weight="balanced").fit(X, y)
    return {"vecs": vecs, "clf": clf}


def svc_decision(model, texts):
    from scipy.sparse import hstack
    X = hstack([v.transform(texts) for v in model["vecs"]]).tocsr()
    dec = np.full((len(texts), K), -10.0, np.float32)
    dec[:, model["clf"].classes_] = model["clf"].decision_function(X)
    return dec
