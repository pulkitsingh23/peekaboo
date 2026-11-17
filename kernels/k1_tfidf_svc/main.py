"""K1: char 1-5 + word 1-2 TF-IDF LinearSVC on the open pool.

Stage 1 (validation): fit on pool only, score all train.csv  -> k1_val.npy, k1_report.json
Stage 2 (final):      fit on pool + train                    -> k1_svc.joblib
Local reference: pool -> train balanced accuracy 0.498.
"""
import os

import joblib
import numpy as np
import pandas as pd

from ntl.common import SMOKE, bal_acc, labels_of, load_pool, load_train, log, out_dir, save_json
from ntl.svc import fit_svc, svc_decision

OUT = out_dir("k1_tfidf_svc")
train, pool = load_train(), load_pool()
yt = labels_of(train)
log(f"train={len(train)} pool={len(pool)} smoke={SMOKE}")

m = fit_svc(pool["text"].tolist(), labels_of(pool), smoke=SMOKE)
val = svc_decision(m, train["text"].tolist())
score = bal_acc(yt, val)
log(f"K1 validation (pool -> train) balanced accuracy = {score:.4f}")
np.save(os.path.join(OUT, "k1_val.npy"), val)
save_json({"member": "k1", "kind": "dec", "T": 0.1, "val_bal_acc": score, "n_pool": len(pool)},
          os.path.join(OUT, "k1_report.json"))
del m

full = pd.concat([pool, train[["text", "model"]]], ignore_index=True)
m = fit_svc(full["text"].tolist(), labels_of(full), smoke=SMOKE)
joblib.dump(m, os.path.join(OUT, "k1_svc.joblib"), compress=3)
log("saved k1_svc.joblib")
