"""Blend pool-trained members, scored on train.csv (members never saw train).

    python src/blend.py
Members: oof/pool_svc_dec.npy (SVC decision values) + oof/<tag>_head.npy (head probs).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import LABELS  # noqa: E402

y = pd.read_csv(ROOT / "data" / "train.csv")["model"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()


def logsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


svc = np.load(ROOT / "oof" / "pool_svc_dec.npy")
heads = sorted((ROOT / "oof").glob("*_head.npy"))
print(f"svc alone {balanced_accuracy_score(y, svc.argmax(1)):.4f}")
for h in heads:
    lp = np.log(np.load(h) + 1e-9)
    print(f"{h.name} alone {balanced_accuracy_score(y, lp.argmax(1)):.4f}")
    for T in [0.05, 0.1, 0.2]:
        ls = logsm(svc / T)
        row = [f"{balanced_accuracy_score(y, (w * ls + (1 - w) * lp).argmax(1)):.4f}" for w in np.linspace(0, 1, 11)]
        print(f"  T={T:<5} w_svc 0..1: {' '.join(row)}")
