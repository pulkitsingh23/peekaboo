"""Train a linear/MLP head on cached embeddings: fit on pool, evaluate on train.csv.

    python src/emb_head.py --tag q3e06 [--layers 0 1 2 3 4 5] [--hidden 0]
-> oof/<tag>_head.npy (train probs)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import LABELS  # noqa: E402
from pool_linear import load_pool  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
L2I = {l: i for i, l in enumerate(LABELS)}


def select(X, layers, H):
    if layers is None:
        return X
    return np.concatenate([X[:, l * H:(l + 1) * H] for l in layers], 1)


def train_head(Xtr, ytr, Xev, yev, hidden=0, epochs=20, lr=2e-3, wd=1e-4, bs=512, drop=0.2, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    Xt, Xe = T(Xtr).to(DEV), T(Xev).to(DEV)
    yt = torch.tensor(ytr, device=DEV)
    d = Xt.shape[1]
    net = (torch.nn.Sequential(torch.nn.Dropout(drop), torch.nn.Linear(d, 18)) if hidden == 0 else
           torch.nn.Sequential(torch.nn.Dropout(drop), torch.nn.Linear(d, hidden), torch.nn.GELU(),
                               torch.nn.Dropout(drop), torch.nn.Linear(hidden, 18))).to(DEV)
    # class-balanced loss (pool is imbalanced; metric is balanced accuracy)
    cnt = np.bincount(ytr, minlength=18).astype(float)
    w = torch.tensor(cnt.sum() / (18 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(Xt) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    best, best_p = -1, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=DEV)
        for s in range(0, len(Xt), bs):
            b = perm[s:s + bs]
            loss = torch.nn.functional.cross_entropy(net(Xt[b]), yt[b], weight=w, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            p = torch.softmax(net(Xe), -1).cpu().numpy()
        s = balanced_accuracy_score(yev, p.argmax(1))
        print(f"  ep {ep:2d} eval bal_acc={s:.4f}", flush=True)
        if s > best:
            best, best_p = s, p
    return best, best_p, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="indices into the saved layer list")
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    a = ap.parse_args()

    import json
    meta = json.load(open(ROOT / "emb" / f"{a.tag}_meta.json"))
    H = meta["hidden"]
    Xp = select(np.load(ROOT / "emb" / f"{a.tag}_pool.npy", mmap_mode="r"), a.layers, H).astype(np.float32)
    Xt = select(np.load(ROOT / "emb" / f"{a.tag}_train.npy"), a.layers, H).astype(np.float32)
    yp = load_pool()["model"].map(L2I).to_numpy()
    yt = pd.read_csv(ROOT / "data" / "train.csv")["model"].map(L2I).to_numpy()
    print(f"pool {Xp.shape} train {Xt.shape}", flush=True)
    best, best_p, last_p = train_head(Xp, yp, Xt, yt, a.hidden, a.epochs, a.lr, a.wd)
    last = balanced_accuracy_score(yt, last_p.argmax(1))
    print(f"{a.tag} head: best-epoch {best:.4f} (optimistic)  last-epoch {last:.4f}")
    np.save(ROOT / "oof" / f"{a.tag}_head.npy", last_p)  # last epoch = honest number


if __name__ == "__main__":
    main()
