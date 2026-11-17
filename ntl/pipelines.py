import os

import numpy as np

from ntl.common import SMOKE, bal_acc, labels_of, load_pool, load_train, log, save_json
from ntl.embed import embed_texts
from ntl.head import predict_head, train_head


def run_emb_head(key, model_path, out, cap_per_class=None, bs=32, max_len=384, epochs=20, hidden=1024):
    """Frozen LM multi-layer embeddings -> MLP head.
    Validation: head fit on pool, scored on train. Final: head fit on pool + train -> <key>_head.pt"""
    import torch
    train, pool = load_train(), load_pool(cap_per_class)
    yt, yp = labels_of(train), labels_of(pool)
    log(f"{key}: train={len(train)} pool={len(pool)} model={model_path}")
    E, meta = embed_texts(pool["text"].tolist() + train["text"].tolist(), model_path, bs=bs, max_len=max_len)
    Ep, Et = E[:len(pool)], E[len(pool):]
    ep = 3 if SMOKE else epochs

    st = train_head(Ep, yp, hidden=hidden, epochs=ep, eval_X=Et, eval_y=yt)
    val = predict_head(st, Et)
    score = bal_acc(yt, val)
    log(f"{key} validation (pool -> train) balanced accuracy = {score:.4f}")
    np.save(os.path.join(out, f"{key}_val.npy"), val)
    save_json({"member": key, "kind": "prob", "val_bal_acc": score, "n_pool": len(pool), **meta},
              os.path.join(out, f"{key}_report.json"))

    st = train_head(E, np.concatenate([yp, yt]), hidden=hidden, epochs=ep)
    torch.save({"head": st, "meta": meta}, os.path.join(out, f"{key}_head.pt"))
    log(f"saved {key}_head.pt")
