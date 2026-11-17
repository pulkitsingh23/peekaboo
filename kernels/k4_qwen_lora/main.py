"""K4: LoRA fine-tune of Qwen3-0.6B (base LM) as an 18-way sequence classifier on the open pool.
LoRA r=16 on all attention + MLP projections; trainable head + adapters only.
Validation: train on pool (capped 6000/class), score all of train.csv -> k4_val.npy, k4_report.json
Artifact:   k4_lora.pt (trainable tensors only)."""
import os

import numpy as np

from ntl.common import SMOKE, bal_acc, find_model, labels_of, load_pool, load_train, log, out_dir, save_json
from ntl.lora import predict_lora, trainable_state, train_lora

OUT = out_dir("k4_qwen_lora")
CFG = dict(r=16, alpha=32, max_len=256, bs=16, lr=2e-4, epochs=1)
path = find_model("NTL_QWEN3_06", ["/qwen-3/", "0.6b"], exclude=["embedding"], hf_fallback="Qwen/Qwen3-0.6B")
train, pool = load_train(), load_pool(cap_per_class=6000)
yt, yp = labels_of(train), labels_of(pool)
log(f"train={len(train)} pool={len(pool)} base={path} cfg={CFG}")

tok, model = train_lora(path, pool["text"].tolist(), yp, epochs=CFG["epochs"], bs=CFG["bs"], lr=CFG["lr"],
                        max_len=CFG["max_len"], r=CFG["r"], alpha=CFG["alpha"], time_budget_s=7 * 3600,
                        eval_texts=train["text"].tolist(), eval_y=yt, eval_every=50 if SMOKE else 2000)
val = predict_lora(tok, model, train["text"].tolist(), max_len=CFG["max_len"])
score = bal_acc(yt, val)
log(f"K4 validation (pool -> train) balanced accuracy = {score:.4f}")
np.save(os.path.join(OUT, "k4_val.npy"), val)
import torch
torch.save({"state": trainable_state(model), "cfg": CFG}, os.path.join(OUT, "k4_lora.pt"))
save_json({"member": "k4", "kind": "prob", "val_bal_acc": score, "n_pool": len(pool), **CFG},
          os.path.join(OUT, "k4_report.json"))
log("saved k4_lora.pt")
