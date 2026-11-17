"""K5: ensemble submission. Internet off; attaches the outputs of K1-K4 plus the base models.

1. Read each member's validation predictions on train.csv (members were fit on the pool only).
2. Grid-search blend weights on those (balanced accuracy).
3. Run every member with weight > 0 on test.csv and write submission.parquet.
Members whose outputs are missing are skipped, so this works with any subset of K1-K4.
"""
import json

import numpy as np
import pandas as pd

from ntl.common import LABELS, bal_acc, find, find_model, labels_of, load_test, load_train, log, out_dir
from ntl.blend import combine, fit_weights, to_logp

OUT = out_dir("k5_ensemble_submit")
train, test = load_train(), load_test()
yt = labels_of(train)
log(f"train={len(train)} test={len(test)}")

reports = {}
for key in ["k1", "k2", "k3", "k4"]:
    rp = find(f"{key}_report.json", required=False)
    vp = find(f"{key}_val.npy", required=False)
    if rp and vp:
        reports[key] = (json.load(open(rp)), np.load(vp))
        log(f"member {key}: val bal_acc {reports[key][0]['val_bal_acc']:.4f}")
    else:
        log(f"member {key}: outputs not attached, skipped")
assert reports, "no members attached"

val_logps = {k: to_logp(v, r["kind"], r.get("T", 1.0)) for k, (r, v) in reports.items()}
weights, val_score = fit_weights(val_logps, yt, step=0.1 if len(reports) <= 4 else 0.2)

texts = test["text"].tolist()
test_logps = {}
for key, w in weights.items():
    if w <= 0:
        continue
    r = reports[key][0]
    if key == "k1":
        import joblib
        from ntl.svc import svc_decision
        test_logps[key] = to_logp(svc_decision(joblib.load(find("k1_svc.joblib")), texts), "dec", r["T"])
    elif key in ("k2", "k3"):
        import torch
        from ntl.embed import embed_texts
        from ntl.head import predict_head
        ck = torch.load(find(f"{key}_head.pt"), weights_only=False)
        if key == "k2":
            mp = find_model("NTL_QWEN_EMB06", ["qwen-3-embedding", "0.6b"], hf_fallback="Qwen/Qwen3-Embedding-0.6B")
        else:
            mp = find_model("NTL_QWEN_EMB4B", ["qwen-3-embedding", "/4b"], hf_fallback="Qwen/Qwen3-Embedding-4B")
        E, _ = embed_texts(texts, mp, layers=ck["meta"]["layers"], bs=16, max_len=ck["meta"]["max_len"])
        test_logps[key] = to_logp(predict_head(ck["head"], E), "prob")
    elif key == "k4":
        import torch
        from ntl.lora import load_lora, predict_lora
        ck = torch.load(find("k4_lora.pt"), weights_only=False)
        mp = find_model("NTL_QWEN3_06", ["/qwen-3/", "0.6b"], exclude=["embedding"], hf_fallback="Qwen/Qwen3-0.6B")
        tok, model = load_lora(mp, ck["state"], ck["cfg"]["r"], ck["cfg"]["alpha"])
        test_logps[key] = to_logp(predict_lora(tok, model, texts, max_len=ck["cfg"]["max_len"]), "prob")
        del model
    log(f"test predictions done for {key}")

score = combine(test_logps, weights)
sub = pd.DataFrame({"id": test["id"], "model": [LABELS[i] for i in score.argmax(1)]})
assert len(sub) == len(test) and sub["id"].is_unique and sub["model"].isin(LABELS).all() and sub.notna().all().all()
sub.to_parquet("submission.parquet", index=False)
json.dump({"weights": weights, "val_bal_acc": val_score,
           "members": {k: r["val_bal_acc"] for k, (r, _) in reports.items()}},
          open(f"{OUT}/k5_report.json", "w"), indent=2)
log(f"wrote submission.parquet ({len(sub)} rows); predicted distribution:\n{sub['model'].value_counts().to_string()}")
