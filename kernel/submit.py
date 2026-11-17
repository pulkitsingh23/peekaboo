"""Name That LLM - Kaggle submission (self-contained, internet off, GPU T4 x2).

Attach (see kernel-metadata.json):
  - competition  name-that-llm
  - dataset      crtproduction/name-that-llm-open-pool         (224k labelled passages, CC BY-SA 4.0)
  - model        qwen-lm/qwen-3-embedding/transformers/0.6b/1

Pipeline (all fit inside this notebook, nothing pre-trained by us):
  A. char 1-5 + word 1-2 TF-IDF LinearSVC on open pool + train     (CPU, child process)
  B. Qwen3-Embedding-0.6B frozen, mean-pooled hidden states from 6 layers
     -> MLP head trained on open pool + train                       (GPU)
  Blend: 0.2 * log_softmax(svc / 0.1) + 0.8 * log(head)
Local validation (members fit on pool only, scored on all of train.csv):
  SVC 0.498 | head 0.515 | blend 0.561 balanced accuracy.
"""
import glob
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

T0 = time.time()
LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
L2I = {l: i for i, l in enumerate(LABELS)}
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
ROOTS = ["/kaggle/input", os.path.join(HERE, "..", "data")]
SVC_T, SVC_W = 0.1, 0.2


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def find(pattern):
    for r in ROOTS:
        hits = sorted(glob.glob(os.path.join(r, "**", pattern), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(pattern)


def find_qwen_embedding():
    env = os.environ.get("NTL_QWEN_EMB")
    if env:
        return env
    for r in ROOTS:
        for c in sorted(glob.glob(os.path.join(r, "**", "config.json"), recursive=True)):
            low = c.lower().replace("_", "-")
            if "embedding" in low and "0.6b" in low:
                return os.path.dirname(c)
    return "Qwen/Qwen3-Embedding-0.6B"  # local dev fallback (HF cache)


# ---------------------------------------------------------------- A. TF-IDF SVC
def svc_member(fit_text, fit_y, test_text):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    vecs = [
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=5, sublinear_tf=True,
                        lowercase=False, max_features=1_000_000, dtype=np.float32),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                        token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=500_000, dtype=np.float32),
    ]
    X = hstack([v.fit_transform(fit_text) for v in vecs]).tocsr()
    Xt = hstack([v.transform(test_text) for v in vecs]).tocsr()
    clf = LinearSVC(C=0.3, class_weight="balanced").fit(X, fit_y)
    dec = np.zeros((len(test_text), len(LABELS)), np.float32)
    dec[:, clf.classes_] = clf.decision_function(Xt)
    return dec


# ---------------------------------------------------------------- B. Qwen embeddings + head
def embed_all(texts, path, bs=32, max_len=384):
    import torch
    from transformers import AutoModel, AutoTokenizer
    ngpu = max(torch.cuda.device_count(), 1)
    dev_names = [f"cuda:{i}" for i in range(ngpu)] if torch.cuda.is_available() else ["cpu"]
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    if os.environ.get("NTL_FP16"):  # reproduce T4 numerics locally
        dtype = torch.float16
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    models = [AutoModel.from_pretrained(path, torch_dtype=dtype).to(d).eval() for d in dev_names]
    n = models[0].config.num_hidden_layers
    layers = sorted(set(int(round(x)) for x in np.linspace(n / 6, n, 6)))
    H = models[0].config.hidden_size
    log(f"embedding {len(texts)} texts on {dev_names} dtype={dtype} layers={layers}")
    out = np.zeros((len(texts), len(layers) * H), np.float16)
    order = np.argsort(-np.array([len(t) for t in texts]))
    shards = [order[i::len(models)] for i in range(len(models))]

    @torch.no_grad()
    def run(model, dev, idx):
        for k, s in enumerate(range(0, len(idx), bs)):
            b = idx[s:s + bs]
            enc = tok([texts[i] for i in b], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(dev)
            hs = model(**enc, output_hidden_states=True).hidden_states
            m = enc["attention_mask"].unsqueeze(-1).float()
            f = torch.cat([(hs[l].float() * m).sum(1) / m.sum(1) for l in layers], -1)
            out[b] = torch.nan_to_num(f, 0.0, 6e4, -6e4).cpu().numpy().astype(np.float16)
            if dev == dev_names[0] and k % 500 == 0:
                log(f"  {dev}: {s}/{len(idx)}")

    th = [threading.Thread(target=run, args=(m, d, sh)) for m, d, sh in zip(models, dev_names, shards)]
    [t.start() for t in th]
    [t.join() for t in th]
    del models
    torch.cuda.empty_cache()
    return out


def train_head(Xtr, ytr, Xte, hidden=1024, epochs=20, lr=1e-3, wd=0.05, bs=512, drop=0.2, seed=0):
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    mu = Xtr.mean(0, dtype=np.float64).astype(np.float32)
    sd = Xtr.std(0, dtype=np.float64).astype(np.float32) + 1e-4
    Xt = torch.tensor((Xtr.astype(np.float32) - mu) / sd, device=dev)
    Xe = torch.tensor((Xte.astype(np.float32) - mu) / sd, device=dev)
    yt = torch.tensor(ytr, device=dev)
    nn = torch.nn
    net = nn.Sequential(nn.Dropout(drop), nn.Linear(Xt.shape[1], hidden), nn.GELU(),
                        nn.Dropout(drop), nn.Linear(hidden, len(LABELS))).to(dev)
    cnt = np.bincount(ytr, minlength=len(LABELS)).astype(float)
    w = torch.tensor(cnt.sum() / (len(LABELS) * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(Xt) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for s in range(0, len(Xt), bs):
            b = perm[s:s + bs]
            loss = nn.functional.cross_entropy(net(Xt[b]), yt[b], weight=w, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(Xe), -1).cpu().numpy()


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    train = pd.read_csv(find("train.csv"))
    test = pd.read_csv(find("test.csv"))
    pool = pd.read_parquet(find("ntl_open_pool.parquet"), columns=["text", "model", "flag_kb_proxy_after_ruling"])
    pool = pool[~pool["flag_kb_proxy_after_ruling"] & pool["model"].isin(LABELS)]
    fit = pd.concat([pool[["text", "model"]], train[["text", "model"]]], ignore_index=True)
    FAST = len(test) < 100  # commit / interactive run: test.csv has 3 rows -> smoke test only
    if FAST:
        fit = fit.sample(3000, random_state=0).reset_index(drop=True)
    fit_y = fit["model"].map(L2I).to_numpy()
    log(f"train={len(train)} pool={len(pool)} fit={len(fit)} test={len(test)} FAST={FAST}")

    with ProcessPoolExecutor(1) as ex:
        svc_fut = ex.submit(svc_member, fit["text"].tolist(), fit_y, test["text"].tolist())
        emb = embed_all(fit["text"].tolist() + test["text"].tolist(), find_qwen_embedding())
        log("embeddings done; training head")
        head = train_head(emb[:len(fit)], fit_y, emb[len(fit):], epochs=3 if FAST else 20)
        log("head done; waiting for SVC")
        svc = svc_fut.result()
    log("SVC done")

    score = SVC_W * log_softmax(svc / SVC_T) + (1 - SVC_W) * np.log(head + 1e-9)
    sub = pd.DataFrame({"id": test["id"], "model": [LABELS[i] for i in score.argmax(1)]})
    assert sub["model"].isin(LABELS).all() and sub["id"].is_unique and sub.notna().all().all()
    assert len(sub) == len(test)
    sub.to_parquet("submission.parquet", index=False)
    print(sub["model"].value_counts().to_string())
    log("wrote submission.parquet")
