"""k5_ensemble_submit - bundled by tools/build_kernels.py from ntl/ + kernels/k5_ensemble_submit/main.py. Do not edit."""

# ============================== ntl/common.py
import glob
import json
import os
import time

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
K = len(LABELS)

ON_KAGGLE = os.path.isdir("/kaggle/input")
REPO = os.environ.get("NTL_REPO", os.getcwd())
SMOKE = os.environ.get("NTL_SMOKE") == "1"  # tiny local dry run
ROOTS = ["/kaggle/input"] if ON_KAGGLE else [os.path.join(REPO, "data"), os.path.join(REPO, "runs")]


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def out_dir(name):
    d = "/kaggle/working" if ON_KAGGLE else os.path.join(REPO, "runs", name)
    os.makedirs(d, exist_ok=True)
    return d


def find(pattern, required=True):
    for r in ROOTS:
        hits = sorted(glob.glob(os.path.join(r, "**", pattern), recursive=True))
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(f"{pattern} not found under {ROOTS}")
    return None


def find_model(env_key, include, exclude=(), hf_fallback=None):
    """Locate a mounted HF model dir: a config.json whose path contains all `include` substrings."""
    if os.environ.get(env_key):
        return os.environ[env_key]
    for r in ROOTS:
        for c in sorted(glob.glob(os.path.join(r, "**", "config.json"), recursive=True)):
            low = c.lower().replace("\\", "/")
            if all(s in low for s in include) and not any(s in low for s in exclude):
                return os.path.dirname(c)
    if hf_fallback and not ON_KAGGLE:
        return hf_fallback
    raise FileNotFoundError(f"model {include} not found")


def load_train():
    return pd.read_csv(find("train.csv"))


def load_test():
    return pd.read_csv(find("test.csv"))


def load_pool(cap_per_class=None, seed=0):
    """Open pool minus rows flagged as unreliable proxy labels. Optionally cap rows per class."""
    p = pd.read_parquet(find("ntl_open_pool.parquet"), columns=["text", "model", "flag_kb_proxy_after_ruling"])
    p = p[~p["flag_kb_proxy_after_ruling"] & p["model"].isin(LABELS)][["text", "model"]]
    if SMOKE:
        cap_per_class = min(cap_per_class or 10**9, 150)
    p = p.sample(frac=1.0, random_state=seed)
    if cap_per_class:
        p = p.groupby("model", sort=False).head(cap_per_class)
    return p.reset_index(drop=True)


def labels_of(df):
    return df["model"].map(L2I).to_numpy()


def bal_acc(y, scores):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, np.asarray(scores).argmax(1)))


def log_softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

# ============================== ntl/embed.py
import threading

import numpy as np



def torch_dtype():
    import os
    import torch
    if not torch.cuda.is_available():
        return torch.float32
    if os.environ.get("NTL_FP16") or not torch.cuda.is_bf16_supported():
        return torch.float16  # T4
    return torch.bfloat16


def default_layers(n_layers, k=6):
    """k evenly spaced hidden_states indices from n/k .. n (index 0 = embeddings)."""
    return sorted(set(int(round(x)) for x in np.linspace(n_layers / k, n_layers, k)))


def embed_texts(texts, path, layers=None, bs=32, max_len=384, prefix=""):
    """Mean-pooled hidden states from several layers, one model replica per GPU (threads).
    Returns (float16 array [n, len(layers)*hidden], meta dict)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    devs = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    dtype = torch_dtype()
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    models = [AutoModel.from_pretrained(path, torch_dtype=dtype).to(d).eval() for d in devs]
    cfg = models[0].config
    layers = layers or default_layers(cfg.num_hidden_layers)
    H = cfg.hidden_size
    log(f"embed {len(texts)} texts with {path} on {devs} {dtype} layers={layers} hidden={H}")
    out = np.zeros((len(texts), len(layers) * H), np.float16)
    order = np.argsort(-np.array([len(t) for t in texts]))  # longest first
    shards = [order[i::len(devs)] for i in range(len(devs))]
    errors = []

    @torch.no_grad()
    def run(model, dev, idx):
        try:
            for k, s in enumerate(range(0, len(idx), bs)):
                b = idx[s:s + bs]
                enc = tok([prefix + texts[i] for i in b], truncation=True, max_length=max_len,
                          padding=True, return_tensors="pt").to(dev)
                hs = model(**enc, output_hidden_states=True).hidden_states
                m = enc["attention_mask"].unsqueeze(-1).float()
                f = torch.cat([(hs[l].float() * m).sum(1) / m.sum(1) for l in layers], -1)
                out[b] = torch.nan_to_num(f, 0.0, 6e4, -6e4).cpu().numpy().astype(np.float16)
                if dev == devs[0] and k % 400 == 0:
                    log(f"  {dev} {s}/{len(idx)}")
        except Exception as e:  # surface thread errors
            errors.append(e)

    th = [threading.Thread(target=run, args=a) for a in zip(models, devs, shards)]
    [t.start() for t in th]
    [t.join() for t in th]
    if errors:
        raise errors[0]
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, {"layers": layers, "hidden": H, "max_len": max_len, "prefix": prefix}

# ============================== ntl/svc.py
import numpy as np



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

# ============================== ntl/head.py
import numpy as np



def _net(d, hidden, drop):
    import torch.nn as nn
    if hidden == 0:
        return nn.Sequential(nn.Dropout(drop), nn.Linear(d, K))
    return nn.Sequential(nn.Dropout(drop), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, K))


def col_stats(X, chunk=8192):
    """Column mean/std without materialising a float64 copy of X."""
    s = np.zeros(X.shape[1]); ss = np.zeros(X.shape[1])
    for i in range(0, len(X), chunk):
        c = X[i:i + chunk].astype(np.float64)
        s += c.sum(0); ss += (c * c).sum(0)
    mu = s / len(X)
    var = np.maximum(ss / len(X) - mu * mu, 0)
    return mu.astype(np.float32), (np.sqrt(var) + 1e-4).astype(np.float32)


def train_head(X, y, hidden=1024, epochs=20, lr=1e-3, wd=0.05, bs=512, drop=0.2, seed=0,
               eval_X=None, eval_y=None):
    """MLP on standardised embeddings, class-balanced CE. X stays on CPU (float16), batches go to GPU."""
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = col_stats(X)
    mu_t, sd_t = torch.tensor(mu, device=dev), torch.tensor(sd, device=dev)
    net = _net(X.shape[1], hidden, drop).to(dev)
    cnt = np.bincount(y, minlength=K).astype(float)
    w = torch.tensor(cnt.sum() / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(X) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    yt = torch.tensor(y, device=dev)
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(X))
        for s in range(0, len(X), bs):
            b = perm[s:s + bs]
            xb = (torch.from_numpy(X[np.sort(b)].astype(np.float32)).to(dev) - mu_t) / sd_t
            loss = torch.nn.functional.cross_entropy(net(xb), yt[np.sort(b)], weight=w, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if eval_X is not None and (ep % 5 == 4 or ep == epochs - 1):
            state = {"mu": mu, "sd": sd, "hidden": hidden, "drop": drop, "sd_dict": net.state_dict()}
            log(f"  head ep {ep} eval bal_acc={bal_acc(eval_y, predict_head(state, eval_X)):.4f}")
    return {"mu": mu, "sd": sd, "hidden": hidden, "drop": drop,
            "sd_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()}}


def predict_head(state, X, bs=4096):
    import torch
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    net = _net(X.shape[1], state["hidden"], state["drop"]).to(dev)
    net.load_state_dict(state["sd_dict"])
    net.eval()
    mu, sd = torch.tensor(state["mu"], device=dev), torch.tensor(state["sd"], device=dev)
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = (torch.from_numpy(X[s:s + bs].astype(np.float32)).to(dev) - mu) / sd
            out.append(torch.softmax(net(xb), -1).cpu().numpy())
    return np.concatenate(out)

# ============================== ntl/lora.py
"""Minimal LoRA sequence classifier (no peft dependency).

Base weights frozen in fp16/bf16, LoRA A/B + classification head trained in fp32.
Only trainable tensors are saved (a few MB)."""
import math
import time

import numpy as np


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _lora_cls():
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base, r, alpha, drop):
            super().__init__()
            self.base = base
            self.A = nn.Parameter(base.weight.new_zeros(r, base.in_features, dtype=__import__("torch").float32))
            self.B = nn.Parameter(base.weight.new_zeros(base.out_features, r, dtype=__import__("torch").float32))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.scale = alpha / r
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            # stay in the activation dtype: an fp32 copy of every input would be kept for backward
            return self.base(x) + (self.drop(x) @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype) * self.scale

    return LoRALinear


def build_lora_model(path, r=16, alpha=32, drop=0.05):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dtype = torch_dtype()
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=K, torch_dtype=dtype)
    model.config.pad_token_id = tok.pad_token_id
    for p in model.parameters():
        p.requires_grad = False
    LoRALinear = _lora_cls()
    n = 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in TARGETS and isinstance(child, torch.nn.Linear):
                setattr(mod, child_name, LoRALinear(child, r, alpha, drop))
                n += 1
    model.score = model.score.float()
    for p in model.score.parameters():
        p.requires_grad = True
    log(f"LoRA on {n} linears, trainable params {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")
    return tok, model


def trainable_state(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def _batches(tok, texts, y, bs, max_len, shuffle, seed, dev):
    import torch
    idx = np.arange(len(texts))
    lens = np.array([len(t) for t in texts])
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
        chunks = np.array_split(idx, max(1, len(idx) // (bs * 50)))
        idx = np.concatenate([c[np.argsort(lens[c])] for c in chunks])
        starts = list(range(0, len(idx), bs))
        np.random.default_rng(seed + 1).shuffle(starts)
    else:
        idx = idx[np.argsort(lens)]
        starts = list(range(0, len(idx), bs))
    for s in starts:
        b = idx[s:s + bs]
        enc = tok([texts[i] for i in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
        yield enc, (torch.tensor(y[b], device=dev) if y is not None else None), b


def predict_lora(tok, model, texts, bs=32, max_len=256):
    import torch
    dev = next(model.parameters()).device
    dtype = next(p for p in model.parameters() if not p.requires_grad).dtype
    model.eval()
    out = np.zeros((len(texts), K), np.float32)
    with torch.no_grad():
        for enc, _, b in _batches(tok, texts, None, bs, max_len, False, 0, dev):
            with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                logits = model(**enc).logits
            out[b] = torch.softmax(logits.float(), -1).cpu().numpy()
    return out


def train_lora(path, texts, y, epochs=1, bs=16, lr=2e-4, max_len=256, r=16, alpha=32, seed=0,
               time_budget_s=6 * 3600, eval_texts=None, eval_y=None, eval_every=2000):
    import torch
    torch.manual_seed(seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok, model = build_lora_model(path, r, alpha)
    model.to(dev)
    if dev.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 12 * 2**30:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        log("gradient checkpointing on (small GPU)")
    dtype = next(p for p in model.parameters() if not p.requires_grad).dtype
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(texts) / bs)
    from transformers import get_cosine_schedule_with_warmup
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    cnt = np.bincount(y, minlength=K).astype(float)
    w = torch.tensor(cnt.sum() / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    t0, step, run = time.time(), 0, 0.0
    log(f"LoRA train {len(texts)} texts, {steps} steps, dtype {dtype}")
    for ep in range(epochs):
        model.train()
        for enc, lab, _ in _batches(tok, texts, y, bs, max_len, True, seed + ep, dev):
            with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                logits = model(**enc).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), lab, weight=w, label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            step += 1
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 200 == 0:
                rate = step * bs / (time.time() - t0)
                log(f"  step {step}/{steps} loss {run:.4f} {rate:.1f} samples/s")
            if eval_texts is not None and step % eval_every == 0:
                log(f"  [eval step {step}] bal_acc={bal_acc(eval_y, predict_lora(tok, model, eval_texts, max_len=max_len)):.4f}")
                model.train()
            if time.time() - t0 > time_budget_s:
                log(f"time budget hit at step {step}; stopping")
                return tok, model
    return tok, model


def load_lora(path, state, r=16, alpha=32):
    import torch
    tok, model = build_lora_model(path, r, alpha)
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    return tok, model.to("cuda:0" if torch.cuda.is_available() else "cpu")

# ============================== ntl/blend.py
import itertools

import numpy as np



def to_logp(arr, kind, T=1.0):
    """Member output -> log-probabilities. kind: 'dec' (SVC decision values) or 'prob'."""
    if kind == "dec":
        return log_softmax(np.asarray(arr) / T)
    return np.log(np.clip(arr, 1e-9, 1.0))


def fit_weights(val_logps, y, step=0.1):
    """Grid search simplex weights maximising balanced accuracy on validation log-probs."""
    names = list(val_logps)
    grid = np.round(np.arange(0, 1 + 1e-9, step), 3)
    best = (-1, None)
    for w in itertools.product(grid, repeat=len(names)):
        if abs(sum(w) - 1) > 1e-6:
            continue
        s = bal_acc(y, sum(wi * val_logps[n] for wi, n in zip(w, names)))
        if s > best[0] + 1e-9:
            best = (s, dict(zip(names, w)))
    log(f"blend weights {best[1]} -> val bal_acc {best[0]:.4f}")
    return best[1], best[0]


def combine(logps, weights):
    return sum(weights[n] * logps[n] for n in weights if weights[n] > 0)

# ============================== ntl/pipelines.py
import os

import numpy as np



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

# ============================== kernels/k5_ensemble_submit/main.py
"""K5: ensemble submission. Internet off; attaches the outputs of K1-K4 plus the base models.

1. Read each member's validation predictions on train.csv (members were fit on the pool only).
2. Grid-search blend weights on those (balanced accuracy).
3. Run every member with weight > 0 on test.csv and write submission.parquet.
Members whose outputs are missing are skipped, so this works with any subset of K1-K4.
"""
import json

import numpy as np
import pandas as pd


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
        test_logps[key] = to_logp(svc_decision(joblib.load(find("k1_svc.joblib")), texts), "dec", r["T"])
    elif key in ("k2", "k3"):
        import torch
        ck = torch.load(find(f"{key}_head.pt"), weights_only=False)
        if key == "k2":
            mp = find_model("NTL_QWEN_EMB06", ["qwen-3-embedding", "0.6b"], hf_fallback="Qwen/Qwen3-Embedding-0.6B")
        else:
            mp = find_model("NTL_QWEN_EMB4B", ["qwen-3-embedding", "/4b"], hf_fallback="Qwen/Qwen3-Embedding-4B")
        E, _ = embed_texts(texts, mp, layers=ck["meta"]["layers"], bs=16, max_len=ck["meta"]["max_len"])
        test_logps[key] = to_logp(predict_head(ck["head"], E), "prob")
    elif key == "k4":
        import torch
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
