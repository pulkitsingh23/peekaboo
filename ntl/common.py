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
