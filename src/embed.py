"""Extract frozen multi-layer mean-pooled hidden states from a HF LM.

    python src/embed.py --model Qwen/Qwen3-Embedding-0.6B --tag q3e06 --what train pool
    -> emb/<tag>_<what>.npy  (float16, [n, n_layers*hidden]) + emb/<tag>_meta.json

`what` in {train, pool, test}. Works on Kaggle too (pass --data_dir and a local --model path).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def embed(texts, tok, model, layers, bs, max_len, prefix=""):
    lens = np.array([len(t) for t in texts])
    order = np.argsort(-lens)  # longest first: OOM shows up immediately
    H = model.config.hidden_size
    out = np.zeros((len(texts), len(layers) * H), dtype=np.float16)
    t0 = time.time()
    for k, s in enumerate(range(0, len(order), bs)):
        b = order[s:s + bs]
        enc = tok([prefix + texts[i] for i in b], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(DEV)
        hs = model(**enc, output_hidden_states=True).hidden_states
        m = enc["attention_mask"].unsqueeze(-1).to(hs[0].dtype)
        feats = [(hs[l] * m).sum(1) / m.sum(1) for l in layers]
        out[b] = torch.cat(feats, -1).float().cpu().numpy().astype(np.float16)
        if k % 200 == 0:
            done = s + len(b)
            rate = done / (time.time() - t0)
            print(f"  {done}/{len(texts)}  {rate:.0f}/s  eta {(len(texts)-done)/rate/60:.1f} min", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--what", nargs="+", default=["train", "pool"])
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="hidden_states indices; default ~6 evenly spaced")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--data_dir", default=str(ROOT / "data"))
    ap.add_argument("--out_dir", default=str(ROOT / "emb"))
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(DEV).eval()
    n = model.config.num_hidden_layers
    layers = a.layers or sorted(set(int(round(x)) for x in np.linspace(n / 6, n, 6)))
    print(f"{a.model}: {n} layers, hidden {model.config.hidden_size}, using {layers}", flush=True)

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"model": a.model, "layers": layers, "hidden": model.config.hidden_size, "max_len": a.max_len,
               "prefix": a.prefix}, open(out_dir / f"{a.tag}_meta.json", "w"))
    data = Path(a.data_dir)
    for w in a.what:
        if w == "pool":
            from pool_linear import load_pool
            texts = load_pool()["text"].tolist()
        else:
            texts = pd.read_csv(data / f"{w}.csv")["text"].tolist()
        print(f"[{w}] {len(texts)} texts", flush=True)
        np.save(out_dir / f"{a.tag}_{w}.npy", embed(texts, tok, model, layers, a.bs, a.max_len, a.prefix))
        print(f"[{w}] saved", flush=True)


if __name__ == "__main__":
    main()
