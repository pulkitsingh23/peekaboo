"""Fine-tune a HF encoder/decoder as an 18-way classifier with GroupKFold OOF.

    python src/ft.py --model microsoft/deberta-v3-base --tag deb_base
    python src/ft.py --model microsoft/deberta-v3-base --tag deb_base --full   # train on all, save weights

OOF probs -> oof/<tag>.npy ; full-fit weights -> models/<tag>/
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import LABELS  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def batches(tok, texts, labels, bs, max_len, shuffle, seed=0):
    idx = np.arange(len(texts))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    # length bucketing: sort inside chunks of 64 batches -> far less padding
    lens = np.fromiter((len(t) for t in texts), int, len(texts))
    chunk = bs * 64
    idx = np.concatenate([c[np.argsort(lens[c])] for c in np.array_split(idx, max(1, len(idx) // chunk))])
    starts = list(range(0, len(idx), bs))
    if shuffle:
        np.random.default_rng(seed + 1).shuffle(starts)
    for s in starts:
        b = idx[s:s + bs]
        enc = tok([texts[i] for i in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(DEV) for k, v in enc.items()}
        yield enc, (torch.tensor(labels[b], device=DEV) if labels is not None else None), b


def build(args):
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), torch_dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    return tok, model.to(DEV)


def train_one(args, texts, y, seed, eval_fn=None):
    torch.manual_seed(seed)
    tok, model = build(args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(texts) / (args.bs * args.accum))
    sch = get_cosine_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    model.train()
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        tot, n = 0.0, 0
        for i, (enc, lab, _) in enumerate(batches(tok, texts, y, args.bs, args.max_len, True, seed + ep)):
            with torch.autocast(DEV, dtype=torch.bfloat16):
                logits = model(**enc).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), lab, label_smoothing=0.05) / args.accum
            loss.backward()
            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad()
                step += 1
                if eval_fn and step % args.eval_steps == 0:
                    print(f"  step {step}/{steps} loss={tot / max(n, 1):.4f} ({time.time()-t0:.0f}s)", flush=True)
                    eval_fn(tok, model, step)
                    model.train()
            tot += loss.item() * args.accum; n += 1
        print(f"  epoch {ep} loss={tot / n:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if eval_fn:
            eval_fn(tok, model, step)
            model.train()
    return tok, model


@torch.no_grad()
def predict(args, tok, model, texts):
    model.eval()
    out = np.zeros((len(texts), len(LABELS)))
    for enc, _, b in batches(tok, texts, None, args.bs * 2, args.max_len, False):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            out[b] = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only_folds", type=int, default=99, help="run only the first N folds (quick check)")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--pool", action="store_true", help="train on open pool, evaluate on train.csv")
    ap.add_argument("--pool_rows", type=int, default=None)
    ap.add_argument("--eval_steps", type=int, default=2000)
    ap.add_argument("--warmup", type=float, default=0.1)
    args = ap.parse_args()

    tr = pd.read_csv(ROOT / "data" / "train.csv")
    texts = tr["text"].tolist()
    y = tr["model"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()

    if args.pool:
        from pool_linear import load_pool
        pool = load_pool(args.pool_rows)
        py = pool["model"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
        out = ROOT / "models" / args.tag
        best = {"score": -1}

        def eval_fn(tok, model, step):
            p = predict(args, tok, model, texts)
            s = balanced_accuracy_score(y, p.argmax(1))
            print(f"  [eval step {step}] train bal_acc={s:.4f}", flush=True)
            if s > best["score"]:
                best["score"] = s
                (ROOT / "oof").mkdir(exist_ok=True)
                np.save(ROOT / "oof" / f"{args.tag}.npy", p)
                model.save_pretrained(out); tok.save_pretrained(out)

        print(f"pool rows={len(pool)}", flush=True)
        train_one(args, pool["text"].tolist(), py, 0, eval_fn)
        print(f"{args.tag} best train bal_acc={best['score']:.4f} -> {out}")
        return

    if args.full:
        tok, model = train_one(args, texts, y, 0)
        out = ROOT / "models" / args.tag
        model.save_pretrained(out); tok.save_pretrained(out)
        print(f"saved {out}")
        return

    oof = np.zeros((len(tr), len(LABELS)))
    done = np.zeros(len(tr), bool)
    for f, (tri, vai) in enumerate(GroupKFold(args.folds).split(tr, groups=tr["prompt_id"])):
        if f >= args.only_folds:
            break
        t = time.time()
        tok, model = train_one(args, [texts[i] for i in tri], y[tri], f)
        oof[vai] = predict(args, tok, model, [texts[i] for i in vai])
        done[vai] = True
        print(f"fold {f}: bal_acc={balanced_accuracy_score(y[vai], oof[vai].argmax(1)):.4f} ({time.time() - t:.0f}s)", flush=True)
        del model; torch.cuda.empty_cache()
    print(f"{args.tag} OOF bal_acc={balanced_accuracy_score(y[done], oof[done].argmax(1)):.4f}")
    if done.all():
        (ROOT / "oof").mkdir(exist_ok=True)
        np.save(ROOT / "oof" / f"{args.tag}.npy", oof)


if __name__ == "__main__":
    main()
