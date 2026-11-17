"""Minimal LoRA sequence classifier (no peft dependency).

Base weights frozen in fp16/bf16, LoRA A/B + classification head trained in fp32.
Only trainable tensors are saved (a few MB)."""
import math
import time

import numpy as np

from ntl.common import K, log, bal_acc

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
    from ntl.embed import torch_dtype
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
