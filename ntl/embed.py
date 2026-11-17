import threading

import numpy as np

from ntl.common import log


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
