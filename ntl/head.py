import numpy as np

from ntl.common import K, log, bal_acc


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
