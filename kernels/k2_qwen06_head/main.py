"""K2: Qwen3-Embedding-0.6B frozen, mean-pooled hidden states of 6 layers -> MLP head, full open pool.
Local reference: pool -> train balanced accuracy 0.515."""
from ntl.common import find_model, out_dir
from ntl.pipelines import run_emb_head

path = find_model("NTL_QWEN_EMB06", ["qwen-3-embedding", "0.6b"], hf_fallback="Qwen/Qwen3-Embedding-0.6B")
run_emb_head("k2", path, out_dir("k2_qwen06_head"), cap_per_class=None, bs=32, max_len=384)
