"""K3: Qwen3-Embedding-4B frozen, mean-pooled hidden states of 6 layers -> MLP head.
Scale-up of K2 (public 0.684 notebooks use the 8B). Pool capped at 6000/class to fit the T4 time budget."""
from ntl.common import find_model, out_dir
from ntl.pipelines import run_emb_head

path = find_model("NTL_QWEN_EMB4B", ["qwen-3-embedding", "/4b"], hf_fallback="Qwen/Qwen3-Embedding-4B")
run_emb_head("k3", path, out_dir("k3_qwen4b_head"), cap_per_class=6000, bs=16, max_len=320)
