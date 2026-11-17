# Name That LLM (Kaggle)

https://www.kaggle.com/competitions/name-that-llm

## Competition at a glance

| | |
|---|---|
| Task | 18-way authorship attribution: which LLM wrote each passage |
| Metric | **Balanced accuracy** (mean per-class recall). Class mix differs between public and private LB |
| Type | **Code competition**. Notebook ≤ 9 h CPU/GPU, **internet off**, public pretrained models/data allowed |
| Output | `submission.parquet` with columns `id, model` (not CSV) |
| Train | `train.csv`: 2,699 passages, 150 prompts. Columns `id, prompt_id, text, model` |
| Test | `test.csv`: `id, text`. ~4,000 hidden passages, **all from prompts not in train** |
| Passage length | 40–250 words, randomised. Length and topic are deliberately weak signals |
| Deadlines | Entry/merge **2027-01-06**, final submission **2027-01-13** (23:59 UTC) |
| Prizes | $50k, $5k each for places 1–10 |
| Public LB (2026-11-13) | #1 0.769, top-10 ≈ 0.747, top-50 ≈ 0.712 |

**Labels:** OpenAI: gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra ·
Google: gemini-3.1-pro-preview, gemini-3.6/3.7/3.8-flash ·
Anthropic: claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5 ·
Qwen: qwen3.8-max · ZAI: glm-5.3, glm-5.3-flash · Moonshot: kimi-k3

### What matters
- **Validate with `GroupKFold` on `prompt_id`.** Test prompts are unseen, so a random split leaks topic and inflates CV.
- **Tiny data (~150 passages per class).** Stylometric features (char n-grams, punctuation, em-dashes, quote styles, list and markdown habits) plus linear models are strong baselines. Fine-tuned encoders (DeBERTa) and LLM embeddings or log-prob features are the next step, ensembled with TF-IDF.
- **Sibling models are the hard part.** gpt-5.6-luna/sol/terra, gemini-3.x-flash, glm-5.3 vs -flash and the Claude family need fine-grained signals. A two-stage approach (lab first, then model) is worth trying.
- Optimise for balanced accuracy. Use `class_weight="balanced"` and consider probability recalibration or prior shifts, because the test class mix is unequal and changes between LB splits.
- Offline inference: any HF model must be attached as a Kaggle dataset or model input.

## Results log
Two validation schemes:
- **train CV**: GroupKFold(5) on `prompt_id` inside train.csv.
- **pool → train**: fit on the external open pool only, then score on all 2,699 train passages. The pool contains no train prompts (`max_cos_train` ≤ 0.30), so this measures unseen-prompt performance with no leakage.

| Date | Model | Validation | Bal-acc | Public LB |
|---|---|---|---|---|
| 2026-11-13 | `src/baseline.py`: char 1-5 + word 1-2 TF-IDF, LogReg | train CV | 0.354 | – |
| 2026-11-13 | LinearSVC / SGD TF-IDF variants | train CV | 0.09–0.31 | – |
| 2026-11-13 | DeBERTa-v3-base fine-tune (1 fold) | train CV | 0.280 | – |
| 2026-11-13 | Qwen3-Embedding-0.6B 6-layer mean-pool + LogReg | train CV | 0.365 | – |
| 2026-11-13 | TF-IDF LinearSVC (`src/pool_linear.py`) | pool → train | 0.498 | – |
| 2026-11-13 | Qwen3-Emb-0.6B + MLP head (`src/embed.py`, `src/emb_head.py`) | pool → train | 0.515 | – |
| 2026-11-13 | **Blend 0.2·SVC(T=0.1) + 0.8·head** (`kernel/submit.py`) | pool → train | **0.561** | not yet submitted |

### Findings
- **External data matters most.** `crtproduction/name-that-llm-open-pool` holds 224k labelled passages (CC BY-SA 4.0); we drop the 17.9k rows flagged `flag_kb_proxy_after_ruling`. Training on it instead of train.csv moves every model from about 0.35 to about 0.50.
- **Hungarian assignment per prompt cluster does not transfer.** It gives +10 points on train (0.354 → 0.452, and topic clusters recover prompts at ARI 0.91), but public notebooks report it *lowering* the LB (for example 0.541 → 0.524). The test set evidently doesn't hold one passage per model per prompt, so it isn't used.
- Early transformer layers carry the style signal: layer 5 of 28 alone gives 0.355, the last layer 0.204.
- Full fine-tuning on this laptop GPU is too slow (~13 samples/s for DeBERTa). Frozen embeddings plus a head are about 7× faster.
- fp16 (Kaggle T4) and bf16 embeddings agree to cosine ≥ 0.9999.
- Public notebooks top out at 0.684 using LoRA-tuned Qwen 8B/14B models on T4×2, Qwen3-Embedding-8B multi-depth heads and the open pool. A single resubmission is noisy, about ±0.008.

### Next ideas (in rough order of value)
1. Larger embedding models on Kaggle GPUs (Qwen3-Embedding-4B/8B; the downloads are too slow locally).
2. LoRA fine-tune of a 1.5–8B decoder on the pool (Kaggle T4×2 or rented GPU).
3. Tune the head (layer choice, dropout, epochs) and SVC `C`; add probability calibration for the blend.

## Setup (done on this machine)
- Kaggle API token: `~/.kaggle/access_token` and user env var `KAGGLE_API_TOKEN`
- Kaggle MCP server: `.mcp.json` (reads `${KAGGLE_API_TOKEN}`, needs Node/npx)
- Python venv: `.venv` with `requirements.txt`

## Workflow
```powershell
.\.venv\Scripts\Activate.ps1
# 1. Accept the rules once on the website ("Join Competition"), then:
kaggle competitions download -c name-that-llm -p data
Expand-Archive data\name-that-llm.zip -DestinationPath data -Force
# 2. Local CV + submission
python src\baseline.py
# 3. Experiments (pool -> train validation)
python src\pool_linear.py                                   # TF-IDF SVC on pool
python src\embed.py --tag q3e06 --what train pool           # ~40 min on RTX 5060
python src\emb_head.py --tag q3e06 --epochs 20 --hidden 1024 --lr 1e-3 --wd 0.05
python src\blend.py
# 4. Kaggle submission notebook (GPU T4x2, internet off; attaches pool dataset + Qwen3-Embedding-0.6B)
kaggle kernels push -p kernel
kaggle kernels status coderhqxg50/name-that-llm-pool-svc-qwen-head
# then click "Submit to competition" on the notebook page once the run finishes
```

Folder map: `src/` experiments, `kernel/` Kaggle submission, `data/` competition and external data,
`emb/` cached embeddings (2.4 GB; consider excluding from OneDrive sync), `oof/` validation predictions.
