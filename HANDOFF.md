# Project Handoff — Name That LLM (Kaggle)

This repository contains the codebase, bundled Kaggle kernels, validation artifacts, and Round 2 research/execution prompts for the Kaggle **[Name That LLM](https://www.kaggle.com/competitions/name-that-llm)** code competition.

---

## 1. Competition & Problem Summary

- **Task**: 18-way LLM authorship attribution for short passages (40–250 words, randomized lengths).
- **Metric**: **Balanced accuracy** (macro-averaged per-class recall). Test class proportions are unequal and differ between public (~40%) and private (~60%) leaderboard splits.
- **Validation constraint**: Test prompts are completely unseen in `data/train.csv`. Random K-Fold leaks prompt topic and inflates CV.
  - Local CV uses `GroupKFold(5)` grouped on `prompt_id`.
  - Primary leak-free validation (**`pool -> train`**) trains exclusively on the external open pool (`crtproduction/name-that-llm-open-pool`, filtered to drop `flag_kb_proxy_after_ruling`, leaving ~206k passages with `max_cos_train <= 0.30`) and evaluates on all 2,699 passages of `train.csv`.
- **Execution constraints**: Kaggle Code Competition, **internet off**, `<= 9 hours` runtime (CPU or GPU `T4 x2`), outputs `submission.parquet` (`id, model`). Commit runs see a 3-row `test.csv`; scoring reruns evaluate ~4,000 hidden rows.
- **Key deadlines**: Entry / team merge **2027-01-06**, final submission **2027-01-13 (23:59 UTC)**.
- **18 Target Labels** (`ntl/common.py::LABELS`):
  - **OpenAI**: `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`
  - **Google**: `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`
  - **Anthropic**: `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`
  - **Qwen**: `qwen3.8-max`
  - **ZAI**: `glm-5.3`, `glm-5.3-flash`
  - **Moonshot**: `kimi-k3`

---

## 2. Repository Layout

| Path | Purpose | Tracked in Git? |
|---|---|---|
| `ntl/` | Shared library (`common.py`, `svc.py`, `embed.py`, `head.py`, `lora.py`, `blend.py`, `pipelines.py`) designed with zero internal external-package dependencies so it can be concatenated into single-file Kaggle scripts. | Yes |
| `kernels/` | Modular multi-stage Kaggle kernels (`k1_tfidf_svc` through `k5_ensemble_submit`), each with `main.py` and `kernel.json`. | Yes |
| `build/` | Auto-generated standalone Kaggle scripts + `kernel-metadata.json` produced by `tools/build_kernels.py`. | Yes |
| `kernel/` | Earlier self-contained single-notebook baseline (`submit.py` = K1 + K2 combined). | Yes |
| `src/` | Local experimentation scripts (`baseline.py`, `exp.py`, `pool_linear.py`, `embed.py`, `emb_head.py`, `blend.py`, `ft.py`, `assign.py`). | Yes |
| `tools/` | `build_kernels.py` (bundler), `smoke.ps1` (local dry-run test), `monitor.ps1` (Kaggle GPU queue watcher). | Yes |
| `docs/` | Confusion matrices from `pool -> train` validation (`confusion_k1_svc.csv`, `confusion_k2_head.csv`, `confusion_blend.csv`). | Yes |
| `prompts/` | Detailed Round 2 deep research and submission-planning prompts (`deep_research_master.md`, `next_iteration_research.md`). | Yes |
| `data/` | Competition CSVs (`train.csv`, `test.csv`, `sample_submission.parquet`) and external `open_pool/` (~111 MB parquet). | **No** (`.gitignore`) |
| `emb/`, `oof/`, `models/`, `runs/` | Cached 2.5 GB embeddings, OOF numpy arrays, `.joblib`/`.pt` weights, and local smoke outputs. | **No** (`.gitignore`) |
| `.venv/` | Local Python virtual environment. | **No** (`.gitignore`) |

---

## 3. Current State & Verified Results

### Validation Results (`pool -> train` balanced accuracy unless noted)
| Component | Validation Scheme | Balanced Accuracy | Notes |
|---|---|---|---|
| `src/baseline.py` (char 1-5 + word 1-2 TF-IDF LogReg) | 5-fold GroupKFold (`train.csv`) | `0.354` | Train-only baseline |
| `src/ft.py` (DeBERTa-v3-base, 1 fold) | GroupKFold (`train.csv`) | `0.280` | Slow locally (~13 samples/s) |
| `K1`: `ntl-k1-tfidf-svc` (char 1-5 + word 1-2 LinearSVC) | `pool -> train` | `0.498` | Verified on Kaggle (31 min CPU) |
| `K2`: `ntl-k2-qwen06-head` (Qwen3-Emb-0.6B 6-layer mean-pool + MLP) | `pool -> train` | `0.515` local / `0.513` Kaggle | Ran 2.5h on Kaggle due to bf16-on-T4 slowdown |
| **K1 + K2 Blend** (`0.2 * log_softmax(SVC / 0.1) + 0.8 * log(head)`) | `pool -> train` | **`0.561`** | Best verified local blend |
| Hungarian per-prompt assignment (`src/assign.py`) | GroupKFold (`train.csv`) | `0.354 -> 0.452` | **Dropped**: reported to hurt public LB (test lacks 1:1 prompt-model balance) |

### Kaggle Pipeline Status (Checked under `coderhqxg50`)
- **`coderhqxg50/ntl-k1-tfidf-svc`**: `COMPLETE` on Kaggle.
- **`coderhqxg50/ntl-k2-qwen06-head`**: `COMPLETE` on Kaggle.
- **`coderhqxg50/ntl-k3-qwen4b-head`**: Built in `build/k3_qwen4b_head/`, **never pushed** (blocked earlier by Kaggle's 2-concurrent-GPU-session cap).
- **`coderhqxg50/ntl-k4-qwen-lora`**: Built in `build/k4_qwen_lora/`, **never pushed**.
- **`coderhqxg50/ntl-k5-ensemble-submit`**: Built in `build/k5_ensemble_submit/`, **never pushed**.
- **Competition submissions**: **0 submissions made** so far (`No submissions found`).

### Error / Confusion Patterns (`docs/confusion_blend.csv`)
From the 2,699-sample `pool -> train` confusion matrix of the K1+K2 blend:
- **Strong lab separation**, especially between Gemini, OpenAI, and Claude/GLM.
- **Main bottlenecks are sibling and cross-family pairs**:
  - `gemini-3.7-flash` heavily confused with `gemini-3.8-flash` (110 of 150 misclassified as 3.8-flash).
  - `glm-5.3` and `glm-5.3-flash` mutually confused and frequently misclassified as `claude-fable-5` / `claude-opus-5` / `kimi-k3`.
  - `gpt-5.6-luna` / `gpt-5.6-sol` / `gpt-5.6-terra` and `gpt-5.5` show heavy intra-family overlap.
  - `claude-fable-5` leaks into `glm-5.3`, `glm-5.3-flash`, and other Claude models.

---

## 4. Known Bugs & Things to Fix Before Running Kernels

1. **T4 `bfloat16` Slowdown in `ntl/embed.py::torch_dtype()`**:
   - Currently checks `torch.cuda.is_bf16_supported()`, which can select `bf16` on Kaggle T4 (SM 7.5) where `bf16` is emulated in software (~4x slower).
   - **Fix**: Check compute capability (`torch.cuda.get_device_capability(0) < (8, 0)`) and force `torch.float16` on T4/Volta/Turing GPUs.
2. **Deprecated `torch_dtype=` argument**:
   - `ntl/embed.py` and `ntl/lora.py` pass `torch_dtype=dtype` to `from_pretrained()`. Update to `dtype=dtype` for newer `transformers` versions if warnings/errors occur.
3. **Hardcoded Kaggle Username (`coderhqxg50`)**:
   - If continuing from a **different Kaggle account**, update:
     - `USER = "coderhqxg50"` in `tools/build_kernels.py`
     - `"kernel_sources"` in `kernels/k5_ensemble_submit/kernel.json`
     - `"id"` in `kernel/kernel-metadata.json`
   - Then re-run `python tools/build_kernels.py`.
4. **Kaggle Queue / Session Cap (`tools/monitor.ps1`)**:
   - Kaggle enforces a **2-concurrent-GPU-batch-session** cap across all kernels on the account (including any unrelated `CASMI26` runs on `coderhqxg50`). Verify `monitor.ps1` queue-push matching before relying on it unattended.
5. **Model Mount Path Matching (`ntl/common.py::find_model`)**:
   - Kaggle mounts attached models under `/kaggle/input/models/<owner>/<model>/<framework>/<variation>/<version>`. Keep `include`/`exclude` substrings compatible when adding new models.

---

## 5. Setup Instructions on the New Account / Machine

1. **Clone & create virtual environment**:
   ```powershell
   git clone https://github.com/pulkitsingh23/peekaboo.git
   cd peekaboo
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   # Install CUDA PyTorch if running locally:
   # pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
2. **Configure Kaggle CLI & MCP**:
   - Place Kaggle credentials at `~/.kaggle/access_token` (or `kaggle.json`) and set `KAGGLE_API_TOKEN` in user environment variables if using `.mcp.json`.
   - Accept competition rules for `name-that-llm` on Kaggle.
3. **Download data (only needed for local runs; Kaggle kernels attach datasets directly)**:
   ```powershell
   kaggle competitions download -c name-that-llm -p data
   Expand-Archive data\name-that-llm.zip -DestinationPath data -Force
   kaggle datasets download -d crtproduction/name-that-llm-open-pool -p data\external\open_pool --unzip
   ```
4. **Rebuild & smoke-test kernels after any `ntl/` or `kernels/` edits**:
   ```powershell
   python tools/build_kernels.py
   .\tools\smoke.ps1
   ```
   *(Note: `tools/smoke.ps1` uses `NTL_SMOKE=1`, `HF_HUB_OFFLINE=1`, and local `Qwen/Qwen3-Embedding-0.6B` as a stand-in if cached locally.)*

---

## 6. Recommended Next Steps to Proceed

1. **Fix the `bf16`-on-T4 bug** in `ntl/embed.py` (`get_device_capability(0) < (8, 0)` -> `float16`) and rebuild `build/` via `python tools/build_kernels.py`.
2. **Run a Deep Research & Day-1 Submission Pass**:
   - Use [`prompts/deep_research_master.md`](prompts/deep_research_master.md) (research-only report + 5-slot plan) or [`prompts/next_iteration_research.md`](prompts/next_iteration_research.md) (5-slot submission execution + deep research) as the kickoff prompt in your new agent session.
   - Context note from `prompts/`: Public notebooks had clustered around `0.701–0.702` (ranks ~150–500) while Top 100 required `>= 0.709`, using techniques such as Qwen 8B/14B/27B LoRA, Qwen3-Embedding-8B multi-depth heads, soft-typography features, GLM-5.3 likelihood features, Sinkhorn class balancing, and cross-lineage probability blending. Verify current leaderboard cutoffs and notebook versions before submitting.
3. **Push & verify K3 / K4 / K5 (or blend K1 + K2 into stronger public lineages)**:
   - Either push `build/k3_qwen4b_head`, `build/k4_qwen_lora`, and `build/k5_ensemble_submit` to get our full 4-member stack running, or attach `k1` and `k2` outputs (`k1_val.npy`, `k2_val.npy`) to an ensemble with top public probability pipelines.
4. **Track all submissions** in `docs/submissions.csv` (see `prompts/next_iteration_research.md` for schema) and keep final selection diversity ("best public LB" + "most robust `pool -> train`") given the public/private class-mix shift.
