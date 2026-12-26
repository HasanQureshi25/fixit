# FixIt — Local Python Error Explainer

Paste Python code and its error message. **FixIt** explains the cause, walks through what went wrong in plain English, and suggests fixed code — **100% locally** on a consumer **RTX 3050 6 GB Laptop GPU** using a fine-tuned **Qwen3.5-2B** model served via **Ollama** and a minimal ChatGPT-style **Gradio** web UI.

> Built end-to-end as a hands-on LLM fine-tuning and local deployment project: dataset curation, Docker-sandboxed verification, bf16 LoRA training with Unsloth, evaluation, Q8_0 GGUF quantization/import into Ollama, and local serving.

---

## Architecture

```text
Training:   Kaggle SO (score >= 5) + Docker-generated bugs
              -> src/make_data.py (clean, dedup, 0 test overlap)
              -> src/train.py (Qwen3.5-2B bf16 LoRA via Unsloth)
              -> merge LoRA -> Q8_0 GGUF -> Ollama (fixit-500)

Evaluation: 30 held-out broken snippets (10 error types)
              -> src/test.py -> locked-down Docker container (no network, :ro)

App:        Your code + error -> src/app.py (Gradio, 127.0.0.1 only)
              -> Ollama (fixit-500) -> Cause / Explanation / Fixed code
```

The web app **never** executes pasted code or model-suggested fixes.

---

## Real Results (Honest Evaluation)

All models were scored on the **exact same 30 held-out test snippets** (3 per error type across `SyntaxError`, `IndentationError`, `NameError`, `TypeError`, `ValueError`, `IndexError`, `KeyError`, `AttributeError`, `ImportError`, and `ZeroDivisionError`). Every generated fix was executed inside a locked-down Docker container (`--network none --memory 256m --cpus 1 --user 1000:1000`, read-only mount).

**Zero test snippets were used in training** (`0` overlaps verified).

| Model | Size / Runtime | Fixed out of 30 | Time (30 cases) |
|---|---|---:|---:|
| Untuned `qwen3.5:2b` (Ollama) | 2.7 GB (`100% GPU`) | **27 / 30 (90.0%)** | 62.8s |
| Fine-tuned `fixit_500_lora` (PyTorch bf16) | 5.4 GB VRAM | **26 / 30 (86.7%)** | 301.9s |
| Exported `fixit-500` (Ollama Q8_0, w/ unseen `SYSTEM` prompt) | 2.1 GB | 20 / 30 (66.7%) | 53.2s |
| **Exported `fixit-500` (Ollama Q8_0, exact training template)** | **2.1 GB (`100% GPU`)** | **25 / 30 (83.3%)** | **53.2s (~1.3s/reply)** |

### Training Run (`fixit_500_lora`)
- **Dataset:** 500 examples (`375` Stack Overflow answers scoring >= 5 + `125` Docker-verified generated examples), 2 epochs
- **Loss:** **`1.9061` -> `0.8250`** (average `1.0049`)
- **Settings:** `unsloth/Qwen3.5-2B`, bf16 LoRA, `r=16`, `lr=2e-4`, `batch_size=1`, `grad_accum=8`, `max_seq_length=1024`
- **Hardware:** NVIDIA GeForce RTX 3050 6 GB Laptop GPU, WSL2 Ubuntu 26.04, Python 3.12
- **Peak GPU memory / time:** `6.65 GB` / `77.01 min` (spilled briefly into shared RAM at step 34; see lessons below)

### Key Engineering Lessons Learned
1. **Chat-template mismatch kills post-export accuracy (`20/30` -> `25/30`):** Adding a `SYSTEM` prompt in the Ollama `Modelfile` that was not present during fine-tuning caused a **-16.6% drop**. Removing the unseen `SYSTEM` prompt immediately recovered **+5 tests** (`25/30`, matching PyTorch bf16 `26/30` within 1 test) at **5.7x faster** speed.
2. **Vision projector stripping:** `Qwen3.5-2B` is multimodal; dropping the unused CLIP blob in Ollama produced a cleaner, faster **2.1 GB** text-only `Q8_0` model (`100% GPU`).
3. **Why fine-tuning on 500 noisy SO pairs scored `26/30` vs `27/30`:** Inspecting all 4 failures showed `fixit_500_lora` **diagnosed every root cause correctly** and improved `KeyError` (`2/3` -> `3/3`). Two automated failures (`SyntaxError #02`, `TypeError #11`) occurred because the model returned only the single changed line rather than the full snippet — a habit learned from real Stack Overflow answers.
4. **VRAM headroom matters:** At `max_seq_length=1024`, peak memory hit `6.65 GB` on a `6.0 GB` card, spilling into shared system RAM (`7.3s/it` -> `42.3s/it`). Using `max_seq_length=512` (and installing `gcc` for Triton) avoids spilling in future 4,000-example runs.

---

## Project Structure

```text
fixit/
  src/
    make_data.py   # Clean Stack Overflow + Docker-verified generated examples (0 test overlap)
    train.py       # bf16 LoRA fine-tuning with Unsloth + metrics JSON
    test.py        # Locked-down Docker scorer for Ollama models and LoRA adapters
    app.py         # Minimal ChatGPT-style local Gradio UI (127.0.0.1 only)
  Modelfile        # Reproducible Ollama configuration (Q8_0, Qwen3.5 renderer/parser)
  requirements.txt # Python dependencies
  MEMORY.md        # Lab notebook with full experiment logs & real numbers
  ARCHITECTURE.md  # System overview
  DESIGN.md        # Training settings & experiment plan
  PHASES.md        # Step-by-step build phases
  BUGCHECK.md      # Verification checklist & common error fixes
  SECURITY.md      # Docker sandbox & local-only app safeguards
```

> Large datasets (`data/`), model weights/adapters (`models/`), virtual environments (`.venv/`), caches (`unsloth_compiled_cache/`), and credentials (`.env`, `kaggle.json`, `access_token`) are excluded via `.gitignore`.

---

## Setup & Usage

### Prerequisites
- Windows 10/11 with **WSL2 (Ubuntu)** and a recent **NVIDIA driver** (or native Linux with CUDA)
- **Docker Desktop** (with WSL integration enabled) for safely testing fixes
- **Ollama** installed and running locally
- **Python 3.12** *(note: Ubuntu 26.04 ships Python 3.14, which Unsloth does not support yet — use `uv` or `pyenv` for Python 3.12)*
- A **Kaggle** account (for the Stack Overflow dataset)

### 1. Environment
```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt --torch-backend=auto
python -c "import torch; print(torch.cuda.is_available())"  # True
docker pull python:3.12-slim
```

### 2. Data & Evaluation
```bash
kaggle auth login
kaggle datasets download -d stackoverflow/pythonquestions -p data/raw --unzip

# Verify your 30 held-out test cases (data/test/cases.json) inside Docker
python src/test.py --verify-cases

# Score the untuned baseline
python src/test.py --model qwen3.5:2b --output-name untuned

# Build 500 clean training examples (375 SO + 125 Docker-verified generated)
python src/make_data.py --total 500 --so-count 375 --gen-count 125
```

### 3. Fine-Tune & Score
```bash
# Train bf16 LoRA adapter
python src/train.py --data data/clean/train_500.jsonl --name fixit_500 --epochs 2

# Score the LoRA adapter directly
python src/test.py --lora models/fixit_500_lora --output-name fixit_500
```

### 4. Import into Ollama & Launch UI
```bash
# After merging LoRA weights and pointing Modelfile at your exported model/blob:
ollama create fixit-500 -f Modelfile -q Q8_0

# Verify in Ollama
python src/test.py --model fixit-500 --output-name fixit_500_ollama

# Launch the minimal local web UI at http://127.0.0.1:7860
python src/app.py
```

---

## Security

- **Docker sandbox:** Generated/test code is executed only with `--rm --network none --memory 256m --cpus 1 --user 1000:1000` and a read-only bind mount (`:ro`).
- **No unsafe execution:** `src/app.py` never calls `eval`, `exec`, or runs pasted code.
- **Local only:** Gradio binds strictly to `127.0.0.1:7860` with `share=False`.
- **Secrets hygiene:** Kaggle credentials stay in `~/.kaggle/` outside the project; `src/make_data.py` scrubs common key/token patterns before saving training data.

---

## Data Attribution & Limits

- **Dataset:** Uses *"Python Questions from Stack Overflow"* (`stackoverflow/pythonquestions` on Kaggle), licensed under **CC BY-SA** — credit goes to Stack Overflow contributors. Older posts may reference Python 2 or outdated libraries.
- **Limits:** Small local models can be wrong or suggest partial snippets. Always read a suggested fix before running it.

## How It Was Built

Built as a hands-on learning project to understand local LLM fine-tuning, evaluation, quantization, and deployment — with AI assistance used along the way for scripting, debugging, and documentation.
