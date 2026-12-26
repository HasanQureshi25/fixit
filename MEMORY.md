# Project memory (Lab notebook)

Read at the start of each session and update at the end.

## Fixed decisions
- Hardware: NVIDIA GeForce RTX 3050 6GB Laptop GPU (`6144 MiB`), `15.71 GB` RAM
- Environment: WSL2 Ubuntu 26.04.1 LTS, Python `3.12.16` (`~/fixit/.venv`), Unsloth `2026.12.16`, PyTorch `2.14.1+cu132` (`cuda: True`), Docker `29.10.2`, Windows Ollama `0.33.2`
- Base model: `unsloth/Qwen3.5-2B` (bf16 LoRA, vision layers off)
- Security: code tested only in locked-down Docker (`--rm --network none --memory 256m --cpus 1 --user 1000:1000`, `:ro`); Gradio strictly on `127.0.0.1:7860` with `share=False`
- 30 separate test snippets (`~/fixit/data/test/cases.json`, 3 per error type across all 10 types) are **never** used for training (`0` overlaps verified)

## Current status
- Phases 1–5 and 7 complete (Phase 7 app running at `http://127.0.0.1:7860`, HTTP `200`)
- Phase 6 (4,000-example run) not run yet (recommended: `max_seq_length=512` and cleaner full-snippet Stack Overflow targets so it stays under 6 GB VRAM without spilling)

## Scores (same 30 Docker-verified test cases)
| Run | Examples | Epochs | Fixed out of 30 | Peak GPU memory | Time | Date |
|---|---|---|---|---|---|---|
| Untuned `qwen3.5:2b` (Ollama) | 0 | 0 | **27 / 30 (90.0%)** | 2.7 GB | 62.8s | 2026-12-26 |
| Fine-tuned `fixit_500_lora` (PyTorch bf16) | 500 | 2 | **26 / 30 (86.7%)** | 6.65 GB train | 77.01 min train / 301.9s eval | 2026-12-26 |
| Exported `fixit-500` (Ollama Q8_0, w/ extra SYSTEM) | 500 | 2 | 20 / 30 (66.7%) | 2.1 GB | 53.2s | 2026-12-26 |
| Exported `fixit-500` (Ollama Q8_0, exact template) | 500 | 2 | **25 / 30 (83.3%)** | 2.1 GB (`100% GPU`) | **53.2s (~1.3s/case)** | 2026-12-26 |
| Full (4,000) | 4000 | 2 | (not run) | | | |

## What I learned (real findings)
- **Phase 1:** Ubuntu 26.04 ships Python 3.14, which Unsloth does not support; used `uv` to create a Python `3.12.16` venv in `~/fixit/.venv`. Windows Ollama `0.33.2` worked smoothly while Ubuntu's GitHub download stalled (`0 B/s`).
- **Phase 2:** Untuned `qwen3.5:2b` ran 100% GPU (`2.4 GB`) in `8.3s` (with `think: false`).
- **Phase 3:** Verified all 30 test snippets inside Docker (caught `#07` and `#09` missing function calls and fixed them). Baseline score: **27/30 (90.0%)** (failed `#11 TypeError`, `#21 KeyError`, `#30 ZeroDivisionError`).
- **Phase 4:** Built `~/fixit/data/clean/train_500.jsonl` (`375` Stack Overflow score >= 5 + `125` Docker-verified generated, all 10 error types, `0` HTML tags, `0` test overlaps). Fixed stdout capture in Docker batch runner, `except ErrorType:` false positive, and HTML tags.
- **Phase 5:** Loss dropped **`1.9061 -> 0.8250`** (avg `1.0049`). Saved `~/fixit/models/fixit_500_lora` (`42M`). Peak VRAM hit **`6.65 GB`** on a `6.0 GB` card, triggering an OOM spill at step 34 (`7.3s/it -> 42.3s/it`, `77.01 min` total).
- **Evaluation (`fixit_500_lora` vs untuned):**
  - Fixed `#21 KeyError` (`KeyError: 2/3 -> 3/3`)!
  - Diagnosed the exact **root cause** correctly on all 4 failures (`#02`, `#11`, `#15`, `#30`) and followed the exact 3-part format (`Cause / Explanation / Fixed code`)!
  - Why it scored `26/30` instead of higher: `#02 SyntaxError` and `#11 TypeError` output only the **one changed line** instead of the full snippet (classic habit learned from Stack Overflow answers!). `#15` drifted to `list.index()` + `del`, and `#30` changed `5 - 5` to `5`.
- **Phase 7:** `~/fixit/src/app.py` (minimal ChatGPT-style Gradio UI) is connected to your exported **`fixit-500`** (`Q8_0 GGUF`, `2.1 GB`, `100% GPU`) in Ollama, live at `http://127.0.0.1:7860` (`status=200`, `share=False`, no `eval`/`exec`).
- **GGUF Export & Ollama debugging win (2026-12-26):** Merged `fixit_500_lora` into `~/fixit/models/fixit_500_merged` (`18s`, zero downloads) and imported into Ollama as `fixit-500` (`Q8_0`). Stripped an unused broken CLIP vision blob to make it pure text-only (`2.1 GB`, `100% GPU`). First Ollama score was `20/30` because `Modelfile` had a `SYSTEM` prompt never seen during training; removing it jumped the score straight to **`25/30` (83.3%)** in **`53.2s`** (**5.7× faster** than PyTorch bf16's `301.9s`, matching `26/30` within 1 test!).
- **Next improvement ideas (if doing Phase 6):** Filter Stack Overflow answers to keep full working code blocks (not 1-line diffs), use `max_seq_length=512` (so training stays under `6.0 GB` VRAM), and install `gcc` for faster Triton kernels.
