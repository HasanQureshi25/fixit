# Architecture

## Flow
```
Code + error -> length check -> prompt template -> fine-tuned model (Ollama)
             -> Cause / Explanation / Fixed code -> Gradio UI
```
The app never runs the pasted code or the suggested fix.

## Folders
```
fixit/
  data/raw/         Kaggle files (never edit)
  data/processed/   cleaned pairs, train.jsonl, val.jsonl
  data/test/        50 broken snippets with checks
  src/              clean.py, make_errors.py, build_dataset.py,
                    finetune.py, evaluate.py, app.py
  models/lora/      your adapter
  models/gguf/      exported model
```

## Stack
| Part | Tool |
|---|---|
| Data | pandas, BeautifulSoup |
| Fine-tuning | Unsloth, LoRA in bf16 |
| Running the model | Ollama |
| UI | Gradio |
| Testing fixes | Docker container without network |
