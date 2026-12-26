# Security

## Running generated code
- Test fixes only in a disposable Docker container: no network, no access to your files, non-root user, time and memory limits.
- The app must never `eval`, `exec` or run code.

## Secrets
- Keep the Kaggle token in `~/.kaggle/`, never in the project.
- `.gitignore`: `.env`, `kaggle.json`, `data/`, `models/`, `.venv/`
- Remove keys and passwords from code before using it as training data or pasting it into the app.

## Downloads and app
- Download models only from official publishers. Prefer safetensors or GGUF.
- Listen on `127.0.0.1` only, with Gradio `share=False`.
- Pasted code may contain instructions aimed at the model. Treat all output as a suggestion.
