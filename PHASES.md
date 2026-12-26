# Phases

| # | Goal | Done when |
|---|---|---|
| 0 | Set up WSL2, Python, Unsloth, Docker | CUDA check prints True |
| 1 | Write 50 test cases | Each fails before its fix and passes after |
| 2 | Score the untuned model | Baseline numbers in MEMORY.md |
| 3 | Clean Stack Overflow data | 100 samples checked by hand |
| 4 | Generate broken-code examples | All 10 error types covered |
| 5 | Smoke test on 50 training examples | No out of memory, loss falls |
| 6 | Full fine-tune | Adapter saved |
| 7 | Score again | Fix rate beats the baseline |
| 8 | Export to GGUF Q8, load in Ollama | Answers match the trained model |
| 9 | Gradio app | BUGCHECK.md passed |
